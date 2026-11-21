"""What happens to a message, in the order it has to happen.

The sequence matters more than any individual step. Everything that can reject
a message for free comes before anything that costs money or writes a row, so
the common case of ordinary group chatter never reaches the classifier, and a
message Telegram delivers twice never reaches it either.
"""

import asyncio
import logging
from collections.abc import Sequence
from datetime import date

from . import trace
from .answers import Answers
from .brief import Brief, Part, SpeechAct
from .classifier import ClassificationResult
from .config import Settings
from .documents import Documents
from .expenses import (
    build_expense,
    gap_note,
    merge_evidence,
    settle_with_early_transfer,
    settle_with_transfer,
)
from .intake import EXPENSE_COMMAND, Intake
from .listening import Heard, Listening
from .matching import (
    Match,
    MatchKind,
    find_early_transfer,
    find_match,
    recent_neighbours,
    resolve_by_answer,
)
from .outcome import Classifier, Outcome, evidence_held, message_from, stored_verdict
from .pricing import Usage
from .prompt import expected_documents, neighbour_context
from .recipients import RecipientBook
from .reconcile import Standing, reconcile
from .replies import find_date
from .reporting import Reporting
from .schema import (
    Action,
    DocumentType,
    ExpenseRecord,
    ExtractedExpense,
    MessageKind,
)
from .sheets import telegram_message_url
from .splitting import Splitting
from .store import ExpenseStore, MessageLog
from .telegram import Message, TelegramClient, Update
from .understand import Understander

log = logging.getLogger(__name__)


class ExpensePipeline(Intake, Listening, Reporting, Answers, Splitting, Documents):
    """One message at a time, from the webhook to a row, a question or nothing."""

    def __init__(
        self,
        telegram: TelegramClient,
        message_log: MessageLog,
        settings: Settings,
        classifier: Classifier | None = None,
        expenses: ExpenseStore | None = None,
        recipients: RecipientBook | None = None,
        understander: Understander | None = None,
    ) -> None:
        self._telegram = telegram
        self._log = message_log
        self._settings = settings
        self._classify = classifier
        self._expenses = expenses
        self._recipients = recipients or RecipientBook.from_csv(settings.recipient_aliases_file)
        self._understander = understander
        self._one_at_a_time = asyncio.Lock()

    async def handle(self, update: Update) -> Outcome:
        """One message at a time, because every decision reads the books first.

        Polling delivers updates in order, but the webhook does not: Cloud Run
        hands Telegram's deliveries to the same process at once, and a batch of
        photos arrives inside a few seconds. Each one decides what to file by
        reading the rows and the open questions, so two running together both
        read the state before either writes it, and both conclude they are the
        first: two rows for one expense, or the same question asked twice. The
        traffic is a few photos a day, so there is nothing to gain by letting
        them overlap. Deployment must also hold `--max-instances=1`, as a lock
        reaches no further than its own process.
        """
        message = update.effective_message
        async with self._one_at_a_time:
            with trace.tracing(
                message.chat.id if message else None, message.message_id if message else None
            ) as decisions:
                outcome = await self._handle(update)
                if message is not None:
                    log.info("%s; outcome=%s", decisions.summary(), outcome.action.value)
                return outcome

    async def _handle(self, update: Update) -> Outcome:
        message = update.effective_message
        if message is None:
            return Outcome(Action.IGNORED, "update carries no message")

        # Checked before the chat filter, because this is precisely the message
        # saying the configured chat id has just become the wrong one.
        migration = message.migration
        if migration is not None:
            return await self._report_migration(message, *migration)

        if not self._is_watched_chat(message):
            return Outcome(Action.IGNORED, f"chat {message.chat.id} is not the expense group")

        if message.sender is not None and message.sender.is_bot:
            return Outcome(Action.IGNORED, "sent by a bot")

        # Before anything that costs money: Telegram retries deliveries, and a
        # second pass over the same message is exactly the double expense this
        # service exists to prevent.
        if await self._log.seen(message.chat.id, message.message_id):
            return Outcome(
                Action.DUPLICATE_MESSAGE, f"message {message.message_id} already handled"
            )

        # Every message with words is read once, caption or typed, and where it
        # goes is decided by what it says rather than by what is attached.
        heard = await self._hear(message)

        # A message that carries a photo is never only an answer, whatever its
        # caption says: a photograph is a new document and has to be read as
        # one. Letting the caption decide cost the gardening invoice, which
        # arrived captioned "Gardening" while a question was open, was taken
        # for an answer to it, and was never downloaded or filed.
        if message.largest_photo is None:
            routed = await self._route_text(message, heard)
            if routed is not None:
                return routed

        if message.largest_photo is None and message.document is not None:
            trace.route("document")
            name = message.document.file_name or "that file"
            await self._say_in_group(
                message,
                f"I can only read photos, images and PDFs, so I could not use {name}. "
                "Please send it as a PDF or a photo.",
            )
            return await self._remember(
                message, Action.IGNORED, f"unsupported file type: {message.document.mime_type}"
            )

        reading_cost = heard.reading.charged if heard is not None else None
        if not self._is_candidate(message):
            trace.route("text")
            nudged = await self._loose_follow_up(message)
            if nudged is not None:
                trace.note("loose_follow_up", "told to reply to the receipt")
                return nudged
            return await self._remember(
                message, Action.IGNORED, "no photo and no /expense command", usage=reading_cost
            )

        trace.route("photo" if message.largest_photo is not None else "command")

        image = await self._fetch_photo(message)
        photo_path = self._store_photo(message, image)

        if self._classify is None:
            return await self._remember(
                message,
                Action.AWAITING_CLASSIFIER,
                "photo received, classifier not wired up yet",
                photo_path=photo_path,
                usage=reading_cost,
            )

        # What was filed just before, so that a photo and its twin are read
        # alike. Sent apart from the caption, which stays as the sender wrote it.
        neighbours = ""
        if self._expenses is not None:
            neighbours = neighbour_context(
                recent_neighbours(await self._expenses.load_expenses(), message.message_id)
            )
        # What the sender said to expect, from the Brief and not the raw
        # caption, so that a count or a figure the parsers could not find in
        # the words never reaches the model as a claim.
        expected = expected_documents(heard.brief) if heard is not None else ""
        if expected:
            trace.note(
                "expected",
                "told the classifier what to look for",
                count=heard.brief.declared_count,
                figures=[item.amount_idr for item in heard.brief.items],
            )
        # Each hint is passed only when there is something to say, so a bare
        # photo reaches the classifier exactly as it always did.
        hints = {
            name: text
            for name, text in (("neighbours", neighbours), ("expected", expected))
            if text
        }
        result = await self._classify(image, message.body, **hints)
        # Reading the caption is part of what this photo cost.
        result = ClassificationResult(result.classification, result.usage.plus(reading_cost))
        outcome = await self._act_on(
            message, result, photo_path, heard.brief if heard is not None else None
        )
        if heard is not None and outcome.action in (
            Action.CREATED_EXPENSE,
            Action.ENRICHED_EXPENSE,
            Action.SETTLED_MANY,
        ):
            await self._settle_what_the_caption_names(message, heard)
        return outcome

    async def _route_text(self, message: Message, heard: Heard | None) -> Outcome | None:
        """Typed text, sent where its Brief says. None leaves it to the text route.

        Chatter the model is sure of is let go here. An answer, a correction or
        an instruction goes to the answers, and so does anything typed as a
        reply to a question or to a receipt the bot asked about, because a
        reply gesture is the strongest sign the bot is being spoken to: if the
        words cannot be used the person is asked again. A command is a
        document to read, never an answer.
        """
        if heard is None or message.body.lower().startswith(EXPENSE_COMMAND):
            return None
        brief = heard.brief
        if brief.speech_act is SpeechAct.CHATTER and brief.is_sure:
            trace.route("chatter")
            return await self._remember(
                message, Action.IGNORED, f"chatter: {brief.note}", usage=heard.reading.charged
            )
        if brief.is_an_answer or heard.hinted is not None or heard.asked_as is not None:
            answered = await self._act_on_answer(message, heard)
            if answered is not None:
                trace.route("answer")
                return answered
        return None

    async def _settle_what_the_caption_names(self, message: Message, heard: Heard) -> None:
        """A caption naming a receipt still being asked about: see if this photo settles it.

        "Bill for the previous transfer" sent while that transfer waits on its
        missing bill fills the question with this document. The receipt is
        replayed from its stored reading, so it may settle, merge or turn out
        to be this same document again, but it is never asked about and never
        filed as new: nobody has answered it. A figure in the caption belongs
        to this photo and is never applied to the other receipt.
        """
        named = heard.brief.refers_to.message_id
        if named is None or named == message.message_id:
            return
        question = next((q for q in await self._open_questions() if q.message_id == named), None)
        trace.note(
            "caption_names", "a waiting receipt" if question else "nothing waiting", receipt=named
        )
        if question is None:
            return
        verdict = stored_verdict(question)
        if verdict is None or verdict.expense is None:
            return
        replayed = await self._file_expense(
            message_from(question),
            ClassificationResult(verdict, Usage(self._model_name(), 0, 0, 0, 0)),
            question.photo_path,
            may_ask=False,
        )
        trace.note("replay", replayed.action.value, receipt=named)
        if replayed.action in (
            Action.SETTLED_MANY,
            Action.ENRICHED_EXPENSE,
            Action.DUPLICATE_EXPENSE,
        ):
            await self._say_in_group(
                message,
                f"That also closed the question about message {named}: {replayed.detail}",
            )

    async def _act_on(
        self,
        message: Message,
        result: ClassificationResult,
        photo_path: str | None,
        brief: Brief | None = None,
    ) -> Outcome:
        """A fresh reading of a photo, held against what its sender said, then filed.

        Reconcile decides what used to be decided by the reading's confidence
        and its doubt about the total: those still ask, but only where the
        caption said nothing that vouches for the figures. What the sender
        stated is applied before anything is filed or asked, so the reading
        kept on the log, which an answer and a replay start from, is the one
        with their figures in it.
        """
        verdict = result.classification
        trace.note(
            "classifier",
            verdict.kind.value,
            document_type=verdict.document_type.value,
            confidence=verdict.confidence,
            amount=verdict.expense.amount if verdict.expense else None,
            documents=len(verdict.expenses),
            more_expenses=verdict.more_expenses,
            covers_several=verdict.covers_several,
            amount_in_doubt=verdict.amount_in_doubt,
            note=verdict.note,
        )

        if verdict.kind is MessageKind.NOT_EXPENSE:
            return await self._remember(
                message, Action.IGNORED, verdict.note, photo_path, result=result
            )

        if verdict.kind is MessageKind.INCONCLUSIVE:
            trace.note("gate:kind", "ask", why="inconclusive")
            return await self._ask_human(
                message, result, photo_path, "the classifier could not decide"
            )

        reconciled = reconcile(brief, verdict, self._settings.confidence_threshold)
        trace.reconciled(reconciled.for_trace())
        trace.note(
            "reconcile",
            reconciled.standing.value,
            findings=[finding.said for finding in reconciled.findings],
        )
        result = ClassificationResult(reconciled.classification, result.usage)
        if reconciled.standing is Standing.CONFLICT:
            return await self._ask_human(
                message, result, photo_path, reconciled.why, findings=reconciled.conflicts
            )

        if self._expenses is None:
            return await self._remember(
                message,
                Action.AWAITING_SHEET,
                "read as an expense; no expense store is configured",
                photo_path,
                result=result,
            )

        return await self._file_expense(
            message,
            result,
            photo_path,
            comment=reconciled.comment,
            division=reconciled.division,
        )

    async def _file_expense(
        self,
        message: Message,
        result: ClassificationResult,
        photo_path: str | None,
        comment: str = "",
        confirmed: bool = False,
        answered: bool = False,
        asked_why: str = "",
        may_ask: bool = True,
        division: Sequence[Part] = (),
    ) -> Outcome:
        """Create a row, complete one, recognise one we have, or ask.

        `confirmed` means a person has already agreed to what was proposed, so
        raising the question again would only ask the same thing twice. What
        they agreed to is whatever was proposed, and matching is deterministic,
        so running it again recovers the proposal rather than it having to be
        carried around in the message log.

        `answered` is wider: a person said something about this receipt, agreeing
        or not, so the gates that put the question (bills still waiting, a match
        in doubt) are not raised again, and nor is reconcile, which only ever
        sees a fresh reading. `asked_why`
        is what was asked, and a match that comes back with the same reason is
        the same question, so it is taken as settled by the answer.

        `may_ask` is False when this is a replay of a receipt that was already
        waiting, run because something else changed. A replay may settle or
        merge, since that is what it is for, but it never asks, and it never
        files a receipt as new: nobody has said yes to that one.

        `division` is the shares the caption divided one payment into. It is
        carried out only for a payment the books do not already hold: a copy
        sent twice is still a duplicate, and one that pays bills on file
        settles them, since those bills already carry the categories.
        """
        incoming = result.classification.expense
        assert incoming is not None  # guaranteed by the Classification validator
        if result.classification.more_expenses:
            trace.note("file", "several bills on one photo", confirmed=confirmed)
            return await self._file_documents(
                message, result, photo_path, comment, confirmed, answered, asked_why, may_ask
            )
        document_type = result.classification.document_type
        url = telegram_message_url(message.chat.id, message.message_id)
        stated_on = find_date(message.body, message.received_on)

        match = await self._match(message, incoming, document_type, stated_on)
        trace.note(
            "match",
            match.kind.value,
            reason=match.reason,
            expense=match.expense.expense_id if match.expense else None,
            candidates=[candidate.expense_id for candidate in match.candidates],
            stated_on=stated_on.isoformat() if stated_on else None,
            confirmed=confirmed,
        )

        if match.kind is MatchKind.DUPLICATE:
            return await self._remember(
                message,
                Action.DUPLICATE_EXPENSE,
                match.reason,
                photo_path,
                result=result,
                expense_id=match.expense.expense_id if match.expense else None,
                message_url=url,
            )

        if division and match.kind is MatchKind.NEW:
            return await self._divide_as_stated(message, result, photo_path, division)

        if (
            match.kind is MatchKind.NEW
            and document_type is DocumentType.TRANSFER_RECEIPT
            and not confirmed
            and not answered
        ):
            # A transfer cannot be ruled unrelated while a bill nobody could
            # read is still waiting, because that bill is the likeliest thing
            # it paid for. Filing it anyway counts the reimbursement twice.
            waiting = [
                question for question in await self._open_questions() if question.is_about_a_bill
            ]
            trace.note("gate:bills_waiting", "ask" if waiting else "pass", waiting=len(waiting))
            if waiting and not may_ask:
                return self._left_waiting("bills are still waiting to be read")
            if waiting:
                return await self._ask_human(
                    message,
                    result,
                    photo_path,
                    f"{len(waiting)} bill(s) are still waiting to be read, so this transfer "
                    "may be reimbursing one of them rather than being an expense of its own",
                    match=match,
                    message_url=url,
                )

        # The same reason as the question a person has just answered is the same
        # question, however the answer was worded, so it is settled rather than
        # raised again. A different reason is a new doubt and is asked.
        repeated = answered and match.kind is MatchKind.ASK and match.reason in asked_why
        if match.kind is MatchKind.ASK and not confirmed and not repeated:
            trace.note("gate:match", "ask", reason=match.reason)
            if not may_ask:
                return self._left_waiting(match.reason)
            return await self._ask_human(
                message, result, photo_path, match.reason, match=match, message_url=url
            )
        if confirmed or repeated:
            match = resolve_by_answer(match, comment, self._recipients, incoming.recipient)
            trace.note("resolve_by_answer", match.kind.value, reason=match.reason)

        if match.kind is MatchKind.SETTLE_MANY or (
            match.kind is MatchKind.ASK and match.settles_together
        ):
            gap = gap_note(match.candidates, incoming.amount)
            for candidate in match.candidates:
                await self._expenses.update_expense(
                    settle_with_transfer(
                        candidate,
                        incoming,
                        url,
                        self._recipients,
                        stated_on,
                        message.received_on,
                        gap,
                    )
                )
            return await self._remember(
                message,
                Action.SETTLED_MANY,
                match.reason,
                photo_path,
                result=result,
                expense_id=match.candidates[0].expense_id,
                message_url=url,
            )

        if not may_ask and match.kind is MatchKind.NEW:
            return self._left_waiting("it matches nothing yet, and nobody has said yes to it")

        row, merged = await self._merge_or_create(
            message, incoming, document_type, match, url, stated_on, comment, taken=set()
        )
        trace.note("file", "merged into a row" if merged else "new row", expense=row.expense_id)
        if merged:
            return await self._remember(
                message,
                Action.ENRICHED_EXPENSE,
                # What happened, not why it was ever in doubt. The doubt is
                # already recorded against the question that was asked, and
                # repeating it back as a confirmation reads like being asked
                # the same thing twice.
                f"{row.expense_id}: {row.amount_k_idr} k IDR to {row.vendor} "
                f"now has {evidence_held(row)}",
                photo_path,
                result=result,
                expense_id=row.expense_id,
                message_url=url,
            )

        detail = f"{row.expense_id}: {row.amount_k_idr} k IDR to {row.vendor}"
        if document_type is DocumentType.BILL:
            detail += await self._settle_early_transfer([row], message)
        return await self._remember(
            message,
            Action.CREATED_EXPENSE,
            detail,
            photo_path,
            result=result,
            expense_id=row.expense_id,
            message_url=url,
        )

    def _left_waiting(self, why: str) -> Outcome:
        """What a replay returns instead of asking: nothing changes, nothing is said."""
        trace.note("replay", "left waiting", why=why)
        return Outcome(Action.IGNORED, f"left waiting: {why}")

    async def _match(
        self,
        message: Message,
        document: ExtractedExpense,
        document_type: DocumentType,
        stated_on: date | None,
        existing: list[ExpenseRecord] | None = None,
    ) -> Match:
        """What the books say about one document, read afresh unless rows are handed in."""
        if existing is None:
            existing = await self._expenses.load_expenses()
        return find_match(
            document,
            document_type,
            existing,
            self._recipients,
            message.received_on,
            stated_on,
            caption=message.body,
            message_number=message.message_id,
        )

    async def _merge_or_create(
        self,
        message: Message,
        document: ExtractedExpense,
        document_type: DocumentType,
        match: Match,
        url: str,
        stated_on: date | None,
        comment: str,
        taken: set[str],
    ) -> tuple[ExpenseRecord, bool]:
        """Carry out a match: add the document to the row it belongs to, or start one.

        A question that named one expense to merge with becomes that merge once
        someone says yes, which is what "ok" to it has to mean: filing a second
        row instead is the double count the question was raised about. `taken`
        holds the rows this photo has already merged into, so two bills on one
        page never pile onto the same row. Returns the row and whether it was merged.
        """
        target = match.expense if match.kind in (MatchKind.ENRICH, MatchKind.ASK) else None
        if target is not None and target.expense_id not in taken:
            taken.add(target.expense_id)
            row = merge_evidence(
                target,
                document,
                document_type,
                url,
                self._recipients,
                stated_on,
                message.received_on,
            )
            await self._expenses.update_expense(row)
            return row, True
        row = build_expense(
            document,
            document_type,
            self._recipients,
            message_url=url,
            received_on=message.received_on,
            comment=comment,
            stated_on=stated_on,
        )
        await self._expenses.append_expense(row)
        return row, False

    async def _settle_early_transfer(self, arrived: list[ExpenseRecord], message: Message) -> str:
        """Pair freshly filed bills with a transfer that was sent before them.

        Returns a sentence to append to what was done, or nothing. The transfer
        was filed as an expense of its own when it arrived, since no bill
        existed to settle; once its bills are in, that row is the batch counted
        a second time, so each bill takes its evidence and the row goes.
        """
        if not arrived:
            return ""
        existing = await self._expenses.load_expenses()
        early = find_early_transfer(arrived, existing, self._recipients)
        if early is None:
            return ""
        trace.note(
            "early_transfer",
            "bills settled by an earlier transfer",
            transfer=early.transfer.expense_id,
            bills=[bill.expense_id for bill in early.bills],
        )
        record = await self._record_at(early.transfer.transfer_photo_url, message.chat.id)
        verdict = stored_verdict(record) if record is not None else None
        # What the transfer really was, to the rupiah, when its reading is
        # still in the log; otherwise the thousand its row was rounded up to.
        paid = (
            verdict.expense.amount
            if verdict is not None and verdict.expense is not None
            else early.transfer.amount_k_idr * 1000
        )
        gap = gap_note(early.bills, paid)
        for bill in early.bills:
            await self._expenses.update_expense(
                settle_with_early_transfer(bill, early.transfer, self._recipients, gap)
            )
        # Last, because deleting a sheet row moves every row beneath it and the
        # updates above go by row number.
        await self._expenses.delete_expense(early.transfer)

        ids = ", ".join(bill.expense_id for bill in early.bills)
        if record is not None and verdict is not None:
            await self._remember(
                message_from(record),
                Action.SETTLED_MANY,
                f"settled {len(early.bills)} bills that arrived after it: {ids}",
                record.photo_path,
                result=ClassificationResult(verdict, Usage(self._model_name(), 0, 0, 0, 0)),
                expense_id=early.bills[0].expense_id,
                message_url=record.message_url,
            )
        return (
            f"; settled by the earlier transfer {early.transfer.expense_id} "
            f"({early.transfer.amount_k_idr} k IDR), whose row is replaced by "
            f"these {len(early.bills)}"
        )
