"""What happens to a message, in the order it has to happen.

The sequence matters more than any individual step. Everything that can reject
a message for free comes before anything that costs money or writes a row, so
the common case of ordinary group chatter never reaches the classifier, and a
message Telegram delivers twice never reaches it either.
"""

import asyncio
import logging
from collections.abc import Sequence
from datetime import UTC, datetime

from . import trace
from .answers import Answers
from .brief import Brief, Part, SpeechAct
from .chasing import Chasing
from .classifier import ClassificationResult
from .config import Settings
from .executing import Executing
from .holding import Holding
from .intake import EXPENSE_COMMAND, Intake
from .listening import Heard, Listening
from .matching import recent_neighbours
from .outcome import Classifier, Outcome, message_from, stored_plan, stored_verdict
from .plan import Situation, Stated, Status, Waiting, plan_filing, stated_bills
from .pricing import Usage
from .prompt import expected_documents, neighbour_context
from .recipients import RecipientBook
from .reconcile import Standing, reconcile
from .replies import find_date
from .reporting import Reporting
from .schema import (
    Action,
    DocumentType,
    MessageKind,
)
from .sheets import telegram_message_url
from .splitting import Splitting
from .store import ExpenseStore, MessageLog, MessageRecord
from .telegram import Message, TelegramClient, Update
from .understand import Understander

log = logging.getLogger(__name__)


class ExpensePipeline(
    Intake, Listening, Reporting, Answers, Splitting, Executing, Holding, Chasing
):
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
        # The group's clock while a message is handled; see `_now`.
        self._clock: datetime | None = None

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
            self._clock = (
                datetime.fromtimestamp(message.date, UTC) if message and message.date else None
            )
            try:
                with trace.tracing(
                    message.chat.id if message else None, message.message_id if message else None
                ) as decisions:
                    outcome = await self._handle(update)
                    if message is not None:
                        log.info("%s; outcome=%s", decisions.summary(), outcome.action.value)
                    return outcome
            finally:
                self._clock = None

    async def tick(self) -> None:
        """Chase unanswered questions and release held transfers, with no message to prompt it.

        Called on a schedule, so that a quiet group still gets its reminder
        and the owner still hears in the morning. Every message does the same
        on its way out; this only covers the hours nobody writes.
        """
        async with self._one_at_a_time:
            self._clock = datetime.now(UTC)
            try:
                await self._chase()
                await self._release_held(self._clock)
            finally:
                self._clock = None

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

        outcome = await self._take_in(message)
        # Whatever this message was, the clock has moved for the questions
        # still waiting, and the books or the clock may have moved for a
        # transfer held for its bills. Its own outcome stands either way: it is
        # already logged, and the next message looks at them all again.
        try:
            await self._chase()
        except Exception:
            log.exception("chasing the open questions after %s failed", message.message_id)
        try:
            await self._release_held(self._now())
        except Exception:
            log.exception("replaying the held transfers after %s failed", message.message_id)
        return outcome

    async def _take_in(self, message: Message) -> Outcome:
        """A new message from the group, read and acted on."""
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
        replayed = await self._replay(question)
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
                message,
                result,
                photo_path,
                reconciled.why,
                findings=reconciled.conflicts,
                declared=brief.declared_count if brief is not None else None,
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
            stated=() if reconciled.division else stated_bills(brief, verdict.document_type),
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
        stated: Sequence[Stated] = (),
        waiting: Waiting | None = None,
    ) -> Outcome:
        """Plan what this reading does to the books, then do it, or ask first.

        `confirmed` means a person has already agreed to what was proposed, so
        raising the question again would only ask the same thing twice. An "ok"
        normally carries out the plan the question stored (see `_resume`); this
        is the way back when that plan no longer stands, and matching is
        deterministic, so it recovers the same proposal from the books as they
        are now.

        `answered` is wider: a person said something about this receipt,
        agreeing or not, so the question they answered is not raised again, a
        transfer is not held back for its bills, and reconcile, which only ever
        sees a fresh reading, does not run. `asked_why` is what was asked, and a
        match that comes back with the same reason is the same question, so it
        is taken as settled by the answer.

        `may_ask` is False when this is a replay of a receipt that was already
        waiting, run because something else changed. A replay may settle or
        merge, since that is what it is for, but it never asks, and it never
        files a receipt as new: nobody has said yes to that one.

        `division` is the shares the caption divided one payment into, and
        `stated` the bills a transfer's caption says it pays. `waiting` is
        what a held transfer is replayed with; for a transfer just arrived it
        is worked out here, from the bills still being asked about.
        """
        verdict = result.classification
        assert verdict.expense is not None  # guaranteed by the Classification validator
        url = telegram_message_url(message.chat.id, message.message_id)
        stated_on = find_date(message.body, message.received_on)
        if (
            waiting is None
            and may_ask
            and not confirmed
            and not answered
            and not verdict.more_expenses
            and verdict.document_type is DocumentType.TRANSFER_RECEIPT
        ):
            waiting = Waiting(bills=await self._bills_asked_about(message))

        planned = plan_filing(
            verdict,
            Situation(
                existing=await self._expenses.load_expenses(),
                recipients=self._recipients,
                message_id=message.message_id,
                url=url,
                received_on=message.received_on,
                stated_on=stated_on,
                caption=message.body,
                comment=comment,
                confirmed=confirmed,
                answered=answered,
                asked_why=asked_why,
                may_ask=may_ask,
                may_file_new=may_ask,
                division=tuple(division),
                stated=tuple(stated),
                waiting=waiting,
            ),
        )
        plan, match = planned.plan, planned.match
        if match is not None:
            trace.note(
                "match",
                match.kind.value,
                reason=match.reason,
                expense=match.expense.expense_id if match.expense else None,
                candidates=[candidate.expense_id for candidate in match.candidates],
                stated_on=stated_on.isoformat() if stated_on else None,
                confirmed=confirmed,
            )
        trace.note(
            "plan",
            plan.status.value,
            reason=plan.reason,
            steps=[step.kind.value for step in plan.steps],
            plan=plan.id,
        )

        if plan.status is Status.DUPLICATE:
            return await self._remember(
                message,
                Action.DUPLICATE_EXPENSE,
                plan.reason,
                photo_path,
                result=result,
                expense_id=plan.expense_id,
                message_url=url,
                plan=plan,
            )
        if plan.status is Status.WAIT:
            return self._left_waiting(plan.reason)
        if plan.status is Status.ASK:
            return await self._ask_human(
                message,
                result,
                photo_path,
                plan.reason,
                match=match,
                message_url=url,
                findings=planned.findings,
                plan=plan,
            )
        return await self._carry_out(
            message, result, photo_path, plan, comment=comment, stated_on=stated_on
        )

    async def _bills_asked_about(self, message: Message) -> tuple[int, ...]:
        """The bills still being asked about, which a transfer arriving now may be paying."""
        return tuple(
            question.message_id
            for question in await self._open_questions()
            if question.is_about_a_bill and question.message_id != message.message_id
        )

    async def _replay(self, record: MessageRecord) -> Outcome:
        """A receipt still waiting, run again from its stored reading because the books changed.

        It costs nothing, since the reading was logged rather than read again,
        and it may settle or merge but never asks or files anything new. The
        bills a transfer's caption listed come back from its stored plan.
        """
        verdict = stored_verdict(record)
        if verdict is None or verdict.expense is None:
            return Outcome(Action.IGNORED, f"nothing stored to replay for {record.message_id}")
        plan = stored_plan(record)
        return await self._file_expense(
            message_from(record),
            ClassificationResult(verdict, Usage(self._model_name(), 0, 0, 0, 0)),
            record.photo_path,
            may_ask=False,
            stated=tuple(plan.stated) if plan is not None else (),
        )

    def _left_waiting(self, why: str) -> Outcome:
        """What a replay returns instead of asking: nothing changes, nothing is said."""
        trace.note("replay", "left waiting", why=why)
        return Outcome(Action.IGNORED, f"left waiting: {why}")
