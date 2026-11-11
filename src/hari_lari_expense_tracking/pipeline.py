"""What happens to a message, in the order it has to happen.

The sequence matters more than any individual step. Everything that can reject
a message for free comes before anything that costs money or writes a row, so
the common case of ordinary group chatter never reaches the classifier, and a
message Telegram delivers twice never reaches it either.
"""

import asyncio
import logging
import re
from collections.abc import Awaitable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Protocol

from pydantic import ValidationError

from .classifier import ClassificationResult, extension_for
from .config import Settings
from .expenses import (
    Share,
    build_expense,
    divide,
    merge_evidence,
    settle_with_early_transfer,
    settle_with_transfer,
)
from .interpret import (
    Intent,
    Interpretation,
    OpenAIAnswerInterpreter,
    OpenQuestion,
    Understanding,
)
from .matching import Match, MatchKind, find_early_transfer, find_match, recent_neighbours
from .pricing import Usage
from .prompt import correction_caption, neighbour_context, share_caption
from .recipients import RecipientBook
from .replies import Answer, Reply, find_amounts, find_date, parse_reply, what_went_wrong
from .schema import (
    LOCAL_TZ,
    SHARE_OF_A_PAYMENT,
    Action,
    Classification,
    Currency,
    DocumentType,
    ExpenseRecord,
    MessageKind,
    round_up_to_k_idr,
)
from .sheets import telegram_message_url
from .store import ExpenseStore, MessageLog, MessageRecord
from .telegram import Chat, Message, PhotoSize, TelegramClient, Update

log = logging.getLogger(__name__)

EXPENSE_COMMAND = "/expense"


# How far back a question looks for other photos recently given up on. Long
# enough to cover a batch being photographed one receipt at a time, short enough
# that an unrelated question from the morning is not offered as the explanation.
QUESTION_MEMORY = timedelta(minutes=30)


def _what_to_reply(verdict: Classification, match: Match | None = None) -> str:
    """What would actually unblock this, said in one line.

    An amount nobody could read is the expensive case: one number settles both
    the bill and the transfer that was waiting on it, so it is worth asking for
    plainly rather than leaving a person to work out what is wanted.
    """
    if verdict.covers_several and verdict.expense is not None:
        # The example carries the shape of an answer rather than demanding it:
        # "the rest" is how people divide a payment out loud, and typing every
        # figure when one can be worked out is the sort of thing that gets a
        # correction left undone.
        return (
            "How should I divide it? Reply with the parts, for example "
            f"'{_a_plausible_share(verdict.expense.amount)} for the first, the rest for "
            "the other', or 'ok' to file it whole as read."
        )
    if verdict.more_expenses:
        return (
            f"Reply 'ok' to file all {len(verdict.expenses)} orders as read, or say which "
            "order is wrong and what its total is."
        )
    if match is not None and match.missing_k is not None:
        return (
            f"Reply with the total of the missing bill in IDR (about "
            f"{match.missing_k} k), or 'alone' to file this transfer as its own expense."
        )
    if verdict.document_type is DocumentType.TRANSFER_RECEIPT:
        # A figure typed here is read as the missing bill's, never as this
        # transfer's: a bank screenshot's total was never in doubt.
        return (
            "Reply with the total of the bill I could not read, "
            "or 'alone' to file this transfer as its own expense."
        )
    expense = verdict.expense
    if expense is None or expense.amount <= 0:
        return "Reply with the total in IDR, or 'no' if this is not an expense."
    return "Reply 'ok' to file it as read, or with the correct total in IDR."


def _a_plausible_share(total: float) -> str:
    """A round figure under the total, so the example reads like a real answer."""
    half = int(total) // 2
    millions = max(1, half // 1_000_000)
    return f"{millions}jt" if millions * 1_000_000 < total else f"{half:,}".replace(",", ".")


def _stored_verdict(asked: MessageRecord) -> Classification | None:
    """The reading kept with the question, so an answer costs no tokens.

    The whole classification is logged, which means a correction is a matter of
    replacing one field and running the rest of the pipeline again rather than
    showing the photo to the model a second time.
    """
    if not asked.classification:
        return None
    try:
        return Classification.model_validate(asked.classification)
    except ValidationError:
        log.warning("the reading stored for message %s no longer parses", asked.message_id)
        return None


def _plainly(reply: Reply) -> Intent | None:
    """What the parser can tell on its own, free and instantly.

    Only the unmistakable short answers. Anything that reads as prose is left
    to the model, which is the whole reason this is not a keyword list.
    """
    if reply.answer is Answer.CONFIRM:
        return Intent.AGREES
    if reply.answer is Answer.ALONE:
        return Intent.ITS_OWN_EXPENSE
    if reply.answer is Answer.REJECT:
        return Intent.NOT_AN_EXPENSE
    if reply.answer is Answer.AMOUNT:
        return Intent.CORRECTS_THE_READING
    return None


def _with_amount(verdict: Classification, amount_idr: int | None, said: str) -> Classification:
    """A person's correction over the top of what the model read.

    All this can take from an answer is the figure, so it is the fallback for
    when the photo cannot go back to the model, not the usual path.
    """
    expense = verdict.expense
    if amount_idr is not None and expense is not None:
        # The currency goes with the amount: a total typed into the group is
        # rupiah, whatever the model thought it was looking at.
        expense = expense.model_copy(update={"amount": float(amount_idr), "currency": Currency.IDR})
    return verdict.model_copy(
        update={
            "expense": expense,
            "kind": MessageKind.EXPENSE,
            "confidence": 1.0,
            "note": f"{verdict.note} Corrected in the group: {said}.",
        }
    )


def _question_answered(
    reply: Reply, hinted: MessageRecord | None, questions: list[MessageRecord]
) -> MessageRecord | None:
    """Which open question an answer is about, or None when it is unclear.

    An amount always describes a bill. A transfer's total is machine-printed on
    a bank screenshot and is never the thing in doubt, and the question raised
    about a transfer asks for the total of the bill that is missing from its
    batch. So a figure is taken to that bill even when it was typed under the
    transfer, which is what previously turned a 980 k transfer into a 260 k one.
    """
    if reply.amount_idr is not None or reply.candidates:
        bill = _the_bill_among(hinted, questions)
        if bill is not None:
            return bill
        if hinted is not None and not any(q.is_about_a_bill for q in questions):
            # Nothing but transfers are open, so the figure is this one's own.
            return hinted
        return None

    if hinted is not None:
        return hinted
    return questions[0] if len(questions) == 1 else None


def _describe(question: MessageRecord) -> OpenQuestion:
    """One waiting question, as it was put to the group.

    Nothing is worked out again here. The reason a question was asked already
    names everything an answer could be about, including the row a merge was
    proposed with and both of its dates, so re-deriving that would only risk
    saying something different from what the group was actually asked.
    """
    verdict = _stored_verdict(question)
    expense = verdict.expense if verdict is not None else None
    return OpenQuestion(
        message_id=question.message_id,
        about=question.summary,
        asked=question.detail,
        amount_k_idr=int(expense.amount / 1000) if expense and expense.amount else None,
    )


def _the_bill_among(
    preferred: MessageRecord | None, questions: list[MessageRecord]
) -> MessageRecord | None:
    """The bill question a figure belongs to, if there is no doubt which.

    A transfer's total is machine-printed on a bank screenshot and is never the
    thing in doubt, and the question raised about one asks for the total of the
    bill missing from its batch. So a figure goes to the bill even when it was
    typed under the transfer, which is what turned a 980 k transfer into a
    260 k one.
    """
    if preferred is not None and preferred.is_about_a_bill:
        return preferred
    bills = [question for question in questions if question.is_about_a_bill]
    return bills[0] if len(bills) == 1 else None


def _which_one(questions: list[MessageRecord]) -> str:
    """Asked back when an answer could belong to more than one question."""
    lines = ["I am not sure which of these you mean. Reply to the one you are answering:"]
    for question in questions[:4]:
        lines.append(f"  {question.summary[:90]}")
    return "\n".join(lines)


def _message_from(record: MessageRecord) -> Message:
    """The receipt a question was about, rebuilt from the log.

    An answer arrives as its own message, but the row belongs to the photo, so
    that is the message the rest of the pipeline has to see.

    Dated by the photo's own arrival rather than by now, because a bill with
    no date of its own is dated by the day it reached the group: answering on Friday
    about Tuesday's receipt must not file it under Friday, which would put it
    outside the window of the transfer reimbursing it.
    """
    # The photo is carried too, so that logging the rebuilt receipt again keeps
    # the file_id: a record written for an answer replaces the question's, and
    # one that forgot the photo would leave the next correction nothing to fetch.
    photo = [PhotoSize(file_id=record.file_id, file_unique_id="")] if record.file_id else []
    return Message(
        message_id=record.message_id,
        date=record.message_date or int(record.received_at.timestamp()),
        chat=Chat(id=record.chat_id),
        caption=record.body,
        photo=photo,
    )


def _confirmation(outcome: "Outcome", settled: list[str]) -> str:
    """Said back in the group, so an answer is visibly acted on."""
    lines = [f"Done: {outcome.detail}"]
    if settled:
        lines += ["", "That also closed:"]
        lines += [f"  {detail}" for detail in settled]
    return "\n".join(lines)


def _split_confirmation(filed: list["Outcome"]) -> str:
    """What the division came to, so it can be checked at a glance."""
    lines = [f"Divided into {len(filed)} expenses:"]
    lines += [f"  {outcome.detail}" for outcome in filed]
    return "\n".join(lines)


def _answer_notice(message: Message, asked: MessageRecord, outcome: str) -> str:
    """The copy the owner asked for: what was answered, and by whom."""
    return (
        f"{message.sender_label or 'Someone'} answered a question in the group.\n\n"
        f"About  : {asked.summary}\n"
        f"Said   : {message.body}\n"
        f"Result : {outcome}"
    )


def _evidence_held(expense: ExpenseRecord) -> str:
    """What we already have for an expense, for the question text."""
    if expense.bill_sent and expense.transfer_sent:
        return "bill and transfer"
    if expense.bill_sent:
        return "bill only"
    return "transfer only"


# Typed text counts as a loose follow-up only when it is this short and sent
# within this many message numbers of a filed receipt (the bot's own replies
# take numbers too).
LOOSE_TEXT_WORDS = 15
LOOSE_LOOKBACK = 4
_TALKS_ABOUT_A_RECEIPT = re.compile(
    r"\b(bill|nota|transfer|receipt|duplicate|previous|belongs?|same)\b", re.IGNORECASE
)


class Classifier(Protocol):
    """Reads one photo. `neighbours` is only passed when there is something to say."""

    def __call__(
        self, image: bytes | None, caption: str, neighbours: str = ""
    ) -> Awaitable[ClassificationResult]: ...


@dataclass(frozen=True)
class Outcome:
    action: Action
    detail: str

    def __str__(self) -> str:
        return f"{self.action.value}: {self.detail}" if self.detail else self.action.value


class ExpensePipeline:
    def __init__(
        self,
        telegram: TelegramClient,
        message_log: MessageLog,
        settings: Settings,
        classifier: Classifier | None = None,
        expenses: ExpenseStore | None = None,
        recipients: RecipientBook | None = None,
        interpreter: "OpenAIAnswerInterpreter | None" = None,
    ) -> None:
        self._telegram = telegram
        self._log = message_log
        self._settings = settings
        self._classify = classifier
        self._expenses = expenses
        self._recipients = recipients or RecipientBook.from_csv(settings.recipient_aliases_file)
        self._interpret = interpreter
        self._last_interpretation: Interpretation | None = None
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
        async with self._one_at_a_time:
            return await self._handle(update)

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

        # An answer carries no photo and would otherwise be dropped as
        # chatter, so it is read before the photo test. A message that does
        # carry a photo is never an answer, whatever its caption says: a
        # photograph is a new document and has to be read as one. Letting the
        # caption decide cost the gardening invoice, which arrived captioned
        # "Gardening" while a question was open, was taken for an answer to
        # it, and was never downloaded or filed.
        if message.largest_photo is None:
            answered = await self._act_on_answer(message)
            if answered is not None:
                return answered

        if message.largest_photo is None and message.document is not None:
            name = message.document.file_name or "that file"
            await self._say_in_group(
                message,
                f"I can only read photos, images and PDFs, so I could not use {name}. "
                "Please send it as a PDF or a photo.",
            )
            return await self._remember(
                message, Action.IGNORED, f"unsupported file type: {message.document.mime_type}"
            )

        if not self._is_candidate(message):
            nudged = await self._loose_follow_up(message)
            if nudged is not None:
                return nudged
            return await self._remember(message, Action.IGNORED, "no photo and no /expense command")

        image = await self._fetch_photo(message)
        photo_path = self._store_photo(message, image)

        if self._classify is None:
            return await self._remember(
                message,
                Action.AWAITING_CLASSIFIER,
                "photo received, classifier not wired up yet",
                photo_path=photo_path,
            )

        # What was filed just before, so that a photo and its twin are read
        # alike. Sent apart from the caption, which stays as the sender wrote it.
        neighbours = ""
        if self._expenses is not None:
            neighbours = neighbour_context(
                recent_neighbours(await self._expenses.load_expenses(), message.message_id)
            )
        if neighbours:
            result = await self._classify(image, message.body, neighbours)
        else:
            result = await self._classify(image, message.body)
        return await self._act_on(message, result, photo_path)

    # ----------------------------------------------------------------- #

    async def _act_on(
        self,
        message: Message,
        result: ClassificationResult,
        photo_path: str | None,
    ) -> Outcome:
        verdict = result.classification

        if verdict.kind is MessageKind.NOT_EXPENSE:
            return await self._remember(
                message, Action.IGNORED, verdict.note, photo_path, result=result
            )

        if verdict.kind is MessageKind.INCONCLUSIVE:
            return await self._ask_human(
                message, result, photo_path, "the classifier could not decide"
            )

        if verdict.confidence < self._settings.confidence_threshold:
            return await self._ask_human(
                message,
                result,
                photo_path,
                f"confidence {verdict.confidence:.2f} is below "
                f"{self._settings.confidence_threshold:.2f}",
            )

        if verdict.amount_in_doubt:
            return await self._ask_human(
                message,
                result,
                photo_path,
                "the total is in doubt: it is written over, amended, or disagrees with "
                "the printed figures",
            )

        if self._expenses is None:
            return await self._remember(
                message,
                Action.AWAITING_SHEET,
                "read as an expense; no expense store is configured",
                photo_path,
                result=result,
            )

        return await self._file_expense(message, result, photo_path)

    async def _file_expense(
        self,
        message: Message,
        result: ClassificationResult,
        photo_path: str | None,
        comment: str = "",
        confirmed: bool = False,
    ) -> Outcome:
        """Create a row, complete one, recognise one we have, or ask.

        `confirmed` means a person has already answered the question this would
        raise, so raising it again would only ask the same thing twice. What
        they agreed to is whatever was proposed, and matching is deterministic,
        so running it again recovers the proposal rather than it having to be
        carried around in the message log.
        """
        incoming = result.classification.expense
        assert incoming is not None  # guaranteed by the Classification validator
        if result.classification.more_expenses:
            return await self._file_orders(message, result, photo_path, comment, confirmed)
        document_type = result.classification.document_type
        url = telegram_message_url(message.chat.id, message.message_id)
        stated_on = find_date(message.body, message.received_on)

        existing = await self._expenses.load_expenses()
        match = find_match(
            incoming,
            document_type,
            existing,
            self._recipients,
            message.received_on,
            stated_on,
            caption=message.body,
            message_number=message.message_id,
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

        # One payment covering two kinds of expense cannot be filed honestly
        # under either, so it is asked about rather than attributed wrongly: a
        # builder's wages under Operations leave the construction budget
        # understated, and nobody goes looking for a row nobody doubted.
        #
        # Asked after the duplicate check and not before it. Asked first, a
        # transfer already in the books was asked about again, and dividing it
        # a second time would have added the whole 7,000,000 twice over. A
        # payment that is sent twice is likeliest to be one that was asked
        # about, since being asked about is what makes someone send it again.
        #
        # And only when the payment would become a new row. One that settles
        # or completes rows already in the books takes its categories from them,
        # so what the caption mentions is beside the point, and the flag is the
        # classifier's to get wrong: a bulk reimbursement worded "equipment and
        # ingredients" was held as a question while five bills it paid waited.
        if result.classification.covers_several and not confirmed and match.kind is MatchKind.NEW:
            return await self._ask_human(
                message,
                result,
                photo_path,
                f"this one payment covers more than one kind of expense: {incoming.description}",
                message_url=url,
            )

        if (
            match.kind is MatchKind.NEW
            and document_type is DocumentType.TRANSFER_RECEIPT
            and not confirmed
        ):
            # A transfer cannot be ruled unrelated while a bill nobody could
            # read is still waiting, because that bill is the likeliest thing
            # it paid for. Filing it anyway counts the reimbursement twice.
            waiting = [
                question for question in await self._open_questions() if question.is_about_a_bill
            ]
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

        if match.kind is MatchKind.ASK and not confirmed:
            return await self._ask_human(
                message, result, photo_path, match.reason, match=match, message_url=url
            )

        if match.kind is MatchKind.SETTLE_MANY or (
            match.kind is MatchKind.ASK and match.settles_together
        ):
            for candidate in match.candidates:
                await self._expenses.update_expense(
                    settle_with_transfer(
                        candidate, incoming, url, self._recipients, stated_on, message.received_on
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

        # A question that named one expense to merge with becomes that merge
        # once someone says yes, which is what "ok" to it has to mean: filing a
        # second row instead is the double count the question was raised about.
        merging = match.expense if match.kind in (MatchKind.ENRICH, MatchKind.ASK) else None
        if merging is not None:
            merged = merge_evidence(
                merging,
                incoming,
                document_type,
                url,
                self._recipients,
                stated_on,
                message.received_on,
            )
            await self._expenses.update_expense(merged)
            return await self._remember(
                message,
                Action.ENRICHED_EXPENSE,
                # What happened, not why it was ever in doubt. The doubt is
                # already recorded against the question that was asked, and
                # repeating it back as a confirmation reads like being asked
                # the same thing twice.
                f"{merged.expense_id}: {merged.amount_k_idr} k IDR to {merged.vendor} "
                f"now has {_evidence_held(merged)}",
                photo_path,
                result=result,
                expense_id=merged.expense_id,
                message_url=url,
            )

        created = build_expense(
            incoming,
            document_type,
            self._recipients,
            message_url=url,
            received_on=message.received_on,
            comment=comment,
            stated_on=stated_on,
        )
        await self._expenses.append_expense(created)
        detail = f"{created.expense_id}: {created.amount_k_idr} k IDR to {created.vendor}"
        if document_type is DocumentType.BILL:
            detail += await self._settle_early_transfer([created], message)
        return await self._remember(
            message,
            Action.CREATED_EXPENSE,
            detail,
            photo_path,
            result=result,
            expense_id=created.expense_id,
            message_url=url,
        )

    async def _file_orders(
        self,
        message: Message,
        result: ClassificationResult,
        photo_path: str | None,
        comment: str,
        confirmed: bool,
    ) -> Outcome:
        """One photo of a marketplace page, filed as one bill per seller order.

        Every order is matched on its own, as a bill photographed alone would
        be, and the whole photo is logged once, with the whole reading, so that
        an answer or a correction sees all the orders. Matching is done for all
        of them before anything is written, because a question about one order
        is a question about the photo and must not leave the others half filed.
        """
        verdict = result.classification
        orders = verdict.expenses
        url = telegram_message_url(message.chat.id, message.message_id)
        stated_on = find_date(message.body, message.received_on)

        existing = await self._expenses.load_expenses()
        matches = [
            find_match(
                order,
                DocumentType.BILL,
                existing,
                self._recipients,
                message.received_on,
                stated_on,
                caption=message.body,
                message_number=message.message_id,
            )
            for order in orders
        ]
        if not confirmed:
            for order, match in zip(orders, matches, strict=True):
                if match.kind is MatchKind.ASK:
                    return await self._ask_human(
                        message,
                        result,
                        photo_path,
                        f"{order.recipient or 'one order'}: {match.reason}",
                        match=match,
                        message_url=url,
                    )

        used: set[str] = set()
        created: list[ExpenseRecord] = []
        details: list[str] = []
        for order, match in zip(orders, matches, strict=True):
            target = match.expense if match.kind in (MatchKind.ENRICH, MatchKind.ASK) else None
            if target is not None and target.expense_id not in used:
                used.add(target.expense_id)
                row = merge_evidence(
                    target,
                    order,
                    DocumentType.BILL,
                    url,
                    self._recipients,
                    stated_on,
                    message.received_on,
                )
                await self._expenses.update_expense(row)
                details.append(
                    f"{row.expense_id}: {row.amount_k_idr} k IDR to {row.vendor} (merged)"
                )
                continue
            row = build_expense(
                order,
                DocumentType.BILL,
                self._recipients,
                message_url=url,
                received_on=message.received_on,
                comment=comment,
                stated_on=stated_on,
            )
            await self._expenses.append_expense(row)
            created.append(row)
            details.append(f"{row.expense_id}: {row.amount_k_idr} k IDR to {row.vendor}")

        detail = f"{len(orders)} orders, " + "; ".join(details)
        detail += await self._settle_early_transfer(created, message)
        return await self._remember(
            message,
            Action.CREATED_EXPENSE if created else Action.ENRICHED_EXPENSE,
            detail,
            photo_path,
            result=result,
            expense_id=created[0].expense_id if created else next(iter(used)),
            message_url=url,
        )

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
        for bill in early.bills:
            await self._expenses.update_expense(
                settle_with_early_transfer(bill, early.transfer, self._recipients)
            )
        # Last, because deleting a sheet row moves every row beneath it and the
        # updates above go by row number.
        await self._expenses.delete_expense(early.transfer)

        ids = ", ".join(bill.expense_id for bill in early.bills)
        record = await self._record_at(early.transfer.transfer_photo_url, message.chat.id)
        verdict = _stored_verdict(record) if record is not None else None
        if record is not None and verdict is not None:
            await self._remember(
                _message_from(record),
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

    async def _report_migration(self, message: Message, was: int, now: int) -> Outcome:
        """Say loudly that the group id changed, because nothing else will.

        After a migration the old id receives nothing, so a bot still watching
        it looks healthy and silently stops recording expenses.
        """
        detail = f"the group is now chat {now}; put it in TELEGRAM_GROUP_CHAT_ID"
        log.warning("%s (was %s)", detail, was)
        owner = self._settings.telegram_owner_chat_id
        if owner is not None:
            try:
                await self._telegram.send_message(
                    owner,
                    "The expense group became a supergroup, so its id changed.\n\n"
                    f"New id: {now}\n\n"
                    "Set TELEGRAM_GROUP_CHAT_ID to that and restart me, or I will "
                    "not see any more expenses.",
                )
            except Exception:
                log.exception("could not tell the owner about the migration")
        return await self._remember(message, Action.CHAT_MIGRATED, detail)

    async def _ask_human(
        self,
        message: Message,
        result: ClassificationResult,
        photo_path: str | None,
        why: str,
        match: Match | None = None,
        message_url: str | None = None,
    ) -> Outcome:
        pending = await self._recent_questions(message)
        text = self._question(message, result, why, match, pending)

        # Asked in the group, as a reply to the receipt itself. The photos are
        # here, so this is where the question can actually be looked at and
        # answered; a direct message would mean scrolling back to the group to
        # see what it was about.
        question_message_id = await self._say_in_group(message, text)
        return await self._remember(
            message,
            Action.ASKED_HUMAN,
            why,
            photo_path,
            result=result,
            message_url=message_url,
            question_message_id=question_message_id,
        )

    async def _say_in_group(self, message: Message, text: str) -> int | None:
        """The id of the question, which is what an answer will reply to."""
        try:
            sent = await self._telegram.send_message(
                message.chat.id, text, reply_to_message_id=message.message_id
            )
        except Exception:
            log.exception("could not ask the group about message %s", message.message_id)
            # Otherwise nobody learns the group was never told: a refused split
            # timed out here and the person who typed it saw only silence.
            await self._tell_owner(
                f"I could not reach the group about message {message.message_id}, so "
                f"it never saw this reply: {text}"
            )
            return None
        return sent.message_id

    async def _tell_owner(self, text: str) -> None:
        """A quiet copy for the owner, who asked to be told what was answered."""
        owner = self._settings.telegram_owner_chat_id
        if owner is None:
            return
        try:
            await self._telegram.send_message(owner, text)
        except Exception:
            log.exception("could not send the owner a copy")

    async def report_failure(self, update: Update, error: BaseException) -> None:
        """Tell the owner an update was lost, so the log line is not the only record.

        Only the kind of error goes out, never its text: HTTP errors from the
        Bot API carry the request URL, and that URL holds the bot token.
        """
        message = update.effective_message
        where = (
            f"message {message.message_id} in chat {message.chat.id}"
            if message is not None
            else "an update with no message"
        )
        await self._tell_owner(
            f"Update {update.update_id} failed and will not be retried ({where}): "
            f"{type(error).__name__}. Nothing was filed for it; re-send the receipt "
            "once the cause is fixed. The server log has the details."
        )

    # ----------------------------------------------------------------- #
    # Answers
    # ----------------------------------------------------------------- #

    async def _act_on_answer(self, message: Message) -> Outcome | None:
        """Read a message as an answer to a question, if that is what it is.

        None when it is not an answer at all, so ordinary conversation falls
        through to the usual handling. Anyone in the group may answer, because
        whoever bought the thing knows what it cost, and waiting for the owner
        is what leaves a batch open; the owner is told afterwards instead.
        """
        if not message.body:
            return None
        questions = await self._open_questions()
        targeted = await self._filed_receipt_replied_to(message, questions)
        if targeted is not None:
            # Replying to a receipt that is already in the books reopens it: it
            # is listed with the waiting questions so the answer is read against
            # it, and its row is withdrawn only once the answer is understood.
            questions = [targeted, *questions]
        stale = await self._already_settled(message, questions)
        if stale is not None:
            return stale
        if not questions:
            return await self._loose_follow_up(message) or await self._nothing_waiting(message)

        asked, intent, amount = await self._understand(message, questions)
        if asked is None:
            return None if intent is None else await self._not_understood(message, intent)

        # Logged before anything is filed, so there is a record of what was
        # said and a redelivered message cannot apply the same answer twice.
        # The reading is charged to this record, where the cost of answering
        # belongs: the expense itself was already paid for when it was read.
        # The question's own id goes on the record, not just into the wording,
        # so which answer settled which receipt can be read back rather than
        # parsed out of a sentence.
        await self._remember(
            message,
            Action.ANSWERED,
            f"answers the question about message {asked.message_id}",
            question_message_id=asked.question_message_id,
            usage=self._last_interpretation.usage if self._last_interpretation else None,
        )

        verdict = _stored_verdict(asked)
        if verdict is None or verdict.expense is None:
            await self._say_in_group(
                message, "I no longer have what I read off that photo, so please send it again."
            )
            return await self._remember(
                message, Action.IGNORED, "the question has no reading left to correct"
            )

        if intent is Intent.NOT_AN_EXPENSE:
            await self._say_in_group(message, "Right, leaving it out of the books.")
            await self._tell_owner(_answer_notice(message, asked, "not an expense"))
            return await self._remember(
                message, Action.IGNORED, f"{message.sender_label} says this is not an expense"
            )

        if targeted is not None and asked.key == targeted.key:
            if intent is Intent.AGREES:
                await self._say_in_group(
                    message, f"That one is already filed as {targeted.detail}. Nothing changed."
                )
                return await self._remember(
                    message, Action.IGNORED, "agreement with a receipt that is already filed"
                )
            await self._withdraw(targeted)

        receipt = _message_from(asked)

        if intent is Intent.SPLITS_THE_EXPENSE and await self._lists_the_open_bills(
            receipt, verdict
        ):
            # "260k Restoware, 99k Toko 39, ..." names bills already in the
            # books. That is "this pays these", not a division, and dividing it
            # demands the parts equal the receipt to the rupiah, which bills
            # rounded up to the thousand never do.
            intent = Intent.AGREES

        if intent is Intent.SPLITS_THE_EXPENSE:
            return await self._split(message, asked, verdict)

        corrected = None
        if intent is Intent.CORRECTS_THE_READING and parse_reply(message.body).needs_reading:
            # Only here does the photo go back to the model: when the answer
            # says more than a figure, so there is something in it a parser
            # cannot take. An answer about which rows belong together is not
            # something re-reading a photograph can settle, and trying cost a
            # question asked twice. A bare "260k" needs no reading either.
            corrected = await self._read_again(asked, message.body)
            if corrected is not None and corrected.classification.expense is None:
                return await self._ask_again(message, asked, corrected)
        if corrected is None and verdict.more_expenses and amount is not None:
            # One figure cannot say which of several orders it corrects, and
            # guessing would rewrite a different seller's total.
            await self._say_in_group(
                message,
                f"That photo holds {len(verdict.expenses)} seller orders, so I cannot tell "
                "which one that total is for. Say which order and its total, for example "
                "'the Rosce one is 109k', or 'ok' to file them as read.",
            )
            return await self._remember(
                message, Action.IGNORED, "a single total cannot correct a photo of several orders"
            )
        if corrected is None:
            corrected = ClassificationResult(
                _with_amount(verdict, amount, message.body),
                Usage(self._model_name(), 0, 0, 0, 0),
            )

        # On the row itself, so that a corrected figure is obvious to anyone
        # reading the spreadsheet rather than only to anyone reading the log.
        comment = f"{message.sender_label}: {message.body}"

        if intent is Intent.ITS_OWN_EXPENSE:
            # Said of a transfer the bot suspected was reimbursing a bill: it is
            # its own expense, so it must not merge into anything.
            outcome = await self._create_regardless(
                receipt, corrected, asked.photo_path, comment=comment
            )
        else:
            # Agreeing means do what was proposed, which may be a merge rather
            # than a new row, so matching runs and the same doubt is not raised
            # again. A correction goes through matching afresh.
            outcome = await self._file_expense(
                receipt,
                corrected,
                asked.photo_path,
                comment=comment,
                confirmed=intent is Intent.AGREES,
            )

        settled = await self._reconsider_open_questions(receipt)
        await self._say_in_group(message, _confirmation(outcome, settled))
        await self._tell_owner(_answer_notice(message, asked, outcome.detail))
        return outcome

    async def _lists_the_open_bills(self, receipt: Message, verdict: Classification) -> bool:
        """Whether the shares someone listed are the unpaid bills this transfer settles.

        Judged by what is in the books and not by how the answer was worded:
        matching must settle exactly these rows, and every listed figure must
        be one of their amounts. A genuine division of a payment that happens
        to settle nothing is left to be divided.
        """
        parts = self._last_interpretation.understanding.parts if self._last_interpretation else []
        incoming = verdict.expense
        if self._expenses is None or incoming is None or len(parts) < 2:
            return False
        if any(part.amount_idr is None for part in parts):
            return False
        match = find_match(
            incoming,
            verdict.document_type,
            await self._expenses.load_expenses(),
            self._recipients,
            receipt.received_on,
            find_date(receipt.body, receipt.received_on),
            caption=receipt.body,
            message_number=receipt.message_id,
        )
        if match.kind is not MatchKind.SETTLE_MANY and not (
            match.kind is MatchKind.ASK and match.settles_together
        ):
            return False
        listed = sorted(round_up_to_k_idr(part.amount_idr or 0) for part in parts)
        return listed == sorted(row.amount_k_idr for row in match.candidates)

    async def _loose_follow_up(self, message: Message) -> Outcome | None:
        """Short text typed right after a filed receipt, with no reply gesture.

        "This was the bill to the previous transfer receipt" and "123k" are
        corrections, but nothing says which receipt they are about, and a figure
        applied to the wrong row rewrites the books. So the text is not acted
        on; the group is told it was not used and how to make it count, which
        is better than the silence that left three messages looking accepted.
        Only fires for a short message that quotes an amount or talks about a
        bill or transfer, so ordinary chat in the group is left alone.
        """
        body = message.body.strip()
        if (
            self._expenses is None
            or not body
            or message.reply_to_message is not None
            or len(body.split()) > LOOSE_TEXT_WORDS
            or not (find_amounts(body) or _TALKS_ABOUT_A_RECEIPT.search(body))
        ):
            return None
        filed = (
            Action.CREATED_EXPENSE,
            Action.ENRICHED_EXPENSE,
            Action.SETTLED_MANY,
            Action.DUPLICATE_EXPENSE,
        )
        for back in range(1, LOOSE_LOOKBACK + 1):
            try:
                record = await self._log.latest_for(message.chat.id, message.message_id - back)
            except Exception:
                log.exception("could not look back from message %s", message.message_id)
                return None
            if record is not None and record.has_photo and record.action in filed:
                await self._say_in_group(
                    message,
                    "I did not use that, because it is not a reply to anything and I cannot "
                    f"tell which receipt it is about (the last one filed was: {record.detail}). "
                    "Reply directly to the photo you mean (long-press it, then Reply) and say "
                    "what is wrong, for example the right total, or that it is the bill for "
                    "the transfer above.",
                )
                return await self._remember(
                    message,
                    Action.IGNORED,
                    f"loose text after the filed receipt {record.message_id}; "
                    "asked to reply to the receipt itself",
                )
        return None

    async def _filed_receipt_replied_to(
        self, message: Message, questions: list[MessageRecord]
    ) -> MessageRecord | None:
        """A receipt already in the books that this message is a reply to.

        This is how a mistake is fixed after the question is long gone: reply to
        the original photo and say what is wrong. None when the reply points at
        a question bubble, a receipt still being asked about, or anything the
        bot did not file.
        """
        replied_to = message.reply_to_message
        if replied_to is None or self._expenses is None:
            return None
        key = (message.chat.id, replied_to.message_id)
        if any(question.key == key for question in questions):
            return None
        try:
            record = await self._log.latest_for(*key)
        except Exception:
            log.exception("could not look up the receipt %s replied to", replied_to.message_id)
            return None
        filed = (
            Action.CREATED_EXPENSE,
            Action.ENRICHED_EXPENSE,
            Action.SETTLED_MANY,
            Action.DUPLICATE_EXPENSE,
        )
        if record is None or record.action not in filed or _stored_verdict(record) is None:
            return None
        return record

    async def _withdraw(self, record: MessageRecord) -> None:
        """Take one receipt's evidence back out of the books.

        A row may hold this receipt next to another one, and the fields they
        gave it are mixed together, so the row cannot be unpicked. It is deleted
        and the other receipts that backed it are filed again from their stored
        readings, which costs nothing and leaves each one alone in the books
        until the corrected receipt is filed and matched afresh.
        """
        assert self._expenses is not None
        url = telegram_message_url(record.chat_id, record.message_id)
        rows = [
            row
            for row in await self._expenses.load_expenses()
            if url in (row.bill_photo_url, row.transfer_photo_url)
        ]
        others: list[MessageRecord] = []
        # Bottom first: deleting a sheet row moves the ones beneath it up.
        rows.sort(key=lambda row: row.row_number or 0, reverse=True)
        for row in rows:
            await self._expenses.delete_expense(row)
            for other_url in (row.bill_photo_url, row.transfer_photo_url):
                other = await self._record_at(other_url, record.chat_id)
                if other is not None and other.key != record.key:
                    others.append(other)
        refiled: set[tuple[int, int]] = set()
        for other in others:
            verdict = _stored_verdict(other)
            if other.key in refiled or verdict is None or verdict.expense is None:
                continue
            refiled.add(other.key)
            await self._file_expense(
                _message_from(other),
                ClassificationResult(verdict, Usage(self._model_name(), 0, 0, 0, 0)),
                other.photo_path,
                confirmed=True,
            )

    async def _record_at(self, url: str | None, chat_id: int) -> MessageRecord | None:
        """The log record for a message link, if it is in this chat."""
        if not url:
            return None
        tail = url.rstrip("/").rsplit("/", 1)[-1]
        if not tail.isdigit() or f"/{str(chat_id).removeprefix('-100')}/" not in url:
            return None
        return await self._log.latest_for(chat_id, int(tail))

    async def _understand(
        self, message: Message, questions: list[MessageRecord]
    ) -> tuple[MessageRecord | None, Intent | None, int | None]:
        """Which question a message answers, what it means, and any total.

        A question and an intent of None together mean this was not an answer
        at all, so ordinary conversation falls through untouched. An intent
        without a question means it was meant as one and could not be used.

        The plain cases are settled here for nothing: one question waiting and
        a reply of "ok" or "260k" needs no help. Everything else is read by the
        model, because three times a keyword list has thrown away an answer
        that any person would have understood.
        """
        self._last_interpretation = None
        hinted = await self._question_replied_to(message, questions)
        reply = parse_reply(message.body)
        settled = _plainly(reply)

        if settled is not None and not reply.needs_reading:
            # Still by the rule that a figure describes a bill, so a total
            # typed under a transfer corrects the bill missing from its batch.
            routed = _question_answered(reply, hinted, questions)
            if routed is not None:
                return routed, settled, reply.amount_idr

        if self._interpret is None:
            # No model to ask, so the parser's verdict stands or nothing does.
            if settled is not None and hinted is not None:
                return hinted, settled, reply.amount_idr
            # A reply to the question was meant as an answer even when it
            # cannot be used, so it is queried rather than passed over.
            return (None, Intent.UNCLEAR, None) if hinted is not None else (None, None, None)

        understanding = await self._read_the_answer(message, questions, hinted)
        if understanding.intent is Intent.SPLITS_THE_EXPENSE and not understanding.splits_cleanly:
            # Shares that cannot even be laid out are a misreading rather than
            # a division, and asking costs less than filing part of a payment.
            return None, Intent.UNCLEAR, None
        if not understanding.is_sure:
            # Asked again when it was plainly meant for the bot, because the
            # person can then say more. Left alone when it was not: the group
            # is a working chat and most of what goes through it is people
            # talking to each other.
            if hinted is not None or understanding.is_an_answer:
                return None, Intent.UNCLEAR, None
            return None, None, None

        answered = next(
            (
                question
                for question in questions
                if question.message_id == understanding.answers_message_id
            ),
            hinted,
        )
        if understanding.amount_idr is not None:
            # By the same rule the parser follows: a figure describes a bill,
            # never the bank screenshot that reimbursed it.
            answered = _the_bill_among(answered, questions) or answered
        if answered is None:
            return None, Intent.UNCLEAR, None
        return answered, understanding.intent, understanding.amount_idr

    async def _read_the_answer(
        self, message: Message, questions: list[MessageRecord], hinted: MessageRecord | None
    ) -> "Understanding":
        """Put the waiting questions and the typed message to the model."""
        assert self._interpret is not None
        said = message.body
        if hinted is not None:
            # Which question they replied to is the strongest thing we know, so
            # it is said rather than left to be inferred from the words.
            said = f"{said}\n(typed as a reply to the question about message {hinted.message_id})"
        interpretation = await self._interpret([_describe(q) for q in questions], said)
        self._last_interpretation = interpretation
        return interpretation.understanding

    async def _asked_as(self, message: Message) -> MessageRecord | None:
        """The receipt a reply gesture points at, found by the question's id.

        Looked up against every question ever asked rather than against the
        ones still open, because the same receipt is asked about more than
        once. An unusable answer gets the question put again, which supersedes
        the bubble the person is still looking at, and the log keeps only the
        newest word on each receipt. Matching on what is open would lose the
        one thing we know for certain about where an answer belongs.
        """
        replied_to = message.reply_to_message
        if replied_to is None:
            return None
        try:
            return await self._log.question_asked_as(message.chat.id, replied_to.message_id)
        except Exception:
            log.exception("could not look up the question asked as %s", replied_to.message_id)
            return None

    async def _question_replied_to(
        self, message: Message, questions: list[MessageRecord]
    ) -> MessageRecord | None:
        """The open question a reply points at, by way of the receipt it named."""
        asked = await self._asked_as(message)
        if asked is None:
            # Replying to the receipt itself rather than to the bubble the bot
            # put under it is just as clear about which one is meant.
            replied_to = message.reply_to_message
            if replied_to is None:
                return None
            key = (message.chat.id, replied_to.message_id)
            return next((question for question in questions if question.key == key), None)
        return next((question for question in questions if question.key == asked.key), None)

    async def _already_settled(
        self, message: Message, questions: list[MessageRecord]
    ) -> Outcome | None:
        """An answer to a question that has since been answered by someone else.

        Two people reach for the same question, or one answer closes a whole
        batch while another is still being typed. Saying what became of it is
        the only way to tell that apart from an answer that went nowhere.
        """
        asked = await self._asked_as(message)
        if asked is None or any(question.key == asked.key for question in questions):
            return None
        await self._say_in_group(
            message,
            "That question has already been settled, so I have left things as they are. "
            "If it was settled wrongly, say what the expense should be and I will look again.",
        )
        return await self._remember(
            message,
            Action.IGNORED,
            f"the question about message {asked.message_id} was settled before this answer",
            question_message_id=asked.question_message_id,
        )

    async def _nothing_waiting(self, message: Message) -> Outcome | None:
        """Someone answering when there is nothing left to answer.

        Staying silent here reads as agreement: the answer looks sent, and
        nothing says it was never used. It happens when a question has already
        been settled, when the bot was restarted, or when the photo it was
        about never reached the books at all. The model is asked whether it was
        being spoken to, because most of what goes through a working group chat
        is not for the bot and replying to all of it would be worse than
        silence.
        """
        if self._interpret is None:
            return None
        interpretation = await self._interpret([], message.body)
        if not interpretation.understanding.is_an_answer:
            return None
        await self._say_in_group(
            message,
            "I have no question open, so I could not use that. If it was about a photo, "
            "send the photo again and I will ask about it.",
        )
        return await self._remember(
            message,
            Action.IGNORED,
            f"nothing was waiting to answer {message.body!r}",
            usage=interpretation.usage,
        )

    async def _not_understood(self, message: Message, intent: Intent) -> Outcome:
        """Say what is still missing, so the next answer can settle it."""
        note = ""
        if self._last_interpretation is not None:
            note = self._last_interpretation.understanding.note
        await self._say_in_group(message, note or what_went_wrong(parse_reply(message.body)))
        return await self._remember(
            message,
            Action.IGNORED,
            f"could not use the answer {message.body!r}: {note}",
            usage=self._last_interpretation.usage if self._last_interpretation else None,
        )

    async def _split(
        self, message: Message, asked: MessageRecord, verdict: Classification
    ) -> Outcome:
        """Divide one payment into the expenses it actually covered.

        The only correction that can change what the books say was spent, so
        the arithmetic is checked before anything is written and a split that
        does not add up is refused. Each share goes back to the photo to be
        categorised on its own, because that is the whole point: a builder's
        wages belong under Construction Labour and a cook's under Staff
        Salary, and filing both under one heading is what was wrong with the
        payment in the first place.
        """
        expense = verdict.expense
        assert expense is not None
        total = expense.amount_idr
        parts = self._last_interpretation.understanding.parts if self._last_interpretation else []
        shares, complaint = divide(total, parts) if total is not None else ([], "")
        if complaint or not shares:
            await self._say_in_group(
                message, complaint or "I could not work out how to divide that one."
            )
            return await self._remember(
                message,
                Action.IGNORED,
                f"could not divide {asked.message_id}: {complaint or 'no parts given'}",
            )

        receipt = _message_from(asked)
        comment = f"{SHARE_OF_A_PAYMENT}, split by {message.sender_label}: {message.body}"
        filed: list[Outcome] = []
        for share in shares:
            reading = await self._read_share(asked, share, message.body)
            if reading is None:
                await self._say_in_group(
                    message,
                    "I could not read the photo again to divide it, so nothing was filed. "
                    "Please send the photo again.",
                )
                return await self._remember(
                    message, Action.IGNORED, f"could not re-read {asked.message_id} to divide it"
                )
            # Filed without asking matching, because a person has just said
            # what these are: offering a share to matching would have the
            # second one recognised as a near-duplicate of the first.
            filed.append(
                await self._create_regardless(receipt, reading, asked.photo_path, comment=comment)
            )

        await self._say_in_group(message, _split_confirmation(filed))
        await self._tell_owner(
            _answer_notice(message, asked, "; ".join(outcome.detail for outcome in filed))
        )
        return filed[0]

    async def _read_share(
        self, asked: MessageRecord, share: Share, said: str
    ) -> ClassificationResult | None:
        """One share of a divided payment, read off the photo on its own.

        The amount is imposed rather than taken from the reading. It was
        decided by a person and checked against the receipt, and a model
        echoing a figure back is one more place for it to change.
        """
        if self._classify is None:
            return None
        image = await self._photo_again(asked)
        if image is None:
            log.warning("cannot get the photo for %s back to divide it", asked.message_id)
            return None

        caption = share_caption(
            what=share.what, amount_idr=share.amount_idr, said=said, caption=asked.body
        )
        try:
            result = await self._classify(image, caption)
        except Exception:
            log.exception("reading a share of message %s failed", asked.message_id)
            return None

        verdict = result.classification
        if verdict.expense is None:
            return None
        return ClassificationResult(
            verdict.model_copy(
                update={
                    "covers_several": False,
                    "confidence": max(verdict.confidence, 0.9),
                    "expense": verdict.expense.model_copy(
                        update={
                            "amount": float(share.amount_idr),
                            "currency": Currency.IDR,
                        }
                    ),
                }
            ),
            result.usage,
        )

    async def _read_again(self, asked: MessageRecord, said: str) -> ClassificationResult | None:
        """Read the photo again, with what the person said beside it.

        A sentence corrects more than the total. "The Restoware bill is 260k
        for a kitchen knife" also names the shop and what was bought, and the
        reading that prompted the question is usually wrong about both, so
        patching in a parsed figure would leave the row saying Unknown. Giving
        the photo back to the model with the answer gets all of it at once,
        keeps the date and the payment reference nobody would type out, and
        lets it object when the figure does not fit what it can see.

        None when it cannot be done, which leaves the parsed figure to be
        applied on its own rather than losing the answer.
        """
        if self._classify is None:
            return None
        image = await self._photo_again(asked)
        if image is None:
            log.warning(
                "cannot get the photo for %s back, so applying the answer as typed",
                asked.message_id,
            )
            return None

        caption = correction_caption(said=said, asked=asked.summary, caption=asked.body)
        try:
            result = await self._classify(image, caption)
        except Exception:
            log.exception("re-reading the photo failed, so applying the answer as typed")
            return None

        verdict = result.classification
        log.info(
            "re-read with the answer: %s (%.2f), %s",
            verdict.kind.value,
            verdict.confidence,
            result.usage.summary(),
        )
        return ClassificationResult(
            verdict.model_copy(update={"note": f"{verdict.note} Said in the group: {said}"}),
            result.usage,
        )

    async def _ask_again(
        self, message: Message, asked: MessageRecord, result: ClassificationResult
    ) -> Outcome:
        """Put the photo back in front of the group, saying what is missing.

        The reading kept on the record is the one the question was first raised
        on, not the re-reading that rejected the answer. A re-reading that
        objects has no expense in it, and storing that would leave the receipt
        with nothing left to correct: the next answer, however good, would be
        told to send the photo again. Only the objection's wording and what it
        cost come from the re-reading.
        """
        objection = result.classification.note
        question_message_id = await self._say_in_group(
            message,
            f"That still does not settle it: {objection} "
            "Reply with the total in IDR, or 'no' if it is not an expense.",
        )
        kept = _stored_verdict(asked)
        if kept is not None and kept.expense is not None:
            result = ClassificationResult(kept, result.usage)
        return await self._remember(
            _message_from(asked),
            Action.ASKED_HUMAN,
            objection,
            asked.photo_path,
            result=result,
            question_message_id=question_message_id,
        )

    async def _create_regardless(
        self,
        receipt: Message,
        result: ClassificationResult,
        photo_path: str | None,
        comment: str = "",
    ) -> Outcome:
        """File a row without asking matching again, because a person said so."""
        incoming = result.classification.expense
        assert incoming is not None
        url = telegram_message_url(receipt.chat.id, receipt.message_id)
        created = build_expense(
            incoming,
            result.classification.document_type,
            self._recipients,
            message_url=url,
            received_on=receipt.received_on,
            comment=comment,
            stated_on=find_date(receipt.body, receipt.received_on),
        )
        await self._expenses.append_expense(created)
        return await self._remember(
            receipt,
            Action.CREATED_EXPENSE,
            f"filed as {created.expense_id} on a person's say-so",
            photo_path,
            result=result,
            expense_id=created.expense_id,
            message_url=url,
        )

    async def _reconsider_open_questions(self, answered: Message) -> list[str]:
        """Run the other open questions again, now that a row has changed.

        This is what closes a batch. The transfer was asked about because its
        bills did not add up; once the missing bill has a total, the same
        stored reading settles the whole batch, and replaying it costs nothing
        because the reading was logged rather than re-read.
        """
        if self._expenses is None:
            return []
        pending = await self._open_questions()

        settled: list[str] = []
        for record in pending:
            if record.message_id == answered.message_id:
                continue
            verdict = _stored_verdict(record)
            if verdict is None or verdict.expense is None:
                continue
            outcome = await self._file_expense(
                _message_from(record),
                ClassificationResult(verdict, Usage(self._model_name(), 0, 0, 0, 0)),
                record.photo_path,
            )
            if outcome.action in (Action.SETTLED_MANY, Action.ENRICHED_EXPENSE):
                settled.append(outcome.detail)
        return settled

    def _model_name(self) -> str:
        return self._settings.openai_model

    async def _open_questions(self) -> list[MessageRecord]:
        """Photos handed to a person lately and not resolved since."""
        since = datetime.now(UTC) - QUESTION_MEMORY
        try:
            return await self._log.open_questions(since)
        except Exception:
            log.exception("could not read back the open questions")
            return []

    async def _recent_questions(self, message: Message) -> list[MessageRecord]:
        """Photos given up on lately, which a later question can refer back to.

        A batch arrives over a minute or two, so the bill nobody could read is
        already in the log by the time its transfer turns up. Mentioning it is
        what makes the question answerable: the shortfall on the transfer and
        the unreadable bill are almost always the same missing number.
        """
        pending = await self._open_questions()
        return [record for record in pending if record.key != (message.chat.id, message.message_id)]

    def _question(
        self,
        message: Message,
        result: ClassificationResult,
        why: str,
        match: Match | None = None,
        pending: list[MessageRecord] | None = None,
    ) -> str:
        """Everything needed to answer from a phone, without opening the sheet."""
        verdict = result.classification
        lines = [
            "I need a decision on an expense.",
            "",
            f"Why: {why}.",
            f"What I saw: {verdict.note}",
        ]
        if verdict.more_expenses:
            lines += ["", f"{len(verdict.expenses)} seller orders on this photo:"]
            for order in verdict.expenses:
                lines.append(
                    f"  {order.amount:,.0f} {order.currency.value}  "
                    f"{order.recipient or 'not legible'}  ({order.description})"
                )
        elif verdict.expense is not None:
            expense = verdict.expense
            lines += [
                "",
                f"Date      : {expense.document_date or 'not legible'}",
                f"Amount    : {expense.amount:,.0f} {expense.currency.value}",
                f"Paid to   : {expense.recipient or 'not legible'}",
                f"Category  : {expense.category_1.value} / {expense.category_2.value}",
                f"For       : {expense.description}",
            ]
        if match is not None and match.candidates:
            lines += ["", "Already on file:"]
            for candidate in match.candidates[:6]:
                lines.append(
                    f"  {candidate.expense_id}  {candidate.expense_date or 'undated'}  "
                    f"{candidate.amount_k_idr} k IDR  {' / '.join(candidate.parties)}  "
                    f"({_evidence_held(candidate)})"
                )
        if pending:
            lines += ["", "I also gave up on these recently, which may be the gap:"]
            for record in pending[:3]:
                when = record.received_at.astimezone(LOCAL_TZ).strftime("%H:%M")
                lines.append(f"  {when}  {record.summary}")
        if message.body:
            lines += ["", f"The sender wrote: {message.body}"]
        lines += ["", _what_to_reply(verdict, match)]
        return "\n".join(lines)

    def _is_watched_chat(self, message: Message) -> bool:
        """An unset group id means "watch everything", which is how you find the id."""
        watched = self._settings.telegram_group_chat_id
        return watched is None or message.chat.id == watched

    def _is_candidate(self, message: Message) -> bool:
        """A photo is always worth looking at; text only on explicit request.

        Most traffic in the group is conversation about expenses rather than
        expenses, so text without the command is dropped for free. The command
        is the way in for a cash expense that never had a receipt.
        """
        if message.largest_photo is not None:
            return True
        return message.body.lower().startswith(EXPENSE_COMMAND)

    async def _fetch_photo(self, message: Message) -> bytes | None:
        photo = message.largest_photo
        if photo is None:
            return None
        return await self._telegram.download_photo(photo.file_id)

    async def _photo_again(self, asked: MessageRecord) -> bytes | None:
        """The photo a question was about, however long ago and wherever it went.

        Fetched from Telegram by `file_id` first, because that survives a
        restart and the local file does not. The copy at `photo_path` is the
        fallback, for rows logged before `file_id` was kept and for when
        Telegram cannot be reached. None when neither yields anything.
        """
        if asked.file_id:
            try:
                return await self._telegram.download_photo(asked.file_id)
            except Exception:
                log.exception("could not download file %s again", asked.file_id)
        if asked.photo_path:
            try:
                return Path(asked.photo_path).read_bytes()
            except OSError:
                log.warning("cannot read %s either", asked.photo_path)
        return None

    def _store_photo(self, message: Message, image: bytes | None) -> str | None:
        """Keep the original image locally, when asked to.

        The evidence behind a row is the photo in the Telegram thread, which
        `file_id` reaches at any time, so the local copy is optional
        (`KEEP_PHOTOS=false`, as on Cloud Run where disk is memory). None when
        not kept; callers must not assume a path exists.

        Named after the chat and message it came from, so re-running cannot
        produce a second copy.
        """
        photo = message.largest_photo
        if photo is None or image is None or not self._settings.keep_photos:
            return None
        directory: Path = self._settings.photo_dir
        directory.mkdir(parents=True, exist_ok=True)
        suffix = extension_for(image)
        path = directory / f"{message.chat.id}_{message.message_id}_{photo.file_unique_id}{suffix}"
        path.write_bytes(image)
        return str(path)

    async def _remember(
        self,
        message: Message,
        action: Action,
        detail: str,
        photo_path: str | None = None,
        result: ClassificationResult | None = None,
        expense_id: str | None = None,
        message_url: str | None = None,
        question_message_id: int | None = None,
        usage: Usage | None = None,
    ) -> Outcome:
        verdict: Classification | None = result.classification if result else None
        photo = message.largest_photo
        if result is not None:
            usage = result.usage
        await self._log.record(
            MessageRecord(
                question_message_id=question_message_id,
                chat_id=message.chat.id,
                message_id=message.message_id,
                message_date=message.date,
                sender=message.sender.label if message.sender else "",
                has_photo=photo is not None,
                body=message.body,
                action=action,
                detail=detail,
                photo_path=photo_path,
                file_id=photo.file_id if photo else None,
                message_url=message_url,
                expense_id=expense_id,
                kind=verdict.kind.value if verdict else "",
                confidence=verdict.confidence if verdict else 0.0,
                classification=verdict.model_dump(mode="json") if verdict else None,
                model=usage.model if usage else "",
                input_tokens=usage.input_tokens if usage else 0,
                cached_input_tokens=usage.cached_input_tokens if usage else 0,
                output_tokens=usage.output_tokens if usage else 0,
                reasoning_tokens=usage.reasoning_tokens if usage else 0,
                cost_usd=usage.cost_usd if usage else 0.0,
            )
        )
        return Outcome(action, detail)
