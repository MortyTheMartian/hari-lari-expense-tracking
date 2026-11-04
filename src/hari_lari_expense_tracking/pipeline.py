"""What happens to a message, in the order it has to happen.

The sequence matters more than any individual step. Everything that can reject
a message for free comes before anything that costs money or writes a row, so
the common case of ordinary group chatter never reaches the classifier, and a
message Telegram delivers twice never reaches it either.
"""

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from .classifier import ClassificationResult
from .config import Settings
from .expenses import build_expense, merge_evidence, settle_with_transfer
from .matching import Match, MatchKind, find_match
from .pricing import Usage
from .recipients import RecipientBook
from .schema import LOCAL_TZ, Action, Classification, ExpenseRecord, MessageKind
from .sheets import telegram_message_url
from .store import ExpenseStore, MessageLog, MessageRecord
from .telegram import Message, TelegramClient, Update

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
    if match is not None and match.missing_k is not None:
        return (
            f"Reply with the total of the missing bill in IDR (about "
            f"{match.missing_k} k), or 'alone' to file this transfer as its own expense."
        )
    expense = verdict.expense
    if expense is None or expense.amount <= 0:
        return "Reply with the total in IDR, or 'no' if this is not an expense."
    return "Reply 'ok' to file it as read, or with the correct total in IDR."


def _evidence_held(expense: ExpenseRecord) -> str:
    """What we already have for an expense, for the question text."""
    if expense.bill_sent and expense.transfer_sent:
        return "bill and transfer"
    if expense.bill_sent:
        return "bill only"
    return "transfer only"


Classifier = Callable[[bytes | None, str], Awaitable[ClassificationResult]]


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
    ) -> None:
        self._telegram = telegram
        self._log = message_log
        self._settings = settings
        self._classify = classifier
        self._expenses = expenses
        self._recipients = recipients or RecipientBook.from_csv(settings.recipient_aliases_file)

    async def handle(self, update: Update) -> Outcome:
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

        if not self._is_candidate(message):
            return await self._remember(message, Action.IGNORED, "no photo and no /expense command")

        image = await self._fetch_photo(message)
        photo_path = self._store_photo(message, image)

        if self._classify is None:
            return await self._remember(
                message,
                Action.AWAITING_CLASSIFIER,
                "photo stored, classifier not wired up yet",
                photo_path=photo_path,
            )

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
    ) -> Outcome:
        """Create a row, complete one, recognise one we have, or ask."""
        incoming = result.classification.expense
        assert incoming is not None  # guaranteed by the Classification validator
        document_type = result.classification.document_type
        url = telegram_message_url(message.chat.id, message.message_id)

        existing = await self._expenses.load_expenses()
        match = find_match(incoming, document_type, existing, self._recipients)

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

        if match.kind is MatchKind.ASK:
            return await self._ask_human(
                message, result, photo_path, match.reason, match=match, message_url=url
            )

        if match.kind is MatchKind.SETTLE_MANY:
            for candidate in match.candidates:
                await self._expenses.update_expense(
                    settle_with_transfer(candidate, incoming, url, self._recipients)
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

        if match.kind is MatchKind.ENRICH and match.expense is not None:
            merged = merge_evidence(match.expense, incoming, document_type, url, self._recipients)
            await self._expenses.update_expense(merged)
            return await self._remember(
                message,
                Action.ENRICHED_EXPENSE,
                match.reason,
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
        )
        await self._expenses.append_expense(created)
        return await self._remember(
            message,
            Action.CREATED_EXPENSE,
            f"{created.expense_id}: {created.amount_k_idr} k IDR to {created.vendor}",
            photo_path,
            result=result,
            expense_id=created.expense_id,
            message_url=url,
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
        owner = self._settings.telegram_owner_chat_id
        if owner is not None:
            pending = await self._recent_questions(message)
            try:
                await self._telegram.send_message(
                    owner, self._question(message, result, why, match, pending)
                )
            except Exception:
                log.exception("could not reach the owner about message %s", message.message_id)
        return await self._remember(
            message,
            Action.ASKED_HUMAN,
            why,
            photo_path,
            result=result,
            message_url=message_url,
        )

    async def _recent_questions(self, message: Message) -> list[MessageRecord]:
        """Photos given up on lately, which a later question can refer back to.

        A batch arrives over a minute or two, so the bill nobody could read is
        already in the log by the time its transfer turns up. Mentioning it is
        what makes the question answerable: the shortfall on the transfer and
        the unreadable bill are almost always the same missing number.
        """
        since = datetime.now(UTC) - QUESTION_MEMORY
        try:
            pending = await self._log.open_questions(since)
        except Exception:
            log.exception("could not read back recent questions")
            return []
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
        if verdict.expense is not None:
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

    def _store_photo(self, message: Message, image: bytes | None) -> str | None:
        """Keep the original image: it is the evidence behind the row.

        Named after the chat and message it came from, so re-running cannot
        produce a second copy.
        """
        photo = message.largest_photo
        if photo is None or image is None:
            return None
        directory: Path = self._settings.photo_dir
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{message.chat.id}_{message.message_id}_{photo.file_unique_id}.jpg"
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
    ) -> Outcome:
        verdict: Classification | None = result.classification if result else None
        usage: Usage | None = result.usage if result else None
        await self._log.record(
            MessageRecord(
                chat_id=message.chat.id,
                message_id=message.message_id,
                sender=message.sender.label if message.sender else "",
                has_photo=message.largest_photo is not None,
                body=message.body,
                action=action,
                detail=detail,
                photo_path=photo_path,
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
