"""What happens to a message, in the order it has to happen.

The sequence matters more than any individual step. Everything that can reject
a message for free comes before anything that costs money or writes a row, so
the common case of ordinary group chatter never reaches the classifier, and a
message Telegram delivers twice never reaches it either.
"""

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from .classifier import ClassificationResult
from .config import Settings
from .pricing import Usage
from .schema import Action, Classification, MessageKind
from .store import MessageLog, MessageRecord
from .telegram import Message, TelegramClient, Update

log = logging.getLogger(__name__)

EXPENSE_COMMAND = "/expense"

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
    ) -> None:
        self._telegram = telegram
        self._log = message_log
        self._settings = settings
        self._classify = classifier

    async def handle(self, update: Update) -> Outcome:
        message = update.effective_message
        if message is None:
            return Outcome(Action.IGNORED, "update carries no message")

        if not self._is_watched_chat(message):
            return Outcome(Action.IGNORED, f"chat {message.chat.id} is not the expense group")

        if message.sender is not None and message.sender.is_bot:
            return Outcome(Action.IGNORED, "sent by a bot")

        # Before anything that costs money: Telegram retries deliveries, and a
        # second pass over the same message is exactly the double expense this
        # service exists to prevent.
        if self._log.seen(message.chat.id, message.message_id):
            return Outcome(
                Action.DUPLICATE_MESSAGE, f"message {message.message_id} already handled"
            )

        if not self._is_candidate(message):
            return self._remember(message, Action.IGNORED, "no photo and no /expense command")

        image = await self._fetch_photo(message)
        photo_path = self._store_photo(message, image)

        if self._classify is None:
            return self._remember(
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
            return self._remember(message, Action.IGNORED, verdict.note, photo_path, result=result)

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

        return self._remember(
            message,
            Action.AWAITING_SHEET,
            "read as an expense; the sheet writer is not built yet",
            photo_path,
            result=result,
        )

    async def _ask_human(
        self,
        message: Message,
        result: ClassificationResult,
        photo_path: str | None,
        why: str,
    ) -> Outcome:
        owner = self._settings.telegram_owner_chat_id
        if owner is not None:
            try:
                await self._telegram.send_message(owner, self._question(message, result, why))
            except Exception:
                log.exception("could not reach the owner about message %s", message.message_id)
        return self._remember(message, Action.ASKED_HUMAN, why, photo_path, result=result)

    def _question(self, message: Message, result: ClassificationResult, why: str) -> str:
        verdict = result.classification
        lines = [
            "I need a decision on an expense.",
            "",
            f"Why: {why}.",
            f"What I saw: {verdict.note}",
        ]
        if verdict.expense is not None:
            expense = verdict.expense
            amount = f"{expense.amount:,.0f} {expense.currency.value}"
            lines += [
                "",
                f"Date      : {expense.document_date or 'not legible'}",
                f"Amount    : {amount}",
                f"Recipient : {expense.recipient or 'not legible'}",
                f"Category  : {expense.category_1.value} / {expense.category_2.value}",
                f"For       : {expense.description}",
            ]
        if message.body:
            lines += ["", f"The sender wrote: {message.body}"]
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

    def _remember(
        self,
        message: Message,
        action: Action,
        detail: str,
        photo_path: str | None = None,
        result: ClassificationResult | None = None,
    ) -> Outcome:
        verdict: Classification | None = result.classification if result else None
        usage: Usage | None = result.usage if result else None
        self._log.record(
            MessageRecord(
                chat_id=message.chat.id,
                message_id=message.message_id,
                sender=message.sender.label if message.sender else "",
                has_photo=message.largest_photo is not None,
                body=message.body,
                action=action,
                detail=detail,
                photo_path=photo_path,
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
