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

from .config import Settings
from .schema import Action, Classification
from .store import MessageLog, MessageRecord
from .telegram import Message, TelegramClient, Update

log = logging.getLogger(__name__)

EXPENSE_COMMAND = "/expense"

Classifier = Callable[[bytes | None, str], Awaitable[Classification]]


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
            return self._remember(
                message, Action.IGNORED, "no photo and no /expense command", photo_path=None
            )

        photo_path = await self._save_photo(message)

        if self._classify is None:
            return self._remember(
                message,
                Action.AWAITING_CLASSIFIER,
                "photo stored, classifier not wired up yet",
                photo_path=photo_path,
            )

        raise NotImplementedError("classification and sheet writing land in the next step")

    # ----------------------------------------------------------------- #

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

    async def _save_photo(self, message: Message) -> str | None:
        """Keep the original image: it is the evidence behind the row.

        Stored under the chat and message id, so the file name alone says which
        message it came from and re-running cannot produce a second copy.
        """
        photo = message.largest_photo
        if photo is None:
            return None
        data = await self._telegram.download_photo(photo.file_id)
        directory: Path = self._settings.photo_dir
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{message.chat.id}_{message.message_id}_{photo.file_unique_id}.jpg"
        path.write_bytes(data)
        return str(path)

    def _remember(
        self,
        message: Message,
        action: Action,
        detail: str,
        photo_path: str | None,
    ) -> Outcome:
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
            )
        )
        return Outcome(action, detail)
