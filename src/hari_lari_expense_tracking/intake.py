"""Deciding whether a message is worth handling, and fetching its photo."""

import logging
import re
from pathlib import Path

from .classifier import extension_for
from .outcome import Outcome
from .replies import find_amounts
from .schema import (
    Action,
)
from .store import MessageRecord
from .telegram import Message

log = logging.getLogger(__name__)


EXPENSE_COMMAND = "/expense"


# Typed text counts as a loose follow-up only when it is this short and sent
# within this many message numbers of a filed receipt (the bot's own replies
# take numbers too).
LOOSE_TEXT_WORDS = 15


LOOSE_LOOKBACK = 4


_TALKS_ABOUT_A_RECEIPT = re.compile(
    r"\b(bill|nota|transfer|receipt|duplicate|previous|belongs?|same)\b", re.IGNORECASE
)


class Intake:
    """Which messages are worth reading, and getting their photos."""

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
