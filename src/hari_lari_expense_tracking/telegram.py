"""The slice of the Telegram Bot API this service uses.

Only six calls are needed, so they are made directly with httpx rather than
through a bot framework: the frameworks are built around a long-running polling
process and sit awkwardly in a container that scales to zero.

Telegram sends far more fields than are modelled here, so the models ignore
what they do not know rather than failing on a new API version.
"""

from datetime import datetime
from typing import Any, Self

import httpx
from pydantic import BaseModel, ConfigDict, Field

from .schema import LOCAL_TZ

API_ROOT = "https://api.telegram.org"


class TelegramError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# Update models
# --------------------------------------------------------------------------- #


class _Incoming(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)


class User(_Incoming):
    id: int
    is_bot: bool = False
    first_name: str = ""
    username: str | None = None

    @property
    def label(self) -> str:
        return f"@{self.username}" if self.username else self.first_name or str(self.id)


class Chat(_Incoming):
    id: int
    type: str = ""
    title: str | None = None


class PhotoSize(_Incoming):
    file_id: str
    file_unique_id: str
    width: int = 0
    height: int = 0
    file_size: int | None = None


class Document(_Incoming):
    """A file sent as a file rather than as a compressed photo."""

    file_id: str
    file_unique_id: str
    file_name: str | None = None
    mime_type: str | None = None
    file_size: int | None = None

    @property
    def is_readable(self) -> bool:
        """Whether the classifier can read it: a PDF or an image."""
        mime = (self.mime_type or "").lower()
        if mime == "application/pdf" or mime in READABLE_IMAGE_TYPES:
            return True
        if mime and mime != "application/octet-stream":
            return False
        name = (self.file_name or "").lower()
        return name.endswith(READABLE_EXTENSIONS)


READABLE_IMAGE_TYPES = ("image/jpeg", "image/png", "image/webp", "image/gif")
READABLE_EXTENSIONS = (".pdf", ".jpg", ".jpeg", ".png", ".webp", ".gif")


class Message(_Incoming):
    message_id: int
    date: int = 0
    chat: Chat
    sender: User | None = Field(default=None, alias="from")
    text: str | None = None
    caption: str | None = None
    photo: list[PhotoSize] = Field(default_factory=list)
    document: Document | None = None
    media_group_id: str | None = None

    # How an answer arrives: the question is asked in the group as a reply to
    # the receipt, so answering it is a reply to the question. Telegram does
    # not nest this any further, which is why the question's own id has to be
    # remembered rather than followed back through the chain.
    reply_to_message: "Message | None" = None

    # Set on the service messages Telegram sends when a basic group becomes a
    # supergroup. The chat id changes, so the configured one goes stale and the
    # bot would otherwise go quietly deaf.
    migrate_to_chat_id: int | None = None
    migrate_from_chat_id: int | None = None

    @property
    def received_on(self) -> date:
        """The day this arrived, in Bali time, for an expense with no receipt."""
        if not self.date:
            return datetime.now(LOCAL_TZ).date()
        return datetime.fromtimestamp(self.date, LOCAL_TZ).date()

    @property
    def largest_photo(self) -> PhotoSize | None:
        """The file to read: a photo, or failing that a PDF/image sent as a file.

        Telegram sends several photo sizes; the largest is chosen. A document
        stands in for a photo everywhere downstream, since invoices often
        arrive as PDFs.
        """
        if not self.photo:
            if self.document is not None and self.document.is_readable:
                return PhotoSize(
                    file_id=self.document.file_id,
                    file_unique_id=self.document.file_unique_id,
                    file_size=self.document.file_size,
                )
            return None
        return max(self.photo, key=lambda p: (p.width * p.height, p.file_size or 0))

    @property
    def body(self) -> str:
        """The caption of a photo, or the text of a plain message."""
        return (self.caption or self.text or "").strip()

    @property
    def sender_label(self) -> str:
        return self.sender.label if self.sender else ""

    @property
    def migration(self) -> tuple[int, int] | None:
        """The (old, new) chat ids when a migration is being reported.

        Telegram says it twice and from both sides: migrate_to_chat_id on a
        message in the chat being left, migrate_from_chat_id on one in the chat
        taking over. Either way the pair is what callers need, since reporting
        this chat's own id as the replacement is how the dead id gets passed on.
        """
        if self.migrate_to_chat_id is not None:
            return self.chat.id, self.migrate_to_chat_id
        if self.migrate_from_chat_id is not None:
            return self.migrate_from_chat_id, self.chat.id
        return None


def supports_permalinks(chat_id: int) -> bool:
    """Only supergroups and channels have linkable messages.

    Their ids are the internal id behind a -100 prefix. A basic group has no
    permalink at all, so an expense from one has no link back to its evidence.
    """
    return str(chat_id).startswith("-100")


class Update(_Incoming):
    update_id: int
    message: Message | None = None
    edited_message: Message | None = None

    @property
    def effective_message(self) -> Message | None:
        return self.message or self.edited_message


# --------------------------------------------------------------------------- #
# Client
# --------------------------------------------------------------------------- #


class TelegramClient:
    def __init__(self, token: str, client: httpx.AsyncClient | None = None) -> None:
        self._token = token
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(70.0))
        self._owns_client = client is None

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def _call(self, method: str, **payload: Any) -> Any:
        url = f"{API_ROOT}/bot{self._token}/{method}"
        body = {k: v for k, v in payload.items() if v is not None}
        response = await self._client.post(url, json=body)
        try:
            envelope = response.json()
        except ValueError as exc:
            raise TelegramError(f"{method} returned non-JSON: {response.text[:200]}") from exc
        if not envelope.get("ok"):
            raise TelegramError(
                f"{method} failed: {envelope.get('description', envelope)} "
                f"(error_code={envelope.get('error_code')})"
            )
        return envelope["result"]

    async def get_me(self) -> dict[str, Any]:
        return await self._call("getMe")

    async def get_updates(self, offset: int | None = None, timeout: int = 50) -> list[Update]:
        raw = await self._call(
            "getUpdates",
            offset=offset,
            timeout=timeout,
            allowed_updates=["message", "edited_message"],
        )
        return [Update.model_validate(item) for item in raw]

    async def send_message(
        self,
        chat_id: int,
        text: str,
        reply_to_message_id: int | None = None,
    ) -> Message:
        raw = await self._call(
            "sendMessage",
            chat_id=chat_id,
            text=text,
            reply_to_message_id=reply_to_message_id,
        )
        return Message.model_validate(raw)

    async def download_photo(self, file_id: str) -> bytes:
        """Resolve a file_id to a path and fetch the bytes behind it."""
        info = await self._call("getFile", file_id=file_id)
        path = info.get("file_path")
        if not path:
            raise TelegramError(f"getFile gave no file_path for {file_id}")
        response = await self._client.get(f"{API_ROOT}/file/bot{self._token}/{path}")
        response.raise_for_status()
        return response.content

    async def set_webhook(self, url: str, secret_token: str) -> bool:
        return await self._call(
            "setWebhook",
            url=url,
            secret_token=secret_token or None,
            allowed_updates=["message", "edited_message"],
            drop_pending_updates=True,
        )

    async def delete_webhook(self) -> bool:
        return await self._call("deleteWebhook", drop_pending_updates=False)

    async def get_webhook_info(self) -> dict[str, Any]:
        return await self._call("getWebhookInfo")
