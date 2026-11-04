"""The message log: one record per message received, and the idempotency guard.

This is a local JSON Lines stand-in for the `MessageLog` sheet. The interface is
what matters, because the Sheets-backed implementation replaces it without the
pipeline changing. Its two jobs are to answer "have I handled this message?"
before any paid work happens, and to keep an audit trail of every message,
including the ones judged not to be expenses.
"""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from .schema import Action


class MessageRecord(BaseModel):
    """What we remember about one Telegram message."""

    model_config = ConfigDict(extra="ignore")

    chat_id: int
    message_id: int
    received_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    sender: str = ""
    has_photo: bool = False
    body: str = ""
    action: Action
    detail: str = ""
    photo_path: str | None = None
    expense_id: str | None = None

    # The verdict, kept so a prompt change can be replayed against real history
    # instead of being judged by impression.
    kind: str = ""
    confidence: float = 0.0
    classification: dict | None = None

    model: str = ""
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0

    @property
    def key(self) -> tuple[int, int]:
        return (self.chat_id, self.message_id)


class MessageLog(Protocol):
    def seen(self, chat_id: int, message_id: int) -> bool: ...

    def record(self, record: MessageRecord) -> None: ...


class JsonlMessageLog:
    """Append-only log on disk, with the seen keys held in memory.

    A message is "seen" once a record exists for it, which is what makes
    Telegram's webhook retries harmless: the second delivery of an update stops
    before the classifier is called.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._seen: set[tuple[int, int]] = set()
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            return
        with self._path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                    self._seen.add((int(payload["chat_id"]), int(payload["message_id"])))
                except (ValueError, KeyError):
                    continue

    def seen(self, chat_id: int, message_id: int) -> bool:
        return (chat_id, message_id) in self._seen

    def record(self, record: MessageRecord) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as handle:
            handle.write(record.model_dump_json() + "\n")
        self._seen.add(record.key)

    def __len__(self) -> int:
        return len(self._seen)
