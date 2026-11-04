"""The message log and the expense store, as interfaces.

Two jobs: answer "have I handled this message?" before any paid work happens,
and keep an audit trail of every message, including the ones judged not to be
expenses. The JSON Lines implementations here are the local stand-ins; the
Google Sheets ones in `sheets.py` satisfy the same protocols, so the pipeline
does not know or care which is in use.

The methods are async because the Sheets implementation talks to a network
service. Awaiting a local file write costs nothing and keeps one interface.
"""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from .schema import Action, ExpenseRecord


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
    message_url: str | None = None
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

    @property
    def summary(self) -> str:
        """What the photo was, rather than why it was a problem.

        A later question refers back to this, and "a construction invoice
        marked Lunas, total faint" identifies the photo to a person, while
        "confidence 0.58 is below 0.75" does not.
        """
        note = (self.classification or {}).get("note", "")
        return note or self.detail

    @property
    def is_open_question(self) -> bool:
        """A photo that was handed to a person and never became a row.

        There is no way to answer yet, so every question counts as open. Once
        replies exist, answering one will file or dismiss its expense and this
        becomes the test of whether that happened.
        """
        return self.action is Action.ASKED_HUMAN and not self.expense_id


class MessageLog(Protocol):
    async def seen(self, chat_id: int, message_id: int) -> bool: ...

    async def record(self, record: MessageRecord) -> None: ...

    async def open_questions(self, since: datetime) -> list[MessageRecord]: ...


class ExpenseStore(Protocol):
    async def load_expenses(self) -> list[ExpenseRecord]: ...

    async def append_expense(self, expense: ExpenseRecord) -> None: ...

    async def update_expense(self, expense: ExpenseRecord) -> None: ...


def is_recent_question(record: MessageRecord, since: datetime) -> bool:
    return record.is_open_question and record.received_at >= since


class JsonlMessageLog:
    """Append-only log on disk, with the seen keys held in memory.

    A message is "seen" once a record exists for it, which is what makes
    Telegram's webhook retries harmless: the second delivery of an update stops
    before the classifier is called. The keys are read back from storage on
    start because Cloud Run scales to zero between messages, so an in-memory
    set alone would be empty every time.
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

    async def seen(self, chat_id: int, message_id: int) -> bool:
        return (chat_id, message_id) in self._seen

    async def record(self, record: MessageRecord) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as handle:
            handle.write(record.model_dump_json() + "\n")
        self._seen.add(record.key)

    async def open_questions(self, since: datetime) -> list[MessageRecord]:
        return [record for record in self._records() if is_recent_question(record, since)]

    def _records(self) -> list[MessageRecord]:
        if not self._path.exists():
            return []
        records = []
        for line in self._path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    records.append(MessageRecord.model_validate_json(line))
                except ValueError:
                    continue
        return records

    def __len__(self) -> int:
        return len(self._seen)


class JsonlExpenseStore:
    """Local stand-in for the `Expenses` sheet, used by the tests."""

    def __init__(self, path: Path) -> None:
        self._path = path

    async def load_expenses(self) -> list[ExpenseRecord]:
        if not self._path.exists():
            return []
        rows = []
        for index, line in enumerate(self._path.read_text(encoding="utf-8").splitlines(), start=2):
            if line.strip():
                rows.append(
                    ExpenseRecord.model_validate_json(line).model_copy(update={"row_number": index})
                )
        return rows

    async def append_expense(self, expense: ExpenseRecord) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as handle:
            handle.write(expense.model_dump_json() + "\n")

    async def update_expense(self, expense: ExpenseRecord) -> None:
        rows = await self.load_expenses()
        replaced = [expense if row.expense_id == expense.expense_id else row for row in rows]
        self._path.write_text(
            "".join(row.model_dump_json() + "\n" for row in replaced), encoding="utf-8"
        )
