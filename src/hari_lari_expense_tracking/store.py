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
from collections.abc import Iterable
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

    # Telegram's own timestamp, which is the day the message reached the group.
    # `received_at` is when this record was written, and the two part company
    # as soon as a receipt is rebuilt from the log to act on an answer: the
    # photo arrived on Tuesday and the answer comes on Friday. A bill with no
    # date of its own is dated by the day it arrived, so without this the row is
    # filed under the day it was discussed and stops matching its transfer.
    # Zero for rows written before this column existed, which is why
    # `received_at` remains the fallback rather than the clock.
    message_date: int = 0

    sender: str = ""
    has_photo: bool = False
    body: str = ""
    action: Action
    detail: str = ""
    photo_path: str | None = None

    # Telegram's handle on the photo, which stays valid for the life of the bot
    # and is how the photo is fetched again after the file at `photo_path` has
    # gone: a cold start on Cloud Run leaves nothing on disk, and without this a
    # split is refused and a sentence correction falls back to the typed figure.
    # None for rows written before this column existed, which fall back to
    # `photo_path`.
    file_id: str | None = None
    message_url: str | None = None
    expense_id: str | None = None

    # The id of the bot's own question in the group, which is what an answer
    # replies to. Telegram hands back only one level of reply, so without this
    # there is no way from "someone replied to that" to the receipt it was about.
    question_message_id: int | None = None

    # The verdict, kept so a prompt change can be replayed against real history
    # instead of being judged by impression.
    kind: str = ""
    confidence: float = 0.0
    classification: dict | None = None

    # Why the pipeline did what it did: the route, every check and how it came
    # out. See `trace.py`. None for rows written before this column existed.
    trace: dict | None = None

    # What filing this message did, or what a question about it proposed. See
    # `plan.py`. An "ok" carries out the plan the question proposed instead of
    # running every check again. None for rows written before this column
    # existed, and for anything that was not filed or asked about.
    plan: dict | None = None

    # On a question: the slot it waits for, the plan a yes carries out, which
    # attempt it is and when it was asked. See `dialogue.py`. None for
    # questions asked before this column existed, and for everything else.
    question: dict | None = None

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
    def is_about_a_bill(self) -> bool:
        """Whether the photo behind this was a seller's document.

        Used to send a figure to the right question: an amount that could not
        be read is always a bill, never a bank screenshot.
        """
        document_type = (self.classification or {}).get("document_type", "")
        return document_type in ("bill", "bill_and_receipt")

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

    async def open_questions(self, since: datetime | None = None) -> list[MessageRecord]: ...

    async def question_asked_as(
        self, chat_id: int, question_message_id: int
    ) -> MessageRecord | None: ...

    async def latest_for(self, chat_id: int, message_id: int) -> MessageRecord | None: ...

    async def times_asked(self, chat_id: int, message_id: int) -> int: ...

    async def recent(self, chat_id: int, limit: int) -> list[MessageRecord]: ...

    async def held(self) -> list[MessageRecord]: ...


class ExpenseStore(Protocol):
    async def load_expenses(self) -> list[ExpenseRecord]: ...

    async def append_expense(self, expense: ExpenseRecord) -> None: ...

    async def update_expense(self, expense: ExpenseRecord) -> None: ...

    async def delete_expense(self, expense: ExpenseRecord) -> None: ...


def is_recent_question(record: MessageRecord, since: datetime | None) -> bool:
    return record.is_open_question and (since is None or record.received_at >= since)


def latest_open_questions(
    records: Iterable[MessageRecord], since: datetime | None = None
) -> list[MessageRecord]:
    """Questions still waiting, counting only the last word on each receipt.

    The log is append-only, so answering a question leaves the record that
    asked it in place. Only the newest record for a message says what is
    currently true of it, and ignoring that would offer the same question
    forever after it had been settled. With no `since`, every question still
    waiting, however old: one nobody answers is chased and then parked, never
    quietly forgotten (see `chasing.py`).
    """
    newest: dict[tuple[int, int], MessageRecord] = {}
    for record in records:
        newest[record.key] = record
    return [record for record in newest.values() if is_recent_question(record, since)]


def question_asked_as(
    records: Iterable[MessageRecord], chat_id: int, question_message_id: int
) -> MessageRecord | None:
    """The receipt a question was about, found from the question's own id.

    Latest first: a question re-asked after an unusable answer leaves more
    than one record pointing at the same receipt, and the newest is the one
    carrying the current reading. Only records that asked something count,
    because an answer records the bubble it replied to as well, and that
    record is about the answer rather than about the receipt.
    """
    for record in reversed(list(records)):
        if (
            record.chat_id == chat_id
            and record.question_message_id == question_message_id
            and record.action is Action.ASKED_HUMAN
        ):
            return record
    return None


def latest_for(
    records: Iterable[MessageRecord], chat_id: int, message_id: int
) -> MessageRecord | None:
    """The newest word on one message, which says what is currently true of it."""
    found = None
    for record in records:
        if record.chat_id == chat_id and record.message_id == message_id:
            found = record
    return found


def held(records: Iterable[MessageRecord]) -> list[MessageRecord]:
    """Transfers still held for their bills, by the newest word on each.

    Not limited in time as a question is: a held transfer has no row, so one
    that dropped out of sight would be an expense missing from the books.
    """
    newest: dict[tuple[int, int], MessageRecord] = {}
    for record in records:
        newest[record.key] = record
    return [record for record in newest.values() if record.action is Action.HELD]


def times_asked(records: Iterable[MessageRecord], chat_id: int, message_id: int) -> int:
    """How many questions have been put to the group about one receipt.

    Counted from the log's own records, because the log is append-only and every
    question leaves one. This is what lets the bot stop at two: a receipt that
    two questions could not settle is not going to be settled by a third. A
    reminder of a question is not another question, so it is not counted.
    """
    return sum(
        1
        for record in records
        if record.chat_id == chat_id
        and record.message_id == message_id
        and record.action is Action.ASKED_HUMAN
        and not (record.question or {}).get("reminder")
    )


def recent(records: Iterable[MessageRecord], chat_id: int, limit: int) -> list[MessageRecord]:
    """The last few messages in a chat, oldest first, each by its newest word.

    In the order they were first logged, which is the order they reached the
    group, so a question the bot asked sits after the receipt it was about
    even when that receipt has been answered since.
    """
    newest: dict[tuple[int, int], MessageRecord] = {}
    for record in records:
        if record.chat_id == chat_id:
            newest[record.key] = record
    return list(newest.values())[-limit:] if limit > 0 else []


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

    async def open_questions(self, since: datetime | None = None) -> list[MessageRecord]:
        return latest_open_questions(self._records(), since)

    async def question_asked_as(
        self, chat_id: int, question_message_id: int
    ) -> MessageRecord | None:
        return question_asked_as(self._records(), chat_id, question_message_id)

    async def latest_for(self, chat_id: int, message_id: int) -> MessageRecord | None:
        return latest_for(self._records(), chat_id, message_id)

    async def times_asked(self, chat_id: int, message_id: int) -> int:
        return times_asked(self._records(), chat_id, message_id)

    async def recent(self, chat_id: int, limit: int) -> list[MessageRecord]:
        return recent(self._records(), chat_id, limit)

    async def held(self) -> list[MessageRecord]:
        return held(self._records())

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

    async def delete_expense(self, expense: ExpenseRecord) -> None:
        rows = await self.load_expenses()
        kept = [row for row in rows if row.expense_id != expense.expense_id]
        self._path.write_text(
            "".join(row.model_dump_json() + "\n" for row in kept), encoding="utf-8"
        )


class MemoryMessageLog:
    """The message log held in a list, for replaying a case without touching disk.

    Behaves exactly like the file-backed log, because it answers every question
    with the same functions over the same records. Nothing survives the object,
    which is the point: a replay must start from nothing and leave nothing.
    """

    def __init__(self, records: Iterable[MessageRecord] = ()) -> None:
        self.records: list[MessageRecord] = list(records)

    async def seen(self, chat_id: int, message_id: int) -> bool:
        return any(record.key == (chat_id, message_id) for record in self.records)

    async def record(self, record: MessageRecord) -> None:
        self.records.append(record)

    async def open_questions(self, since: datetime | None = None) -> list[MessageRecord]:
        return latest_open_questions(self.records, since)

    async def question_asked_as(
        self, chat_id: int, question_message_id: int
    ) -> MessageRecord | None:
        return question_asked_as(self.records, chat_id, question_message_id)

    async def latest_for(self, chat_id: int, message_id: int) -> MessageRecord | None:
        return latest_for(self.records, chat_id, message_id)

    async def times_asked(self, chat_id: int, message_id: int) -> int:
        return times_asked(self.records, chat_id, message_id)

    async def recent(self, chat_id: int, limit: int) -> list[MessageRecord]:
        return recent(self.records, chat_id, limit)

    async def held(self) -> list[MessageRecord]:
        return held(self.records)


class MemoryExpenseStore:
    """The expenses held in a list, numbered the way sheet rows are.

    Row 1 is the header, so the first expense is row 2, and deleting a row
    moves every row beneath it up. The pipeline updates by row number, so a
    stand-in that did not shift would hide the bugs that shifting causes.
    """

    def __init__(self, rows: Iterable[ExpenseRecord] = ()) -> None:
        self._rows: list[ExpenseRecord] = list(rows)

    @property
    def rows(self) -> list[ExpenseRecord]:
        return [row.model_copy(update={"row_number": i}) for i, row in enumerate(self._rows, 2)]

    async def load_expenses(self) -> list[ExpenseRecord]:
        return self.rows

    async def append_expense(self, expense: ExpenseRecord) -> None:
        self._rows.append(expense)

    async def update_expense(self, expense: ExpenseRecord) -> None:
        self._rows = [
            expense if row.expense_id == expense.expense_id else row for row in self._rows
        ]

    async def delete_expense(self, expense: ExpenseRecord) -> None:
        self._rows = [row for row in self._rows if row.expense_id != expense.expense_id]
