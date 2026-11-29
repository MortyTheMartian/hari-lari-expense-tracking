"""Google Sheets as the only store.

gspread is synchronous, so every call is handed to a thread: the webhook runs
in an event loop and a blocking network call there would stall the health check
and anything else in flight.

There are no transactions in Sheets, so "check then append" is not atomic. At
five to ten expenses a day with one worker that is not a real risk, and the
guard that matters is elsewhere: a message already in the log never reaches
this layer twice.
"""

import asyncio
import json
import logging
import random
import time
from collections import Counter
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from typing import Any

import gspread
from google.oauth2.service_account import Credentials
from pydantic import ValidationError

from .categories import Category1, Category2, Category3
from .config import Settings
from .schema import ExpenseRecord, history_expense_id, is_ours
from .store import (
    ExpenseStore,
    JsonlExpenseStore,
    JsonlMessageLog,
    MessageLog,
    MessageRecord,
    held,
    latest_for,
    latest_open_questions,
    question_asked_as,
    recent,
    times_asked,
)
from .telegram import supports_permalinks

log = logging.getLogger(__name__)

SCOPES = ["https://www.googleapis.com/auth/spreadsheets"]

EXPENSES_TAB = "ExpensesByLineItem"
MESSAGE_LOG_TAB = "MessageLog"

# The headers as they stand in the sheet, paired with the field each one holds.
# Driven from the sheet's own wording rather than from the model, so the column
# order and the spelling stay the sheet's to decide.
EXPENSE_FIELD_BY_HEADER: dict[str, str] = {
    "Expense ID": "expense_id",
    "Expense Date": "expense_date",
    "Expense Category1": "category_1",
    "Expense Category2": "category_2",
    "Expense Category3": "category_3",
    "Expense Documentation": "description",
    "Recipient": "vendor",
    "Reimbursed to": "reimbursed_to",
    "Bill/Screenshot was sent": "bill_sent",
    "Transfer Receipt was sent": "transfer_sent",
    "Expense Amount (in k IDR)": "amount_k_idr",
    "Comment": "comment",
    "Transfer Reference": "transfer_txn_id",
    "Bill Photo": "bill_photo_url",
    "Transfer Photo": "transfer_photo_url",
}

EXPENSE_COLUMNS = list(EXPENSE_FIELD_BY_HEADER)

MESSAGE_LOG_COLUMNS = [
    "received_at",
    "chat_id",
    "message_id",
    "sender",
    "has_photo",
    "body",
    "action",
    "detail",
    "kind",
    "confidence",
    "expense_id",
    "question_message_id",
    "message_url",
    "model",
    "input_tokens",
    "cached_input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "cost_usd",
    "classification",
    # Where the photo was put, which is how a question asked an hour ago can
    # still be acted on. Left off this list at first, so the spreadsheet
    # remembered that a message had a photo but not where it went, and every
    # answer needing a second look at the document got none: a split could not
    # be read at all, and a correction fell back to the figure as typed.
    #
    # On the end rather than beside `message_url` where it belongs, because
    # only columns added on the end can be added to a log that already has
    # rows in it. Order here is cosmetic; a reordering is not.
    "photo_path",
    # The day the message reached the group, which is not the minute this row
    # was written. On the end for the same reason as `photo_path`.
    "message_date",
    # Telegram's handle on the photo, so it can be downloaded again when the
    # file at `photo_path` is gone. On the end for the same reason.
    "file_id",
    # Why the pipeline did what it did, as JSON: the route, each check and how
    # it came out. On the end for the same reason as `photo_path`.
    "trace",
    # What filing did or a question proposed, as JSON, so that an answer can
    # carry it out. On the end for the same reason as `photo_path`.
    "plan",
    # On a question, as JSON: the slot it waits for, its plan's id, which
    # attempt it is and when it was asked. On the end for the same reason.
    "question",
]

_MESSAGE_ID_COLUMN = MESSAGE_LOG_COLUMNS.index("message_id") + 1
_CHAT_ID_COLUMN = MESSAGE_LOG_COLUMNS.index("chat_id") + 1


def telegram_message_url(chat_id: int, message_id: int) -> str | None:
    """A link back to the original message, which is the evidence.

    Members of the group can open the result, so the receipt stays viewable in
    its own thread with its caption and nothing has to be copied anywhere.

    None for a basic group, which has no permalinks at all. Converting the
    group to a supergroup is what makes these links exist, and it changes the
    chat id, so it is far better done before expenses accumulate.
    """
    if not supports_permalinks(chat_id):
        return None
    return f"https://t.me/c/{str(chat_id)[4:]}/{message_id}"


class RetryingHTTPClient(gspread.HTTPClient):
    """gspread's HTTP client, trying again when Google says it is busy.

    A message costs six to eight reads against a quota of 60 a minute per user,
    so a burst of receipts reaches the limit in ordinary use and the answer is a
    429 that clears by itself. Without this the pipeline fails the message,
    and the webhook, which must answer 200, then swallows it.

    Retried: 429 and any 5xx. Not retried: 403, which here means a missing
    share or a disabled API and will not mend by waiting, and every other 4xx.

    The total wait is bounded, about a minute with the defaults, because the
    pipeline holds a lock while it works and Cloud Run ends a request at its
    timeout. Backing off for much longer would only turn a failed message into
    a stalled queue behind it.

    Retrying a write that failed with a 5xx can repeat one the server did
    apply. For `update` that is harmless, it names its range; for `append_row`
    it could file a row twice, which `expense-bot audit` exists to find.
    """

    ATTEMPTS = 6
    BASE_DELAY = 2.0
    MAX_DELAY = 30.0

    @staticmethod
    def _retryable(code: int) -> bool:
        return code == 429 or 500 <= code <= 599

    def _delay(self, attempt: int, error: gspread.exceptions.APIError) -> float:
        """Exponential with jitter, or Google's own word when it gives one."""
        advised = error.response.headers.get("Retry-After", "")
        if advised.isdigit():
            return min(float(advised), self.MAX_DELAY)
        # Jitter so a retried burst does not come back in step with itself.
        return min(self.BASE_DELAY * 2**attempt, self.MAX_DELAY) * random.uniform(0.75, 1.0)

    def request(self, *args: Any, **kwargs: Any) -> Any:
        for attempt in range(self.ATTEMPTS):
            try:
                return super().request(*args, **kwargs)
            except gspread.exceptions.APIError as error:
                if not self._retryable(error.code) or attempt == self.ATTEMPTS - 1:
                    raise
                delay = self._delay(attempt, error)
                log.warning(
                    "sheets answered %s; retrying in %.1fs (attempt %d of %d)",
                    error.code,
                    delay,
                    attempt + 1,
                    self.ATTEMPTS,
                )
                time.sleep(delay)
        raise AssertionError("unreachable")  # pragma: no cover


def _credentials(settings: Settings) -> Credentials:
    """A JSON file locally; the JSON itself in an env var on Cloud Run."""
    if settings.google_service_account_json:
        info = json.loads(settings.google_service_account_json)
        return Credentials.from_service_account_info(info, scopes=SCOPES)
    path = Path(settings.google_service_account_file)
    if not path.exists():
        raise FileNotFoundError(
            f"No service account credentials: {path} is missing and "
            "GOOGLE_SERVICE_ACCOUNT_JSON is empty."
        )
    return Credentials.from_service_account_file(str(path), scopes=SCOPES)


def _to_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, Enum):
        # StrEnum would survive being sent as-is, but only by being a str.
        return value.value
    if isinstance(value, bool):
        # So the tick-box columns read as booleans in the sheet rather than text.
        return "TRUE" if value else "FALSE"
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, datetime):
        return value.isoformat(timespec="seconds")
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return value


def _blank_to_none(value: Any) -> Any:
    return None if value in ("", None) else value


_TRUTHY = {"true", "yes", "y", "x", "1", "✓", "ya", "sudah"}


def _as_bool(value: Any) -> bool:
    """Generous, because these columns were being ticked by hand until now."""
    if isinstance(value, bool):
        return value
    return str(value or "").strip().casefold() in _TRUTHY


def _as_int(value: Any) -> int | None:
    value = _blank_to_none(value)
    if value is None:
        return None
    if isinstance(value, str):
        value = value.replace(",", "").replace(".", "").strip()
    return int(float(value))


def _as_date(value: Any) -> date | None:
    value = _blank_to_none(value)
    if value is None:
        return None
    if isinstance(value, date):
        return value
    for pattern in ("%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y"):
        try:
            return datetime.strptime(str(value).strip(), pattern).date()
        except ValueError:
            continue
    log.warning("could not read %r as a date; treating the expense as undated", value)
    return None


class SheetsWorkbook:
    """The `Expenses` and `MessageLog` tabs of the existing spreadsheet."""

    def __init__(self, spreadsheet: gspread.Spreadsheet) -> None:
        self._spreadsheet = spreadsheet

    @classmethod
    def open(cls, settings: Settings, sheet_id: str | None = None) -> "SheetsWorkbook":
        """The configured spreadsheet, or another one the same account can reach."""
        client = gspread.authorize(_credentials(settings), http_client=RetryingHTTPClient)
        return cls(client.open_by_key(sheet_id or settings.google_sheet_id))

    @property
    def spreadsheet(self) -> gspread.Spreadsheet:
        return self._spreadsheet

    @property
    def title(self) -> str:
        return self._spreadsheet.title

    # --- setup --------------------------------------------------------- #

    def ensure_tabs(self) -> list[str]:
        """Check the expense headers and create the message log if it is absent.

        The expense tab is the one that was being kept by hand, so its headers
        are read rather than written: the sheet decides what the columns are
        called and this complains when it no longer agrees.
        """
        existing = {worksheet.title for worksheet in self._spreadsheet.worksheets()}
        if EXPENSES_TAB not in existing:
            raise ValueError(f"{EXPENSES_TAB} is not a tab in this spreadsheet")
        headers = self._expense_headers()
        missing = [header for header in EXPENSE_COLUMNS if header not in headers]
        if missing:
            raise ValueError(f"{EXPENSES_TAB} has no column headed {', '.join(missing)}")

        created = []
        if MESSAGE_LOG_TAB not in existing:
            worksheet = self._spreadsheet.add_worksheet(
                title=MESSAGE_LOG_TAB, rows=1000, cols=len(MESSAGE_LOG_COLUMNS)
            )
            worksheet.update(range_name="A1", values=[MESSAGE_LOG_COLUMNS])
            worksheet.freeze(rows=1)
            created.append(MESSAGE_LOG_TAB)
        else:
            created += self._refresh_log_headers()
        return created

    def _refresh_log_headers(self) -> list[str]:
        """Bring the log's headers up to date with the columns in use.

        This tab belongs to the service rather than to anyone's bookkeeping, so
        while it holds nothing the headers can simply be rewritten.

        Once there are rows in it, only one change is made: columns added on
        the end. Rows are read and written by header name, so an older row
        simply has nothing under a new column, which is the truth about it.
        Anything else -- a column renamed, removed or moved -- would silently
        change what existing rows say, so it is reported as a migration rather
        than done.
        """
        worksheet = self._tab(MESSAGE_LOG_TAB)
        found = worksheet.row_values(1)
        if found == MESSAGE_LOG_COLUMNS:
            return []
        added = MESSAGE_LOG_COLUMNS[len(found) :]
        if found and MESSAGE_LOG_COLUMNS[: len(found)] != found:
            raise ValueError(
                f"{MESSAGE_LOG_TAB} has rows under different headers. Expected "
                f"{', '.join(MESSAGE_LOG_COLUMNS)}"
            )
        if worksheet.col_count < len(MESSAGE_LOG_COLUMNS):
            worksheet.add_cols(len(MESSAGE_LOG_COLUMNS) - worksheet.col_count)
        worksheet.update(range_name="A1", values=[MESSAGE_LOG_COLUMNS])
        worksheet.freeze(rows=1)
        if added and len(worksheet.get_all_values()) > 1:
            return [f"{MESSAGE_LOG_TAB} (added {', '.join(added)})"]
        return [f"{MESSAGE_LOG_TAB} (headers refreshed)"]

    def _tab(self, title: str) -> gspread.Worksheet:
        return self._spreadsheet.worksheet(title)

    def tab(self, title: str) -> gspread.Worksheet:
        """Any tab by name, for commands that copy whole rows rather than records."""
        return self._tab(title)

    @property
    def expense_tab(self) -> gspread.Worksheet:
        """The expense tab itself, for the one-off tidying of its history."""
        return self._tab(EXPENSES_TAB)

    # --- expenses ------------------------------------------------------ #

    def _expense_headers(self) -> list[str]:
        """Stripped, because two of them were typed with a trailing space."""
        return [header.strip() for header in self._tab(EXPENSES_TAB).row_values(1)]

    def _read_expenses(self, include_history: bool = False) -> list[ExpenseRecord]:
        headers = self._expense_headers()
        rows = self._tab(EXPENSES_TAB).get_all_values()[1:]
        expenses = []
        for index, values in enumerate(rows, start=2):  # row 1 holds the headers
            row = dict(zip(headers, values, strict=False))
            # Only rows this service wrote are offered to matching. The 437
            # kept by hand are closed history, and treating one as awaiting a
            # receipt would let a new transfer attach itself to a rent payment
            # from January. What says so is the `exp_` prefix rather than
            # whether the cell has anything in it: history has ids of its own
            # now, and a blank cell should never have been carrying a meaning
            # this important.
            #
            # The audit does want them. It attaches nothing and only reports, so
            # a double count made by hand is as worth finding as one of ours,
            # and a row with no id is named by where it sits in the sheet.
            identifier = str(row.get("Expense ID") or "").strip()
            if not is_ours(identifier) and not include_history:
                continue
            try:
                expenses.append(self._to_record(row, index, identifier or f"row {index}"))
            except Exception as exc:
                # A hand-kept row with a blank category is history, not a fault
                # to be traced. Said once, briefly, so that a run reporting on
                # 434 rows also says it could not read three.
                log.warning("skipping row %s of %s: %s", index, EXPENSES_TAB, exc)
        return expenses

    def read_all_expenses(self) -> list[ExpenseRecord]:
        """Every row, the hand-kept history included. For checking, not matching."""
        return self._read_expenses(include_history=True)

    def label_history(self, dry_run: bool = False) -> list[tuple[int, str]]:
        """Give every row kept by hand an id of its own.

        Only the Expense ID column is touched, and only where it is empty, so
        nothing a person wrote can be disturbed. Returns what was labelled, or
        what would be, as row number and id.
        """
        tab = self.expense_tab
        headers = self._expense_headers()
        id_column = headers.index("Expense ID")
        date_column = headers.index("Expense Date")
        rows = tab.get_all_values()
        counts: Counter[str] = Counter()

        column = [str(row[id_column]) if len(row) > id_column else "" for row in rows]
        labelled: list[tuple[int, str]] = []
        for index, values in enumerate(rows[1:], start=2):
            if column[index - 1].strip():
                continue
            if not any(str(value).strip() for value in values):
                # A trailing empty row is not history and needs no name.
                continue
            when = _as_date(values[date_column] if len(values) > date_column else "")
            stamp = f"{when:%Y%m%d}" if when is not None else "undated"
            counts[stamp] += 1
            identifier = history_expense_id(when, counts[stamp])
            column[index - 1] = identifier
            labelled.append((index, identifier))

        if labelled and not dry_run:
            # One write for the whole column, rather than 437 of them.
            tab.update(
                range_name=f"A2:A{len(rows)}",
                values=[[value] for value in column[1:]],
                value_input_option="USER_ENTERED",
            )
        return labelled

    def _to_record(
        self, row: dict[str, Any], row_number: int, identifier: str | None = None
    ) -> ExpenseRecord:
        detail = _blank_to_none(row.get("Expense Category3"))
        return ExpenseRecord(
            expense_id=identifier or str(row["Expense ID"]).strip(),
            expense_date=_as_date(row.get("Expense Date")),
            category_1=Category1(str(row["Expense Category1"]).strip()),
            category_2=Category2(str(row["Expense Category2"]).strip()),
            category_3=Category3(str(detail).strip()) if detail else None,
            description=str(row.get("Expense Documentation") or ""),
            vendor=str(row.get("Recipient") or ""),
            reimbursed_to=str(row.get("Reimbursed to") or ""),
            bill_sent=_as_bool(row.get("Bill/Screenshot was sent")),
            transfer_sent=_as_bool(row.get("Transfer Receipt was sent")),
            amount_k_idr=_as_int(row.get("Expense Amount (in k IDR)")) or 0,
            comment=str(row.get("Comment") or ""),
            transfer_txn_id=_blank_to_none(row.get("Transfer Reference")),
            bill_photo_url=_blank_to_none(row.get("Bill Photo")),
            transfer_photo_url=_blank_to_none(row.get("Transfer Photo")),
            row_number=row_number,
        )

    def _row_values(self, expense: ExpenseRecord, headers: list[str]) -> list[Any]:
        """Laid out to match the sheet's own column order, whatever it is."""
        payload = expense.model_dump()
        return [
            _to_cell(payload.get(EXPENSE_FIELD_BY_HEADER.get(header, ""))) for header in headers
        ]

    def _append_expense(self, expense: ExpenseRecord) -> None:
        """Written to the row after the last one holding anything.

        Not appended by the API's own reckoning of where the table ends. That
        is worked out from the anchor cell, and the anchor was A1, the Expense
        ID column, which is blank on every row of the hand-kept history. So the
        table looked one row tall and the first expense landed on row 2, on top
        of the oldest rent payment in the book. The last row is counted here
        instead, which does not care which columns happen to be filled.
        """
        headers = self._expense_headers()
        tab = self._tab(EXPENSES_TAB)
        row = len(tab.get_all_values()) + 1
        self._write_row(tab, row, self._row_values(expense, headers), len(headers))

    def _update_expense(self, expense: ExpenseRecord) -> None:
        if expense.row_number is None:
            raise ValueError(f"{expense.expense_id} has no row number, so it cannot be updated")
        headers = self._expense_headers()
        tab = self._tab(EXPENSES_TAB)
        # Guard against the row having moved since it was read: writing the
        # wrong row would silently rewrite a different expense.
        found = tab.cell(expense.row_number, 1).value
        if (found or "").strip() != expense.expense_id:
            raise ValueError(
                f"row {expense.row_number} now holds {found!r}, not {expense.expense_id}"
            )
        self._write_row(tab, expense.row_number, self._row_values(expense, headers), len(headers))

    def _delete_expense(self, expense: ExpenseRecord) -> None:
        """Remove a row this service wrote, after checking it is the one meant.

        Only ever called for `exp_` rows, which sit below the hand-kept history,
        and checked by id because deleting shifts every row beneath it.
        """
        if expense.row_number is None or not is_ours(expense.expense_id):
            raise ValueError(f"{expense.expense_id} cannot be deleted")
        tab = self._tab(EXPENSES_TAB)
        found = tab.cell(expense.row_number, 1).value
        if (found or "").strip() != expense.expense_id:
            raise ValueError(
                f"row {expense.row_number} now holds {found!r}, not {expense.expense_id}"
            )
        tab.delete_rows(expense.row_number)

    @staticmethod
    def _write_row(tab: gspread.Worksheet, row: int, values: list[Any], width: int) -> None:
        last = gspread.utils.rowcol_to_a1(1, width).rstrip("1")
        tab.update(
            range_name=f"A{row}:{last}{row}",
            values=[values],
            value_input_option="USER_ENTERED",
        )

    # --- message log --------------------------------------------------- #

    def _seen(self, chat_id: int, message_id: int) -> bool:
        tab = self._tab(MESSAGE_LOG_TAB)
        message_ids = tab.col_values(_MESSAGE_ID_COLUMN)[1:]
        if str(message_id) not in message_ids:
            return False
        chat_ids = tab.col_values(_CHAT_ID_COLUMN)[1:]
        return any(
            logged_message == str(message_id) and logged_chat == str(chat_id)
            for logged_message, logged_chat in zip(message_ids, chat_ids, strict=False)
        )

    def _record(self, record: MessageRecord) -> None:
        payload = record.model_dump()
        self._tab(MESSAGE_LOG_TAB).append_row(
            [_to_cell(payload[column]) for column in MESSAGE_LOG_COLUMNS],
            value_input_option="RAW",
        )

    @staticmethod
    def _decode_classification(cell: str | None) -> dict | None:
        """A column holding JSON rather than a scalar."""
        if not cell:
            return None
        try:
            decoded = json.loads(cell)
        except ValueError:
            return None
        return decoded if isinstance(decoded, dict) else None

    def _read_log(self) -> list[MessageRecord]:
        records = []
        for values in self._tab(MESSAGE_LOG_TAB).get_all_values()[1:]:
            row = dict(zip(MESSAGE_LOG_COLUMNS, values, strict=False))
            row["classification"] = self._decode_classification(row.get("classification"))
            row["trace"] = self._decode_classification(row.get("trace"))
            row["plan"] = self._decode_classification(row.get("plan"))
            row["question"] = self._decode_classification(row.get("question"))
            # Blanks are what an unset number looks like in a cell, and they
            # are not what the model means by "absent".
            row = {key: value for key, value in row.items() if value != ""}
            try:
                records.append(MessageRecord.model_validate(row))
            except ValidationError:
                continue
        return records

    def _open_questions(self, since: datetime | None) -> list[MessageRecord]:
        return latest_open_questions(self._read_log(), since)

    def _question_asked_as(self, chat_id: int, question_message_id: int) -> MessageRecord | None:
        return question_asked_as(self._read_log(), chat_id, question_message_id)

    def _latest_for(self, chat_id: int, message_id: int) -> MessageRecord | None:
        return latest_for(self._read_log(), chat_id, message_id)

    def _times_asked(self, chat_id: int, message_id: int) -> int:
        return times_asked(self._read_log(), chat_id, message_id)

    def _recent(self, chat_id: int, limit: int) -> list[MessageRecord]:
        return recent(self._read_log(), chat_id, limit)

    def _held(self) -> list[MessageRecord]:
        return held(self._read_log())


class SheetsExpenseStore:
    """`ExpenseStore` over a `SheetsWorkbook`, off the event loop."""

    def __init__(self, workbook: SheetsWorkbook) -> None:
        self._workbook = workbook

    async def load_expenses(self) -> list[ExpenseRecord]:
        return await asyncio.to_thread(self._workbook._read_expenses)

    async def append_expense(self, expense: ExpenseRecord) -> None:
        await asyncio.to_thread(self._workbook._append_expense, expense)

    async def update_expense(self, expense: ExpenseRecord) -> None:
        await asyncio.to_thread(self._workbook._update_expense, expense)

    async def delete_expense(self, expense: ExpenseRecord) -> None:
        await asyncio.to_thread(self._workbook._delete_expense, expense)


class SheetsMessageLog:
    """`MessageLog` over a `SheetsWorkbook`, off the event loop."""

    def __init__(self, workbook: SheetsWorkbook) -> None:
        self._workbook = workbook

    async def seen(self, chat_id: int, message_id: int) -> bool:
        return await asyncio.to_thread(self._workbook._seen, chat_id, message_id)

    async def record(self, record: MessageRecord) -> None:
        await asyncio.to_thread(self._workbook._record, record)

    async def open_questions(self, since: datetime | None = None) -> list[MessageRecord]:
        return await asyncio.to_thread(self._workbook._open_questions, since)

    async def question_asked_as(
        self, chat_id: int, question_message_id: int
    ) -> MessageRecord | None:
        return await asyncio.to_thread(
            self._workbook._question_asked_as, chat_id, question_message_id
        )

    async def latest_for(self, chat_id: int, message_id: int) -> MessageRecord | None:
        return await asyncio.to_thread(self._workbook._latest_for, chat_id, message_id)

    async def times_asked(self, chat_id: int, message_id: int) -> int:
        return await asyncio.to_thread(self._workbook._times_asked, chat_id, message_id)

    async def recent(self, chat_id: int, limit: int) -> list[MessageRecord]:
        return await asyncio.to_thread(self._workbook._recent, chat_id, limit)

    async def held(self) -> list[MessageRecord]:
        return await asyncio.to_thread(self._workbook._held)


def service_account_email(settings: Settings) -> str | None:
    """The address the spreadsheet has to be shared with."""
    try:
        return _credentials(settings).service_account_email
    except Exception:
        return None


class SheetUnavailable(RuntimeError):
    """The spreadsheet was required and could not be used."""


def build_stores(
    settings: Settings, *, local: bool = False, strict: bool = False
) -> tuple[MessageLog, ExpenseStore]:
    """The spreadsheet when it is configured, local files otherwise.

    Falling back rather than failing keeps the bot usable while the Google
    Cloud side is still being set up. Pass local=True to stay off the
    spreadsheet deliberately, which is how a real receipt can be run through
    the whole pipeline without putting a row in front of anyone.

    Pass strict=True in production, where the fallback is the worse outcome:
    the JSONL files live on an instance's memory filesystem, so a bot that
    quietly used them would look healthy and lose every row. Strict raises
    SheetUnavailable instead, whether the sheet is unconfigured or unreachable.
    """
    if strict and local:
        raise ValueError("strict and local contradict each other")
    if not local:
        if settings.has_sheet:
            try:
                workbook = SheetsWorkbook.open(settings)
            except Exception as error:
                if strict:
                    raise SheetUnavailable(
                        f"cannot open the spreadsheet {settings.google_sheet_id}: "
                        f"{type(error).__name__}: {error}"
                    ) from error
                raise
            return SheetsMessageLog(workbook), SheetsExpenseStore(workbook)
        if strict:
            raise SheetUnavailable(f"no spreadsheet to write to: {settings.missing_for_sheet}")
        log.warning(
            "not using the spreadsheet (%s); writing to %s and %s instead",
            settings.missing_for_sheet,
            settings.message_log_path,
            settings.expenses_path,
        )
    return (
        JsonlMessageLog(settings.message_log_path),
        JsonlExpenseStore(settings.expenses_path),
    )
