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
from datetime import date, datetime
from pathlib import Path
from typing import Any

import gspread
from google.oauth2.service_account import Credentials

from .categories import Category1, Category2
from .config import Settings
from .schema import (
    Currency,
    DocStatus,
    ExpenseRecord,
    PaymentMethod,
    ReviewStatus,
)
from .store import (
    ExpenseStore,
    JsonlExpenseStore,
    JsonlMessageLog,
    MessageLog,
    MessageRecord,
)
from .telegram import supports_permalinks

log = logging.getLogger(__name__)

SCOPES = ["https://www.googleapis.com/auth/spreadsheets"]

EXPENSES_TAB = "Expenses"
MESSAGE_LOG_TAB = "MessageLog"

EXPENSE_COLUMNS = [
    "expense_id",
    "expense_date",
    "category_1",
    "category_2",
    "description",
    "vendor",
    "reimbursed_to",
    "amount_k_idr",
    "amount_idr_exact",
    "currency",
    "original_amount",
    "payment_method",
    "doc_status",
    "transfer_txn_id",
    "bill_photo_url",
    "transfer_photo_url",
    "review_status",
    "comment",
]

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
    "message_url",
    "model",
    "input_tokens",
    "cached_input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "cost_usd",
    "classification",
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
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, datetime):
        return value.isoformat(timespec="seconds")
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return value


def _blank_to_none(value: Any) -> Any:
    return None if value in ("", None) else value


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
    def open(cls, settings: Settings) -> "SheetsWorkbook":
        client = gspread.authorize(_credentials(settings))
        return cls(client.open_by_key(settings.google_sheet_id))

    # --- setup --------------------------------------------------------- #

    def ensure_tabs(self) -> list[str]:
        """Create the two tabs with their headers if they are not there yet.

        The existing tabs, including ExpensesByLineItem, Injections and
        Uncertainties, are left untouched.
        """
        created = []
        existing = {worksheet.title for worksheet in self._spreadsheet.worksheets()}
        for title, columns in (
            (EXPENSES_TAB, EXPENSE_COLUMNS),
            (MESSAGE_LOG_TAB, MESSAGE_LOG_COLUMNS),
        ):
            if title in existing:
                continue
            worksheet = self._spreadsheet.add_worksheet(title=title, rows=1000, cols=len(columns))
            worksheet.update(range_name="A1", values=[columns])
            worksheet.freeze(rows=1)
            created.append(title)
        return created

    def _tab(self, title: str) -> gspread.Worksheet:
        return self._spreadsheet.worksheet(title)

    # --- expenses ------------------------------------------------------ #

    def _read_expenses(self) -> list[ExpenseRecord]:
        rows = self._tab(EXPENSES_TAB).get_all_records(expected_headers=EXPENSE_COLUMNS)
        expenses = []
        for index, row in enumerate(rows, start=2):  # row 1 holds the headers
            if not row.get("expense_id"):
                continue
            try:
                expenses.append(self._to_record(row, index))
            except Exception:
                log.exception("skipping unreadable row %s of %s", index, EXPENSES_TAB)
        return expenses

    def _to_record(self, row: dict[str, Any], row_number: int) -> ExpenseRecord:
        return ExpenseRecord(
            expense_id=str(row["expense_id"]).strip(),
            expense_date=_as_date(row.get("expense_date")),
            category_1=Category1(str(row["category_1"]).strip()),
            category_2=Category2(str(row["category_2"]).strip()),
            description=str(row.get("description") or ""),
            vendor=str(row.get("vendor") or ""),
            reimbursed_to=str(row.get("reimbursed_to") or ""),
            amount_k_idr=_as_int(row.get("amount_k_idr")) or 0,
            amount_idr_exact=_as_int(row.get("amount_idr_exact")),
            currency=Currency(str(row.get("currency") or "IDR").strip()),
            original_amount=(
                float(row["original_amount"])
                if _blank_to_none(row.get("original_amount"))
                else None
            ),
            payment_method=PaymentMethod(str(row.get("payment_method") or "Unknown").strip()),
            doc_status=DocStatus(str(row["doc_status"]).strip()),
            transfer_txn_id=_blank_to_none(row.get("transfer_txn_id")),
            bill_photo_url=_blank_to_none(row.get("bill_photo_url")),
            transfer_photo_url=_blank_to_none(row.get("transfer_photo_url")),
            review_status=ReviewStatus(str(row.get("review_status") or "needs review").strip()),
            comment=str(row.get("comment") or ""),
            row_number=row_number,
        )

    def _row_values(self, expense: ExpenseRecord) -> list[Any]:
        payload = expense.model_dump()
        return [_to_cell(payload[column]) for column in EXPENSE_COLUMNS]

    def _append_expense(self, expense: ExpenseRecord) -> None:
        self._tab(EXPENSES_TAB).append_row(
            self._row_values(expense), value_input_option="USER_ENTERED"
        )

    def _update_expense(self, expense: ExpenseRecord) -> None:
        if expense.row_number is None:
            raise ValueError(f"{expense.expense_id} has no row number, so it cannot be updated")
        last_column = chr(ord("A") + len(EXPENSE_COLUMNS) - 1)
        self._tab(EXPENSES_TAB).update(
            range_name=f"A{expense.row_number}:{last_column}{expense.row_number}",
            values=[self._row_values(expense)],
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


class SheetsMessageLog:
    """`MessageLog` over a `SheetsWorkbook`, off the event loop."""

    def __init__(self, workbook: SheetsWorkbook) -> None:
        self._workbook = workbook

    async def seen(self, chat_id: int, message_id: int) -> bool:
        return await asyncio.to_thread(self._workbook._seen, chat_id, message_id)

    async def record(self, record: MessageRecord) -> None:
        await asyncio.to_thread(self._workbook._record, record)


def service_account_email(settings: Settings) -> str | None:
    """The address the spreadsheet has to be shared with."""
    try:
        return _credentials(settings).service_account_email
    except Exception:
        return None


def build_stores(settings: Settings, *, local: bool = False) -> tuple[MessageLog, ExpenseStore]:
    """The spreadsheet when it is configured, local files otherwise.

    Falling back rather than failing keeps the bot usable while the Google
    Cloud side is still being set up. Pass local=True to stay off the
    spreadsheet deliberately, which is how a real receipt can be run through
    the whole pipeline without putting a row in front of anyone.
    """
    if not local:
        if settings.has_sheet:
            workbook = SheetsWorkbook.open(settings)
            return SheetsMessageLog(workbook), SheetsExpenseStore(workbook)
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
