"""What the spreadsheet remembers about a message.

The log had no column for the photo path, so the sheet remembered that a
message had a photo but not where the photo went. Every answer needing a
second look at the document got none: a split could not be read at all, and a
correction fell back to the figure as typed without saying so.

Nothing caught it because the tests log to a file, which keeps whatever it is
given. Only the spreadsheet has a fixed set of columns, and a field missing
from that list is dropped in silence -- no error, no warning, just a None in
place of the answer.
"""

from datetime import UTC, datetime
from typing import Any

import pytest

from hari_lari_expense_tracking.schema import Action
from hari_lari_expense_tracking.sheets import (
    MESSAGE_LOG_COLUMNS,
    MESSAGE_LOG_TAB,
    SheetsWorkbook,
)
from hari_lari_expense_tracking.store import MessageRecord


class FakeLogTab:
    """Enough of a worksheet to append log rows and read them back."""

    def __init__(self, headers: list[str] | None = None) -> None:
        self.rows: list[list[str]] = [list(headers if headers is not None else MESSAGE_LOG_COLUMNS)]
        self.col_count = len(self.rows[0])
        self.frozen = 0

    def get_all_values(self) -> list[list[str]]:
        return self.rows

    def row_values(self, row: int) -> list[str]:
        return self.rows[row - 1]

    def append_row(self, values: list[Any], **_: Any) -> None:
        self.rows.append([str(value) for value in values])

    def update(self, range_name: str, values: list[list[Any]], **_: Any) -> None:
        assert range_name == "A1"
        self.rows[0] = [str(value) for value in values[0]]

    def add_cols(self, count: int) -> None:
        self.col_count += count

    def freeze(self, rows: int = 0) -> None:
        self.frozen = rows


class FakeSpreadsheet:
    def __init__(self, tab: FakeLogTab) -> None:
        self.tab = tab

    def worksheet(self, title: str) -> FakeLogTab:
        assert title == MESSAGE_LOG_TAB
        return self.tab

    def worksheets(self) -> list[Any]:
        class Titled:
            title = MESSAGE_LOG_TAB

        return [Titled()]


@pytest.fixture
def log() -> tuple[SheetsWorkbook, FakeLogTab]:
    tab = FakeLogTab()
    return SheetsWorkbook(FakeSpreadsheet(tab)), tab


def a_question_about_a_photo(**overrides: Any) -> MessageRecord:
    fields = {
        "chat_id": -1007654321098,
        "message_id": 84,
        "received_at": datetime(2026, 11, 5, 8, 29, 38, tzinfo=UTC),
        "message_date": 1793861378,
        "sender": "@MortyTheMartian",
        "has_photo": True,
        "body": "3.5j for kitchen worker and 3.5j for construction worker",
        "action": Action.ASKED_HUMAN,
        "detail": "this one payment covers more than one kind of expense",
        "photo_path": "data/photos/-1007654321098_84_AQADRRprG.jpg",
        "file_id": "AgACAgQAAxkBAAIBVGZ-large",
        "question_message_id": 85,
    }
    return MessageRecord(**(fields | overrides))


def test_where_the_photo_went_survives_the_spreadsheet(log):
    """The bug itself: a question is no use without the document."""
    workbook, _ = log
    workbook._record(a_question_about_a_photo())

    (read_back,) = workbook._read_log()
    assert read_back.photo_path == "data/photos/-1007654321098_84_AQADRRprG.jpg"
    assert read_back.message_date == 1793861378, "and the day the photo arrived with it"
    assert read_back.file_id == "AgACAgQAAxkBAAIBVGZ-large", "and the handle to fetch it again"


def test_every_field_of_a_record_has_a_column():
    """The guard against the next field that gets dropped.

    A field the log cannot hold is not a smaller version of the bug; it is
    the same one. Asserting the whole shape is cheap, and it fails when the
    field is added rather than months later when something needs it.
    """
    missing = set(MessageRecord.model_fields) - set(MESSAGE_LOG_COLUMNS)
    assert not missing, f"the spreadsheet would silently drop {sorted(missing)}"


def test_a_question_read_back_is_the_one_that_was_asked(log):
    """Not just the photo: everything an answer is matched against."""
    workbook, _ = log
    workbook._record(a_question_about_a_photo())

    (read_back,) = workbook._read_log()
    assert read_back.message_id == 84
    assert read_back.question_message_id == 85
    assert read_back.chat_id == -1007654321098
    assert read_back.action is Action.ASKED_HUMAN
    assert read_back.has_photo is True


def test_a_column_added_on_the_end_is_filled_in_rather_than_refused(log):
    """An older row simply has nothing under a new column, which is true.

    Rows are read by header name, so this costs nothing and keeps a release
    that adds a column from needing the log emptied by hand first.
    """
    workbook, tab = log
    tab.rows[0] = MESSAGE_LOG_COLUMNS[:-6]
    tab.append_row(["" for _ in MESSAGE_LOG_COLUMNS[:-6]])

    assert workbook._refresh_log_headers() == [
        f"{MESSAGE_LOG_TAB} (added {', '.join(MESSAGE_LOG_COLUMNS[-6:])})"
    ]
    assert MESSAGE_LOG_COLUMNS[-6:] == [
        "photo_path",
        "message_date",
        "file_id",
        "trace",
        "plan",
        "question",
    ], "each appended last, in the order it was added"
    assert tab.rows[0] == MESSAGE_LOG_COLUMNS


def test_a_trace_is_stored_as_json_and_read_back_as_a_dict(log):
    workbook, tab = log
    trace = {"v": 1, "route": "photo", "steps": [{"step": "gate:confidence", "result": "ask"}]}
    workbook._record(a_question_about_a_photo(trace=trace))

    assert tab.rows[-1][MESSAGE_LOG_COLUMNS.index("trace")].startswith("{")
    (read_back,) = workbook._read_log()
    assert read_back.trace == trace


def test_a_row_written_before_traces_existed_reads_back_without_one(log):
    workbook, _ = log
    workbook._record(a_question_about_a_photo())

    (read_back,) = workbook._read_log()
    assert read_back.trace is None


def test_a_plan_is_stored_as_json_and_read_back_as_a_dict(log):
    """A question keeps what it proposed, so an answer can carry it out."""
    workbook, tab = log
    plan = {"id": "plan_1a2b3c4d", "status": "ask", "steps": [{"kind": "merge", "rows": []}]}
    workbook._record(a_question_about_a_photo(plan=plan))

    assert tab.rows[-1][MESSAGE_LOG_COLUMNS.index("plan")].startswith("{")
    (read_back,) = workbook._read_log()
    assert read_back.plan == plan


def test_columns_rearranged_under_existing_rows_is_reported_not_guessed(log):
    """Rewriting these headers would change what every row says."""
    workbook, tab = log
    tab.rows[0] = list(reversed(MESSAGE_LOG_COLUMNS))
    tab.append_row(["" for _ in MESSAGE_LOG_COLUMNS])

    with pytest.raises(ValueError, match="different headers"):
        workbook._refresh_log_headers()


def test_a_record_with_no_photo_reads_back_without_one(log):
    """A blank cell is absence, not the string "None"."""
    workbook, _ = log
    workbook._record(a_question_about_a_photo(has_photo=False, photo_path=None, file_id=None))

    (read_back,) = workbook._read_log()
    assert read_back.photo_path is None
    assert read_back.file_id is None
