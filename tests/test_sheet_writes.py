"""Where a row is written, which until now nothing checked.

The first expense the bot ever wrote to the real sheet's shape landed on row
2, on top of a 10,000 k rent payment from January. It was appended by the
API's reckoning of where the table ends, worked out from the anchor cell A1 --
the Expense ID column, blank on all 437 rows of the hand-kept history. The
table looked one row tall, so "after the end of it" was row 2.

Nothing caught it because the sheet was only ever exercised against a
spreadsheet with no history in it, where the two answers agree.
"""

from typing import Any

import pytest

from hari_lari_expense_tracking.schema import Category1, Category2
from hari_lari_expense_tracking.sheets import EXPENSE_COLUMNS, EXPENSES_TAB, SheetsWorkbook
from hari_lari_expense_tracking.store import ExpenseRecord

HISTORY_ROWS = 437


def _cell(reference: str) -> tuple[int, int]:
    """ "A1" as (row, column), both counted from one."""
    letters = "".join(character for character in reference if character.isalpha())
    column = 0
    for character in letters:
        column = column * 26 + (ord(character.upper()) - ord("A") + 1)
    return int("".join(character for character in reference if character.isdigit())), column


class FakeWorksheet:
    """Enough of a gspread worksheet to say which cell was written.

    `append_row` is deliberately absent: a call to it is the bug, and a double
    that quietly accepted one would hide it again.
    """

    def __init__(self, rows: list[list[str]]) -> None:
        self.rows = rows
        self.writes: list[tuple[str, list[Any]]] = []

    def get_all_values(self) -> list[list[str]]:
        return self.rows

    def row_values(self, row: int) -> list[str]:
        return self.rows[row - 1]

    def cell(self, row: int, column: int) -> Any:
        class Cell:
            value = self.rows[row - 1][column - 1]

        return Cell()

    def update(self, range_name: str, values: list[list[Any]], **_: Any) -> None:
        """Writes only the cells the range names, as the real one does.

        Worth getting right rather than approximating: a double that treated
        a one-column range as a whole row reported the labelling as having
        wiped the sheet, which is the opposite of what it does.
        """
        self.writes.append((range_name, values[0]))
        start, end = range_name.split(":")
        top, left = _cell(start)
        _, right = _cell(end)
        for down, row_values in enumerate(values):
            row = top + down
            while len(self.rows) < row:
                self.rows.append([""] * len(EXPENSE_COLUMNS))
            cells = self.rows[row - 1]
            while len(cells) <= right - 1:
                cells.append("")
            for across, value in enumerate(row_values[: right - left + 1]):
                cells[left - 1 + across] = str(value)


class FakeSpreadsheet:
    def __init__(self, worksheet: FakeWorksheet) -> None:
        self.worksheet_obj = worksheet

    def worksheet(self, title: str) -> FakeWorksheet:
        assert title == EXPENSES_TAB
        return self.worksheet_obj


def a_sheet_kept_by_hand() -> FakeWorksheet:
    """Headers, then history with nothing in the Expense ID column."""
    rows = [list(EXPENSE_COLUMNS)]
    for number in range(HISTORY_ROWS):
        row = [""] * len(EXPENSE_COLUMNS)
        row[EXPENSE_COLUMNS.index("Expense Date")] = "2026-01-18"
        row[EXPENSE_COLUMNS.index("Expense Category1")] = Category1.RENT.value
        row[EXPENSE_COLUMNS.index("Expense Category2")] = Category2.LEASE.value
        row[EXPENSE_COLUMNS.index("Recipient")] = f"Anak Agung {number}"
        row[EXPENSE_COLUMNS.index("Expense Amount (in k IDR)")] = "10,000"
        rows.append(row)
    return rows and FakeWorksheet(rows)


def an_expense(expense_id: str = "exp_20261028_d6cbe3", row_number: int | None = None):
    return ExpenseRecord(
        expense_id=expense_id,
        expense_date=None,
        category_1=Category1.CONSTRUCTION,
        category_2=Category2.CONSTRUCTION_MATERIALS,
        description="building materials",
        vendor="UD. CIPTA KARYA",
        amount_k_idr=2_910,
        row_number=row_number,
    )


@pytest.fixture
def sheet() -> tuple[SheetsWorkbook, FakeWorksheet]:
    worksheet = a_sheet_kept_by_hand()
    return SheetsWorkbook(FakeSpreadsheet(worksheet)), worksheet


def test_a_new_expense_goes_after_the_history_not_on_top_of_it(sheet):
    """The row that was lost: January's rent, 10,000 k, at row 2."""
    workbook, worksheet = sheet
    rent_before = worksheet.row_values(2)

    workbook._append_expense(an_expense())

    [(where, _)] = worksheet.writes
    assert where.startswith(f"A{HISTORY_ROWS + 2}:"), f"wrote to {where}, over the history"
    assert worksheet.row_values(2) == rent_before, "January's rent is untouched"


def test_each_expense_goes_below_the_last(sheet):
    """Two in a row, as a batch of photos produces."""
    workbook, worksheet = sheet

    workbook._append_expense(an_expense("exp_a"))
    workbook._append_expense(an_expense("exp_b"))

    ids = EXPENSE_COLUMNS.index("Expense ID")
    assert worksheet.row_values(HISTORY_ROWS + 2)[ids] == "exp_a"
    assert worksheet.row_values(HISTORY_ROWS + 3)[ids] == "exp_b"
    assert len(worksheet.rows) == HISTORY_ROWS + 3, "and nothing else grew"


def test_a_row_is_only_updated_where_its_own_id_still_sits(sheet):
    """The guard that kept the damage to one row.

    Enriching reads a row number back, and a row number means nothing if the
    rows have moved since. Writing anyway would rewrite somebody else's
    expense, which is worse than refusing.
    """
    workbook, worksheet = sheet

    with pytest.raises(ValueError, match="not exp_missing"):
        workbook._update_expense(an_expense("exp_missing", row_number=2))

    assert worksheet.writes == [], "nothing was written"


def test_an_expense_with_no_row_number_is_refused(sheet):
    workbook, _ = sheet

    with pytest.raises(ValueError, match="no row number"):
        workbook._update_expense(an_expense(row_number=None))


def test_the_hand_kept_rows_are_given_ids_of_their_own(sheet):
    """So that no blank cell has to carry a meaning this important."""
    workbook, worksheet = sheet

    labelled = workbook.label_history()

    assert len(labelled) == HISTORY_ROWS, "every row kept by hand"
    assert labelled[0] == (2, "hist_20260118_0001")
    assert labelled[1] == (3, "hist_20260118_0002"), "numbered within the day"
    ids = EXPENSE_COLUMNS.index("Expense ID")
    assert worksheet.row_values(2)[ids] == "hist_20260118_0001"
    assert len({identifier for _, identifier in labelled}) == HISTORY_ROWS, "and all distinct"


def test_labelling_leaves_everything_but_the_id_column_alone(sheet):
    """A person's own figures and wording are not ours to rewrite."""
    workbook, worksheet = sheet
    before = [row[1:] for row in worksheet.rows]

    workbook.label_history()

    assert [row[1:] for row in worksheet.rows] == before


def test_labelling_twice_changes_nothing(sheet):
    """Safe to repeat, and so safe to interrupt."""
    workbook, _ = sheet
    workbook.label_history()

    assert workbook.label_history() == []


def test_labelling_says_what_it_would_do_without_doing_it(sheet):
    workbook, worksheet = sheet

    labelled = workbook.label_history(dry_run=True)

    assert len(labelled) == HISTORY_ROWS
    assert worksheet.writes == [], "and wrote nothing"


def test_a_row_the_bot_wrote_keeps_its_own_id(sheet):
    workbook, worksheet = sheet
    workbook._append_expense(an_expense())

    workbook.label_history()

    ids = EXPENSE_COLUMNS.index("Expense ID")
    assert worksheet.row_values(HISTORY_ROWS + 2)[ids] == "exp_20261028_d6cbe3"


def test_labelled_history_is_still_kept_out_of_matching(sheet):
    """The reason this needed care.

    Matching may add a transfer to a row that is waiting for one. Every row
    kept by hand is closed, and if labelling them made them look like ours, a
    new transfer could attach itself to January's rent.
    """
    workbook, _ = sheet
    workbook.label_history()
    workbook._append_expense(an_expense())

    offered = workbook._read_expenses()

    assert [row.expense_id for row in offered] == ["exp_20261028_d6cbe3"]
    assert len(workbook.read_all_expenses()) == HISTORY_ROWS + 1, "but the audit sees them all"
