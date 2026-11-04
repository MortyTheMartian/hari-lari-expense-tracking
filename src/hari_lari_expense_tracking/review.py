"""The spreadsheet cleaning, as a file to skim and an optional write.

Nothing is changed in the spreadsheet until the values currently in it have
been written to disk, so every edit can be undone from a file rather than from
memory. The workbook produced alongside it marks each changed cell, which is
what makes 111 corrections checkable in a couple of minutes instead of row by
row.
"""

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import gspread
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .cleanup import CleanedRow, clean_all, recognised

# Yellow for a cell that changed, so the eye lands on them while scrolling.
CHANGED_FILL = PatternFill("solid", start_color="FFF2CC")
# Red for a pair that is still not one the schema accepts, which means the
# mapping has a gap rather than the sheet having a typo.
UNRESOLVED_FILL = PatternFill("solid", start_color="F8CBAD")
HEADER_FONT = Font(bold=True)


@dataclass(frozen=True)
class CleaningReport:
    rows: list[CleanedRow]
    backup_path: Path
    workbook_path: Path

    @property
    def changed(self) -> list[CleanedRow]:
        return [row for row in self.rows if row.was_changed]

    @property
    def unresolved(self) -> list[CleanedRow]:
        """Rows the mapping could not bring into the vocabulary."""
        return [row for row in self.rows if _still_unrecognised(row)]

    @property
    def cells_changed(self) -> int:
        return sum(len(row.changes) for row in self.rows)


def back_up(headers: list[str], rows: list[list[str]], directory: Path) -> Path:
    """Every value as it stands, so any edit can be undone from a file."""
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    path = directory / f"expenses_before_cleaning_{stamp}.json"
    path.write_text(
        json.dumps({"headers": headers, "rows": rows}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    return path


def write_workbook(headers: list[str], rows: list[CleanedRow], path: Path) -> Path:
    """The cleaned sheet with every change marked, plus a page of just those.

    Two sheets because the two questions are different: "does this all look
    right" is answered by scrolling the full sheet, and "what exactly did you
    change" by a list with the old value beside the new one.
    """
    book = Workbook()
    _write_full_sheet(book.active, headers, rows)
    _write_changes_sheet(book.create_sheet("Changes"), rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    book.save(path)
    return path


def _write_full_sheet(sheet, headers: list[str], rows: list[CleanedRow]) -> None:
    sheet.title = "Cleaned"
    sheet.append(["Row", "Changed", *headers])
    for cell in sheet[1]:
        cell.font = HEADER_FONT

    for row in rows:
        changed_columns = {change.column for change in row.changes}
        sheet.append(
            [
                row.row_number,
                "yes" if row.was_changed else "",
                *(row.values.get(header, "") for header in headers),
            ]
        )
        written = sheet[sheet.max_row]
        if row.was_changed:
            written[1].fill = CHANGED_FILL
        for offset, header in enumerate(headers, start=2):
            if header in changed_columns:
                written[offset].fill = CHANGED_FILL
        if _still_unrecognised(row):
            written[2 + headers.index("Expense Category2")].fill = UNRESOLVED_FILL

    _fit_columns(sheet)
    sheet.freeze_panes = "C2"


def _still_unrecognised(row: CleanedRow) -> bool:
    """A categorised row the mapping could not bring into the vocabulary."""
    category_1 = row.values.get("Expense Category1", "")
    category_2 = row.values.get("Expense Category2", "")
    if not (category_1 or category_2):
        return False
    return not recognised(category_1, category_2)


def _write_changes_sheet(sheet, rows: list[CleanedRow]) -> None:
    sheet.append(["Row", "Column", "Was", "Now"])
    for cell in sheet[1]:
        cell.font = HEADER_FONT
    for row in rows:
        for change in row.changes:
            sheet.append([row.row_number, change.column, change.was, change.now])
    _fit_columns(sheet)
    sheet.freeze_panes = "A2"


def _fit_columns(sheet) -> None:
    for index, column in enumerate(sheet.columns, start=1):
        longest = max((len(str(cell.value or "")) for cell in column), default=0)
        sheet.column_dimensions[get_column_letter(index)].width = min(max(longest + 2, 8), 46)
    for cell in sheet[1]:
        cell.alignment = Alignment(vertical="top")


def apply_to_sheet(worksheet: gspread.Worksheet, headers: list[str], rows: list[CleanedRow]) -> int:
    """Write back only the cells that changed, in one batch."""
    updates = []
    for row in rows:
        for change in row.changes:
            column = headers.index(change.column) + 1
            updates.append(
                {
                    "range": gspread.utils.rowcol_to_a1(row.row_number, column),
                    "values": [[change.now]],
                }
            )
    if updates:
        worksheet.batch_update(updates, value_input_option="USER_ENTERED")
    return len(updates)


def clean_spreadsheet(
    worksheet: gspread.Worksheet, data_dir: Path, *, apply: bool
) -> tuple[CleaningReport, int]:
    """Read, back up, clean, write the workbook, and optionally write back."""
    values = worksheet.get_all_values()
    headers = [header.strip() for header in values[0]]
    raw = values[1:]

    backup_path = back_up(headers, raw, data_dir / "backups")
    rows = clean_all(headers, raw)
    workbook_path = write_workbook(headers, rows, data_dir / "review" / "expenses_cleaned.xlsx")
    report = CleaningReport(rows=rows, backup_path=backup_path, workbook_path=workbook_path)

    written = apply_to_sheet(worksheet, headers, rows) if apply else 0
    return report, written
