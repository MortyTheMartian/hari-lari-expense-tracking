"""Moving the bot's rows from one spreadsheet into another.

The backfill was filed into a staging copy and checked there, so those rows
are the deliverable rather than a test. Promotion appends them to the real
books unchanged, ids included, together with every MessageLog row: that tab is
what carries dedupe, open questions, the stored readings that make a later
correction free, and the Telegram file ids, so books without it would file a
resent receipt twice and could not act on an answer to an old question.

Everything is checked before anything is written, and a refusal writes
nothing. The target is read once, backed up to disk from that reading, and
checked again just before each write, because the rows go after the last one
holding anything and a row added in between would be written over.
"""

import json
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import gspread
from gspread.utils import ValueRenderOption

from .schema import ExpenseRecord, is_ours
from .sheets import (
    EXPENSE_COLUMNS,
    EXPENSES_TAB,
    MESSAGE_LOG_COLUMNS,
    MESSAGE_LOG_TAB,
    SheetsWorkbook,
    _as_date,
)

_CHAT = MESSAGE_LOG_COLUMNS.index("chat_id")
_MESSAGE = MESSAGE_LOG_COLUMNS.index("message_id")
_RECEIVED = MESSAGE_LOG_COLUMNS.index("received_at")


class PromotionRefused(ValueError):
    """Something about the two sheets makes copying unsafe. Nothing was written."""


@dataclass(frozen=True)
class Promotion:
    """What would be copied, where it would land, and what the target held."""

    headers: list[str]
    expenses: list[ExpenseRecord]
    expense_values: list[list[str]]
    log_values: list[list[Any]]
    expense_start: int
    log_start: int
    left_behind: int
    # Rows already in the target dated within the promoted range. The premise
    # of the backfill is that there are none; any that exist may be the same
    # spending entered by hand, so they are shown rather than refused.
    overlapping: list[tuple[int, str, date, str, str]]
    target_expense_values: list[list[str]]
    target_log_values: list[list[Any]]

    @property
    def first_date(self) -> date | None:
        return min((e.expense_date for e in self.expenses if e.expense_date), default=None)

    @property
    def last_date(self) -> date | None:
        return max((e.expense_date for e in self.expenses if e.expense_date), default=None)

    @property
    def messages(self) -> int:
        return len({(str(row[_CHAT]), str(row[_MESSAGE])) for row in self.log_values})

    @property
    def latest_received(self) -> str:
        return max((str(row[_RECEIVED]) for row in self.log_values), default="")


@dataclass(frozen=True)
class Promoted:
    backup_path: Path
    expense_rows: tuple[int, int] | None
    log_rows: tuple[int, int] | None


def _filled(rows: list[list[Any]]) -> list[list[Any]]:
    return [row for row in rows if any(str(value).strip() for value in row)]


def _fit(row: list[Any], width: int) -> list[Any]:
    """A row as wide as the headers: the API leaves off trailing blanks."""
    return (list(row) + [""] * width)[:width]


def _trimmed(headers: list[str]) -> list[str]:
    while headers and not headers[-1]:
        headers = headers[:-1]
    return headers


def _tabs(workbook: SheetsWorkbook, role: str) -> None:
    titles = {worksheet.title for worksheet in workbook.spreadsheet.worksheets()}
    for title in (EXPENSES_TAB, MESSAGE_LOG_TAB):
        if title not in titles:
            hint = " Run `expense-bot init-sheet` against it first." if role == "target" else ""
            raise PromotionRefused(f"the {role} has no {title} tab.{hint}")


def _expense_headers(source: SheetsWorkbook, target: SheetsWorkbook) -> list[str]:
    """The same columns in the same order, or no copying.

    Stricter than writing by header name needs to be, on purpose: a column the
    two sheets disagree about is a question about the books, and answering it
    by dropping or rearranging cells is not this command's to decide.
    """
    theirs = _trimmed(source._expense_headers())
    ours = _trimmed(target._expense_headers())
    if theirs != ours:
        only_source = [header for header in theirs if header not in ours]
        only_target = [header for header in ours if header not in theirs]
        detail = []
        if only_source:
            detail.append(f"only the source has {', '.join(only_source)}")
        if only_target:
            detail.append(f"only the target has {', '.join(only_target)}")
        if not detail:
            detail.append("the same columns stand in a different order")
        raise PromotionRefused(f"{EXPENSES_TAB} headers differ: {'; '.join(detail)}")
    missing = [header for header in EXPENSE_COLUMNS if header not in ours]
    if missing:
        raise PromotionRefused(f"{EXPENSES_TAB} has no column headed {', '.join(missing)}")
    return ours


def _log_headers(workbook: SheetsWorkbook, role: str) -> None:
    found = workbook.tab(MESSAGE_LOG_TAB).row_values(1)
    if found != MESSAGE_LOG_COLUMNS:
        raise PromotionRefused(
            f"the {role}'s {MESSAGE_LOG_TAB} headers are not the current ones. "
            f"Run `expense-bot init-sheet` against it first."
        )


def plan_promotion(source: SheetsWorkbook, target: SheetsWorkbook) -> Promotion:
    """Read both sheets and say what would be copied, or refuse."""
    _tabs(source, "source")
    _tabs(target, "target")
    headers = _expense_headers(source, target)
    _log_headers(source, "source")
    _log_headers(target, "target")
    width = len(headers)
    id_column = headers.index("Expense ID")
    date_column = headers.index("Expense Date")

    # Displayed text, re-entered as a person would type it, which is how the
    # bot writes these rows in the first place.
    source_rows = source.tab(EXPENSES_TAB).get_all_values()[1:]
    expenses: list[ExpenseRecord] = []
    expense_values: list[list[str]] = []
    unreadable: list[str] = []
    left_behind = 0
    for number, values in enumerate(source_rows, start=2):
        values = _fit(values, width)
        identifier = str(values[id_column]).strip()
        if not is_ours(identifier):
            if any(str(value).strip() for value in values):
                left_behind += 1
            continue
        try:
            row = dict(zip(headers, values, strict=True))
            expenses.append(source._to_record(row, number, identifier))
        except Exception as error:  # noqa: BLE001 - every bad row is named, then refused
            unreadable.append(f"row {number} ({identifier}): {error}")
            continue
        expense_values.append(values)
    if unreadable:
        raise PromotionRefused(
            f"{len(unreadable)} of the source's rows cannot be read as expenses, "
            "and copying them would put rows in the books the bot cannot read back:\n  "
            + "\n  ".join(unreadable)
        )

    repeated = [key for key, count in Counter(e.expense_id for e in expenses).items() if count > 1]
    if repeated:
        raise PromotionRefused(f"the source holds these ids more than once: {', '.join(repeated)}")

    target_expense_values = target.tab(EXPENSES_TAB).get_all_values()
    on_file = {str(_fit(row, width)[id_column]).strip() for row in target_expense_values[1:]}
    taken = [e.expense_id for e in expenses if e.expense_id in on_file]
    if taken:
        raise PromotionRefused(
            f"{len(taken)} ids are already in the target: {', '.join(taken[:10])}"
            + (" ..." if len(taken) > 10 else "")
        )

    # Unformatted, so a number the bot wrote as a number is copied as one.
    log_values = [
        _fit(row, len(MESSAGE_LOG_COLUMNS))
        for row in _filled(
            source.tab(MESSAGE_LOG_TAB).get_all_values(
                value_render_option=ValueRenderOption.unformatted
            )[1:]
        )
    ]
    target_log_values = target.tab(MESSAGE_LOG_TAB).get_all_values(
        value_render_option=ValueRenderOption.unformatted
    )
    logged = {
        (str(row[_CHAT]), str(row[_MESSAGE]))
        for row in (_fit(row, len(MESSAGE_LOG_COLUMNS)) for row in target_log_values[1:])
    }
    twice = sorted(
        {(str(row[_CHAT]), str(row[_MESSAGE])) for row in log_values} & logged,
        key=lambda pair: pair[1],
    )
    if twice:
        shown = ", ".join(f"{chat}/{message}" for chat, message in twice[:10])
        raise PromotionRefused(
            f"{len(twice)} messages are already in the target's {MESSAGE_LOG_TAB}: {shown}"
            + (" ..." if len(twice) > 10 else "")
        )

    overlapping = []
    first = min((e.expense_date for e in expenses if e.expense_date), default=None)
    if first is not None:
        for number, values in enumerate(target_expense_values[1:], start=2):
            values = _fit(values, width)
            when = _as_date(values[date_column])
            if when is not None and when >= first:
                overlapping.append(
                    (
                        number,
                        values[id_column].strip(),
                        when,
                        values[headers.index("Expense Amount (in k IDR)")],
                        values[headers.index("Recipient")],
                    )
                )

    return Promotion(
        headers=headers,
        expenses=expenses,
        expense_values=expense_values,
        log_values=log_values,
        expense_start=len(target_expense_values) + 1,
        log_start=len(target_log_values) + 1,
        left_behind=left_behind,
        overlapping=overlapping,
        target_expense_values=target_expense_values,
        target_log_values=target_log_values,
    )


def back_up(promotion: Promotion, directory: Path, label: str) -> Path:
    """The target as the plan read it, in the shape of the staging snapshots."""
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    path = directory / f"{label}-before-promote-{stamp}.json"
    path.write_text(
        json.dumps(
            {
                EXPENSES_TAB: promotion.target_expense_values,
                MESSAGE_LOG_TAB: promotion.target_log_values,
            },
            ensure_ascii=False,
            indent=1,
            default=str,
        ),
        encoding="utf-8",
    )
    return path


def _write_block(
    tab: gspread.Worksheet,
    start: int,
    rows: list[list[Any]],
    expected_length: int,
    value_input_option: str,
) -> tuple[int, int] | None:
    if not rows:
        return None
    now = len(tab.get_all_values())
    if now != expected_length:
        raise PromotionRefused(
            f"{tab.title} has changed since it was read ({expected_length} rows then, "
            f"{now} now), so row {start} may no longer be free"
        )
    end = start + len(rows) - 1
    if tab.row_count < end:
        tab.add_rows(end - tab.row_count)
    last = gspread.utils.rowcol_to_a1(1, len(rows[0])).rstrip("1")
    tab.update(
        range_name=f"A{start}:{last}{end}", values=rows, value_input_option=value_input_option
    )
    return start, end


def apply_promotion(
    target: SheetsWorkbook, promotion: Promotion, backup_dir: Path, label: str = "target"
) -> Promoted:
    """Back the target up, append both blocks, then read the ids back.

    The expenses go first. If the log then fails to write, the books hold the
    rows without the record of the messages behind them; that is only harmful
    once the bot writes to this sheet, and the backup says what to restore.
    """
    backup_path = back_up(promotion, backup_dir, label)
    expense_rows = _write_block(
        target.tab(EXPENSES_TAB),
        promotion.expense_start,
        promotion.expense_values,
        len(promotion.target_expense_values),
        "USER_ENTERED",
    )
    try:
        log_rows = _write_block(
            target.tab(MESSAGE_LOG_TAB),
            promotion.log_start,
            promotion.log_values,
            len(promotion.target_log_values),
            "RAW",
        )
    except Exception as error:
        raise PromotionRefused(
            f"the expenses were written to rows {expense_rows} but the "
            f"{MESSAGE_LOG_TAB} was not ({error}). The target before any of this "
            f"is in {backup_path}."
        ) from error

    if expense_rows is not None:
        id_column = promotion.headers.index("Expense ID")
        written = target.tab(EXPENSES_TAB).get_all_values()[expense_rows[0] - 1 : expense_rows[1]]
        found = [str(_fit(row, len(promotion.headers))[id_column]).strip() for row in written]
        if found != [e.expense_id for e in promotion.expenses]:
            raise PromotionRefused(
                f"rows {expense_rows[0]} to {expense_rows[1]} of {EXPENSES_TAB} do not read "
                f"back as the ids written. The target before any of this is in {backup_path}."
            )
    return Promoted(backup_path=backup_path, expense_rows=expense_rows, log_rows=log_rows)
