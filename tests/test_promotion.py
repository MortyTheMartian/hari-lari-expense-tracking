"""Promotion copies the bot's rows into the real books, and only when it is safe.

What matters here is the guards rather than the copying: headers checked,
collisions refused, the target backed up before anything is written, nothing
written without --apply, and a refusal that leaves both sheets as they were.
"""

import json
from typing import Any

import gspread
import pytest

from hari_lari_expense_tracking import cli
from hari_lari_expense_tracking.categories import Category1, Category2
from hari_lari_expense_tracking.promotion import (
    PromotionRefused,
    apply_promotion,
    plan_promotion,
)
from hari_lari_expense_tracking.sheets import (
    EXPENSE_COLUMNS,
    EXPENSES_TAB,
    MESSAGE_LOG_COLUMNS,
    MESSAGE_LOG_TAB,
    SheetsWorkbook,
)

GROUP = "-1002223334445"


def _cell(reference: str) -> tuple[int, int]:
    letters = "".join(character for character in reference if character.isalpha())
    column = 0
    for character in letters:
        column = column * 26 + (ord(character.upper()) - ord("A") + 1)
    return int("".join(character for character in reference if character.isdigit())), column


class FakeTab:
    """A worksheet with a grid size, so writing past its last row fails as it does."""

    def __init__(self, title: str, rows: list[list[Any]], row_count: int | None = None) -> None:
        self.title = title
        self.rows = rows
        self.row_count = row_count if row_count is not None else len(rows)
        self.writes: list[tuple[str, str]] = []
        self.before_write = lambda: None

    def get_all_values(self, **_: Any) -> list[list[Any]]:
        return [list(row) for row in self.rows]

    def row_values(self, row: int) -> list[Any]:
        return list(self.rows[row - 1]) if row <= len(self.rows) else []

    def add_rows(self, count: int) -> None:
        self.row_count += count

    def update(self, range_name: str, values: list[list[Any]], value_input_option: str) -> None:
        self.before_write()
        start, end = range_name.split(":")
        top, left = _cell(start)
        bottom, right = _cell(end)
        if bottom > self.row_count:
            raise gspread.exceptions.GSpreadException(f"{range_name} exceeds grid limits")
        self.writes.append((range_name, value_input_option))
        for down, row_values in enumerate(values):
            while len(self.rows) < top + down:
                self.rows.append([])
            cells = self.rows[top + down - 1]
            while len(cells) < right:
                cells.append("")
            for across, value in enumerate(row_values[: right - left + 1]):
                cells[left - 1 + across] = value


class FakeSpreadsheet:
    def __init__(self, title: str, *tabs: FakeTab) -> None:
        self.title = title
        self.tabs = {tab.title: tab for tab in tabs}

    def worksheet(self, title: str) -> FakeTab:
        if title not in self.tabs:
            raise gspread.exceptions.WorksheetNotFound(title)
        return self.tabs[title]

    def worksheets(self) -> list[FakeTab]:
        return list(self.tabs.values())


def an_expense_row(
    expense_id: str, when: str = "2026-10-28", amount: str = "2910", recipient: str = "UD. CIPTA"
) -> list[str]:
    row = [""] * len(EXPENSE_COLUMNS)
    row[EXPENSE_COLUMNS.index("Expense ID")] = expense_id
    row[EXPENSE_COLUMNS.index("Expense Date")] = when
    row[EXPENSE_COLUMNS.index("Expense Category1")] = Category1.CONSTRUCTION.value
    row[EXPENSE_COLUMNS.index("Expense Category2")] = Category2.CONSTRUCTION_MATERIALS.value
    row[EXPENSE_COLUMNS.index("Expense Documentation")] = "building materials"
    row[EXPENSE_COLUMNS.index("Recipient")] = recipient
    row[EXPENSE_COLUMNS.index("Expense Amount (in k IDR)")] = amount
    row[EXPENSE_COLUMNS.index("Bill/Screenshot was sent")] = "TRUE"
    return row


def a_history_row(number: int, when: str = "2026-01-18") -> list[str]:
    row = [""] * len(EXPENSE_COLUMNS)
    row[EXPENSE_COLUMNS.index("Expense ID")] = f"hist_{when.replace('-', '')}_{number:04d}"
    row[EXPENSE_COLUMNS.index("Expense Date")] = when
    row[EXPENSE_COLUMNS.index("Expense Category1")] = Category1.RENT.value
    row[EXPENSE_COLUMNS.index("Expense Category2")] = Category2.LEASE.value
    row[EXPENSE_COLUMNS.index("Recipient")] = f"Landlord {number}"
    row[EXPENSE_COLUMNS.index("Expense Amount (in k IDR)")] = "10,000"
    return row


def a_log_row(message_id: int, expense_id: str = "", chat: str = GROUP) -> list[Any]:
    row: list[Any] = [""] * len(MESSAGE_LOG_COLUMNS)
    row[MESSAGE_LOG_COLUMNS.index("received_at")] = f"2026-11-05T07:46:{message_id:02d}+00:00"
    row[MESSAGE_LOG_COLUMNS.index("chat_id")] = int(chat)
    row[MESSAGE_LOG_COLUMNS.index("message_id")] = message_id
    row[MESSAGE_LOG_COLUMNS.index("action")] = "filed"
    row[MESSAGE_LOG_COLUMNS.index("expense_id")] = expense_id
    row[MESSAGE_LOG_COLUMNS.index("cost_usd")] = 0.00026964
    row[MESSAGE_LOG_COLUMNS.index("file_id")] = f"AgAC-{message_id}"
    return row


HISTORY = [a_history_row(number) for number in range(1, 4)]
OURS = [
    an_expense_row("exp_20261028_d6cbe3"),
    an_expense_row("exp_20261029_413d19", "2026-10-29", "534"),
    an_expense_row("exp_20261110_c01a71", "2026-11-10", "3500"),
]


def staging() -> SheetsWorkbook:
    return SheetsWorkbook(
        FakeSpreadsheet(
            "Hari Lari Expenses (staging)",
            FakeTab(EXPENSES_TAB, [list(EXPENSE_COLUMNS), *map(list, HISTORY + OURS)]),
            FakeTab(
                MESSAGE_LOG_TAB,
                [
                    list(MESSAGE_LOG_COLUMNS),
                    a_log_row(74, "exp_20261028_d6cbe3"),
                    a_log_row(75, "exp_20261028_d6cbe3"),
                    a_log_row(76, "exp_20261029_413d19"),
                    a_log_row(76),
                ],
            ),
        )
    )


def production() -> SheetsWorkbook:
    """Exactly as big as what it holds, so a write past it needs the grid grown."""
    return SheetsWorkbook(
        FakeSpreadsheet(
            "Hari Lari Expenses",
            FakeTab(EXPENSES_TAB, [list(EXPENSE_COLUMNS), *map(list, HISTORY)]),
            FakeTab(MESSAGE_LOG_TAB, [list(MESSAGE_LOG_COLUMNS)], row_count=1000),
        )
    )


def _tabs(workbook: SheetsWorkbook) -> tuple[FakeTab, FakeTab]:
    return workbook.tab(EXPENSES_TAB), workbook.tab(MESSAGE_LOG_TAB)


def _nothing_written(*workbooks: SheetsWorkbook) -> bool:
    return all(not tab.writes for workbook in workbooks for tab in _tabs(workbook))


def test_a_dry_run_says_what_it_would_copy_and_writes_nothing():
    source, target = staging(), production()

    promotion = plan_promotion(source, target)

    assert [e.expense_id for e in promotion.expenses] == [row[0] for row in OURS]
    assert promotion.expense_start == len(HISTORY) + 2, "after the last row holding anything"
    assert promotion.log_start == 2
    assert len(promotion.log_values) == 4
    assert promotion.messages == 3, "two log rows about message 76 are one message"
    assert promotion.left_behind == len(HISTORY), "staging's copy of the history stays there"
    assert _nothing_written(source, target)


def test_only_the_bots_rows_are_appended_and_the_history_is_untouched(tmp_path):
    source, target = staging(), production()
    expenses, _ = _tabs(target)

    apply_promotion(target, plan_promotion(source, target), tmp_path)

    assert expenses.rows[1 : 1 + len(HISTORY)] == HISTORY
    assert expenses.rows[1 + len(HISTORY) :] == OURS, "unchanged, ids included"
    assert expenses.writes == [("A5:O7", "USER_ENTERED")], "entered as the bot enters them"
    assert expenses.row_count >= 7, "the grid was grown to take them"


def test_every_log_row_is_copied_with_its_numbers_still_numbers(tmp_path):
    source, target = staging(), production()
    _, log = _tabs(target)

    apply_promotion(target, plan_promotion(source, target), tmp_path)

    assert log.rows[1:] == source.tab(MESSAGE_LOG_TAB).rows[1:]
    assert log.writes[0][1] == "RAW", "not re-parsed, so a body like +62... stays text"
    assert isinstance(log.rows[1][MESSAGE_LOG_COLUMNS.index("message_id")], int)


def test_the_target_is_backed_up_before_anything_is_written(tmp_path):
    source, target = staging(), production()
    expenses, _ = _tabs(target)
    before = expenses.get_all_values()
    seen: list[dict] = []
    expenses.before_write = lambda: seen.extend(
        json.loads(path.read_text()) for path in (tmp_path / "backups").glob("*.json")
    )

    promoted = apply_promotion(target, plan_promotion(source, target), tmp_path / "backups")

    assert seen, "the backup was on disk when the first write arrived"
    assert seen[0][EXPENSES_TAB] == before
    assert seen[0][MESSAGE_LOG_TAB] == [MESSAGE_LOG_COLUMNS]
    assert promoted.backup_path.parent == tmp_path / "backups"


@pytest.mark.parametrize(
    "change",
    [
        lambda headers: headers.__setitem__(headers.index("Comment"), "Notes"),
        lambda headers: headers.reverse(),
        lambda headers: headers.append("Checked by"),
    ],
    ids=["renamed", "reordered", "added"],
)
def test_expense_headers_that_differ_are_refused(change):
    source, target = staging(), production()
    change(target.tab(EXPENSES_TAB).rows[0])

    with pytest.raises(PromotionRefused, match="headers differ"):
        plan_promotion(source, target)


def test_a_target_without_a_message_log_is_sent_to_init_sheet():
    source = staging()
    target = SheetsWorkbook(
        FakeSpreadsheet("books", FakeTab(EXPENSES_TAB, [list(EXPENSE_COLUMNS), *HISTORY]))
    )

    with pytest.raises(PromotionRefused, match="no MessageLog tab.*init-sheet"):
        plan_promotion(source, target)


def test_a_message_log_with_old_headers_is_refused():
    source, target = staging(), production()
    target.tab(MESSAGE_LOG_TAB).rows[0] = MESSAGE_LOG_COLUMNS[:-3]

    with pytest.raises(PromotionRefused, match="init-sheet"):
        plan_promotion(source, target)


def test_an_id_already_in_the_target_is_refused():
    source, target = staging(), production()
    target.tab(EXPENSES_TAB).rows.append(an_expense_row("exp_20261029_413d19"))

    with pytest.raises(PromotionRefused, match="already in the target: exp_20261029_413d19"):
        plan_promotion(source, target)


def test_promoting_a_second_time_is_refused(tmp_path):
    source, target = staging(), production()
    apply_promotion(target, plan_promotion(source, target), tmp_path)

    with pytest.raises(PromotionRefused, match="3 ids are already in the target"):
        plan_promotion(source, target)


def test_an_id_twice_in_the_source_is_refused():
    source, target = staging(), production()
    source.tab(EXPENSES_TAB).rows.append(an_expense_row("exp_20261028_d6cbe3"))

    with pytest.raises(PromotionRefused, match="more than once: exp_20261028_d6cbe3"):
        plan_promotion(source, target)


def test_a_message_already_in_the_targets_log_is_refused():
    source, target = staging(), production()
    target.tab(MESSAGE_LOG_TAB).rows.append(a_log_row(75))

    with pytest.raises(PromotionRefused, match=f"already in the target's MessageLog: {GROUP}/75"):
        plan_promotion(source, target)


def test_a_row_that_cannot_be_read_is_refused_rather_than_left_out():
    """`_read_expenses` skips such a row with a warning; here it would vanish."""
    source, target = staging(), production()
    broken = an_expense_row("exp_20261031_8966b8")
    broken[EXPENSE_COLUMNS.index("Expense Category1")] = "Miscellaneous stuff"
    source.tab(EXPENSES_TAB).rows.append(broken)

    with pytest.raises(PromotionRefused, match="row 8 \\(exp_20261031_8966b8\\)"):
        plan_promotion(source, target)


def test_a_target_that_grew_after_it_was_read_is_not_written_over(tmp_path):
    source, target = staging(), production()
    promotion = plan_promotion(source, target)
    expenses, log = _tabs(target)
    expenses.rows.append(a_history_row(4, "2026-10-20"))

    with pytest.raises(PromotionRefused, match="has changed since it was read"):
        apply_promotion(target, promotion, tmp_path)

    assert expenses.rows[-1] == a_history_row(4, "2026-10-20"), "the new row survives"
    assert not expenses.writes and not log.writes


def test_rows_by_hand_in_the_promoted_window_are_reported():
    """The backfill assumes nobody kept books for these days; say so if someone did."""
    source, target = staging(), production()
    target.tab(EXPENSES_TAB).rows.append(a_history_row(1, "2026-10-30"))
    target.tab(EXPENSES_TAB).rows.append(a_history_row(1, "2026-10-27"))

    promotion = plan_promotion(source, target)

    assert [(row, identifier) for row, identifier, *_ in promotion.overlapping] == [
        (5, "hist_20261030_0001")
    ]


@pytest.fixture
def command_line(monkeypatch, tmp_path):
    """`main` builds its own settings, so give it some that reach nothing real."""
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:TEST")
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setattr(cli, "service_account_email", lambda settings: "bot@example.iam")
    cli.get_settings.cache_clear()
    yield
    cli.get_settings.cache_clear()


def test_the_command_refuses_one_sheet_as_both_ends(command_line, capsys):
    assert cli.main(["promote", "--source", "abc", "--target", "abc"]) == 1
    assert "same spreadsheet" in capsys.readouterr().out


def test_the_command_writes_only_with_apply(command_line, monkeypatch, tmp_path, capsys):
    sheets = {"staging-id": staging(), "prod-id": production()}
    monkeypatch.setattr(
        cli.SheetsWorkbook, "open", classmethod(lambda cls, settings, sheet_id: sheets[sheet_id])
    )
    arguments = ["promote", "--source", "staging-id", "--target", "prod-id"]

    assert cli.main(arguments) == 0
    assert _nothing_written(*sheets.values())
    out = capsys.readouterr().out
    assert "Nothing was written" in out
    assert "exp_20261029_413d19  2026-10-29" in out, "each row listed with its date"

    assert cli.main([*arguments, "--apply"]) == 0

    out = capsys.readouterr().out
    assert "ids read back and matching" in out
    assert list((tmp_path / "backups").glob("hari-lari-expenses-before-promote-*.json"))
    assert sheets["prod-id"].tab(EXPENSES_TAB).rows[1 + len(HISTORY) :] == OURS
