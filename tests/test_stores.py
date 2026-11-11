"""Which store a run writes to.

Getting this wrong is not recoverable in the usual sense: a row appears in the
real spreadsheet, in front of whoever is looking at it.
"""

import pytest

from hari_lari_expense_tracking.config import Settings
from hari_lari_expense_tracking.sheets import (
    JsonlExpenseStore,
    JsonlMessageLog,
    SheetsWorkbook,
    SheetUnavailable,
    build_stores,
)


def test_the_suite_cannot_see_the_developers_own_config():
    """A bare Settings() must not inherit the real sheet, key or token.

    It did, which is how a test ended up querying live expense data.
    """
    bare = Settings(telegram_bot_token="123:TEST")

    assert not bare.google_sheet_id
    assert not bare.openai_api_key
    assert not bare.has_sheet
    assert bare.telegram_group_chat_id is None


def test_local_stays_off_the_spreadsheet_even_when_it_is_configured(settings, tmp_path):
    """The point of --local: fully configured, deliberately not used."""
    settings.google_sheet_id = "a-real-sheet"
    settings.google_service_account_file = tmp_path / "key.json"
    settings.google_service_account_file.write_text("{}")
    assert settings.has_sheet, "the test is meaningless unless the sheet is reachable"

    message_log, expenses = build_stores(settings, local=True)

    assert isinstance(message_log, JsonlMessageLog)
    assert isinstance(expenses, JsonlExpenseStore)


def test_without_credentials_it_falls_back_rather_than_failing(settings):
    """Half-finished Google setup must not block testing the Telegram side."""
    settings.google_sheet_id = "a-real-sheet"
    settings.google_service_account_file = settings.data_dir / "absent.json"

    message_log, expenses = build_stores(settings)

    assert isinstance(message_log, JsonlMessageLog)
    assert isinstance(expenses, JsonlExpenseStore)


def test_strict_refuses_to_fall_back_when_the_key_is_missing(settings):
    """In production a bot on ephemeral files looks healthy and loses every row."""
    settings.google_sheet_id = "a-real-sheet"
    settings.google_service_account_file = settings.data_dir / "absent.json"

    with pytest.raises(SheetUnavailable, match="absent.json"):
        build_stores(settings, strict=True)


def test_strict_refuses_when_no_sheet_is_configured(settings):
    settings.google_sheet_id = ""

    with pytest.raises(SheetUnavailable, match="GOOGLE_SHEET_ID"):
        build_stores(settings, strict=True)


def test_strict_refuses_when_the_sheet_cannot_be_opened(settings, monkeypatch):
    settings.google_sheet_id = "a-real-sheet"
    settings.google_service_account_json = "{}"

    def unreachable(_settings):
        raise ConnectionError("no route to sheets.googleapis.com")

    monkeypatch.setattr(SheetsWorkbook, "open", staticmethod(unreachable))

    with pytest.raises(SheetUnavailable, match="a-real-sheet.*ConnectionError"):
        build_stores(settings, strict=True)


def test_strict_and_local_contradict_each_other(settings):
    with pytest.raises(ValueError):
        build_stores(settings, local=True, strict=True)


def test_the_warning_names_the_missing_piece(settings, caplog):
    """'no spreadsheet configured' sent me looking in the wrong place once."""
    settings.google_sheet_id = "a-real-sheet"
    settings.google_service_account_file = settings.data_dir / "absent.json"

    build_stores(settings)

    assert "absent.json" in caplog.text

    caplog.clear()
    settings.google_sheet_id = ""
    build_stores(settings)
    assert "GOOGLE_SHEET_ID" in caplog.text
