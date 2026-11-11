"""Sheets saying it is busy must cost a pause, not a lost receipt.

Each message reads the sheet six to eight times against a quota of 60 a minute,
so a burst reaches the limit in ordinary use.
"""

import json

import gspread
import pytest
import requests

from hari_lari_expense_tracking import sheets
from hari_lari_expense_tracking.sheets import RetryingHTTPClient


def _response(status: int, headers: dict[str, str] | None = None) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response.headers.update(headers or {})
    body = {"error": {"code": status, "message": f"http {status}", "status": "X"}}
    response._content = json.dumps(body).encode()
    return response


class ScriptedSession:
    """Answers with each status in turn, and counts the calls."""

    def __init__(self, *statuses: int, headers: dict[str, str] | None = None) -> None:
        self._statuses = list(statuses)
        self._headers = headers
        self.calls = 0

    def request(self, **_: object) -> requests.Response:
        status = self._statuses[min(self.calls, len(self._statuses) - 1)]
        self.calls += 1
        return _response(status, self._headers if status != 200 else None)


@pytest.fixture
def naps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Record the waits instead of sitting through them."""
    slept: list[float] = []
    monkeypatch.setattr(sheets.time, "sleep", slept.append)
    return slept


def _client(session: ScriptedSession) -> RetryingHTTPClient:
    return RetryingHTTPClient(None, session=session)  # type: ignore[arg-type]


def test_a_request_that_succeeds_is_made_once(naps):
    session = ScriptedSession(200)

    _client(session).request("get", "https://example.test")

    assert session.calls == 1
    assert naps == []


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
def test_a_busy_or_failing_sheet_is_tried_again_until_it_answers(status, naps):
    session = ScriptedSession(status, status, 200)

    response = _client(session).request("get", "https://example.test")

    assert response.ok
    assert session.calls == 3
    assert len(naps) == 2


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_an_error_that_waiting_cannot_mend_is_raised_at_once(status, naps):
    session = ScriptedSession(status, 200)

    with pytest.raises(gspread.exceptions.APIError) as raised:
        _client(session).request("get", "https://example.test")

    assert raised.value.code == status
    assert session.calls == 1
    assert naps == []


def test_it_gives_up_and_raises_the_last_error(naps):
    session = ScriptedSession(429)

    with pytest.raises(gspread.exceptions.APIError) as raised:
        _client(session).request("get", "https://example.test")

    assert raised.value.code == 429
    assert session.calls == RetryingHTTPClient.ATTEMPTS
    assert len(naps) == RetryingHTTPClient.ATTEMPTS - 1


def test_the_waits_grow_but_never_pass_the_cap(naps):
    session = ScriptedSession(503)

    with pytest.raises(gspread.exceptions.APIError):
        _client(session).request("get", "https://example.test")

    assert naps == sorted(naps)
    assert all(0 < nap <= RetryingHTTPClient.MAX_DELAY for nap in naps)
    # Bounded in total, because the pipeline lock is held while this waits.
    assert sum(naps) < 90


def test_the_servers_own_retry_after_is_obeyed_up_to_the_cap(naps):
    session = ScriptedSession(429, 200, headers={"Retry-After": "7"})

    _client(session).request("get", "https://example.test")

    assert naps == [7.0]


def test_an_absurd_retry_after_is_capped(naps):
    session = ScriptedSession(429, 200, headers={"Retry-After": "3600"})

    _client(session).request("get", "https://example.test")

    assert naps == [RetryingHTTPClient.MAX_DELAY]


def test_the_workbook_connects_through_the_retrying_client(monkeypatch):
    """Everything goes through `SheetsWorkbook.open`, so this is what matters."""
    seen = {}

    class Client:
        def open_by_key(self, key):
            return key

    def authorize(credentials, http_client):
        seen["http_client"] = http_client
        return Client()

    monkeypatch.setattr(sheets, "_credentials", lambda settings: None)
    monkeypatch.setattr(sheets.gspread, "authorize", authorize)

    from hari_lari_expense_tracking.config import Settings

    sheets.SheetsWorkbook.open(Settings(telegram_bot_token="123:TEST", google_sheet_id="abc"))

    assert seen["http_client"] is RetryingHTTPClient
