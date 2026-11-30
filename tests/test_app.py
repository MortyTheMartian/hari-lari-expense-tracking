import pytest
from fastapi.testclient import TestClient

from hari_lari_expense_tracking.app import (
    PROCESS_PATH,
    PROCESS_SECRET_HEADER,
    SECRET_HEADER,
    TICK_PATH,
    TICK_SECRET_HEADER,
    WEBHOOK_PATH,
    create_app,
)
from hari_lari_expense_tracking.sheets import SheetUnavailable

from .conftest import OWNER_CHAT_ID, make_update


@pytest.fixture
def client(settings, telegram, monkeypatch):
    app = create_app(settings)
    with TestClient(app) as test_client:
        # The real client is built during startup; swap in the fake so no call
        # leaves the machine.
        app.state.telegram = telegram
        app.state.pipeline._telegram = telegram
        yield test_client


def test_it_refuses_to_serve_without_a_webhook_secret(settings):
    settings.telegram_webhook_secret = ""

    with pytest.raises(RuntimeError, match="TELEGRAM_WEBHOOK_SECRET"):
        create_app(settings)


def test_it_refuses_to_start_without_a_reachable_sheet(settings):
    """The default is production: no sheet means no start, not a quiet JSONL fallback."""
    settings.allow_local_stores = False

    with pytest.raises(SheetUnavailable, match="GOOGLE_SHEET_ID"):
        with TestClient(create_app(settings)):
            pass


@pytest.mark.parametrize("path", ["/health", "/healthz"])
def test_health_answers_for_cloud_run(client, path):
    """/health is the one Cloud Run can reach; its front end intercepts /healthz."""
    response = client.get(path)

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_a_request_without_the_secret_is_refused(client):
    response = client.post(WEBHOOK_PATH, json=make_update(with_photo=True))

    assert response.status_code == 403


def test_a_request_with_the_wrong_secret_is_refused(client, telegram):
    response = client.post(
        WEBHOOK_PATH,
        json=make_update(with_photo=True),
        headers={SECRET_HEADER: "not-the-secret"},
    )

    assert response.status_code == 403
    assert telegram.downloaded == [], "a forged call must not reach the pipeline"


def test_a_properly_signed_update_is_handled(client, settings, telegram):
    response = client.post(
        WEBHOOK_PATH,
        json=make_update(with_photo=True, caption="cement"),
        headers={SECRET_HEADER: settings.telegram_webhook_secret},
    )

    assert response.status_code == 200
    assert telegram.downloaded == ["large"]


def test_a_failure_still_answers_200_so_telegram_stops_retrying(client, settings, telegram):
    async def explode(file_id: str) -> bytes:
        raise RuntimeError("Telegram is down")

    telegram.download_photo = explode

    response = client.post(
        WEBHOOK_PATH,
        json=make_update(with_photo=True),
        headers={SECRET_HEADER: settings.telegram_webhook_secret},
    )

    assert response.status_code == 200


def test_a_failure_tells_the_owner_without_leaking_the_error_text(client, settings, telegram):
    async def explode(file_id: str) -> bytes:
        raise RuntimeError("GET https://api.telegram.org/bot123:SECRET/getFile failed")

    telegram.download_photo = explode

    client.post(
        WEBHOOK_PATH,
        json=make_update(with_photo=True),
        headers={SECRET_HEADER: settings.telegram_webhook_secret},
    )

    notices = telegram.texts_to(OWNER_CHAT_ID)
    assert len(notices) == 1
    assert "RuntimeError" in notices[0]
    assert "SECRET" not in notices[0], "error text can carry the bot token"


def test_a_failure_still_answers_200_when_the_owner_cannot_be_told(client, settings, telegram):
    async def explode(file_id: str) -> bytes:
        raise RuntimeError("Telegram is down")

    async def unreachable(chat_id, text, reply_to_message_id=None):
        raise RuntimeError("Telegram is down")

    telegram.download_photo = explode
    telegram.send_message = unreachable

    response = client.post(
        WEBHOOK_PATH,
        json=make_update(with_photo=True),
        headers={SECRET_HEADER: settings.telegram_webhook_secret},
    )

    assert response.status_code == 200


def test_a_handled_update_does_not_alarm_the_owner(client, settings, telegram):
    client.post(
        WEBHOOK_PATH,
        json=make_update(with_photo=True, caption="cement"),
        headers={SECRET_HEADER: settings.telegram_webhook_secret},
    )

    assert not any("failed" in text for text in telegram.texts_to(OWNER_CHAT_ID))


class FakeQueue:
    def __init__(self, answer: bool | Exception = True) -> None:
        self.answer = answer
        self.put_calls: list[tuple[int, bytes]] = []

    async def put(self, update_id: int, body: bytes) -> bool:
        self.put_calls.append((update_id, body))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def test_it_refuses_a_queue_with_no_address_to_call_back(settings):
    settings.cloud_tasks_queue = "projects/p/locations/l/queues/q"

    with pytest.raises(RuntimeError, match="PUBLIC_URL"):
        create_app(settings)


def test_with_a_queue_the_webhook_answers_without_handling_the_update(client, settings, telegram):
    queue = FakeQueue()
    client.app.state.queue = queue

    response = client.post(
        WEBHOOK_PATH,
        json=make_update(update_id=42, with_photo=True, caption="cement"),
        headers={SECRET_HEADER: settings.telegram_webhook_secret},
    )

    assert response.status_code == 200
    assert [update_id for update_id, _ in queue.put_calls] == [42]
    assert telegram.downloaded == [], "handling is left to the queued task"


def test_an_update_already_queued_is_answered_and_not_handled_again(client, settings, telegram):
    client.app.state.queue = FakeQueue(answer=False)

    response = client.post(
        WEBHOOK_PATH,
        json=make_update(with_photo=True),
        headers={SECRET_HEADER: settings.telegram_webhook_secret},
    )

    assert response.status_code == 200
    assert telegram.downloaded == []


def test_an_update_the_queue_refuses_is_handled_in_the_webhook(client, settings, telegram):
    client.app.state.queue = FakeQueue(answer=RuntimeError("Cloud Tasks is down"))

    response = client.post(
        WEBHOOK_PATH,
        json=make_update(with_photo=True, caption="cement"),
        headers={SECRET_HEADER: settings.telegram_webhook_secret},
    )

    assert response.status_code == 200
    assert telegram.downloaded == ["large"]


def test_a_forged_webhook_call_is_not_queued(client):
    queue = FakeQueue()
    client.app.state.queue = queue

    client.post(WEBHOOK_PATH, json=make_update(with_photo=True), headers={SECRET_HEADER: "no"})

    assert queue.put_calls == []


def test_a_queued_update_without_the_secret_is_refused(client, telegram):
    for headers in ({}, {PROCESS_SECRET_HEADER: "not-the-secret"}):
        response = client.post(PROCESS_PATH, json=make_update(with_photo=True), headers=headers)
        assert response.status_code == 403
    assert telegram.downloaded == []


def test_a_queued_update_is_handled_when_cloud_tasks_delivers_it(client, settings, telegram):
    response = client.post(
        PROCESS_PATH,
        json=make_update(with_photo=True, caption="cement"),
        headers={PROCESS_SECRET_HEADER: settings.telegram_webhook_secret},
    )

    assert response.status_code == 200
    assert telegram.downloaded == ["large"]


def test_a_queued_update_that_fails_answers_200_and_tells_the_owner(client, settings, telegram):
    """A non-2xx would have Cloud Tasks run a half-handled update again."""

    async def explode(file_id: str) -> bytes:
        raise RuntimeError("Telegram is down")

    telegram.download_photo = explode

    response = client.post(
        PROCESS_PATH,
        json=make_update(with_photo=True),
        headers={PROCESS_SECRET_HEADER: settings.telegram_webhook_secret},
    )

    assert response.status_code == 200
    assert len(telegram.texts_to(OWNER_CHAT_ID)) == 1


def test_a_tick_without_the_secret_is_refused(client):
    assert client.post(TICK_PATH).status_code == 403
    assert client.post(TICK_PATH, headers={TICK_SECRET_HEADER: "nope"}).status_code == 403


def test_a_signed_tick_is_run(client, settings):
    response = client.post(
        TICK_PATH, headers={TICK_SECRET_HEADER: settings.telegram_webhook_secret}
    )

    assert response.status_code == 200


def test_logging_is_json_on_stdout_at_info(settings, capsys):
    """Cloud Run only shows a decision if it is INFO, on stdout, and structured."""
    import json
    import logging

    create_app(settings)
    logging.getLogger("hari_lari_expense_tracking.pipeline").info("decided %s", "x")
    logging.getLogger("httpx").info("GET https://api.telegram.org/bot123:SECRET/getUpdates")

    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    entries = [json.loads(line) for line in lines]
    assert [e["message"] for e in entries] == ["decided x"]
    assert entries[0]["severity"] == "INFO"


def test_configuring_logging_twice_does_not_double_every_line(settings, capsys):
    import json
    import logging

    create_app(settings)
    create_app(settings)
    logging.getLogger("hari_lari_expense_tracking.pipeline").warning("once")

    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert [json.loads(line)["message"] for line in lines] == ["once"]


def test_a_logged_exception_carries_its_traceback(settings, capsys):
    import json
    import logging

    create_app(settings)
    try:
        raise ValueError("boom")
    except ValueError:
        logging.getLogger("x").exception("failed")

    entry = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert entry["severity"] == "ERROR"
    assert "ValueError: boom" in entry["exception"]
