import pytest
from fastapi.testclient import TestClient

from hari_lari_expense_tracking.app import SECRET_HEADER, WEBHOOK_PATH, create_app

from .conftest import make_update


@pytest.fixture
def client(settings, telegram, monkeypatch):
    app = create_app(settings)
    with TestClient(app) as test_client:
        # The real client is built during startup; swap in the fake so no call
        # leaves the machine.
        app.state.telegram = telegram
        app.state.pipeline._telegram = telegram
        yield test_client


def test_healthz_answers_for_cloud_run(client):
    response = client.get("/healthz")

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
