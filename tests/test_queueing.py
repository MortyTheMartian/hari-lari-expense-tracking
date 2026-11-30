import base64
import json

import httpx
import pytest

from hari_lari_expense_tracking.queueing import TASKS_API, QueueError, UpdateQueue

QUEUE = "projects/p/locations/asia-southeast2/queues/telegram-updates"
TARGET = "https://bot.example/telegram/process"


class FakeCredentials:
    def __init__(self, valid: bool = True) -> None:
        self.token: str | None = "access-token" if valid else None
        self._valid = valid
        self.refreshed = 0

    @property
    def valid(self) -> bool:
        return self._valid

    def refresh(self, request) -> None:
        self.refreshed += 1
        self.token = "fresh-token"
        self._valid = True


def make_queue(respond, credentials=None):
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return respond(request)

    queue = UpdateQueue(
        QUEUE,
        TARGET,
        "x-process-secret",
        "a-shared-secret",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        credentials=credentials or FakeCredentials(),
    )
    return queue, sent


async def test_an_update_becomes_a_task_named_after_it_carrying_the_body_unchanged():
    queue, sent = make_queue(lambda request: httpx.Response(200, json={}))
    body = b'{"update_id": 42, "message": {"message_id": 7, "chat": {"id": -1}}}'

    assert await queue.put(42, body) is True

    (request,) = sent
    assert str(request.url) == f"{TASKS_API}/{QUEUE}/tasks"
    assert request.headers["authorization"] == "Bearer access-token"
    task = json.loads(request.content)["task"]
    assert task["name"] == f"{QUEUE}/tasks/update-42"
    assert task["httpRequest"]["url"] == TARGET
    assert task["httpRequest"]["httpMethod"] == "POST"
    assert task["httpRequest"]["headers"]["x-process-secret"] == "a-shared-secret"
    assert base64.b64decode(task["httpRequest"]["body"]) == body


async def test_a_redelivered_update_is_refused_by_name_and_reported_as_already_queued():
    queue, _ = make_queue(
        lambda request: httpx.Response(409, json={"error": {"status": "ALREADY_EXISTS"}})
    )

    assert await queue.put(42, b"{}") is False


async def test_a_refusal_raises_without_the_secret_in_the_message():
    queue, _ = make_queue(
        lambda request: httpx.Response(
            403,
            json={"error": {"status": "PERMISSION_DENIED", "message": "cloudtasks.tasks.create"}},
        )
    )

    with pytest.raises(QueueError, match="PERMISSION_DENIED") as raised:
        await queue.put(42, b"{}")
    assert "a-shared-secret" not in str(raised.value)


async def test_an_expired_token_is_refreshed_before_the_call():
    credentials = FakeCredentials(valid=False)
    queue, sent = make_queue(lambda request: httpx.Response(200, json={}), credentials)

    await queue.put(42, b"{}")

    assert credentials.refreshed == 1
    assert sent[0].headers["authorization"] == "Bearer fresh-token"
