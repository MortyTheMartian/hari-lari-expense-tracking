"""Handing a webhook delivery to Cloud Tasks, so Telegram has its answer at once.

Handled inside the webhook call, an update holds Telegram's request open while
it waits for the lock, the Sheets quota and the classifier. A batch of photos
took over a minute each on 29 Nov, and Telegram, tired of waiting, delivered
nine of them again. Each repeat was dropped, but only after reading the message
log, which spent Sheets quota exactly when it was scarce.

Queued instead, the webhook answers in well under a second and Cloud Tasks
posts each update back to the service one at a time. Processing still happens
inside a request, so Cloud Run keeps its CPU, and an instance that dies part way
through is retried by the queue rather than losing the update. Each task is
named after its update, so a delivery Telegram repeats is refused by Cloud Tasks
without reaching the books at all.

Called over REST with httpx, as the Bot API is: the client library would bring
gRPC into the image for a single call.
"""

import asyncio
import base64
import logging
from typing import Protocol

import google.auth
import httpx
from google.auth.transport.requests import Request as AuthRequest

log = logging.getLogger(__name__)

TASKS_API = "https://cloudtasks.googleapis.com/v2"
SCOPES = ("https://www.googleapis.com/auth/cloud-platform",)
# Matches Cloud Run's request timeout, so a task is never abandoned while the
# request it started is still allowed to run.
DISPATCH_DEADLINE = "300s"


class QueueError(RuntimeError):
    pass


class _Credentials(Protocol):
    token: str | None

    @property
    def valid(self) -> bool: ...

    def refresh(self, request: AuthRequest) -> None: ...


class UpdateQueue:
    """Puts a Telegram update on a Cloud Tasks queue, addressed back to this service."""

    def __init__(
        self,
        queue: str,
        target_url: str,
        secret_header: str,
        secret: str,
        client: httpx.AsyncClient | None = None,
        credentials: _Credentials | None = None,
    ) -> None:
        self._queue = queue
        self._target_url = target_url
        self._secret_header = secret_header
        self._secret = secret
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(10.0))
        self._owns_client = client is None
        self._credentials = credentials

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def put(self, update_id: int, body: bytes) -> bool:
        """Queue one update. False when it is already queued, which is a redelivery."""
        task = {
            "name": f"{self._queue}/tasks/update-{update_id}",
            "dispatchDeadline": DISPATCH_DEADLINE,
            "httpRequest": {
                "httpMethod": "POST",
                "url": self._target_url,
                "headers": {
                    "Content-Type": "application/json",
                    self._secret_header: self._secret,
                },
                "body": base64.b64encode(body).decode("ascii"),
            },
        }
        response = await self._client.post(
            f"{TASKS_API}/{self._queue}/tasks",
            json={"task": task},
            headers={"Authorization": f"Bearer {await self._token()}"},
        )
        if response.status_code == httpx.codes.CONFLICT:
            return False
        if response.is_error:
            # Google's error body names the status and the reason; it never
            # echoes the task back, so the secret header does not leak here.
            raise QueueError(
                f"creating the task for update {update_id} failed: "
                f"{response.status_code} {response.text[:300]}"
            )
        return True

    async def _token(self) -> str:
        """The runtime service account's access token, refreshed when it runs out."""
        if self._credentials is None:
            self._credentials, _ = await asyncio.to_thread(google.auth.default, scopes=SCOPES)
        credentials = self._credentials
        if not credentials.valid:
            await asyncio.to_thread(credentials.refresh, AuthRequest())
        if not credentials.token:
            raise QueueError("no access token for Cloud Tasks")
        return credentials.token
