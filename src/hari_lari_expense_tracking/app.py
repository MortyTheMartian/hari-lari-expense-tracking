"""The webhook, which is how Telegram reaches this service in production."""

import hmac
import json
import logging
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, Request, Response

from .classifier import build_classifier
from .config import Settings, get_settings
from .pipeline import ExpensePipeline
from .queueing import UpdateQueue
from .sheets import build_stores
from .telegram import TelegramClient, Update
from .understand import build_understander

log = logging.getLogger(__name__)

WEBHOOK_PATH = "/telegram/webhook"
SECRET_HEADER = "x-telegram-bot-api-secret-token"
PROCESS_PATH = "/telegram/process"
# Sent by Cloud Tasks with each queued update, holding the same secret as the webhook.
PROCESS_SECRET_HEADER = "x-process-secret"
TICK_PATH = "/tick"
# Sent by the scheduler that calls TICK_PATH, holding the same secret as the webhook.
TICK_SECRET_HEADER = "x-tick-secret"


class JsonFormatter(logging.Formatter):
    """One JSON object per line, in the shape Cloud Logging understands.

    Cloud Run captures stdout and parses a line that is JSON into a structured
    entry: `severity` becomes the entry's level and `message` its text, so an
    alert on ERROR and a filter on a single message both work. Plain text
    arrives as an undifferentiated INFO blob, which is how the pipeline's
    decisions were invisible in production.
    """

    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, object] = {
            "severity": record.levelname,
            "message": record.getMessage(),
            "logger": record.name,
            "time": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
        }
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False, default=str)


# Libraries that log request URLs at INFO. The Telegram bot token is part of
# every Telegram URL, so these stay quiet whatever the root level is.
_QUIET_LOGGERS = ("httpx", "httpcore", "urllib3", "google.auth", "google.auth.transport")


def configure_logging(level: int = logging.INFO) -> None:
    """INFO and above, as JSON on stdout. Safe to call more than once."""
    root = logging.getLogger()
    root.setLevel(level)
    for handler in list(root.handlers):
        if getattr(handler, "_expense_bot_json", False):
            root.removeHandler(handler)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    handler._expense_bot_json = True  # type: ignore[attr-defined]
    root.addHandler(handler)
    for name in _QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


async def _handle(pipeline: ExpensePipeline, update: Update) -> None:
    # Telegram, and Cloud Tasks for a queued update, retry anything not
    # answered with a 200, so a failure here must not become a retry storm.
    # Nothing reaches the message log unless the message was handled, so a
    # message lost this way is visible by its absence and can be replayed. The
    # owner is told as well, so that absence is not the only way anyone finds out.
    try:
        outcome = await pipeline.handle(update)
        log.info("update %s -> %s", update.update_id, outcome)
    except Exception as error:
        log.exception("update %s failed and will not be retried", update.update_id)
        await pipeline.report_failure(update, error)


def create_app(settings: Settings | None = None) -> FastAPI:
    configure_logging()
    resolved = settings or get_settings()

    # Without a secret the check on the webhook is skipped and anyone who finds
    # the URL can post expenses into the sheet, so there is nothing to serve.
    if not resolved.telegram_webhook_secret:
        raise RuntimeError(
            "TELEGRAM_WEBHOOK_SECRET is not set; refusing to serve an unauthenticated webhook"
        )
    if resolved.cloud_tasks_queue and not resolved.public_url:
        raise RuntimeError(
            "CLOUD_TASKS_QUEUE is set without PUBLIC_URL, so queued updates have nowhere to go"
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Strict, so a missing or unreachable sheet stops the container starting
        # instead of quietly filing receipts into files that die with the instance.
        message_log, expenses = build_stores(resolved, strict=not resolved.allow_local_stores)
        telegram = TelegramClient(resolved.telegram_bot_token)
        app.state.telegram = telegram
        app.state.pipeline = ExpensePipeline(
            telegram=telegram,
            message_log=message_log,
            settings=resolved,
            classifier=build_classifier(resolved),
            expenses=expenses,
            understander=build_understander(resolved),
        )
        queue = (
            UpdateQueue(
                resolved.cloud_tasks_queue,
                resolved.public_url.rstrip("/") + PROCESS_PATH,
                PROCESS_SECRET_HEADER,
                resolved.telegram_webhook_secret,
            )
            if resolved.cloud_tasks_queue
            else None
        )
        app.state.queue = queue
        try:
            yield
        finally:
            await telegram.aclose()
            if queue is not None:
                await queue.aclose()

    app = FastAPI(
        title="Hari Lari expense tracking",
        docs_url=None,
        redoc_url=None,
        lifespan=lifespan,
    )

    # Cloud Run's front end swallows /healthz on *.run.app with its own 404, so
    # the request never reaches the container. /health is the path to probe when
    # deployed; /healthz stays for local use and for other hosts.
    @app.get("/health")
    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post(WEBHOOK_PATH)
    async def telegram_webhook(
        request: Request,
        secret: str | None = Header(default=None, alias=SECRET_HEADER),
    ) -> Response:
        expected = resolved.telegram_webhook_secret
        if not hmac.compare_digest(secret or "", expected):
            log.warning("rejected a webhook call with a bad secret token")
            return Response(status_code=403)

        body = await request.body()
        update = Update.model_validate_json(body)

        # A queue that cannot take the update is no reason to lose it: handled
        # here it is only slow, as every update was before the queue.
        queue = request.app.state.queue
        if queue is not None:
            try:
                queued = await queue.put(update.update_id, body)
            except Exception:
                log.exception("could not queue update %s; handling it here", update.update_id)
            else:
                log.info("update %s %s", update.update_id, "queued" if queued else "already queued")
                return Response(status_code=200)

        await _handle(request.app.state.pipeline, update)
        return Response(status_code=200)

    # Called by Cloud Tasks with an update the webhook queued, one at a time.
    @app.post(PROCESS_PATH)
    async def process(
        request: Request,
        secret: str | None = Header(default=None, alias=PROCESS_SECRET_HEADER),
    ) -> Response:
        if not hmac.compare_digest(secret or "", resolved.telegram_webhook_secret):
            log.warning("rejected a queued update with a bad secret")
            return Response(status_code=403)
        update = Update.model_validate_json(await request.body())
        await _handle(request.app.state.pipeline, update)
        return Response(status_code=200)

    # Called by Cloud Scheduler, so that questions are chased and held
    # transfers released in the hours nobody writes in the group.
    @app.post(TICK_PATH)
    async def tick(
        request: Request,
        secret: str | None = Header(default=None, alias=TICK_SECRET_HEADER),
    ) -> Response:
        if not hmac.compare_digest(secret or "", resolved.telegram_webhook_secret):
            log.warning("rejected a tick with a bad secret")
            return Response(status_code=403)
        try:
            await request.app.state.pipeline.tick()
        except Exception:
            log.exception("the scheduled tick failed")
            return Response(status_code=500)
        return Response(status_code=200)

    return app
