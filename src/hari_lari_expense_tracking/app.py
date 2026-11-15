"""The webhook, which is how Telegram reaches this service in production."""

import hmac
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, Request, Response

from .classifier import build_classifier
from .config import Settings, get_settings
from .interpret import build_interpreter
from .pipeline import ExpensePipeline
from .sheets import build_stores
from .telegram import TelegramClient, Update

log = logging.getLogger(__name__)

WEBHOOK_PATH = "/telegram/webhook"
SECRET_HEADER = "x-telegram-bot-api-secret-token"


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved = settings or get_settings()

    # Without a secret the check on the webhook is skipped and anyone who finds
    # the URL can post expenses into the sheet, so there is nothing to serve.
    if not resolved.telegram_webhook_secret:
        raise RuntimeError(
            "TELEGRAM_WEBHOOK_SECRET is not set; refusing to serve an unauthenticated webhook"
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
            interpreter=build_interpreter(resolved),
        )
        try:
            yield
        finally:
            await telegram.aclose()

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

        update = Update.model_validate(await request.json())

        # Telegram keeps retrying anything not answered with a 200, so a failure
        # here must not become a retry storm. Nothing reaches the message log
        # unless the message was handled, so a message lost this way is visible
        # by its absence and can be replayed. The owner is told as well, so that
        # absence is not the only way anyone finds out.
        pipeline = request.app.state.pipeline
        try:
            outcome = await pipeline.handle(update)
            log.info("update %s -> %s", update.update_id, outcome)
        except Exception as error:
            log.exception("update %s failed and will not be retried", update.update_id)
            await pipeline.report_failure(update, error)

        return Response(status_code=200)

    return app
