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

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        telegram = TelegramClient(resolved.telegram_bot_token)
        message_log, expenses = build_stores(resolved)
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

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post(WEBHOOK_PATH)
    async def telegram_webhook(
        request: Request,
        secret: str | None = Header(default=None, alias=SECRET_HEADER),
    ) -> Response:
        expected = resolved.telegram_webhook_secret
        if expected and not hmac.compare_digest(secret or "", expected):
            log.warning("rejected a webhook call with a bad secret token")
            return Response(status_code=403)

        update = Update.model_validate(await request.json())

        # Telegram keeps retrying anything not answered with a 200, so a failure
        # here must not become a retry storm. Nothing reaches the message log
        # unless the message was handled, so a message lost this way is visible
        # by its absence and can be replayed.
        try:
            outcome = await request.app.state.pipeline.handle(update)
            log.info("update %s -> %s", update.update_id, outcome)
        except Exception:
            log.exception("update %s failed and will not be retried", update.update_id)

        return Response(status_code=200)

    return app
