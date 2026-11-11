# Cloud Run sets $PORT and expects the container to listen on it.
FROM python:3.13-slim

# Pin `uv` so builds can't change when `:latest` is updated.
COPY --from=ghcr.io/astral-sh/uv:0.5.16 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Dependencies first, so a code change does not reinstall them.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project --no-dev

COPY README.md ./
COPY src ./src
RUN uv sync --locked --no-dev
COPY config ./config

# Switch to a non-root user for Cloud Run safety.
RUN addgroup --system --gid 10001 appgroup \
    && adduser --system --uid 10001 --ingroup appgroup appuser \
    && chown -R appuser:appgroup /app

# Cloud Run's filesystem is memory, so a photo written there counts against the
# instance limit. file_id re-downloads from Telegram instead.
ENV PATH="/app/.venv/bin:$PATH" \
    PORT=8080 \
    KEEP_PHOTOS=false

USER appuser

CMD exec uvicorn --factory hari_lari_expense_tracking.app:create_app \
    --host 0.0.0.0 --port ${PORT}
