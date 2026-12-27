# syntax=docker/dockerfile:1
FROM python:3.14.10-slim-bookworm AS python-base

FROM ghcr.io/astral-sh/uv:0.13.7 AS uv-bin

FROM python-base AS dependencies
WORKDIR /app

COPY --from=uv-bin /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project --no-build

FROM python-base AS runtime
WORKDIR /app

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN groupadd --gid 10001 app \
    && useradd --uid 10001 --gid 10001 --create-home --no-log-init --shell /usr/sbin/nologin app \
    && install -d -m 0750 -o app -g app /var/lib/celery /var/lib/basic-rag/uploads /var/lib/basic-rag/logs

COPY --from=dependencies /app/.venv ./.venv
COPY app/ ./app/
COPY alembic/ ./alembic/
COPY alembic.ini ./

USER app
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--timeout-graceful-shutdown", "125"]
