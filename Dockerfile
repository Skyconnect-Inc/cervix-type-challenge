FROM ghcr.io/astral-sh/uv:0.9.5-python3.12-bookworm-slim

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_NO_CACHE=1 \
    PATH=/opt/venv/bin:$PATH \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    GIT_PYTHON_REFRESH=quiet
WORKDIR /app

COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-install-project --no-dev
COPY cervix cervix
COPY backend backend
RUN uv sync --frozen --no-dev
