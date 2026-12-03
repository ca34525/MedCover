# syntax=docker/dockerfile:1

# Stage 1: Install locked runtime dependencies, pre-bake offline assets, and install medcover.
FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    MEDCOVER_FASTEMBED_CACHE_DIR=/opt/medcover/fastembed \
    MEDCOVER_DUCKDB_EXTENSION_DIR=/opt/medcover/duckdb_extensions

WORKDIR /app

# Install locked third-party runtime dependencies first for maximal layer cache reuse.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# Pre-bake BOTH runtime assets before copying src/ so code edits reuse this layer,
# while DuckDB/FastEmbed upgrades in uv.lock automatically refresh the baked binaries.
RUN mkdir -p "${MEDCOVER_FASTEMBED_CACHE_DIR}" "${MEDCOVER_DUCKDB_EXTENSION_DIR}" \
    && /app/.venv/bin/python -c "\
import os, duckdb; \
from fastembed import TextEmbedding; \
con = duckdb.connect(':memory:', config={'extension_directory': os.environ['MEDCOVER_DUCKDB_EXTENSION_DIR']}); \
con.execute('INSTALL fts'); \
con.execute('LOAD fts'); \
con.close(); \
model = TextEmbedding(model_name='BAAI/bge-small-en-v1.5', cache_dir=os.environ['MEDCOVER_FASTEMBED_CACHE_DIR']); \
vec = next(model.embed(['medicare coverage warmup'])); \
assert len(vec) == 384, f'Unexpected embedding dimension: {len(vec)}'"

# Install medcover non-editably so packaged SQL loads cleanly via importlib.resources.
COPY README.md ./
COPY src/ ./src/
RUN uv sync --frozen --no-dev --no-editable \
    && /app/.venv/bin/python -c "from medcover.sql import load_sql; assert load_sql('hybrid_search.sql').strip()" \
    && chmod -R a+rX /app/.venv /opt/medcover

# Stage 2: Minimal non-root runtime image with zero external downloads at startup.
FROM python:3.12-slim AS runtime

ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    MEDCOVER_FASTEMBED_CACHE_DIR=/opt/medcover/fastembed \
    MEDCOVER_DUCKDB_EXTENSION_DIR=/opt/medcover/duckdb_extensions

RUN groupadd --gid 10001 --system medcover \
    && useradd --uid 10001 --gid medcover --system --no-log-init --create-home --shell /usr/sbin/nologin medcover

WORKDIR /app

COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /opt/medcover /opt/medcover

USER medcover

EXPOSE 8000

CMD ["uvicorn", "medcover.api:app", "--host", "0.0.0.0", "--port", "8000"]
