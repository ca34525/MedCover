# MedCover

A self-sufficient **Medallion RAG pipeline** (**Bronze → Silver → Gold → Write-Audit-Publish → FastAPI**) over the [CMS Medicare Coverage Database (MCD)](https://www.cms.gov/medicare-coverage-database/) — covering National Coverage Determinations (NCDs), Local Coverage Determinations (LCDs), Billing/Coding Articles, and CPT/HCPCS/ICD-10 crosswalks.

MedCover is built around four concrete primitives with zero orchestration frameworks, zero RAG frameworks, and zero vendor LLM SDKs:

1. **Grain-Safe Medallion Tables (`Bronze → Silver → Gold`):** Immutable raw snapshots, structure-preserving HTML-to-Markdown conversion (keeping headings and Markdown tables intact), `LIST(DISTINCT code)` anti-fan-out billing-code aggregation, and timeless SCD Type 2 `[effective_date, valid_to)` version windows.
2. **Arrow + DuckDB SQL Contracts & Write-Audit-Publish (WAP):** Zero-copy PyArrow schemas, vectorized `dq_invariants.sql` checks, dead-letter quarantine routing, and a golden retrieval evaluation gate that block promotion to `latest.json` on any regression.
3. **Incremental CPU Embeddings & Pre-Built Hybrid Index:** Content-addressed `chunk_sha256` reuse (`chunks_embedded == 0` on unchanged rebuilds) with `fastembed` (`BAAI/bge-small-en-v1.5`, 384-dim ONNX) and a pre-indexed `index.duckdb` fusing BM25 lexical rank and cosine vector rank via Reciprocal Rank Fusion (RRF).
4. **Hardened Offline Container & Stateless FastAPI Serving:** Multi-stage non-root Docker image pre-baking both FastEmbed ONNX weights and the DuckDB `fts` extension for zero-download startup, serving keyless `/retrieve` and stateless `/ask` (local Ollama or BYO cloud API key) via built-in Swagger `/docs`.

---

## Architecture Overview

```mermaid
flowchart LR
    CMS["CMS MCD Bulk ZIPs / Sample Fixtures"] --> Bronze["Bronze Parquet (raw_documents + crosswalks)"]
    Bronze --> Silver["Silver Parquet (Markdown + SCD2 valid_to + quarantine)"]
    Silver --> Gold["Gold Artifacts (chunks.parquet + index.duckdb + run_manifest.json)"]
    Gold --> WAP["Write-Audit-Publish (Arrow + dq_invariants.sql + Eval Gate)"]
    WAP -->|Pass| Release["Immutable Release (releases/run_id + latest.json)"]
    WAP -->|Fail| Blocked["Blocked (latest.json unchanged)"]
    Release --> API["FastAPI Service (read-only DuckDB: /health, /retrieve, /ask, /docs)"]
```

- **[docs/architecture.md](docs/architecture.md)** — Detailed system design, SCD Type 2 temporal rules, chunking & incremental embedding mechanics, WAP guarantees, and full-corpus scale-out seams.
- **[docs/data_dictionary.md](docs/data_dictionary.md)** — Canonical Bronze/Silver/Gold Parquet schemas, `index.duckdb` views/macros, manifest/eval/release JSON contracts, and HTTP API reference.
- **[SPEC.md](SPEC.md)** — Canonical architecture and contract specification (including target AWS S3/ECR/ECS delivery topology).
- **[AGENTS.md](AGENTS.md)** — Engineering standards, non-negotiable invariants, and verification gates.

---

## Quickstart (Offline Sample Pipeline)

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/). The repository includes an offline sample corpus under `tests/fixtures/mcd_sample/` (16 real-world-shaped CMS documents including multi-version `L33822` v11→v12, retired `L33381`, and malformed `L99999` for quarantine testing).

```bash
# 1. Install locked dependencies
uv sync

# 2. Build Bronze -> Silver -> Gold (isolated under data/sample/)
uv run medcover build --sample

# 3. Run the 21-query golden retrieval eval gate (Recall@5 >= 0.85, 0 temporal violations)
uv run medcover eval --sample

# 4. Run Write-Audit-Publish locally and generate a Markdown DQ scorecard
uv run medcover publish --local --sample --summary-out data/sample/dq_scorecard.md

# 5. Query hybrid BM25 + vector retrieval directly from the CLI
uv run medcover query "lumbar spine MRI conservative therapy" \
  --sample --hcpcs 72148 --as-of 2026-01-01
```

Re-running `uv run medcover build --sample` on unchanged inputs produces `chunks_embedded: 0` and reuses 100% of prior embeddings via `chunk_sha256`.

---

## Running the FastAPI Service Locally

Point `MEDCOVER_DATA_DIR` at a built/published data directory (such as `data/sample`) and start `uvicorn`:

```bash
# Linux / macOS
MEDCOVER_DATA_DIR=data/sample uv run uvicorn medcover.api:app --host 127.0.0.1 --port 8000

# Windows PowerShell
$env:MEDCOVER_DATA_DIR = "data/sample"
uv run uvicorn medcover.api:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000/docs** for interactive Swagger UI (with pre-populated request examples), or call the endpoints directly:

```bash
# Live corpus health and active/retired counts
curl -s http://127.0.0.1:8000/health | python -m json.tool

# Keyless hybrid retrieval with point-in-time SCD2 filtering (returns L33822 v12 on 2026-01-01)
curl -s -X POST http://127.0.0.1:8000/retrieve \
  -H "Content-Type: application/json" \
  -d '{
    "query": "How many weeks of conservative therapy are required before lumbar spine MRI?",
    "top_k": 5,
    "as_of_date": "2026-01-01",
    "hcpcs_code": "72148"
  }' | python -m json.tool

# Stateless RAG synthesis via local Ollama (default gemma4:12b, no API key required)
curl -s -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What are the conservative therapy requirements for lumbar spine MRI?",
    "as_of_date": "2026-01-01",
    "hcpcs_code": "72148",
    "provider": "ollama",
    "model": "gemma4:12b"
  }' | python -m json.tool

# Stateless RAG synthesis via BYO cloud API key (openai | anthropic | gemini)
# Key stays strictly in memory on the outbound httpx call and is never logged or persisted.
curl -s -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -H "X-LLM-API-Key: $OPENAI_API_KEY" \
  -d '{
    "query": "What are the conservative therapy requirements for lumbar spine MRI?",
    "as_of_date": "2026-01-01",
    "hcpcs_code": "72148",
    "provider": "openai",
    "model": "gpt-4o-mini"
  }' | python -m json.tool
```

---

## Running with Docker (Offline-Capable Container)

The multi-stage non-root [`Dockerfile`](Dockerfile) installs `medcover` non-editably from `uv.lock` and pre-bakes both the `BAAI/bge-small-en-v1.5` ONNX weights (`/opt/medcover/fastembed`) and the locked DuckDB `fts` extension (`/opt/medcover/duckdb_extensions`), setting `HF_HUB_OFFLINE=1` in the runtime stage so startup requires zero outbound network access.

```bash
# 1. Stage a local WAP release (if you haven't already)
uv run medcover build --sample
uv run medcover publish --local --sample

# 2. Build the production image
docker build -t medcover:local .

# 3. Boot the non-root container mounting the local WAP release read-only
#    (On Linux hosts, ensure the mounted dir is world-readable: chmod -R a+rX data/sample)
docker run --rm -p 8000:8000 \
  -v "$(pwd)/data/sample:/data:ro" \
  -e MEDCOVER_DATA_DIR=/data \
  medcover:local
```

On Windows PowerShell, replace `"$(pwd)/data/sample:/data:ro"` with `"${PWD}\data\sample:/data:ro"`.

To verify zero-network offline boot directly:

```bash
docker run --rm -i --network=none \
  -v "$(pwd)/data/sample:/data:ro" \
  -e MEDCOVER_DATA_DIR=/data \
  medcover:local python - <<'PY'
from fastapi.testclient import TestClient
from medcover.api import create_app

with TestClient(create_app()) as client:
    print(client.get("/health").json())
PY
```

To use `/ask` with a host-running Ollama daemon from inside Docker, pass `-e MEDCOVER_OLLAMA_BASE_URL=http://host.docker.internal:11434` (plus `--add-host=host.docker.internal:host-gateway` on Linux).

---

## Full-Corpus CMS Bulk Ingestion

To build against official CMS MCD bulk ZIP downloads (Current/All LCDs, Articles, and NCDs):

```bash
uv run medcover ingest-zip /path/to/cms_mcd_downloads/
uv run medcover build
uv run medcover eval --queries config/eval_queries_prod.json
uv run medcover publish --local --queries config/eval_queries_prod.json --summary-out data/dq_scorecard.md
```

---

## Verification & CI Gates

Run the full local verification suite (or `make check && make smoke` on POSIX systems):

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy src
uv run sqlfluff lint src/medcover/sql
uv run python -m pytest
uv run medcover build --sample && uv run medcover eval --sample
```

Every pull request and push to `main` runs four completely credential-free gates in [`.github/workflows/ci.yml`](.github/workflows/ci.yml):

| Gate | Job | What It Proves |
| --- | --- | --- |
| **Gate 1** | Static, SQL & Clean Wheel | `ruff`, `mypy --strict`, `sqlfluff`, plus `uv build --wheel` installed into a fresh non-editable venv running `pytest` (proves `importlib.resources` SQL loading outside editable installs). |
| **Gate 2** | Pipeline Idempotency, Delta & WAP Protection | Repeat build reports `chunks_embedded == 0`; 1-doc fixture mutation re-embeds strictly the delta; `publish --local` advances `latest.json`; corrupted Gold build exits non-zero without altering `latest.json`. |
| **Gate 3** | DQ Scorecard & Retained Artifacts | Appends the Markdown scorecard (`run_manifest.json` + Arrow/SQL `AuditReport` + `eval_report.json`) to `$GITHUB_STEP_SUMMARY` and retains audit artifacts via `actions/upload-artifact`. |
| **Gate 4** | GenAI Eval & Live Container Smoke | Asserts `Recall@5 >= 0.85` with `0` temporal/forbidden violations; builds `Dockerfile`; proves `--network=none` non-root offline startup; boots the container against the staged WAP release and asserts live `/health` and `/retrieve` (including `as_of_date` SCD2 version switching). |

---

## Implementation Scope

- **Implemented & verified end-to-end:** Bulk ZIP/CSV ingestion (`ingest-zip`), Silver HTML-to-Markdown + SCD2 + quarantine (`build`), Gold incremental FastEmbed + DuckDB FTS indexing, Arrow + SQL DQ auditing, S3/local Write-Audit-Publish (`publish`), hybrid BM25 + cosine RRF retrieval (`query`, `/retrieve`), golden evaluation harness (`eval`), hardened stateless `/ask` (Ollama + OpenAI/Anthropic/Gemini BYO-key), offline non-root `Dockerfile`, and credential-free CI Gates 1–4.
- **Documented blueprint extensions (not enabled in this credential-free repo):** AWS infrastructure provisioning (`infra/`), ECS OIDC deploy Gate 5, scheduled weekly CMS API sync (`sync-api` / `sync-mcd.yml`). Their target design is documented in [SPEC.md](SPEC.md) §3 & §6.
