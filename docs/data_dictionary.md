# MedCover Data Dictionary & API Contract

Canonical schemas for MedCover's Medallion Parquet tables, pre-built DuckDB serving index, control-plane JSON artifacts, and FastAPI endpoints. All table schemas are enforced in code via PyArrow (`src/medcover/contracts.py`) and DuckDB SQL (`src/medcover/sql/dq_invariants.sql`).

---

## 1. Bronze Layer (`bronze/`)

### `bronze/raw_documents.parquet`
- **Grain:** Strictly 1 row per `(doc_id, version)` (upsert-only; historical versions preserved).

| Column | Arrow Type | Nullable | Description |
| --- | --- | --- | --- |
| `doc_id` | `string` | No | Normalized CMS identifier (e.g., `NCD220.6`, `L33822`, `A56542`). |
| `doc_type` | `string` | Yes | Raw document family (`NCD`, `LCD`, or `ARTICLE`; validated at Silver). |
| `version` | `int64` | No | Positive integer revision number (`>= 1`). |
| `title` | `string` | Yes | Policy title as published by CMS. |
| `raw_html` | `string` | Yes | Raw policy HTML body (concatenated CMS HTML fields for native bulk CSVs). |
| `mac_jurisdiction` | `string` | Yes | Regional MAC contractor name(s); `null` for nationwide NCDs. |
| `effective_date` | `date32` | Yes | Parsed policy effective date. |
| `retired_date` | `date32` | Yes | Parsed policy retirement date (`null` if unretired). |
| `status` | `string` | Yes | Raw normalized CMS status (`ACTIVE`, `RETIRED`, `PROPOSED`, or `null`; never fabricated). |
| `source_mode` | `string` | No | Ingestion provenance: `zip` or `api`. |
| `ingested_at` | `timestamp[us, tz=UTC]` | No | UTC ingestion timestamp. |
| `source_sha256` | `string` | No | Deterministic SHA-256 over canonical source fields. |

### `bronze/raw_code_crosswalks.parquet`
- **Grain:** Deduplicated 1 row per `(doc_id, version, code_system, code)`. Scoped strictly to **covered** codes (`noncovered` ICD-10 tables are excluded).

| Column | Arrow Type | Nullable | Description |
| --- | --- | --- | --- |
| `doc_id` | `string` | No | Normalized policy identifier. |
| `version` | `int64` | No | Policy revision number (`>= 1`). |
| `code_system` | `string` | No | `HCPCS` (includes CPT / HCPCS Level I) or `ICD10`. |
| `code` | `string` | No | Uppercase billing or diagnosis code (e.g., `72148`, `G0121`, `M51.16`). |

---

## 2. Silver Layer (`silver/`)

### `silver/policies.parquet`
- **Grain:** Strictly 1 row per `(doc_id, version)`. No `is_active` or raw `status` column is materialized.

| Column | Arrow Type | Nullable | Description |
| --- | --- | --- | --- |
| `doc_id` | `string` | No | Normalized policy identifier. |
| `doc_type` | `string` | No | Validated enum: `NCD`, `LCD`, or `ARTICLE`. |
| `version` | `int64` | No | Positive integer revision number (`>= 1`). |
| `title` | `string` | No | Non-empty policy title. |
| `markdown_text` | `string` | No | Structure-preserving ATX Markdown converted from `raw_html` (headings + pipe tables). |
| `hcpcs_codes` | `list<string>` | No | Sorted distinct HCPCS/CPT codes aggregated via `LIST(DISTINCT code)`. |
| `icd10_codes` | `list<string>` | No | Sorted distinct **covered** ICD-10 codes aggregated via `LIST(DISTINCT code)`. |
| `mac_jurisdiction` | `string` | Yes | Regional MAC contractor name(s); `null` for nationwide NCDs. |
| `effective_date` | `date32` | No | Inclusive start date of the policy version validity window. |
| `retired_date` | `date32` | Yes | Raw CMS retirement date retained for provenance (`>= effective_date` when non-null). |
| `valid_to` | `date32` | Yes | Exclusive SCD Type 2 upper bound: `LEAST(retired_date, LEAD(effective_date))`; `null` when currently open-ended. |
| `source_sha256` | `string` | No | Lineage SHA-256 carried from Bronze. |

### `silver/quarantine.parquet`
- **Grain:** 1 row per rejected Bronze document; excluded from `silver/policies.parquet` and Gold.

| Column | Arrow Type | Nullable | Description |
| --- | --- | --- | --- |
| `doc_id`, `doc_type`, `version`, `title`, `effective_date`, `retired_date`, `status`, `source_mode`, `source_sha256` | *(nullable Bronze types)* | Yes | Original raw fields preserved for debugging and triage. |
| `failure_reason` | `string` | No | Semicolon-delimited failure codes (e.g., `retired_date_before_effective_date; empty_cleaned_text`). |
| `quarantined_at` | `timestamp[us, tz=UTC]` | No | UTC timestamp when the record was quarantined. |

---

## 3. Gold Layer (`gold/`)

### `gold/chunks.parquet`
- **Grain:** Strictly 1 row per `(doc_id, version, chunk_index)`. Primary Lakehouse data product for downstream ML/analytics consumers.

| Column | Arrow Type | Nullable | Description |
| --- | --- | --- | --- |
| `chunk_id` | `string` | No | Deterministic key `{doc_id}_v{version}_c{chunk_index:04d}`. |
| `doc_id` | `string` | No | Policy identifier. |
| `doc_type` | `string` | No | `NCD`, `LCD`, or `ARTICLE`. |
| `version` | `int64` | No | Policy revision number (`>= 1`). |
| `chunk_index` | `int64` | No | Zero-based sequential chunk index within `(doc_id, version)`. |
| `title` | `string` | No | Policy title. |
| `section_heading` | `string` | No | Nearest enclosing Markdown heading (falls back to `title`). |
| `chunk_text` | `string` | No | Non-empty Markdown chunk body. |
| `token_count` | `int64` | No | Deterministic lexical token count in `(0, max_chunk_tokens]` (soft budget `450`, hard cap `900`). |
| `chunk_sha256` | `string` | No | SHA-256 over `(embedding_model, title, section_heading, chunk_text)` for incremental embedding reuse. |
| `hcpcs_codes` | `list<string>` | No | Sorted distinct HCPCS/CPT codes inherited from Silver. |
| `icd10_codes` | `list<string>` | No | Sorted distinct covered ICD-10 codes inherited from Silver. |
| `mac_jurisdiction` | `string` | Yes | Regional MAC contractor name(s); `null` for nationwide NCDs. |
| `effective_date` | `date32` | No | Inclusive SCD Type 2 start date. |
| `retired_date` | `date32` | Yes | Provenance retirement date. |
| `valid_to` | `date32` | Yes | Exclusive SCD Type 2 end date (`[effective_date, valid_to)`). |
| `embedding` | `fixed_size_list<float32>[384]` | No | L2-normalized 384-dim `BAAI/bge-small-en-v1.5` embedding (zero nulls/NaNs). |
| `embedding_model` | `string` | No | Exact embedding model identifier (default `BAAI/bge-small-en-v1.5`). |

### `gold/index.duckdb`
Pre-indexed DuckDB database written with pinned `storage_compatibility_version = 'v1.5.0'` (`sql/build_index.sql`) for sub-second `read_only=True` serving:
- **`chunks` (table):** Exact projection of `gold/chunks.parquet` with `embedding` stored as `FLOAT[384]`.
- **`fts_main_chunks` (schema):** Pre-built DuckDB FTS BM25 index over `(title, section_heading, chunk_text)` with Porter stemmer and English stopwords.
- **`CHUNKS_AS_OF(as_of_date)` (table macro):** Filters `chunks` to `effective_date <= as_of_date AND (valid_to IS NULL OR valid_to > as_of_date)`.
- **`active_chunks` (view):** Evaluates `CHUNKS_AS_OF(CURRENT_DATE)` dynamically at query time.

---

## 4. Control-Plane JSON Artifacts

### `run_manifest.json` (Immutable Build Lineage)
Written exclusively by `gold.py` and never mutated by `eval.py` or `publish.py`:
- `run_id` (`YYYYMMDDTHHMMSSZ_<git_sha>`), `git_sha`, `timestamp_utc`, `source_modes` (`["zip"]` / `["api"]`)
- `duckdb_version`, `duckdb_storage_version`
- `bronze_docs`, `silver_docs`, `quarantined_docs`, `gold_chunks`, `chunks_reused`, `chunks_embedded`
- `token_p50`, `token_p95` (`quarantine_rate` is derived on read as `quarantined_docs / (silver_docs + quarantined_docs)`)

### `eval_report.json` (Retrieval Gate Output)
Written separately by `eval.py`:
- `evaluated_at_utc`, `passed`, `total_queries`, `scored_queries`, `min_recall_at_5`
- `recall_at_5`, `mrr`, `temporal_filter_violations`, `forbidden_doc_violations`
- `results[]` (per-query `query_id`, `as_of_date`, `expected_doc_ids`, `retrieved_doc_ids`, `recall_at_5`, `reciprocal_rank`, violations)

### `releases/latest.json` (Atomic WAP Pointer)
Atomically updated by `publish.py` only after PyArrow contracts, `dq_invariants.sql`, read-only `index.duckdb` verification, and `eval.py` all pass:

```json
{
  "run_id": "20261202T180000Z_8f1a97f",
  "chunks_uri": "20261202T180000Z_8f1a97f/chunks.parquet",
  "index_uri": "20261202T180000Z_8f1a97f/index.duckdb",
  "manifest_uri": "20261202T180000Z_8f1a97f/run_manifest.json",
  "eval_report_uri": "20261202T180000Z_8f1a97f/eval_report.json",
  "quarantine_uri": "20261202T180000Z_8f1a97f/quarantine.parquet",
  "duckdb_storage_version": "v1.5.0",
  "embedding_model": "BAAI/bge-small-en-v1.5"
}
```

Local releases store relative paths resolved against `releases/` (portable across Docker bind mounts); S3 releases store `s3://<bucket>/<prefix>/releases/<run_id>/...` URIs.

---

## 5. FastAPI Serving Contract (`src/medcover/api.py`)

Interactive OpenAPI documentation is served at `GET /docs`.

### `GET /health`
Returns `200 OK` with live corpus and runtime metadata:
- `status` (`"ok"`), `run_id`, `chunk_count`, `doc_count`, `active_docs`, `retired_docs` (evaluated live via `active_chunks`), `duckdb_version`, `embedding_model`.

### `POST /retrieve`
Keyless hybrid BM25 + cosine RRF retrieval endpoint.
- **Request fields:** `query` (required non-blank string), `top_k` (`1..50`, default `5`), `as_of_date` (`YYYY-MM-DD`, defaults to today; `null` disables temporal filtering), `hcpcs_code`, `icd10_code`, `doc_type` (`NCD` | `LCD` | `ARTICLE`), `mac_jurisdiction` (includes nationwide NCDs).
- **Response fields:** `query`, `as_of_date`, `chunks[]` (full Gold metadata plus `bm25_score`, `bm25_rank`, `cosine_distance`, `vec_rank`, `rrf_score`).

### `POST /ask`
Stateless RAG synthesis endpoint extending `POST /retrieve`:
- **Additional request fields:** `provider` (`ollama` default | `openai` | `anthropic` | `gemini`), `model` (optional; cloud names validated against `^[A-Za-z0-9._-]{1,64}$`, Ollama allows `name:tag` up to 64 chars).
- **Header:** `X-LLM-API-Key` (required for `openai`/`anthropic`/`gemini`, omitted for local `ollama`; kept strictly in memory and never logged or persisted).
- **Response fields:** `query`, `provider`, `model`, `answer`, `cited_doc_ids`, `ungrounded_doc_ids`, `citations_verified` (citation-provenance check only, not clinical accuracy), `disclaimer`, `chunks[]`.
