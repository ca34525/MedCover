# MedCover Architecture

This document explains how MedCover transforms raw CMS Medicare Coverage Database (MCD) releases into versioned, quality-gated, hybrid-searchable RAG artifacts, and documents the explicit seams for full-corpus production scale-out.

---

## 1. End-to-End System Flow

```mermaid
flowchart TD
    subgraph Ingest["Ingestion Layer (bronze.py)"]
        ZIP["CMS Bulk ZIPs / CSVs (NCD, LCD, Article, Crosswalks)"] --> BDocs["bronze/raw_documents.parquet (grain: doc_id, version)"]
        ZIP --> BCodes["bronze/raw_code_crosswalks.parquet (covered HCPCS & ICD-10)"]
    end

    subgraph Silver["Silver Layer (silver.py + silver_policies.sql)"]
        BDocs --> Parse["HTML to ATX Markdown (headings + pipe tables)"]
        Parse -->|Valid| Join["sql/silver_policies.sql: LIST(DISTINCT code) + SCD2 valid_to"]
        BCodes --> Join
        Parse -->|Malformed| Quar["silver/quarantine.parquet (explicit failure_reason)"]
        Join --> SPol["silver/policies.parquet (grain: doc_id, version)"]
    end

    subgraph Gold["Gold Layer (gold.py + build_index.sql)"]
        SPol --> Chunk["Section-Aware, Table-Safe Chunker (450 soft / 900 hard cap)"]
        Chunk --> Hash["chunk_sha256 Content Join (reuse unchanged prior vectors)"]
        Hash --> Embed["FastEmbed CPU ONNX: BAAI/bge-small-en-v1.5 (384-dim)"]
        Embed --> GParq["gold/chunks.parquet (grain: doc_id, version, chunk_index)"]
        GParq --> Duck["sql/build_index.sql + FTS PRAGMA -> gold/index.duckdb"]
        GParq --> Manifest["gold/run_manifest.json (immutable build lineage)"]
    end

    subgraph WAP["Write-Audit-Publish (quality.py, eval.py, publish.py)"]
        GParq & Duck & Quar & Manifest --> Stage["Stage in releases/.staging-run_id/"]
        Stage --> Audit["PyArrow Contracts + dq_invariants.sql + FTS Check + Eval Gate"]
        Audit -->|All Pass| Promote["Atomic Promote -> releases/run_id/ + latest.json"]
        Audit -->|Any Failure| Abort["Clean Staging & Exit Non-Zero (latest.json untouched)"]
    end

    subgraph Serve["Stateless Serving (api.py, retrieve.py, Dockerfile)"]
        Promote --> Lifespan["FastAPI Lifespan: resolve run_id or latest.json, 1 read_only DuckDB"]
        Lifespan --> Endpoints["/health · /retrieve · /ask · /docs"]
    end
```

---

## 2. Explicit Module & SQL Boundaries

All pipeline stages map onto cohesive single-responsibility modules under `src/medcover/`, and all relational joins, DDL, DQ assertions, and hybrid retrieval queries live in `src/medcover/sql/` loaded via `importlib.resources.files("medcover.sql")`:

| Layer | Module | Packaged SQL | Core Responsibility |
| --- | --- | --- | --- |
| Configuration & Contracts | `config.py`, `contracts.py` | — | Typed `MEDCOVER_*` settings, canonical PyArrow schemas, `RunManifest`, `LatestRelease`, scalar parsers |
| Bronze | `bronze.py` | — | Nested `_CSV.ZIP` streaming, UTF-8/cp1252 decoding, covered-only code normalization, `(doc_id, version)` upsert |
| Silver | `silver.py` | `silver_policies.sql` | DOM-based HTML-to-Markdown conversion, quarantine routing, `LIST(DISTINCT code)` aggregation, SCD2 `valid_to` |
| Gold | `gold.py` | `build_index.sql` | Heading/table-safe chunking, incremental `chunk_sha256` embedding, pre-built DuckDB FTS + temporal macros |
| Audit & Eval | `quality.py`, `eval.py` | `dq_invariants.sql` | Arrow contract checks, vectorized SQL invariants, read-only index sync, `Recall@5`/MRR/temporal eval |
| Delivery | `publish.py`, `cli.py` | — | Staged local/S3 WAP promotion, atomic `latest.json`, Markdown scorecard generation, thin CLI |
| Serving | `retrieve.py`, `api.py` | `hybrid_search.sql` | Shared read-only DuckDB hybrid BM25 + cosine RRF retrieval, zero-trust `/ask`, Swagger `/docs` |

---

## 3. Core Data Engineering Invariants

### Strict Grain & Anti-Fan-Out Code Arrays
- **Bronze & Silver:** Strictly unique on `(doc_id, version)`. Historical versions are preserved via upsert and never overwritten in place.
- **Crosswalk Safety:** CMS Billing Articles and LCDs attach many HCPCS/CPT and ICD-10 diagnosis codes to a single policy version. Joining 1-to-many crosswalk rows directly onto policy text causes severe row fan-out and corrupts BM25 term frequencies. Instead, `sql/silver_policies.sql` aggregates covered codes into sorted deduplicated arrays (`hcpcs_codes VARCHAR[]`, `icd10_codes VARCHAR[]`) via `LIST(DISTINCT code ORDER BY code)`.
- **Covered-Only Diagnosis Scope:** Files containing `noncovered` in their name (such as `article_x_icd10_noncovered.csv`) are explicitly excluded during Bronze ingestion so non-covered diagnosis codes never pollute `icd10_codes`.

### Timeless SCD Type 2 Validity Windows (`[effective_date, valid_to)`)
Materializing an `is_active` boolean column decays the moment a future retirement date passes and fails when a policy is revised (`v11 → v12`) without CMS back-filling `retired_date` on `v11`.

Instead, `sql/silver_policies.sql` computes a half-open validity interval `[effective_date, valid_to)`:
- `next_effective_date = LEAD(effective_date) OVER (PARTITION BY doc_id ORDER BY version ASC)`
- `valid_to = LEAST(retired_date, next_effective_date)` (handling nulls gracefully)
- `retired_date` is retained solely for provenance; no `is_active` column exists anywhere in Silver or Gold.

At query time, `chunks_as_of(as_of_date)` and `sql/hybrid_search.sql` enforce:

```sql
effective_date <= as_of_date
AND (valid_to IS NULL OR valid_to > as_of_date)
```

This guarantees **zero dual-version leakage** on any `as_of_date` (e.g., `2021-06-01` resolves strictly `L33822 v11`, while `2022-04-01` resolves strictly `L33822 v12`) and supports historical point-in-time audits cleanly.

### Structure-Preserving Parsing & Two-Tier Chunk Budgeting
- CMS policy HTML relies heavily on tables for coverage criteria, blood-gas thresholds, and modifier rules. `silver.py` parses the DOM once with BeautifulSoup (`<script>`/`<style>`/`<noscript>` stripped) and converts to ATX Markdown (`#`, `##`, `###`) with intact Markdown pipe tables.
- `gold.py` splits on heading boundaries first, then packs blocks to a **soft budget** (`chunk_token_limit = 450`, `chunk_token_overlap = 60` for prose only — never slicing Markdown tables for overlap). Large tables repeat their header rows across splits without tearing a row in half.
- Because real CMS tables occasionally contain wide single rows exceeding 450 tokens, DQ enforces a separate **hard ceiling** (`max_chunk_tokens = 900`), preventing false WAP build failures while still guarding against runaway chunks.

### Incremental Content-Addressed Embedding (`chunk_sha256`)
- `chunk_sha256` is computed strictly over `(embedding_model, title, section_heading, chunk_text)`.
- Metadata-only updates (such as adding a `retired_date`, closing `valid_to`, or updating billing-code arrays) reuse existing vectors without paying ONNX inference cost.
- Prior Gold vectors are loaded once and intra-build duplicates are embedded once; repeat builds on unchanged inputs report `chunks_embedded == 0`.

---

## 4. Write-Audit-Publish (WAP) & Canary Control

1. **Write (Staging):** `publish.py` copies `chunks.parquet`, `index.duckdb`, `quarantine.parquet`, and immutable `run_manifest.json` into an isolated `.staging-<run_id>-<uuid>/` directory.
2. **Audit:** Runs all three verification layers before any release promotion:
   - Exact PyArrow schema, type, nullability, and composite key grain checks (`contracts.py`).
   - Vectorized `sql/dq_invariants.sql` checks (unique grain, zero empty text, zero null/NaN/wrong-dim embeddings, valid dates, zero overlapping SCD2 versions, zero quarantined docs in Gold, `token_count` in `(0, max_chunk_tokens]`, `quarantine_rate <= 0.10`).
   - Read-only `index.duckdb` FTS + row-count alignment and `eval.py` golden query evaluation (`Recall@5 >= 0.85`, `temporal_filter_violations == 0`, `forbidden_doc_violations == 0`), writing `eval_report.json` separately so `run_manifest.json` stays immutable.
3. **Publish:** Only on unanimous pass (and non-`--dry-run`) are the five release files moved/uploaded to `releases/<run_id>/`, followed by an atomic write of `latest.json`. Any failure cleans up staging, exits non-zero, and leaves prior `latest.json` and release directories byte-for-byte untouched.
4. **Canary / Rollback Pinning:** The FastAPI service checks `MEDCOVER_DATA_RUN_ID` first before falling back to `latest.json`. Pinning an explicit `run_id` lets operators roll forward or roll back cleanly without mutating historical releases.

---

## 5. Hybrid Retrieval, Offline Container & Zero-Trust `/ask`

- **Single-Query Hybrid RRF (`sql/hybrid_search.sql`):** Pre-filters chunks by `as_of_date`, `hcpcs_code`, `icd10_code`, `doc_type`, and `mac_jurisdiction` (always keeping nationwide `NCD` rows alongside matching regional MAC LCDs/Articles). Ranks top lexical candidates with DuckDB `fts_main_chunks.MATCH_BM25` and top semantic candidates with `ARRAY_COSINE_DISTANCE(embedding, query_embedding)`, then fuses them via Reciprocal Rank Fusion (`1/(60 + rank_bm25) + 1/(60 + rank_vec)`).
- **Shared Read-Only Serving (`api.py`):** Opens **one shared `read_only=True` DuckDB connection** during FastAPI `lifespan` with explicit `memory_limit` (`1GB`) and `threads` (`2`) caps, issuing lightweight `.cursor()` handles per request. FTS is built exclusively at Gold build time — never at API startup.
- **Zero-Download Container (`Dockerfile`):** Multi-stage Python 3.12 + `uv` build installs `medcover` non-editably and pre-bakes both `BAAI/bge-small-en-v1.5` ONNX weights and the DuckDB `fts` extension matching `uv.lock`. Runtime runs as non-root user `medcover` (uid `10001`) with `HF_HUB_OFFLINE=1`.
- **Hardened `/ask`:** Supports keyless local `ollama` (default `gemma4:12b`) and BYO-key cloud providers (`openai`, `anthropic`, `gemini`) via timeout-bounded `httpx` JSON calls. Caller-supplied `model` names pass strict regex validation before request/URL construction; `X-LLM-API-Key` stays strictly in memory and is never logged, cached, persisted, or echoed in error responses; deterministic `verify_citations()` checks citation provenance (`citations_verified`) with an explicit informational-only disclaimer.

---

## 6. Known Full-Corpus Scale-Out Seams

Per `SPEC.md` §7, MedCover keeps v1 lean and inspectable while identifying three explicit evolutions for large multi-decade full-corpus deployments:

1. **Many-to-Many MAC Contractors:** Real CMS bulk tables map LCDs and Articles to multiple contractors through `lcd_x_contractor` and `article_x_contractor` (common on joint DME MAC policies). Today MedCover concatenates sorted contractor business names into `mac_jurisdiction` and matches case-insensitively with `CONTAINS(...)`. At full scale, modeling `mac_jurisdictions VARCHAR[]` keyed by official contractor/jurisdiction code eliminates substring ambiguity and supports exact state-to-MAC routing.
2. **LCD ↔ Billing Article Crosswalk Propagation:** CMS increasingly places the bulk of HCPCS/CPT and covered ICD-10 codes on companion Billing and Coding Articles linked via `*_related_documents`, leaving parent LCD crosswalk tables sparse. Propagating linked Article codes onto parent LCDs during Silver aggregation improves code-filtered recall when callers restrict `doc_type = 'LCD'`.
3. **High-Cardinality Code Normalization:** Certain CMS Billing Articles list 1,000–15,000 covered ICD-10 codes. At 100k+ Gold chunks, repeating large code arrays on every chunk increases Parquet/DuckDB footprint and JSON payload size. Normalizing billing codes into a `(doc_id, version)` lookup table inside `index.duckdb` (joined at query/projection time) keeps chunk rows compact while preserving exact filtering semantics.
