"""Hybrid DuckDB BM25 + cosine RRF retrieval and stateless BYO-key httpx RAG synthesis."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, Self

import duckdb
import httpx
import pyarrow as pa
from fastembed import TextEmbedding
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from medcover.config import Settings, get_settings
from medcover.contracts import DocType, parse_optional_str
from medcover.sql import load_sql

EmbedFn = Callable[[Sequence[str]], list[list[float]]]
LLMProvider = Literal["openai", "anthropic", "gemini", "ollama"]

_DEFAULT_MODELS: dict[LLMProvider, str] = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-haiku-latest",
    "gemini": "gemini-2.5-flash",
    "ollama": "gemma4:12b",
}

_MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_OLLAMA_MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}(?::[A-Za-z0-9._-]{1,32})?$")
_BRACKET_GROUP_RE = re.compile(r"\[([^\[\]\n]{1,80})\](?!\()")
_POLICY_ID_RE = re.compile(r"^[A-Za-z]+[0-9][A-Za-z0-9._-]*$")

_INFORMATIONAL_DISCLAIMER = (
    "Informational summary of retrieved CMS coverage policies only; "
    "citations_verified checks citation provenance, not clinical or legal accuracy."
)

_SYSTEM_PROMPT = (
    "You are a Medicare coverage policy assistant. Answer strictly from the provided "
    "CMS Medicare Coverage Database excerpts. Cite every factual claim inline with "
    "exact bracketed policy doc_id tags from the context (for example [L33822], "
    "[A56542], or [NCD220.6]). Do not cite any policy ID that is not present in the "
    "excerpts. If the excerpts do not answer the question, state that clearly."
)


def validate_model_name(model: str, *, allow_tag: bool = False) -> str:
    """Validate an LLM model identifier against the strict character policy.

    Inputs: non-empty model identifier string and optional ``allow_tag`` flag for local Ollama
    ``name:tag`` syntax (sent strictly in JSON body, never interpolated into URLs).
    Output grain: single stripped, validated model string.
    Invariants: rejects path traversal, query strings, whitespace, and strings >64 chars.
    """
    cleaned = model.strip()
    if allow_tag:
        if len(cleaned) > 64 or ".." in cleaned or not _OLLAMA_MODEL_NAME_RE.match(cleaned):
            msg = "model must match ^[A-Za-z0-9._-]{1,64}(:[A-Za-z0-9._-]{1,32})?$ (max 64 chars)"
            raise ValueError(msg)
        return cleaned

    if not _MODEL_NAME_RE.match(cleaned):
        msg = "model must match ^[A-Za-z0-9._-]{1,64}$"
        raise ValueError(msg)
    return cleaned


class RetrieveRequest(BaseModel):
    """Typed search query and metadata filters for hybrid DuckDB retrieval."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "query": (
                        "How many weeks of conservative therapy are required "
                        "before lumbar spine MRI?"
                    ),
                    "top_k": 5,
                    "as_of_date": "2026-01-01",
                    "hcpcs_code": "72148",
                }
            ]
        }
    )

    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    as_of_date: date | None = Field(default_factory=date.today)
    hcpcs_code: str | None = Field(default=None)
    icd10_code: str | None = Field(default=None)
    doc_type: DocType | None = Field(default=None)
    mac_jurisdiction: str | None = Field(default=None)

    @field_validator("query")
    @classmethod
    def _strip_non_empty_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            msg = "query must not be blank"
            raise ValueError(msg)
        return cleaned

    @field_validator("hcpcs_code", "icd10_code", mode="before")
    @classmethod
    def _normalize_code(cls, value: Any) -> str | None:
        cleaned = parse_optional_str(value)
        return cleaned.upper() if cleaned is not None else None

    @field_validator("doc_type", mode="before")
    @classmethod
    def _normalize_doc_type(cls, value: Any) -> str | None:
        cleaned = parse_optional_str(value)
        return cleaned.upper() if cleaned is not None else None

    @field_validator("mac_jurisdiction", mode="before")
    @classmethod
    def _normalize_mac(cls, value: Any) -> str | None:
        return parse_optional_str(value)


class RetrievedChunk(BaseModel):
    """Single Gold policy chunk ranked by hybrid BM25 + cosine Reciprocal Rank Fusion."""

    chunk_id: str
    doc_id: str
    doc_type: DocType
    version: int
    chunk_index: int
    title: str
    section_heading: str
    chunk_text: str
    token_count: int
    hcpcs_codes: list[str]
    icd10_codes: list[str]
    mac_jurisdiction: str | None
    effective_date: date
    retired_date: date | None
    valid_to: date | None = None
    bm25_score: float | None = None
    bm25_rank: int | None = None
    cosine_distance: float | None = None
    vec_rank: int | None = None
    rrf_score: float


class RetrieveResponse(BaseModel):
    """Ranked hybrid retrieval result set with filter provenance."""

    query: str
    as_of_date: date | None
    chunks: list[RetrievedChunk]


class AskRequest(RetrieveRequest):
    """Request payload for stateless RAG synthesis over retrieved policies."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "query": (
                        "How many weeks of conservative therapy are required "
                        "before lumbar spine MRI and what are the red flag exceptions?"
                    ),
                    "top_k": 5,
                    "as_of_date": "2026-01-01",
                    "provider": "ollama",
                    "model": "gemma4:12b",
                }
            ]
        }
    )

    provider: LLMProvider = Field(default="ollama")
    model: str | None = Field(default=None)

    @field_validator("model", mode="before")
    @classmethod
    def _clean_optional_model(cls, value: Any) -> str | None:
        return parse_optional_str(value)

    @model_validator(mode="after")
    def _validate_provider_model(self) -> Self:
        if self.model is not None:
            self.model = validate_model_name(
                self.model,
                allow_tag=(self.provider == "ollama"),
            )
        return self


class AskResponse(BaseModel):
    """RAG answer with deterministic citation-provenance verification metadata."""

    query: str
    provider: LLMProvider
    model: str
    answer: str
    cited_doc_ids: list[str]
    ungrounded_doc_ids: list[str]
    citations_verified: bool
    disclaimer: str = Field(default=_INFORMATIONAL_DISCLAIMER)
    chunks: list[RetrievedChunk]


class HybridRetriever:
    """Shared read-only DuckDB hybrid BM25 + vector RRF retriever over Gold ``index.duckdb``."""

    def __init__(
        self,
        index_path: Path,
        *,
        settings: Settings | None = None,
        embed_fn: EmbedFn | None = None,
    ) -> None:
        """Initialize a shared read-only retriever bound to a pre-built Gold ``index.duckdb``.

        Inputs: path to pre-indexed ``index.duckdb``, optional ``Settings``, optional ``embed_fn``.
        Output grain: reusable retriever holding one read-only DuckDB connection (using per-query
        ``.cursor()`` handles) and lazy-cached ONNX embedder.
        Invariants: never mutates ``index.duckdb``, caps DuckDB ``memory_limit`` and ``threads``,
        and loads pre-baked ``fts`` once at initialization.
        """
        if not index_path.exists():
            msg = f"Gold DuckDB index not found: {index_path}"
            raise FileNotFoundError(msg)
        self._index_path = index_path
        self._settings = settings if settings is not None else get_settings()
        self._embed_fn = embed_fn
        self._model: TextEmbedding | None = None
        self._sql = load_sql("hybrid_search.sql")

        config: dict[str, str | bool | int | float | list[str]] = {
            "memory_limit": self._settings.duckdb_memory_limit,
            "threads": self._settings.duckdb_threads,
        }
        ext_dir = self._settings.resolved_duckdb_extension_dir()
        if ext_dir is not None:
            config["extension_directory"] = str(ext_dir.resolve())

        self._con: duckdb.DuckDBPyConnection | None = duckdb.connect(
            str(self._index_path),
            read_only=True,
            config=config,
        )
        try:
            self._con.execute("LOAD fts")
        except Exception:
            self.close()
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Close the shared read-only DuckDB connection idempotently.

        Inputs: none.
        Output grain: ``None``.
        Invariants: safe to call multiple times (e.g., FastAPI lifespan shutdown).
        """
        if self._con is not None:
            self._con.close()
            self._con = None

    def cursor(self) -> duckdb.DuckDBPyConnection:
        """Create a lightweight read-only DuckDB cursor from the shared connection.

        Inputs: none.
        Output grain: single ``DuckDBPyConnection`` cursor for per-request queries.
        Invariants: raises ``RuntimeError`` if the retriever has been closed.
        """
        if self._con is None:
            msg = "HybridRetriever connection is closed"
            raise RuntimeError(msg)
        return self._con.cursor()

    def search(self, request: RetrieveRequest) -> RetrieveResponse:
        """Run metadata-filtered BM25 + cosine RRF retrieval against shared read-only DuckDB.

        Inputs: validated ``RetrieveRequest`` containing query text, ``top_k``, and filters.
        Output grain: ``RetrieveResponse`` with up to ``top_k`` ranked ``RetrievedChunk`` rows.
        Invariants: uses a per-call ``.cursor()``; enforces SCD2 ``[effective_date, valid_to)``
        containment whenever ``as_of_date`` is provided.
        """
        query_embedding = self._embed_query(request.query)
        candidate_limit = max(request.top_k * 4, 25)
        params_table = _build_search_params_table(
            request=request,
            query_embedding=query_embedding,
            embedding_dim=self._settings.embedding_dim,
            rrf_k=self._settings.rrf_k,
            candidate_limit=candidate_limit,
        )

        cur = self.cursor()
        try:
            cur.register("search_params", params_table)
            rows = cur.sql(self._sql).to_arrow_table().to_pylist()
        finally:
            cur.close()

        chunks = [_row_to_chunk(row) for row in rows]
        return RetrieveResponse(
            query=request.query,
            as_of_date=request.as_of_date,
            chunks=chunks,
        )

    def warmup(self) -> None:
        """Eagerly load the FastEmbed ONNX model into memory when no custom ``embed_fn`` is set.

        Inputs: none.
        Output grain: ``None``.
        Invariants: no-op when ``embed_fn`` is injected or the model is already initialized.
        """
        if self._embed_fn is None and self._model is None:
            cache_dir = self._settings.resolved_fastembed_cache_dir()
            self._model = TextEmbedding(
                model_name=self._settings.embedding_model,
                cache_dir=str(cache_dir) if cache_dir is not None else None,
            )

    def _embed_query(self, query: str) -> list[float]:
        if self._embed_fn is not None:
            vectors = self._embed_fn([query])
        else:
            self.warmup()
            assert self._model is not None
            vectors = [list(vec.tolist()) for vec in self._model.embed([query])]

        if len(vectors) != 1 or len(vectors[0]) != self._settings.embedding_dim:
            msg = f"Query embedder must return 1 vector of dim {self._settings.embedding_dim}"
            raise ValueError(msg)
        return [float(val) for val in vectors[0]]


def retrieve_chunks(
    request: RetrieveRequest,
    *,
    settings: Settings | None = None,
    index_path: Path | None = None,
    embed_fn: EmbedFn | None = None,
) -> RetrieveResponse:
    """Execute a single hybrid retrieval query against Gold ``index.duckdb``.

    Inputs: ``RetrieveRequest`` plus optional ``Settings``, explicit ``index_path``, and embedder.
    Output grain: ``RetrieveResponse`` ordered by descending RRF score.
    Invariants: opens ``index.duckdb`` strictly read-only and closes the connection on return.
    """
    resolved_settings = settings if settings is not None else get_settings()
    resolved_index = (
        index_path if index_path is not None else resolved_settings.gold_dir / "index.duckdb"
    )
    with HybridRetriever(
        resolved_index, settings=resolved_settings, embed_fn=embed_fn
    ) as retriever:
        return retriever.search(request)


def verify_citations(
    answer: str,
    retrieved_chunks: Sequence[RetrievedChunk],
) -> tuple[list[str], list[str], bool]:
    """Verify every bracketed policy citation in an LLM answer against retrieved ``doc_id`` values.

    Inputs: generated answer string and sequence of retrieved chunks provided as context.
    Output grain: ``(cited_doc_ids, ungrounded_doc_ids, citations_verified)`` tuple.
    Invariants: verifies citation provenance only (not clinical accuracy); deduplicates cited IDs
    in appearance order; requires zero ungrounded IDs and at least one retrieved citation whenever
    ``retrieved_chunks`` is non-empty.
    """
    allowed = {chunk.doc_id.upper(): chunk.doc_id for chunk in retrieved_chunks}
    cited: list[str] = []
    seen: set[str] = set()

    for match in _BRACKET_GROUP_RE.finditer(answer):
        for raw_token in re.split(r"[,;]", match.group(1)):
            token = raw_token.strip()
            if not token or not _POLICY_ID_RE.match(token):
                continue
            key = token.upper()
            if key not in seen:
                seen.add(key)
                cited.append(allowed.get(key, token))

    ungrounded = [doc_id for doc_id in cited if doc_id.upper() not in allowed]
    if not retrieved_chunks:
        verified = len(ungrounded) == 0
    else:
        verified = bool(cited) and len(ungrounded) == 0
    return cited, ungrounded, verified


def synthesize_answer(
    query: str,
    chunks: Sequence[RetrievedChunk],
    *,
    provider: LLMProvider,
    api_key: str | None = None,
    model: str | None = None,
    ollama_base_url: str = "http://127.0.0.1:11434",
    http_client: httpx.Client | None = None,
    timeout_seconds: float | None = None,
) -> AskResponse:
    """Synthesize a cited Medicare coverage summary via stateless ``httpx`` request.

    Inputs: question, retrieved chunks, LLM provider (cloud BYO-key or local ``ollama``),
    optional in-memory BYO API key (required for cloud providers), optional model, and Ollama URL.
    Output grain: ``AskResponse`` with deterministic ``citations_verified`` provenance status.
    Invariants: validates ``model`` before request construction (strict URL-safe regex for cloud
    providers); ``api_key`` stays strictly in memory on outbound request headers and is never
    logged, cached, persisted, or echoed in exceptions or responses.
    """
    if provider == "ollama":
        cleaned_key = ""
    else:
        cleaned_key = (api_key or "").strip()
        if not cleaned_key:
            msg = "X-LLM-API-Key header must be non-empty"
            raise ValueError(msg)

    raw_model = parse_optional_str(model)
    resolved_model = (
        validate_model_name(raw_model, allow_tag=(provider == "ollama"))
        if raw_model is not None
        else _DEFAULT_MODELS[provider]
    )
    resolved_timeout = (
        timeout_seconds
        if timeout_seconds is not None
        else (120.0 if provider == "ollama" else 30.0)
    )
    user_prompt = _build_user_prompt(query, chunks)
    url, headers, payload = _build_provider_request(
        provider=provider,
        model=resolved_model,
        api_key=cleaned_key,
        user_prompt=user_prompt,
        ollama_base_url=ollama_base_url,
    )

    try:
        if http_client is not None:
            response = http_client.post(
                url, headers=headers, json=payload, timeout=resolved_timeout
            )
        else:
            with httpx.Client(timeout=resolved_timeout) as client:
                response = client.post(url, headers=headers, json=payload)
    except httpx.HTTPError as exc:
        msg = f"LLM provider '{provider}' transport error: {type(exc).__name__}"
        raise RuntimeError(msg) from None

    if response.status_code >= 400:
        msg = f"LLM provider '{provider}' returned HTTP {response.status_code}"
        raise RuntimeError(msg)

    answer = _extract_provider_text(provider, response.json())
    cited, ungrounded, verified = verify_citations(answer, chunks)
    return AskResponse(
        query=query,
        provider=provider,
        model=resolved_model,
        answer=answer,
        cited_doc_ids=cited,
        ungrounded_doc_ids=ungrounded,
        citations_verified=verified,
        chunks=list(chunks),
    )


def _build_search_params_table(
    *,
    request: RetrieveRequest,
    query_embedding: Sequence[float],
    embedding_dim: int,
    rrf_k: int,
    candidate_limit: int,
) -> pa.Table:
    schema = pa.schema(
        [
            pa.field("query_text", pa.string(), nullable=False),
            pa.field("query_embedding", pa.list_(pa.float32(), embedding_dim), nullable=False),
            pa.field("as_of_date", pa.date32(), nullable=True),
            pa.field("hcpcs_code", pa.string(), nullable=True),
            pa.field("icd10_code", pa.string(), nullable=True),
            pa.field("doc_type", pa.string(), nullable=True),
            pa.field("mac_jurisdiction", pa.string(), nullable=True),
            pa.field("rrf_k", pa.int64(), nullable=False),
            pa.field("candidate_limit", pa.int64(), nullable=False),
            pa.field("top_k", pa.int64(), nullable=False),
        ]
    )
    return pa.Table.from_pylist(
        [
            {
                "query_text": request.query,
                "query_embedding": list(query_embedding),
                "as_of_date": request.as_of_date,
                "hcpcs_code": request.hcpcs_code,
                "icd10_code": request.icd10_code,
                "doc_type": request.doc_type,
                "mac_jurisdiction": request.mac_jurisdiction,
                "rrf_k": rrf_k,
                "candidate_limit": candidate_limit,
                "top_k": request.top_k,
            }
        ],
        schema=schema,
    )


def _row_to_chunk(row: dict[str, Any]) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=str(row["chunk_id"]),
        doc_id=str(row["doc_id"]),
        doc_type=row["doc_type"],
        version=int(row["version"]),
        chunk_index=int(row["chunk_index"]),
        title=str(row["title"]),
        section_heading=str(row["section_heading"]),
        chunk_text=str(row["chunk_text"]),
        token_count=int(row["token_count"]),
        hcpcs_codes=[str(code) for code in (row["hcpcs_codes"] or ())],
        icd10_codes=[str(code) for code in (row["icd10_codes"] or ())],
        mac_jurisdiction=parse_optional_str(row["mac_jurisdiction"]),
        effective_date=row["effective_date"],
        retired_date=row["retired_date"],
        valid_to=row["valid_to"],
        bm25_score=float(row["bm25_score"]) if row["bm25_score"] is not None else None,
        bm25_rank=int(row["bm25_rank"]) if row["bm25_rank"] is not None else None,
        cosine_distance=(
            float(row["cosine_distance"]) if row["cosine_distance"] is not None else None
        ),
        vec_rank=int(row["vec_rank"]) if row["vec_rank"] is not None else None,
        rrf_score=float(row["rrf_score"]),
    )


def _build_user_prompt(query: str, chunks: Sequence[RetrievedChunk]) -> str:
    if not chunks:
        return f"Question: {query}\n\nRetrieved Context: (no matching policy chunks)"

    blocks: list[str] = []
    for chunk in chunks:
        codes = ", ".join(chunk.hcpcs_codes[:10]) if chunk.hcpcs_codes else "none"
        valid_to = chunk.valid_to.isoformat() if chunk.valid_to is not None else "open"
        blocks.append(
            f"[{chunk.doc_id}] ({chunk.doc_type} v{chunk.version}, "
            f"Effective: {chunk.effective_date.isoformat()}, "
            f"Valid To: {valid_to}, HCPCS: {codes})\n"
            f"Title: {chunk.title}\n"
            f"Section: {chunk.section_heading}\n"
            f"{chunk.chunk_text}"
        )
    context = "\n\n---\n\n".join(blocks)
    return f"Question: {query}\n\nRetrieved Context:\n{context}"


def _build_provider_request(
    *,
    provider: LLMProvider,
    model: str,
    api_key: str,
    user_prompt: str,
    ollama_base_url: str,
) -> tuple[str, dict[str, str], dict[str, Any]]:
    if provider == "openai":
        return (
            "https://api.openai.com/v1/chat/completions",
            {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            {
                "model": model,
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            },
        )
    if provider == "anthropic":
        return (
            "https://api.anthropic.com/v1/messages",
            {
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            {
                "model": model,
                "max_tokens": 1024,
                "temperature": 0.0,
                "system": _SYSTEM_PROMPT,
                "messages": [{"role": "user", "content": user_prompt}],
            },
        )
    if provider == "ollama":
        return (
            f"{ollama_base_url.rstrip('/')}/api/chat",
            {"Content-Type": "application/json"},
            {
                "model": model,
                "stream": False,
                "options": {"temperature": 0.0},
                "messages": [
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            },
        )
    return (
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        {
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        },
        {
            "systemInstruction": {"parts": [{"text": _SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.0},
        },
    )


def _extract_provider_text(provider: LLMProvider, body: Any) -> str:
    if not isinstance(body, dict):
        msg = f"Unexpected non-object JSON payload from LLM provider '{provider}'"
        raise RuntimeError(msg)

    if provider == "openai":
        choices = body.get("choices")
        if isinstance(choices, list) and choices:
            content = choices[0].get("message", {}).get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()
    elif provider == "anthropic":
        content_blocks = body.get("content")
        if isinstance(content_blocks, list):
            parts = [
                block.get("text", "")
                for block in content_blocks
                if isinstance(block, dict) and block.get("type") == "text"
            ]
            joined = "\n".join(part for part in parts if part).strip()
            if joined:
                return joined
    elif provider == "ollama":
        message = body.get("message")
        if isinstance(message, dict):
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()
    else:
        candidates = body.get("candidates")
        if isinstance(candidates, list) and candidates:
            parts = candidates[0].get("content", {}).get("parts", [])
            if isinstance(parts, list):
                joined = "\n".join(
                    str(part.get("text", "")) for part in parts if isinstance(part, dict)
                ).strip()
                if joined:
                    return joined

    msg = f"LLM provider '{provider}' response contained no answer text"
    raise RuntimeError(msg)
