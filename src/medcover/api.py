"""Thin FastAPI service exposing /health, /retrieve, /ask, and built-in Swagger /docs."""

from __future__ import annotations

import os
import re
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse
from urllib.request import url2pathname
from uuid import uuid4

import boto3
import duckdb
import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

from medcover import __version__
from medcover.config import Settings, get_settings
from medcover.contracts import LatestRelease, RunManifest
from medcover.retrieve import (
    AskRequest,
    AskResponse,
    EmbedFn,
    HybridRetriever,
    RetrieveRequest,
    RetrieveResponse,
    synthesize_answer,
)

_RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


class HealthResponse(BaseModel):
    """Live health and active-corpus telemetry returned by ``GET /health``."""

    status: Literal["ok"] = "ok"
    run_id: str
    chunk_count: int = Field(ge=0)
    doc_count: int = Field(ge=0)
    active_docs: int = Field(ge=0)
    retired_docs: int = Field(ge=0)
    duckdb_version: str
    embedding_model: str


@dataclass(frozen=True)
class _ServingState:
    run_id: str
    embedding_model: str
    manifest: RunManifest
    retriever: HybridRetriever
    ollama_base_url: str
    ollama_timeout_seconds: float
    http_client: httpx.Client | None = None


def create_app(
    settings: Settings | None = None,
    *,
    embed_fn: EmbedFn | None = None,
    s3_client: Any | None = None,
    http_client: httpx.Client | None = None,
    temp_dir: Path | None = None,
) -> FastAPI:
    """Create the stateless MedCover FastAPI application with shared read-only DuckDB lifespan.

    Inputs: optional ``Settings`` (loaded via ``get_settings()`` at startup when omitted), plus
    optional injectable ``embed_fn``, ``s3_client``, ``http_client``, and ``temp_dir`` for testing.
    Output grain: configured ``FastAPI`` application exposing ``/health``, ``/retrieve``, ``/ask``,
    and built-in Swagger UI at ``/docs``.
    Invariants: opens one shared ``read_only=True`` DuckDB connection in lifespan, never rebuilds
    FTS at runtime, and keeps ``X-LLM-API-Key`` strictly in memory on outbound ``httpx`` calls.
    """

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        resolved_settings = settings if settings is not None else get_settings()
        index_path, manifest, hint_model = _resolve_serving_artifacts(
            resolved_settings,
            s3_client=s3_client,
            temp_dir=temp_dir,
        )
        retriever = HybridRetriever(
            index_path,
            settings=resolved_settings,
            embed_fn=embed_fn,
        )
        try:
            retriever.warmup()
            embedding_model = _resolve_index_embedding_model(retriever, fallback=hint_model)
            application.state.serving = _ServingState(
                run_id=manifest.run_id,
                embedding_model=embedding_model,
                manifest=manifest,
                retriever=retriever,
                ollama_base_url=resolved_settings.ollama_base_url,
                ollama_timeout_seconds=resolved_settings.ollama_timeout_seconds,
                http_client=http_client,
            )
            yield
        finally:
            retriever.close()

    application = FastAPI(
        title="MedCover API",
        version=__version__,
        description=(
            "Stateless hybrid retrieval and RAG over the CMS Medicare Coverage Database. "
            "Use POST /retrieve for keyless hybrid search, or POST /ask with local Ollama "
            "(default gemma4:12b, no key needed) or cloud providers via an in-memory "
            "X-LLM-API-Key header."
        ),
        lifespan=lifespan,
    )

    @application.get("/health", response_model=HealthResponse, tags=["Health"])
    def health(raw_request: Request) -> HealthResponse:
        """Report live release metadata and active/retired policy counts via ``active_chunks``."""
        state = _get_serving_state(raw_request)
        chunk_count, doc_count, active_docs, retired_docs = _query_health_counts(state.retriever)
        return HealthResponse(
            run_id=state.run_id,
            chunk_count=chunk_count,
            doc_count=doc_count,
            active_docs=active_docs,
            retired_docs=retired_docs,
            duckdb_version=duckdb.__version__,
            embedding_model=state.embedding_model,
        )

    @application.post("/retrieve", response_model=RetrieveResponse, tags=["Retrieval"])
    def retrieve(request: RetrieveRequest, raw_request: Request) -> RetrieveResponse:
        """Run keyless hybrid BM25 + cosine RRF retrieval with temporal and code filters."""
        state = _get_serving_state(raw_request)
        return state.retriever.search(request)

    @application.post("/ask", response_model=AskResponse, tags=["RAG"])
    def ask(
        request: AskRequest,
        raw_request: Request,
        x_llm_api_key: str | None = Header(
            default=None,
            alias="X-LLM-API-Key",
            description=(
                "BYO LLM provider API key (required for openai/anthropic/gemini; omitted for "
                "local ollama). Kept strictly in memory and never logged."
            ),
        ),
    ) -> AskResponse:
        """Synthesize a citation-checked policy summary via local Ollama or BYO-key cloud LLM."""
        if request.provider != "ollama" and (x_llm_api_key is None or not x_llm_api_key.strip()):
            raise HTTPException(
                status_code=401,
                detail="Missing or empty X-LLM-API-Key header",
            )

        state = _get_serving_state(raw_request)
        retrieved = state.retriever.search(request)
        try:
            return synthesize_answer(
                query=request.query,
                chunks=retrieved.chunks,
                provider=request.provider,
                api_key=x_llm_api_key,
                model=request.model,
                ollama_base_url=state.ollama_base_url,
                http_client=state.http_client,
                timeout_seconds=(
                    state.ollama_timeout_seconds if request.provider == "ollama" else 30.0
                ),
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from None

    return application


def _get_serving_state(request: Request) -> _ServingState:
    state: _ServingState | None = getattr(request.app.state, "serving", None)
    if state is None:
        raise HTTPException(status_code=503, detail="MedCover serving state is not initialized")
    return state


def _query_health_counts(retriever: HybridRetriever) -> tuple[int, int, int, int]:
    cur = retriever.cursor()
    try:
        chunk_row = cur.execute("SELECT COUNT(*) FROM chunks").fetchone()
        doc_row = cur.execute("SELECT COUNT(DISTINCT (doc_id, version)) FROM chunks").fetchone()
        active_row = cur.execute(
            "SELECT COUNT(DISTINCT (doc_id, version)) FROM active_chunks"
        ).fetchone()
    finally:
        cur.close()

    chunk_count = int(chunk_row[0]) if chunk_row is not None else 0
    doc_count = int(doc_row[0]) if doc_row is not None else 0
    active_docs = int(active_row[0]) if active_row is not None else 0
    retired_docs = max(0, doc_count - active_docs)
    return chunk_count, doc_count, active_docs, retired_docs


def _resolve_index_embedding_model(retriever: HybridRetriever, *, fallback: str) -> str:
    cur = retriever.cursor()
    try:
        row = cur.execute("SELECT embedding_model FROM chunks LIMIT 1").fetchone()
    finally:
        cur.close()
    if row is not None and row[0]:
        return str(row[0])
    return fallback


def _resolve_serving_artifacts(
    settings: Settings,
    *,
    s3_client: Any | None,
    temp_dir: Path | None,
) -> tuple[Path, RunManifest, str]:
    cache_root = temp_dir if temp_dir is not None else Path(tempfile.gettempdir()) / "medcover"

    if settings.s3_bucket:
        client = s3_client if s3_client is not None else boto3.client("s3")
        return _resolve_s3_artifacts(
            settings=settings,
            s3_client=client,
            cache_root=cache_root,
        )

    if settings.data_run_id is not None:
        _validate_run_id(settings.data_run_id)
        release_dir = settings.releases_dir / settings.data_run_id
        index_path = release_dir / "index.duckdb"
        manifest_path = release_dir / "run_manifest.json"
        expected_run_id: str | None = settings.data_run_id
        hint_model = settings.embedding_model
    elif (settings.releases_dir / "latest.json").exists():
        latest_path = settings.releases_dir / "latest.json"
        latest = LatestRelease.model_validate_json(latest_path.read_text(encoding="utf-8"))
        _validate_run_id(latest.run_id)
        index_path = _resolve_uri_to_local_path(
            latest.index_uri,
            base_dir=latest_path.parent,
            cache_dir=cache_root / latest.run_id,
            s3_client=s3_client,
        )
        manifest_path = _resolve_uri_to_local_path(
            latest.manifest_uri,
            base_dir=latest_path.parent,
            cache_dir=cache_root / latest.run_id,
            s3_client=s3_client,
        )
        expected_run_id = latest.run_id
        hint_model = latest.embedding_model
    else:
        index_path = settings.gold_dir / "index.duckdb"
        manifest_path = settings.gold_dir / "run_manifest.json"
        expected_run_id = None
        hint_model = settings.embedding_model

    return _load_validated_artifacts(
        index_path=index_path,
        manifest_path=manifest_path,
        expected_run_id=expected_run_id,
        hint_model=hint_model,
    )


def _resolve_s3_artifacts(
    *,
    settings: Settings,
    s3_client: Any,
    cache_root: Path,
) -> tuple[Path, RunManifest, str]:
    assert settings.s3_bucket is not None
    bucket = settings.s3_bucket
    clean_prefix = settings.s3_prefix.strip("/")

    if settings.data_run_id is not None:
        _validate_run_id(settings.data_run_id)
        run_id = settings.data_run_id
        release_prefix = (
            f"{clean_prefix}/releases/{run_id}" if clean_prefix else f"releases/{run_id}"
        )
        index_uri = f"s3://{bucket}/{release_prefix}/index.duckdb"
        manifest_uri = f"s3://{bucket}/{release_prefix}/run_manifest.json"
        hint_model = settings.embedding_model
    else:
        latest_key = f"{clean_prefix}/latest.json" if clean_prefix else "latest.json"
        response = s3_client.get_object(Bucket=bucket, Key=latest_key)
        raw_latest = response["Body"].read().decode("utf-8")
        latest = LatestRelease.model_validate_json(raw_latest)
        _validate_run_id(latest.run_id)
        run_id = latest.run_id
        index_uri = latest.index_uri
        manifest_uri = latest.manifest_uri
        hint_model = latest.embedding_model

    target_dir = cache_root / run_id
    target_dir.mkdir(parents=True, exist_ok=True)
    index_path = _download_s3_uri(s3_client, index_uri, target_dir / "index.duckdb")
    manifest_path = _download_s3_uri(s3_client, manifest_uri, target_dir / "run_manifest.json")
    return _load_validated_artifacts(
        index_path=index_path,
        manifest_path=manifest_path,
        expected_run_id=settings.data_run_id or run_id,
        hint_model=hint_model,
    )


def _resolve_uri_to_local_path(
    uri: str,
    *,
    base_dir: Path,
    cache_dir: Path,
    s3_client: Any | None,
) -> Path:
    if uri.startswith("s3://"):
        client = s3_client if s3_client is not None else boto3.client("s3")
        filename = Path(urlparse(uri).path).name
        cache_dir.mkdir(parents=True, exist_ok=True)
        return _download_s3_uri(client, uri, cache_dir / filename)

    if uri.startswith("file://"):
        parsed = urlparse(uri)
        return Path(url2pathname(parsed.path))

    candidate = Path(uri)
    return candidate if candidate.is_absolute() else (base_dir / candidate)


def _download_s3_uri(s3_client: Any, uri: str, dest: Path) -> Path:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.lstrip("/"):
        msg = f"Invalid S3 URI: {uri!r}"
        raise ValueError(msg)

    bucket = parsed.netloc
    key = parsed.path.lstrip("/")
    tmp_path = dest.parent / f".{dest.name}.{uuid4().hex[:8]}.tmp"
    try:
        s3_client.download_file(bucket, key, str(tmp_path))
        os.replace(tmp_path, dest)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return dest


def _load_validated_artifacts(
    *,
    index_path: Path,
    manifest_path: Path,
    expected_run_id: str | None,
    hint_model: str,
) -> tuple[Path, RunManifest, str]:
    if not index_path.exists():
        msg = f"Serving Gold index not found: {index_path}"
        raise FileNotFoundError(msg)
    if not manifest_path.exists():
        msg = f"Serving run manifest not found: {manifest_path}"
        raise FileNotFoundError(msg)

    manifest = RunManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    if expected_run_id is not None and manifest.run_id != expected_run_id:
        msg = f"Manifest run_id '{manifest.run_id}' does not match expected '{expected_run_id}'"
        raise ValueError(msg)
    return index_path, manifest, hint_model


def _validate_run_id(run_id: str) -> None:
    if not _RUN_ID_RE.match(run_id) or ".." in run_id:
        msg = f"Invalid MEDCOVER_DATA_RUN_ID: {run_id!r}"
        raise ValueError(msg)


app = create_app()
