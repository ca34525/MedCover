"""Offline tests for the FastAPI serving layer (/health, /retrieve, /ask, lifespan loading)."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import duckdb
import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from medcover.api import create_app
from medcover.bronze import ingest_sample_fixtures
from medcover.config import Settings
from medcover.contracts import RunManifest
from medcover.gold import build_gold
from medcover.publish import publish_release
from medcover.silver import build_silver

_WORD_RE = re.compile(r"[a-z0-9]+")


def _hashed_bow_embed(texts: Sequence[str], dim: int = 384) -> list[list[float]]:
    vectors: list[list[float]] = []
    for text in texts:
        vec = [0.0] * dim
        for token in _WORD_RE.findall(text.lower()):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:2], "big") % dim
            sign = 1.0 if digest[2] % 2 == 0 else -1.0
            vec[bucket] += sign
        norm = math.sqrt(sum(val * val for val in vec))
        if norm > 0.0:
            vec = [val / norm for val in vec]
        vectors.append(vec)
    return vectors


class _FakeS3Client:
    """In-memory S3 stub supporting WAP uploads and FastAPI lifespan downloads."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}
        self.downloads: list[tuple[str, str]] = []

    def upload_file(self, filename: str, bucket: str, key: str) -> None:
        self.objects[(bucket, key)] = Path(filename).read_bytes()

    def put_object(
        self,
        *,
        Bucket: str,
        Key: str,
        Body: bytes,
        ContentType: str = "application/octet-stream",
    ) -> dict[str, Any]:
        del ContentType
        self.objects[(Bucket, Key)] = Body
        return {"ETag": "fake"}

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}

    def download_file(self, bucket: str, key: str, filename: str) -> None:
        self.downloads.append((bucket, key))
        Path(filename).write_bytes(self.objects[(bucket, key)])


def _build_and_publish_local(
    tmp_path: Path,
    *,
    run_id: str = "20260110T000000Z_api0001",
) -> tuple[Settings, RunManifest]:
    settings = Settings(data_dir=tmp_path)
    ingest_sample_fixtures(settings)
    silver_res = build_silver(settings)
    gold_res = build_gold(
        settings,
        bronze_docs=silver_res.bronze_docs,
        quarantined_docs=silver_res.quarantined_docs,
        embed_fn=_hashed_bow_embed,
    )
    manifest = gold_res.manifest.model_copy(update={"run_id": run_id})
    (settings.gold_dir / "run_manifest.json").write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2) + "\n",
        encoding="utf-8",
    )
    pub = publish_release(settings, local=True, embed_fn=_hashed_bow_embed)
    assert pub.published is True
    return settings, manifest


def test_api_health_retrieve_readonly_and_swagger_docs(tmp_path: Path) -> None:
    """Verify /health, /retrieve filters, read-only DuckDB connection, and Swagger /docs."""
    settings, manifest = _build_and_publish_local(tmp_path)
    application = create_app(settings, embed_fn=_hashed_bow_embed)

    with TestClient(application) as client:
        # Built-in Swagger UI and OpenAPI schema expose /health, /retrieve, and /ask with examples.
        docs_res = client.get("/docs")
        assert docs_res.status_code == 200
        openapi = client.get("/openapi.json").json()
        assert {"/health", "/retrieve", "/ask"}.issubset(set(openapi["paths"]))
        ask_examples = openapi["components"]["schemas"]["AskRequest"]["examples"]
        assert ask_examples[0]["provider"] == "ollama"
        assert ask_examples[0]["model"] == "gemma4:12b"
        retrieve_examples = openapi["components"]["schemas"]["RetrieveRequest"]["examples"]
        assert "hcpcs_code" in retrieve_examples[0]

        # /health returns run_id, exact counts, and live active/retired totals via active_chunks.
        health_res = client.get("/health")
        assert health_res.status_code == 200
        health = health_res.json()
        assert health["status"] == "ok"
        assert health["run_id"] == manifest.run_id
        assert health["chunk_count"] == manifest.gold_chunks
        assert health["doc_count"] == 15
        assert health["active_docs"] == 13
        assert health["retired_docs"] == 2
        assert health["duckdb_version"] == duckdb.__version__
        assert health["embedding_model"] == settings.embedding_model

        # Shared DuckDB connection is strictly read-only.
        cur = application.state.serving.retriever.cursor()
        try:
            with pytest.raises(duckdb.Error):
                cur.execute("DELETE FROM chunks")
        finally:
            cur.close()

        # Keyless POST /retrieve enforces as_of_date SCD2 windows, HCPCS, ICD-10, and MAC+NCD.
        current_res = client.post(
            "/retrieve",
            json={
                "query": "lumbar spine MRI radiculopathy",
                "as_of_date": "2026-01-01",
                "hcpcs_code": "72148",
                "icd10_code": "m51.16",
            },
        )
        assert current_res.status_code == 200
        current_payload = current_res.json()
        assert {c["doc_id"] for c in current_payload["chunks"]} == {"L33822", "A56542"}
        assert all(c["version"] == 12 for c in current_payload["chunks"] if c["doc_id"] == "L33822")

        historical_res = client.post(
            "/retrieve",
            json={
                "query": "lumbar spine MRI conservative therapy",
                "as_of_date": "2021-06-01",
                "hcpcs_code": "72148",
                "doc_type": "LCD",
            },
        )
        assert historical_res.status_code == 200
        assert {(c["doc_id"], c["version"]) for c in historical_res.json()["chunks"]} == {
            ("L33822", 11)
        }

        retired_res = client.post(
            "/retrieve",
            json={
                "query": "Roux-en-Y gastric bypass bariatric surgery 43644",
                "as_of_date": None,
                "hcpcs_code": "43644",
            },
        )
        assert retired_res.status_code == 200
        assert retired_res.json()["chunks"][0]["doc_id"] == "L33381"

        # Blank query fails Pydantic validation with HTTP 422.
        blank_res = client.post("/retrieve", json={"query": "   "})
        assert blank_res.status_code == 422


def test_api_ask_providers_model_guard_and_zero_key_leakage(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify /ask enforces X-LLM-API-Key, regex-guards model, verifies citations, and hides key."""
    settings, _ = _build_and_publish_local(tmp_path)
    application = create_app(settings, embed_fn=_hashed_bow_embed)
    secret_key = "sk-medcover-ultra-secret-byo-key-999"

    with (
        caplog.at_level(logging.DEBUG),
        respx.mock(assert_all_called=False) as router,
        TestClient(application) as client,
    ):
        router.route(host="testserver").pass_through()

        # Missing or blank X-LLM-API-Key returns 401 for cloud providers without calling upstream.
        missing_res = client.post("/ask", json={"query": "lumbar spine MRI", "provider": "openai"})
        assert missing_res.status_code == 401
        blank_key_res = client.post(
            "/ask",
            json={"query": "lumbar spine MRI", "provider": "gemini"},
            headers={"X-LLM-API-Key": "   "},
        )
        assert blank_key_res.status_code == 401

        # Local Ollama (default provider + gemma4:12b) works keyless without X-LLM-API-Key.
        ollama_route = router.post("http://127.0.0.1:11434/api/chat").mock(
            return_value=httpx.Response(
                200,
                json={
                    "message": {
                        "role": "assistant",
                        "content": "Requires 6 weeks conservative therapy [L33822].",
                    }
                },
            )
        )
        ollama_res = client.post(
            "/ask",
            json={
                "query": "lumbar spine MRI conservative therapy",
                "as_of_date": "2026-01-01",
                "hcpcs_code": "72148",
                "doc_type": "LCD",
            },
        )
        assert ollama_res.status_code == 200
        assert ollama_route.called
        ollama_body = ollama_res.json()
        assert ollama_body["provider"] == "ollama"
        assert ollama_body["model"] == "gemma4:12b"
        assert ollama_body["citations_verified"] is True
        assert ollama_body["cited_doc_ids"] == ["L33822"]

        # Invalid model name is rejected with 422 BEFORE outbound URL construction.
        bad_model_res = client.post(
            "/ask",
            json={
                "query": "lumbar spine MRI",
                "provider": "gemini",
                "model": "../v1/files?key=leak",
            },
            headers={"X-LLM-API-Key": secret_key},
        )
        assert bad_model_res.status_code == 422
        bad_ollama_model_res = client.post(
            "/ask",
            json={
                "query": "lumbar spine MRI",
                "provider": "ollama",
                "model": "../escape:12b",
            },
        )
        assert bad_ollama_model_res.status_code == 422

        # Grounded OpenAI synthesis returns verified citations and never echoes or logs secret_key.
        openai_route = router.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "choices": [
                        {"message": {"content": "Requires 6 weeks conservative therapy [L33822]."}}
                    ]
                },
            )
        )
        ok_res = client.post(
            "/ask",
            json={
                "query": "lumbar spine MRI conservative therapy",
                "as_of_date": "2026-01-01",
                "hcpcs_code": "72148",
                "doc_type": "LCD",
                "provider": "openai",
            },
            headers={"X-LLM-API-Key": secret_key},
        )
        assert ok_res.status_code == 200
        assert openai_route.called
        assert openai_route.calls[0].request.headers["authorization"] == f"Bearer {secret_key}"
        ok_body = ok_res.json()
        assert ok_body["citations_verified"] is True
        assert ok_body["cited_doc_ids"] == ["L33822"]
        assert ok_body["ungrounded_doc_ids"] == []
        assert "provenance" in ok_body["disclaimer"]
        assert secret_key not in ok_res.text

        # Anthropic response citing an unretrieved ID marks citations_verified=False.
        anthropic_route = router.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(
                200,
                json={"content": [{"type": "text", "text": "See [L33822] and [L99999]."}]},
            )
        )
        ungrounded_res = client.post(
            "/ask",
            json={
                "query": "lumbar spine MRI conservative therapy",
                "as_of_date": "2026-01-01",
                "hcpcs_code": "72148",
                "doc_type": "LCD",
                "provider": "anthropic",
            },
            headers={"X-LLM-API-Key": secret_key},
        )
        assert ungrounded_res.status_code == 200
        assert anthropic_route.called
        assert ungrounded_res.json()["citations_verified"] is False
        assert ungrounded_res.json()["ungrounded_doc_ids"] == ["L99999"]

        # Gemini custom valid model sends key strictly via header (never URL).
        gemini_route = router.post(
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent"
        ).mock(
            return_value=httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": "Covered [L33822]."}]}}]},
            )
        )
        gemini_res = client.post(
            "/ask",
            json={
                "query": "lumbar spine MRI conservative therapy",
                "as_of_date": "2026-01-01",
                "hcpcs_code": "72148",
                "doc_type": "LCD",
                "provider": "gemini",
                "model": "gemini-2.5-pro",
            },
            headers={"X-LLM-API-Key": secret_key},
        )
        assert gemini_res.status_code == 200
        assert gemini_route.called
        assert gemini_route.calls[0].request.headers["x-goog-api-key"] == secret_key
        assert secret_key not in str(gemini_route.calls[0].request.url)
        assert gemini_res.json()["citations_verified"] is True

        # Upstream 401 containing secret_key maps to 502 without leaking the key.
        router.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(
                401,
                json={"error": {"message": f"Rejected API key {secret_key}"}},
            )
        )
        upstream_fail = client.post(
            "/ask",
            json={"query": "lumbar spine MRI", "as_of_date": "2026-01-01", "provider": "openai"},
            headers={"X-LLM-API-Key": secret_key},
        )
        assert upstream_fail.status_code == 502
        assert secret_key not in upstream_fail.text
        assert secret_key not in caplog.text
        assert secret_key not in repr(vars(application.state))


def test_api_lifespan_resolves_pinned_run_id_and_s3_releases(tmp_path: Path) -> None:
    """Verify startup resolves MEDCOVER_DATA_RUN_ID and S3 latest.json, and fails fast if bad."""
    # Publish two releases locally and to fake S3 so latest.json points to release 2.
    settings = Settings(data_dir=tmp_path / "work", s3_bucket="medcover-prod")
    ingest_sample_fixtures(settings)
    silver_res = build_silver(settings)
    gold_res = build_gold(
        settings,
        bronze_docs=silver_res.bronze_docs,
        quarantined_docs=silver_res.quarantined_docs,
        embed_fn=_hashed_bow_embed,
    )
    fake_s3 = _FakeS3Client()

    for run_id in ("20260101T000000Z_rel0001", "20260102T000000Z_rel0002"):
        manifest = gold_res.manifest.model_copy(update={"run_id": run_id})
        (settings.gold_dir / "run_manifest.json").write_text(
            json.dumps(manifest.model_dump(mode="json"), indent=2) + "\n",
            encoding="utf-8",
        )
        assert publish_release(settings, local=True, embed_fn=_hashed_bow_embed).published is True
        assert (
            publish_release(
                settings,
                local=False,
                embed_fn=_hashed_bow_embed,
                s3_client=fake_s3,
            ).published
            is True
        )

    # 1. S3 latest.json resolution downloads release 2 into temp_dir and serves it.
    s3_latest_settings = Settings(data_dir=tmp_path / "empty_local", s3_bucket="medcover-prod")
    s3_cache = tmp_path / "s3_cache"
    with TestClient(
        create_app(
            s3_latest_settings,
            embed_fn=_hashed_bow_embed,
            s3_client=fake_s3,
            temp_dir=s3_cache,
        )
    ) as client:
        assert client.get("/health").json()["run_id"] == "20260102T000000Z_rel0002"
        assert (s3_cache / "20260102T000000Z_rel0002" / "index.duckdb").exists()

    # 2. S3 pinned MEDCOVER_DATA_RUN_ID loads release 1 directly for canary / rollback control.
    s3_pinned_settings = Settings(
        data_dir=tmp_path / "empty_local",
        s3_bucket="medcover-prod",
        data_run_id="20260101T000000Z_rel0001",
    )
    with TestClient(
        create_app(
            s3_pinned_settings,
            embed_fn=_hashed_bow_embed,
            s3_client=fake_s3,
            temp_dir=s3_cache,
        )
    ) as client:
        assert client.get("/health").json()["run_id"] == "20260101T000000Z_rel0001"

    # 3. Local pinned MEDCOVER_DATA_RUN_ID loads release 1 even though local latest.json is rel 2.
    local_pinned = Settings(
        data_dir=tmp_path / "work",
        s3_bucket=None,
        data_run_id="20260101T000000Z_rel0001",
    )
    with TestClient(create_app(local_pinned, embed_fn=_hashed_bow_embed)) as client:
        assert client.get("/health").json()["run_id"] == "20260101T000000Z_rel0001"

    # 4. Invalid or missing MEDCOVER_DATA_RUN_ID fails fast (never silently falls back to latest).
    bad_id = Settings(data_dir=tmp_path / "work", s3_bucket=None, data_run_id="../escape")
    with (
        pytest.raises(ValueError, match="Invalid MEDCOVER_DATA_RUN_ID"),
        TestClient(create_app(bad_id, embed_fn=_hashed_bow_embed)),
    ):
        pass

    missing_id = Settings(
        data_dir=tmp_path / "work",
        s3_bucket=None,
        data_run_id="20260199T000000Z_missing",
    )
    with (
        pytest.raises(FileNotFoundError, match="Serving Gold index not found"),
        TestClient(create_app(missing_id, embed_fn=_hashed_bow_embed)),
    ):
        pass
