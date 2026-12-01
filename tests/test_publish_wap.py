"""Offline tests for Write-Audit-Publish staging, audit gating, and atomic latest.json."""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from medcover import cli, gold, retrieve
from medcover.bronze import ingest_sample_fixtures
from medcover.config import Settings
from medcover.contracts import LatestRelease, RunManifest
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
    """In-memory S3 stub recording exact upload order and object bytes."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}
        self.operations: list[tuple[str, str, str]] = []

    def upload_file(self, filename: str, bucket: str, key: str) -> None:
        self.objects[(bucket, key)] = Path(filename).read_bytes()
        self.operations.append(("upload_file", bucket, key))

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
        self.operations.append(("put_object", Bucket, Key))
        return {"ETag": "fake"}

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        data = self.objects[(Bucket, Key)]
        return {"Body": io.BytesIO(data)}

    def download_file(self, bucket: str, key: str, filename: str) -> None:
        Path(filename).write_bytes(self.objects[(bucket, key)])


def _build_sample_medallion(tmp_path: Path, *, s3_bucket: str | None = None) -> Settings:
    settings = Settings(data_dir=tmp_path, s3_bucket=s3_bucket)
    ingest_sample_fixtures(settings)
    silver_res = build_silver(settings)
    build_gold(
        settings,
        bronze_docs=silver_res.bronze_docs,
        quarantined_docs=silver_res.quarantined_docs,
        embed_fn=_hashed_bow_embed,
    )
    return settings


def _rewrite_manifest_run_id(settings: Settings, run_id: str) -> RunManifest:
    manifest_path = settings.gold_dir / "run_manifest.json"
    manifest = RunManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    updated = manifest.model_copy(update={"run_id": run_id})
    manifest_path.write_text(
        json.dumps(updated.model_dump(mode="json"), indent=2) + "\n",
        encoding="utf-8",
    )
    return updated


def test_publish_local_wap_stages_all_artifacts_and_advances_latest_json(tmp_path: Path) -> None:
    """Verify local WAP stages all 5 artifacts, preserves run_manifest.json, and advances latest."""
    settings = _build_sample_medallion(tmp_path)
    _rewrite_manifest_run_id(settings, "20260101T000000Z_abc1234")
    manifest_path = settings.gold_dir / "run_manifest.json"
    manifest_bytes_before = manifest_path.read_bytes()
    summary_path = tmp_path / "scorecard.md"

    first = publish_release(
        settings,
        local=True,
        summary_path=summary_path,
        embed_fn=_hashed_bow_embed,
    )

    assert first.passed is True
    assert first.published is True
    assert first.dry_run is False
    assert first.target == "local"
    assert first.latest is not None
    assert first.eval_report is not None
    assert first.eval_report.passed is True
    assert manifest_path.read_bytes() == manifest_bytes_before

    latest_path = settings.releases_dir / "latest.json"
    assert latest_path.exists()
    persisted_latest = LatestRelease.model_validate_json(latest_path.read_text(encoding="utf-8"))
    assert persisted_latest.run_id == "20260101T000000Z_abc1234"
    assert persisted_latest.chunks_uri == "20260101T000000Z_abc1234/chunks.parquet"
    assert persisted_latest.index_uri == "20260101T000000Z_abc1234/index.duckdb"
    assert persisted_latest.manifest_uri == "20260101T000000Z_abc1234/run_manifest.json"
    assert persisted_latest.eval_report_uri == "20260101T000000Z_abc1234/eval_report.json"
    assert persisted_latest.quarantine_uri == "20260101T000000Z_abc1234/quarantine.parquet"
    assert persisted_latest.duckdb_storage_version == settings.duckdb_storage_version
    assert persisted_latest.embedding_model == settings.embedding_model

    release_dir = settings.releases_dir / "20260101T000000Z_abc1234"
    for filename in (
        "chunks.parquet",
        "index.duckdb",
        "quarantine.parquet",
        "run_manifest.json",
        "eval_report.json",
    ):
        assert (release_dir / filename).exists()

    assert list(settings.releases_dir.glob(".staging-*")) == []
    assert summary_path.exists()
    summary_text = summary_path.read_text(encoding="utf-8")
    assert "Data Quality Audit: PASSED" in summary_text
    assert "20260101T000000Z_abc1234" in summary_text

    # Second release advances latest.json while keeping the earlier release immutable.
    _rewrite_manifest_run_id(settings, "20260102T000000Z_def5678")
    second = publish_release(settings, local=True, embed_fn=_hashed_bow_embed)
    assert second.passed is True
    assert second.published is True
    advanced_latest = LatestRelease.model_validate_json(latest_path.read_text(encoding="utf-8"))
    assert advanced_latest.run_id == "20260102T000000Z_def5678"
    assert (settings.releases_dir / "20260101T000000Z_abc1234" / "index.duckdb").exists()
    assert (settings.releases_dir / "20260102T000000Z_def5678" / "index.duckdb").exists()


def test_publish_failed_dq_audit_preserves_prior_latest_and_release(tmp_path: Path) -> None:
    """Verify a corrupted Gold build fails audit without mutating latest.json or prior releases."""
    settings = _build_sample_medallion(tmp_path)
    _rewrite_manifest_run_id(settings, "20260101T000000Z_good001")
    first = publish_release(settings, local=True, embed_fn=_hashed_bow_embed)
    assert first.published is True

    latest_path = settings.releases_dir / "latest.json"
    prior_latest_bytes = latest_path.read_bytes()
    prior_chunks_path = settings.releases_dir / "20260101T000000Z_good001" / "chunks.parquet"
    prior_chunks_bytes = prior_chunks_path.read_bytes()

    # Corrupt Gold chunks with a NaN embedding while keeping the same run_id.
    chunks_path = settings.gold_dir / "chunks.parquet"
    table = pq.read_table(chunks_path)
    rows = table.to_pylist()
    bad_vec = list(rows[0]["embedding"])
    bad_vec[0] = float("nan")
    rows[0]["embedding"] = bad_vec
    pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), chunks_path)

    failed = publish_release(settings, local=True, embed_fn=_hashed_bow_embed)
    assert failed.passed is False
    assert failed.published is False
    assert failed.latest is None
    assert "gold_valid_embeddings" in {check.name for check in failed.audit.failed_checks}
    assert latest_path.read_bytes() == prior_latest_bytes
    assert prior_chunks_path.read_bytes() == prior_chunks_bytes
    assert list(settings.releases_dir.glob(".staging-*")) == []


def test_publish_corrupted_index_skips_eval_and_protects_latest(tmp_path: Path) -> None:
    """Verify unreadable index.duckdb fails gold_index_sync cleanly without promoting."""
    settings = _build_sample_medallion(tmp_path)
    _rewrite_manifest_run_id(settings, "20260101T000000Z_good001")
    assert publish_release(settings, local=True, embed_fn=_hashed_bow_embed).published is True
    latest_before = (settings.releases_dir / "latest.json").read_bytes()

    _rewrite_manifest_run_id(settings, "20260102T000000Z_badidx1")
    (settings.gold_dir / "index.duckdb").write_bytes(b"not-a-duckdb-file")

    failed = publish_release(settings, local=True, embed_fn=_hashed_bow_embed)
    assert failed.passed is False
    assert failed.published is False
    assert failed.eval_report is None
    assert "gold_index_sync" in {check.name for check in failed.audit.failed_checks}
    assert (settings.releases_dir / "latest.json").read_bytes() == latest_before
    assert not (settings.releases_dir / "20260102T000000Z_badidx1").exists()


def test_publish_failed_eval_gate_blocks_promotion(tmp_path: Path) -> None:
    """Verify Recall@5 eval failure blocks latest.json promotion even when DQ checks pass."""
    settings = _build_sample_medallion(tmp_path)
    _rewrite_manifest_run_id(settings, "20260101T000000Z_good001")
    assert publish_release(settings, local=True, embed_fn=_hashed_bow_embed).published is True
    latest_before = (settings.releases_dir / "latest.json").read_bytes()

    failing_queries = tmp_path / "failing_eval.json"
    failing_queries.write_text(
        json.dumps(
            [
                {
                    "query_id": "q_miss",
                    "query": "lumbar spine MRI radiculopathy",
                    "expected_doc_ids": ["NCD999.99"],
                    "as_of_date": "2026-01-01",
                }
            ]
        ),
        encoding="utf-8",
    )
    _rewrite_manifest_run_id(settings, "20260102T000000Z_badeval")
    failed = publish_release(
        settings,
        local=True,
        queries_path=failing_queries,
        embed_fn=_hashed_bow_embed,
    )

    assert failed.audit.passed is True
    assert failed.eval_report is not None
    assert failed.eval_report.passed is False
    assert failed.passed is False
    assert failed.published is False
    assert (settings.releases_dir / "latest.json").read_bytes() == latest_before
    assert not (settings.releases_dir / "20260102T000000Z_badeval").exists()


def test_publish_dry_run_audits_without_mutating_releases(tmp_path: Path) -> None:
    """Verify --dry-run runs full DQ + eval + summary without writing releases or latest.json."""
    settings = _build_sample_medallion(tmp_path)
    summary_path = tmp_path / "dry_run_summary.md"

    res = publish_release(
        settings,
        local=False,
        dry_run=True,
        summary_path=summary_path,
        embed_fn=_hashed_bow_embed,
    )

    assert res.passed is True
    assert res.published is False
    assert res.dry_run is True
    assert res.latest is None
    assert summary_path.exists()
    assert not (settings.releases_dir / "latest.json").exists()
    assert list(settings.releases_dir.iterdir()) == []


def test_publish_s3_wap_uploads_artifacts_before_latest_and_blocks_on_failure(
    tmp_path: Path,
) -> None:
    """Verify S3 WAP uploads immutable release objects before atomically writing latest.json."""
    settings_no_bucket = _build_sample_medallion(tmp_path / "nobucket", s3_bucket=None)
    with pytest.raises(ValueError, match="MEDCOVER_S3_BUCKET"):
        publish_release(settings_no_bucket, local=False, embed_fn=_hashed_bow_embed)

    settings = _build_sample_medallion(tmp_path / "withbucket", s3_bucket="medcover-test-bucket")
    _rewrite_manifest_run_id(settings, "20260105T120000Z_s3good1")
    fake_s3 = _FakeS3Client()

    res = publish_release(
        settings,
        local=False,
        embed_fn=_hashed_bow_embed,
        s3_client=fake_s3,
    )
    assert res.passed is True
    assert res.published is True
    assert res.target == "s3"
    assert res.latest_uri == "s3://medcover-test-bucket/gold/latest.json"

    # All 5 release files must be uploaded before atomic latest.json put_object.
    assert len(fake_s3.operations) == 6
    assert all(op[0] == "upload_file" for op in fake_s3.operations[:5])
    assert fake_s3.operations[5] == ("put_object", "medcover-test-bucket", "gold/latest.json")

    latest_bytes = fake_s3.objects[("medcover-test-bucket", "gold/latest.json")]
    latest = LatestRelease.model_validate_json(latest_bytes.decode("utf-8"))
    assert latest.run_id == "20260105T120000Z_s3good1"
    assert (
        latest.index_uri
        == "s3://medcover-test-bucket/gold/releases/20260105T120000Z_s3good1/index.duckdb"
    )

    # Corrupt Gold chunks and confirm zero S3 writes happen on failed audit.
    chunks_path = settings.gold_dir / "chunks.parquet"
    table = pq.read_table(chunks_path)
    rows = table.to_pylist()
    rows[0]["chunk_text"] = "   "
    pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), chunks_path)
    ops_before = len(fake_s3.operations)

    failed = publish_release(
        settings,
        local=False,
        embed_fn=_hashed_bow_embed,
        s3_client=fake_s3,
    )
    assert failed.passed is False
    assert failed.published is False
    assert len(fake_s3.operations) == ops_before
    assert fake_s3.objects[("medcover-test-bucket", "gold/latest.json")] == latest_bytes


def test_cli_publish_local_sample_and_failure_exit_code(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify `medcover publish --local --sample` succeeds, writes summary, and exits 1 on fail."""
    monkeypatch.setenv("MEDCOVER_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(
        gold,
        "_embed_with_fastembed",
        lambda texts, *, settings: _hashed_bow_embed(texts, dim=settings.embedding_dim),
    )
    monkeypatch.setattr(
        retrieve.HybridRetriever,
        "_embed_query",
        lambda self, query: _hashed_bow_embed([query], dim=self._settings.embedding_dim)[0],
    )

    assert cli.main(["build", "--sample"]) == 0
    capsys.readouterr()

    summary_file = tmp_path / "step_summary.md"
    assert cli.main(["publish", "--local", "--sample", "--summary-out", str(summary_file)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert payload["published"] is True
    assert summary_file.exists()

    latest_path = tmp_path / "sample" / "releases" / "latest.json"
    latest_before = latest_path.read_bytes()

    # Dry-run succeeds with exit 0 and published=False.
    assert cli.main(["publish", "--local", "--sample", "--dry-run"]) == 0
    dry_payload = json.loads(capsys.readouterr().out)
    assert dry_payload["passed"] is True
    assert dry_payload["published"] is False
    assert dry_payload["dry_run"] is True

    # Corrupt sample chunks and verify CLI returns exit code 1 without altering latest.json.
    sample_chunks = tmp_path / "sample" / "gold" / "chunks.parquet"
    table = pq.read_table(sample_chunks)
    rows = table.to_pylist()
    rows[0]["token_count"] = 9999
    pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), sample_chunks)

    assert cli.main(["publish", "--local", "--sample"]) == 1
    fail_payload = json.loads(capsys.readouterr().out)
    assert fail_payload["passed"] is False
    assert fail_payload["published"] is False
    assert "gold_bounded_token_count" in fail_payload["failed_checks"]
    assert latest_path.read_bytes() == latest_before
