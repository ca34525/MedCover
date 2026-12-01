"""Write-Audit-Publish staging and atomic latest.json promotion for S3 and local releases."""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import boto3
import pyarrow.parquet as pq
from pydantic import BaseModel

from medcover.config import Settings
from medcover.contracts import LatestRelease, RunManifest
from medcover.eval import EvalReport, evaluate_retrieval
from medcover.quality import AuditReport, audit_medallion, render_manifest_summary
from medcover.retrieve import EmbedFn

PublishTarget = Literal["local", "s3"]

_RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")

_RELEASE_FILES: tuple[str, ...] = (
    "chunks.parquet",
    "index.duckdb",
    "quarantine.parquet",
    "run_manifest.json",
    "eval_report.json",
)


class PublishResult(BaseModel):
    """Structured outcome of a Write-Audit-Publish release attempt."""

    run_id: str
    passed: bool
    published: bool
    dry_run: bool
    target: PublishTarget
    latest_uri: str | None = None
    latest: LatestRelease | None = None
    audit: AuditReport
    eval_report: EvalReport | None = None
    summary_markdown: str


def publish_release(
    settings: Settings,
    *,
    local: bool = False,
    dry_run: bool = False,
    queries_path: Path | None = None,
    summary_path: Path | None = None,
    embed_fn: EmbedFn | None = None,
    s3_client: Any | None = None,
) -> PublishResult:
    """Execute Write-Audit-Publish staging, audit gates, and atomic ``latest.json`` promotion.

    Inputs: ``Settings``, target mode (``local`` vs S3), optional ``dry_run``, ``queries_path``,
    ``summary_path``, injectable ``embed_fn``, and injectable ``s3_client``.
    Output grain: single ``PublishResult`` capturing audit checks, eval metrics, and pointer state.
    Invariants: never mutates ``run_manifest.json``; never promotes release files or overwrites
    ``latest.json`` unless PyArrow contracts, ``dq_invariants.sql``, read-only ``index.duckdb``
    verification, and golden retrieval evaluation all pass (and ``dry_run`` is ``False``).
    """
    target: PublishTarget = "local" if local else "s3"
    if not local and not dry_run and not settings.s3_bucket:
        msg = "MEDCOVER_S3_BUCKET must be configured when publishing to S3"
        raise ValueError(msg)

    source_artifacts = _require_build_artifacts(settings)
    manifest = RunManifest.model_validate_json(
        source_artifacts["run_manifest.json"].read_text(encoding="utf-8")
    )
    _validate_run_id(manifest.run_id)

    settings.releases_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = settings.releases_dir / f".staging-{manifest.run_id}-{uuid4().hex[:8]}"
    staging_dir.mkdir(parents=True, exist_ok=False)

    try:
        for name, src_path in source_artifacts.items():
            shutil.copy2(src_path, staging_dir / name)

        audit = audit_medallion(settings)
        index_ok = all(check.passed for check in audit.checks if check.name == "gold_index_sync")

        eval_report: EvalReport | None = None
        if index_ok:
            staged_eval_path = staging_dir / "eval_report.json"
            eval_report = evaluate_retrieval(
                settings,
                queries_path=queries_path,
                index_path=staging_dir / "index.duckdb",
                embed_fn=embed_fn,
                report_path=staged_eval_path,
                write_report=True,
            )
            shutil.copy2(staged_eval_path, settings.gold_dir / "eval_report.json")

        passed = audit.passed and eval_report is not None and eval_report.passed
        summary_markdown = render_manifest_summary(manifest, audit, eval_report=eval_report)
        if summary_path is not None:
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            summary_path.write_text(summary_markdown, encoding="utf-8")

        if not passed or dry_run:
            return PublishResult(
                run_id=manifest.run_id,
                passed=passed,
                published=False,
                dry_run=dry_run,
                target=target,
                audit=audit,
                eval_report=eval_report,
                summary_markdown=summary_markdown,
            )

        embedding_model = _resolve_embedding_model(
            staging_dir / "chunks.parquet",
            fallback=settings.embedding_model,
        )
        if local:
            latest, latest_uri = _promote_local_release(
                staging_dir=staging_dir,
                releases_dir=settings.releases_dir,
                manifest=manifest,
                embedding_model=embedding_model,
            )
        else:
            assert settings.s3_bucket is not None
            client = s3_client if s3_client is not None else boto3.client("s3")
            latest, latest_uri = _promote_s3_release(
                staging_dir=staging_dir,
                bucket=settings.s3_bucket,
                prefix=settings.s3_prefix,
                manifest=manifest,
                embedding_model=embedding_model,
                s3_client=client,
            )

        return PublishResult(
            run_id=manifest.run_id,
            passed=True,
            published=True,
            dry_run=False,
            target=target,
            latest_uri=latest_uri,
            latest=latest,
            audit=audit,
            eval_report=eval_report,
            summary_markdown=summary_markdown,
        )
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)


def _require_build_artifacts(settings: Settings) -> dict[str, Path]:
    policies_path = settings.silver_dir / "policies.parquet"
    if not policies_path.exists():
        msg = f"Required Silver policies file not found: {policies_path}"
        raise FileNotFoundError(msg)

    artifacts = {
        "chunks.parquet": settings.gold_dir / "chunks.parquet",
        "index.duckdb": settings.gold_dir / "index.duckdb",
        "quarantine.parquet": settings.silver_dir / "quarantine.parquet",
        "run_manifest.json": settings.gold_dir / "run_manifest.json",
    }
    for path in artifacts.values():
        if not path.exists():
            msg = f"Required release artifact not found: {path}"
            raise FileNotFoundError(msg)
    return artifacts


def _validate_run_id(run_id: str) -> None:
    if not _RUN_ID_RE.match(run_id) or ".." in run_id:
        msg = f"Invalid release run_id: {run_id!r}"
        raise ValueError(msg)


def _resolve_embedding_model(chunks_path: Path, *, fallback: str) -> str:
    table = pq.read_table(chunks_path, columns=["embedding_model"])
    models = sorted({str(val) for val in table.column("embedding_model").to_pylist() if val})
    if len(models) > 1:
        msg = f"Multiple embedding models found in Gold chunks: {models}"
        raise ValueError(msg)
    return models[0] if models else fallback


def _promote_local_release(
    *,
    staging_dir: Path,
    releases_dir: Path,
    manifest: RunManifest,
    embedding_model: str,
) -> tuple[LatestRelease, str]:
    release_dir = releases_dir / manifest.run_id
    if release_dir.exists():
        shutil.rmtree(release_dir)
    staging_dir.rename(release_dir)

    latest = LatestRelease(
        run_id=manifest.run_id,
        chunks_uri=f"{manifest.run_id}/chunks.parquet",
        index_uri=f"{manifest.run_id}/index.duckdb",
        manifest_uri=f"{manifest.run_id}/run_manifest.json",
        eval_report_uri=f"{manifest.run_id}/eval_report.json",
        quarantine_uri=f"{manifest.run_id}/quarantine.parquet",
        duckdb_storage_version=manifest.duckdb_storage_version,
        embedding_model=embedding_model,
    )
    latest_path = releases_dir / "latest.json"
    _write_json_atomic(latest_path, latest.model_dump(mode="json"))
    return latest, str(latest_path)


def _promote_s3_release(
    *,
    staging_dir: Path,
    bucket: str,
    prefix: str,
    manifest: RunManifest,
    embedding_model: str,
    s3_client: Any,
) -> tuple[LatestRelease, str]:
    clean_prefix = prefix.strip("/")
    release_prefix = (
        f"{clean_prefix}/releases/{manifest.run_id}"
        if clean_prefix
        else f"releases/{manifest.run_id}"
    )
    latest_key = f"{clean_prefix}/latest.json" if clean_prefix else "latest.json"

    for filename in _RELEASE_FILES:
        file_path = staging_dir / filename
        s3_client.upload_file(str(file_path), bucket, f"{release_prefix}/{filename}")

    latest = LatestRelease(
        run_id=manifest.run_id,
        chunks_uri=f"s3://{bucket}/{release_prefix}/chunks.parquet",
        index_uri=f"s3://{bucket}/{release_prefix}/index.duckdb",
        manifest_uri=f"s3://{bucket}/{release_prefix}/run_manifest.json",
        eval_report_uri=f"s3://{bucket}/{release_prefix}/eval_report.json",
        quarantine_uri=f"s3://{bucket}/{release_prefix}/quarantine.parquet",
        duckdb_storage_version=manifest.duckdb_storage_version,
        embedding_model=embedding_model,
    )
    payload = (json.dumps(latest.model_dump(mode="json"), indent=2) + "\n").encode("utf-8")
    s3_client.put_object(
        Bucket=bucket,
        Key=latest_key,
        Body=payload,
        ContentType="application/json",
    )
    return latest, f"s3://{bucket}/{latest_key}"


def _write_json_atomic(target: Path, payload: dict[str, Any]) -> None:
    tmp_path = target.parent / f".{target.name}.{uuid4().hex[:8]}.tmp"
    text = json.dumps(payload, indent=2) + "\n"
    try:
        with tmp_path.open("w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
