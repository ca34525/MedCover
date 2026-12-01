"""Tests for canonical Bronze ingestion (nested bulk ZIP, encodings, multiline HTML, upsert)."""

from __future__ import annotations

import io
import zipfile
from datetime import date
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from medcover.bronze import ingest_sample_fixtures, ingest_zip_or_dir
from medcover.config import Settings


def test_ingest_sample_fixtures_grain_and_counts(tmp_path: Path) -> None:
    """Verify sample fixture directory loads into Bronze with unique (doc_id, version)."""
    settings = Settings(data_dir=tmp_path)
    result = ingest_sample_fixtures(settings)

    docs = pq.read_table(result.documents_path).to_pylist()
    codes = pq.read_table(result.crosswalks_path).to_pylist()

    assert result.total_documents == 16
    assert len(docs) == 16
    keys = [(row["doc_id"], row["version"]) for row in docs]
    assert len(keys) == len(set(keys))
    assert {row["doc_type"] for row in docs if row["doc_type"] is not None} == {
        "NCD",
        "LCD",
        "ARTICLE",
    }
    assert len(codes) > 0


def test_nested_csv_zip_multiline_and_windows1252(tmp_path: Path) -> None:
    """Verify nested _CSV.ZIP streaming decodes cp1252 bytes and multiline HTML cells."""
    csv_text = (
        "doc_id,doc_type,version,title,mac_jurisdiction,effective_date,retired_date,status,raw_html\n"
        'L77777,LCD,1,"CP1252 \u2014 Test Policy",Novitas,2024-01-01,,ACTIVE,'
        '"<h1>Section \u00a71</h1>\n<p>Line one\nLine two \u2013 preserved.</p>"\n'
    )
    inner_buf = io.BytesIO()
    with zipfile.ZipFile(inner_buf, "w") as inner_zip:
        inner_zip.writestr("lcd_cp1252.csv", csv_text.encode("cp1252"))

    outer_path = tmp_path / "cms_bulk_download.zip"
    with zipfile.ZipFile(outer_path, "w") as outer_zip:
        outer_zip.writestr("current_lcd_CSV.ZIP", inner_buf.getvalue())

    bronze_dir = tmp_path / "bronze"
    result = ingest_zip_or_dir(outer_path, bronze_dir)
    docs = pq.read_table(result.documents_path).to_pylist()

    assert result.total_documents == 1
    row = docs[0]
    assert row["doc_id"] == "L77777"
    assert "\u00a71" in str(row["raw_html"])
    assert "Line one\nLine two" in str(row["raw_html"])


def test_bronze_upsert_preserves_historical_versions(tmp_path: Path) -> None:
    """Verify ingesting a new version preserves prior (doc_id, version) rows."""
    v1_csv = tmp_path / "v1.csv"
    v1_csv.write_text(
        "doc_id,doc_type,version,title,mac_jurisdiction,effective_date,retired_date,status,raw_html\n"
        'L88888,LCD,1,Test Policy,Novitas,2023-01-01,,ACTIVE,"<h1>V1</h1><p>Original</p>"\n',
        encoding="utf-8",
    )
    v2_csv = tmp_path / "v2.csv"
    v2_csv.write_text(
        "doc_id,doc_type,version,title,mac_jurisdiction,effective_date,retired_date,status,raw_html\n"
        'L88888,LCD,2,Test Policy,Novitas,2024-01-01,,ACTIVE,"<h1>V2</h1><p>Updated</p>"\n',
        encoding="utf-8",
    )

    bronze_dir = tmp_path / "bronze"
    ingest_zip_or_dir(v1_csv, bronze_dir)
    ingest_zip_or_dir(v2_csv, bronze_dir)
    docs = pq.read_table(bronze_dir / "raw_documents.parquet").to_pylist()

    assert len(docs) == 2
    assert [row["version"] for row in docs] == [1, 2]


def test_bronze_reingest_replaces_obsolete_crosswalks(tmp_path: Path) -> None:
    """Verify re-ingestion keeps crosswalk count stable and removes dropped codes."""
    settings = Settings(data_dir=tmp_path)
    first = ingest_sample_fixtures(settings)
    second = ingest_sample_fixtures(settings)
    assert second.total_crosswalks == first.total_crosswalks

    updated_codes = tmp_path / "updated_crosswalks.csv"
    updated_codes.write_text(
        "doc_id,version,code_system,code\nL33822,12,CPT,72148\n",
        encoding="utf-8",
    )
    ingest_zip_or_dir(updated_codes, settings.bronze_dir)
    codes = pq.read_table(settings.bronze_dir / "raw_code_crosswalks.parquet").to_pylist()
    l33822_codes = [row for row in codes if row["doc_id"] == "L33822" and row["version"] == 12]
    assert [row["code_system"] for row in l33822_codes] == ["HCPCS"]
    assert [row["code"] for row in l33822_codes] == ["72148"]


def test_cms_bulk_lcd_columns_dates_noncovered_exclusion_and_unknown_archive(
    tmp_path: Path,
) -> None:
    """Verify CMS bulk tables parse dates, skip noncovered ICD-10 files, and reject unknown CSVs."""
    cms_dir = tmp_path / "cms_bulk"
    cms_dir.mkdir()
    (cms_dir / "lcd.csv").write_text(
        "lcd_id,lcd_version,title,indication,orig_det_eff_date,ret_date,status\n"
        '35391,3,Lumbar MRI,"<p>Radiculopathy criteria</p>",04/01/2024,,A\n'
        '35392,1,Bad Date Policy,"<p>Body</p>",not-a-date,,A\n',
        encoding="utf-8",
    )
    (cms_dir / "lcd_x_hcpc_code.csv").write_text(
        "lcd_id,lcd_version,hcpc_code_id\n35391,3,72148\n35391,3,E0601\n35391,3,0042T\n",
        encoding="utf-8",
    )
    (cms_dir / "article_x_icd10_covered.csv").write_text(
        "article_id,article_version,icd10_code_id\n56542,1,M51.16\n",
        encoding="utf-8",
    )
    (cms_dir / "article_x_icd10_noncovered.csv").write_text(
        "article_id,article_version,icd10_code_id\n56542,1,Z00.00\n",
        encoding="utf-8",
    )

    result = ingest_zip_or_dir(cms_dir, tmp_path / "bronze")
    docs = {row["doc_id"]: row for row in pq.read_table(result.documents_path).to_pylist()}
    codes = pq.read_table(result.crosswalks_path).to_pylist()

    assert result.total_documents == 2
    assert set(docs) == {"L35391", "L35392"}
    l35391 = docs["L35391"]
    assert l35391["doc_type"] == "LCD"
    assert l35391["effective_date"] == date(2024, 4, 1)
    assert l35391["retired_date"] is None
    assert l35391["status"] == "ACTIVE"
    assert docs["L35392"]["effective_date"] is None
    assert {(row["doc_id"], row["code_system"], row["code"]) for row in codes} == {
        ("L35391", "HCPCS", "72148"),
        ("L35391", "HCPCS", "E0601"),
        ("L35391", "HCPCS", "0042T"),
        ("A56542", "ICD10", "M51.16"),
    }

    unknown_csv = tmp_path / "unknown.csv"
    unknown_csv.write_text("foo,bar\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="No recognized CMS policy"):
        ingest_zip_or_dir(unknown_csv, tmp_path / "bronze_empty")


def test_bronze_partial_bundle_preserves_other_family_crosswalks_and_rejects_garbage_dates(
    tmp_path: Path,
) -> None:
    """Verify LCD crosswalk updates keep NCD codes and trailing garbage dates parse to None."""
    settings = Settings(data_dir=tmp_path)
    ingest_sample_fixtures(settings)

    partial_dir = tmp_path / "partial_bundle"
    partial_dir.mkdir()
    (partial_dir / "lcd.csv").write_text(
        "lcd_id,lcd_version,title,indication,orig_det_eff_date,ret_date,status\n"
        '35399,1,Trailing Garbage Date,"<p>Body</p>",2024-01-15garbage,,A\n',
        encoding="utf-8",
    )
    (partial_dir / "ncd.csv").write_text(
        "ncd_id,ncd_mnl_sect,ncd_vrsn_num,ncd_mnl_sect_title,itm_srvc_desc,ncd_efctv_dt\n"
        '220,220.6,2,PET Scans Updated,"<p>Updated NCD body</p>",2013-06-11\n',
        encoding="utf-8",
    )
    (partial_dir / "lcd_x_hcpc_code.csv").write_text(
        "lcd_id,lcd_version,hcpc_code_id\n35399,1,72148\n",
        encoding="utf-8",
    )

    ingest_zip_or_dir(partial_dir, settings.bronze_dir)
    docs = {
        (row["doc_id"], row["version"]): row
        for row in pq.read_table(settings.bronze_dir / "raw_documents.parquet").to_pylist()
    }
    codes = pq.read_table(settings.bronze_dir / "raw_code_crosswalks.parquet").to_pylist()

    assert docs[("L35399", 1)]["effective_date"] is None
    assert docs[("NCD220.6", 2)]["status"] is None

    ncd_codes = {
        row["code"] for row in codes if row["doc_id"] == "NCD220.6" and row["version"] == 2
    }
    assert ncd_codes >= {"78815", "78816", "C34.90"}
    l35399_codes = [
        row["code"] for row in codes if row["doc_id"] == "L35399" and row["version"] == 1
    ]
    assert l35399_codes == ["72148"]


def test_cms_article_auxiliary_tables_contractor_mac_and_all_data_dedup(tmp_path: Path) -> None:
    """Verify real CMS article tables ignore code-description CSVs, resolve MACs, and dedup zips."""
    all_art_csv_buf = io.BytesIO()
    with zipfile.ZipFile(all_art_csv_buf, "w") as inner:
        inner.writestr(
            "article.csv",
            "article_id,article_version,title,description,article_eff_date,article_pub_date,"
            "article_end_date,date_retired,status\n"
            '54137,2,Response to Comments,"<p>Published RTC body</p>",,'
            "2015-10-01 00:00:00,,,A\n"
            '52725,38,Retired Article,"<p>Retired body</p>",2025-10-01 00:00:00,,'
            "2026-03-05 00:00:00,2026-03-12 11:05:29.433000,R\n"
            '57143,3,Proposed Article,"<p>Draft body</p>",,,,,P\n',
        )
        # Auxiliary code CSV has article_id/article_version/description (no title): must be ignored.
        inner.writestr(
            "article_x_bill_code.csv",
            "article_id,article_version,bill_code_id,description\n"
            "54137,2,011X,Should never overwrite article\n",
        )
        inner.writestr(
            "article_x_hcpc_code.csv",
            "article_id,article_version,hcpc_code_id\n54137,2,J1561\n54137,2,J1561\n",
        )
        inner.writestr(
            "contractor.csv",
            "contractor_id,contractor_version,contractor_bus_name\n"
            "139,2,Noridian Healthcare Solutions LLC\n"
            "140,2,CGS Administrators LLC\n",
        )
        inner.writestr(
            "article_x_contractor.csv",
            "article_id,article_version,contractor_id,contractor_version\n"
            "54137,2,139,2\n"
            "54137,2,140,2\n"
            "52725,38,139,2\n",
        )

    all_art_buf = io.BytesIO()
    with zipfile.ZipFile(all_art_buf, "w") as z:
        z.writestr("all_article_csv.zip", all_art_csv_buf.getvalue())

    # Redundant current_article.zip inside the same outer all_data.zip should be skipped.
    cur_art_csv_buf = io.BytesIO()
    with zipfile.ZipFile(cur_art_csv_buf, "w") as inner:
        inner.writestr(
            "article.csv",
            "article_id,article_version,title,description,article_eff_date,status\n"
            '54137,2,Should Be Skipped,"<p>Duplicate current</p>",2020-01-01,A\n',
        )
    cur_art_buf = io.BytesIO()
    with zipfile.ZipFile(cur_art_buf, "w") as z:
        z.writestr("current_article_csv.zip", cur_art_csv_buf.getvalue())

    all_data_zip = tmp_path / "all_data.zip"
    with zipfile.ZipFile(all_data_zip, "w") as outer:
        outer.writestr("all_article.zip", all_art_buf.getvalue())
        outer.writestr("current_article.zip", cur_art_buf.getvalue())

    res = ingest_zip_or_dir(all_data_zip, tmp_path / "bronze")
    docs = {row["doc_id"]: row for row in pq.read_table(res.documents_path).to_pylist()}
    codes = pq.read_table(res.crosswalks_path).to_pylist()

    assert res.total_documents == 3
    assert docs["A54137"]["title"] == "Response to Comments"
    assert docs["A54137"]["effective_date"] == date(2015, 10, 1)
    assert docs["A54137"]["mac_jurisdiction"] == (
        "CGS Administrators LLC, Noridian Healthcare Solutions LLC"
    )
    assert docs["A52725"]["retired_date"] == date(2026, 3, 5)
    assert docs["A52725"]["status"] == "RETIRED"
    assert docs["A57143"]["status"] == "PROPOSED"
    assert docs["A57143"]["effective_date"] is None
    assert len(codes) == 1
    assert codes[0]["code"] == "J1561"
