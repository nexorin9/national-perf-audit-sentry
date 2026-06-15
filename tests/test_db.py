"""tests/test_db.py — SQLite schema + init/reset lifecycle tests."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

# 确保 src/ 可导入
ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import db  # noqa: E402

# 绑定常用符号
SCHEMA_VERSION = db.SCHEMA_VERSION
DDL_STATEMENTS = db.DDL_STATEMENTS
init_db = db.init_db
reset_db = db.reset_db
get_connection = db.get_connection
list_tables = db.list_tables
table_exists = db.table_exists
get_schema_version = db.get_schema_version
apply_ddl = db.apply_ddl


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def tmp_db_path(tmp_path: Path) -> Path:
    return tmp_path / "audit.db"


@pytest.fixture()
def tmp_db_path_str(tmp_db_path: Path) -> str:
    return str(tmp_db_path)


# ---------------------------------------------------------------------------
# init_db / reset_db
# ---------------------------------------------------------------------------


EXPECTED_TABLES = {
    "indicators",
    "national_kpi_facts",
    "weitong_facts",
    "hospital_src_facts",
    "reconciliations",
    "anomalies",
    "reports",
    "schema_meta",
}


def test_init_db_creates_all_expected_tables(tmp_db_path: Path) -> None:
    conn = init_db(str(tmp_db_path))
    try:
        tables = set(list_tables(conn))
        assert EXPECTED_TABLES.issubset(tables), (
            f"missing tables: {EXPECTED_TABLES - tables}"
        )
    finally:
        conn.close()


def test_init_db_records_schema_version(tmp_db_path: Path) -> None:
    conn = init_db(str(tmp_db_path))
    try:
        assert get_schema_version(conn) == SCHEMA_VERSION
    finally:
        conn.close()


def test_init_db_is_idempotent(tmp_db_path: Path) -> None:
    """二次调用不应报错（CREATE TABLE IF NOT EXISTS）。"""
    c1 = init_db(str(tmp_db_path))
    c1.close()
    c2 = init_db(str(tmp_db_path))
    try:
        # 仍然能读到 schema_version
        assert get_schema_version(c2) == SCHEMA_VERSION
    finally:
        c2.close()


def test_reset_db_removes_existing_data(tmp_db_path: Path) -> None:
    # 先 init + 写入数据
    conn = init_db(str(tmp_db_path))
    conn.execute(
        "INSERT INTO indicators (code, name, dimension, unit) VALUES (?,?,?,?)",
        ("K01", "测试指标", "medical_quality", "%"),
    )
    conn.commit()
    conn.close()

    assert tmp_db_path.exists()

    # reset
    new_conn = reset_db(str(tmp_db_path))
    try:
        row = new_conn.execute(
            "SELECT COUNT(*) AS n FROM indicators"
        ).fetchone()
        assert row["n"] == 0
        assert get_schema_version(new_conn) == SCHEMA_VERSION
    finally:
        new_conn.close()


def test_reset_db_creates_file_when_missing(tmp_path: Path) -> None:
    fresh_path = tmp_path / "fresh.db"
    assert not fresh_path.exists()
    conn = reset_db(str(fresh_path))
    try:
        assert fresh_path.exists()
        assert get_schema_version(conn) == SCHEMA_VERSION
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# get_connection / table_exists
# ---------------------------------------------------------------------------


def test_get_connection_creates_parent_dirs(tmp_path: Path) -> None:
    nested = tmp_path / "deep" / "nested" / "audit.db"
    conn = get_connection(str(nested))
    try:
        cur = conn.execute("PRAGMA foreign_keys")
        assert cur.fetchone()[0] == 1
        # 注意：get_connection 只负责连接 + 启用外键；建表需 init_db
        assert not table_exists(conn, "schema_meta")
    finally:
        conn.close()


def test_init_db_creates_parent_dirs(tmp_path: Path) -> None:
    nested = tmp_path / "deep" / "nested" / "audit.db"
    conn = init_db(str(nested))
    try:
        assert nested.exists()
        assert table_exists(conn, "schema_meta")
    finally:
        conn.close()


def test_get_connection_row_factory_is_row(tmp_db_path: Path) -> None:
    conn = init_db(str(tmp_db_path))
    try:
        conn.execute(
            "INSERT INTO indicators (code, name, dimension) VALUES ('X1','x','d')"
        )
        conn.commit()
        row = conn.execute(
            "SELECT code, name FROM indicators WHERE code='X1'"
        ).fetchone()
        assert row["code"] == "X1"
        assert row["name"] == "x"
    finally:
        conn.close()


def test_table_exists_returns_correct(tmp_db_path: Path) -> None:
    conn = init_db(str(tmp_db_path))
    try:
        assert table_exists(conn, "indicators")
        assert table_exists(conn, "anomalies")
        assert not table_exists(conn, "no_such_table")
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Foreign keys
# ---------------------------------------------------------------------------


def test_foreign_keys_are_enforced(tmp_db_path: Path) -> None:
    """尝试插入不存在 indicator 的 fact 必须失败。"""
    conn = init_db(str(tmp_db_path))
    try:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO national_kpi_facts (year, indicator_code, value) "
                "VALUES (2024, 'NOPE', 1.0)",
            )
            conn.commit()
    finally:
        conn.close()


def test_unique_year_indicator_enforced(tmp_db_path: Path) -> None:
    conn = init_db(str(tmp_db_path))
    try:
        conn.execute(
            "INSERT INTO indicators (code, name, dimension) VALUES ('K01','k','d')"
        )
        conn.execute(
            "INSERT INTO national_kpi_facts (year, indicator_code, value) "
            "VALUES (2024, 'K01', 1.0)"
        )
        conn.commit()
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO national_kpi_facts (year, indicator_code, value) "
                "VALUES (2024, 'K01', 2.0)",
            )
            conn.commit()
    finally:
        conn.close()


def test_unique_year_table_weitong_enforced(tmp_db_path: Path) -> None:
    conn = init_db(str(tmp_db_path))
    try:
        conn.execute(
            "INSERT INTO weitong_facts (year, table_no, weitong_code, value) "
            "VALUES (2024, 1, 'WT01', 10)"
        )
        conn.commit()
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO weitong_facts (year, table_no, weitong_code, value) "
                "VALUES (2024, 1, 'WT01', 20)",
            )
            conn.commit()
    finally:
        conn.close()


def test_unique_year_type_metric_hospital_src_enforced(tmp_db_path: Path) -> None:
    conn = init_db(str(tmp_db_path))
    try:
        conn.execute(
            "INSERT INTO hospital_src_facts "
            "(year, source_type, metric_key, value) "
            "VALUES (2024, 'his', 'bed_count', 1000)"
        )
        conn.commit()
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO hospital_src_facts "
                "(year, source_type, metric_key, value) "
                "VALUES (2024, 'his', 'bed_count', 1100)",
            )
            conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# apply_ddl / public exports
# ---------------------------------------------------------------------------


def test_apply_ddl_runs_supplied_statements(tmp_db_path: Path) -> None:
    conn = init_db(str(tmp_db_path))
    try:
        apply_ddl(
            conn,
            [
                "CREATE TABLE IF NOT EXISTS adhoc (a INTEGER PRIMARY KEY)",
            ],
        )
        assert table_exists(conn, "adhoc")
    finally:
        conn.close()


def test_ddl_statements_count() -> None:
    # 7 张业务表 + schema_meta = 8 个 DDL 块
    assert len(DDL_STATEMENTS) == 8


def test_schema_version_format() -> None:
    # 简单 sanity check
    parts = SCHEMA_VERSION.split(".")
    assert len(parts) == 3
    for p in parts:
        assert p.isdigit()
