"""SQLite database schema and lifecycle for national-perf-audit-sentry.

Tables
------
- indicators            : KPI 元数据（与 meta/kpi_indicators.yaml 对齐）
- national_kpi_facts    : 国考 55 项指标的逐年事实
- weitong_facts         : 卫统 4 表事实（卫统指标编号 + 关联到国考 indicator_code）
- hospital_src_facts    : 院内源（HIS/财务/医务/病案首页）事实
- reconciliations       : 同表 / 跨表 勾稽结果（违规记录）
- anomalies             : 跨年 + SPC + 断崖式等异常聚合
- reports               : 已生成的报告产物索引（Markdown/HTML/JSON）

Public API
----------
- SCHEMA_VERSION
- init_db(db_path)         : 首次运行建库；返回 sqlite3.Connection
- reset_db(db_path)        : 删除并重建库（演示用）
- get_connection(db_path)  : 打开库并启用外键
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Iterable, Optional

SCHEMA_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# DDL
# ---------------------------------------------------------------------------

_DDL_INDICATORS = """
CREATE TABLE IF NOT EXISTS indicators (
    code              TEXT PRIMARY KEY,
    name              TEXT NOT NULL,
    name_cn           TEXT,
    dimension         TEXT NOT NULL,
    dimension_cn      TEXT,
    formula           TEXT,
    unit              TEXT,
    type              TEXT,
    direction         TEXT,
    sources           TEXT,
    thresholds        TEXT,
    responsible_dept  TEXT,
    weitong_ref       TEXT,
    version           TEXT,
    tags              TEXT
);
"""

_DDL_NATIONAL_KPI_FACTS = """
CREATE TABLE IF NOT EXISTS national_kpi_facts (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    year             INTEGER NOT NULL,
    indicator_code   TEXT NOT NULL,
    value            REAL,
    unit             TEXT,
    responsible_dept TEXT,
    source_file      TEXT,
    loaded_at        TEXT,
    note             TEXT,
    UNIQUE (year, indicator_code),
    FOREIGN KEY (indicator_code) REFERENCES indicators(code) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_national_kpi_year
    ON national_kpi_facts (year);
CREATE INDEX IF NOT EXISTS idx_national_kpi_code
    ON national_kpi_facts (indicator_code);
"""

_DDL_WEITONG_FACTS = """
CREATE TABLE IF NOT EXISTS weitong_facts (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    year            INTEGER NOT NULL,
    table_no        INTEGER NOT NULL,
    weitong_code    TEXT NOT NULL,
    indicator_code  TEXT,
    value           REAL,
    unit            TEXT,
    source_file     TEXT,
    loaded_at       TEXT,
    note            TEXT,
    UNIQUE (year, table_no, weitong_code),
    FOREIGN KEY (indicator_code) REFERENCES indicators(code) ON DELETE SET NULL
);
CREATE INDEX IF NOT EXISTS idx_weitong_year
    ON weitong_facts (year);
CREATE INDEX IF NOT EXISTS idx_weitong_table
    ON weitong_facts (table_no);
CREATE INDEX IF NOT EXISTS idx_weitong_indicator
    ON weitong_facts (indicator_code);
"""

_DDL_HOSPITAL_SRC_FACTS = """
CREATE TABLE IF NOT EXISTS hospital_src_facts (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    year            INTEGER NOT NULL,
    source_type     TEXT NOT NULL,
    metric_key      TEXT NOT NULL,
    metric_name     TEXT,
    value           REAL,
    unit            TEXT,
    indicator_code  TEXT,
    department      TEXT,
    source_file     TEXT,
    loaded_at       TEXT,
    note            TEXT,
    UNIQUE (year, source_type, metric_key),
    FOREIGN KEY (indicator_code) REFERENCES indicators(code) ON DELETE SET NULL
);
CREATE INDEX IF NOT EXISTS idx_hospital_src_year
    ON hospital_src_facts (year);
CREATE INDEX IF NOT EXISTS idx_hospital_src_type
    ON hospital_src_facts (source_type);
CREATE INDEX IF NOT EXISTS idx_hospital_src_indicator
    ON hospital_src_facts (indicator_code);
"""

_DDL_RECONCILIATIONS = """
CREATE TABLE IF NOT EXISTS reconciliations (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    year              INTEGER NOT NULL,
    rule_id           TEXT NOT NULL,
    rule_name         TEXT,
    scope             TEXT NOT NULL,         -- 'intra_table' / 'cross_table'
    indicator_code    TEXT,
    left_value        REAL,
    right_value       REAL,
    diff              REAL,
    diff_pct          REAL,
    severity          TEXT,                  -- 'low' / 'medium' / 'high'
    evidence          TEXT,                  -- JSON {left_field, right_field, ...}
    note              TEXT,
    detected_at       TEXT,
    UNIQUE (year, rule_id, indicator_code)
);
CREATE INDEX IF NOT EXISTS idx_recon_year
    ON reconciliations (year);
CREATE INDEX IF NOT EXISTS idx_recon_scope
    ON reconciliations (scope);
CREATE INDEX IF NOT EXISTS idx_recon_indicator
    ON reconciliations (indicator_code);
"""

_DDL_ANOMALIES = """
CREATE TABLE IF NOT EXISTS anomalies (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    year            INTEGER NOT NULL,
    indicator_code  TEXT,
    anomaly_type    TEXT NOT NULL,    -- 'reconciliation' / 'cusum' / 'ewma' /
                                       -- 'variance_change' / 'yoy_jump' / 'mom_jump' / 'missing'
    severity        REAL,             -- 0..10
    score_breakdown TEXT,             -- JSON {components: {...}}
    evidence        TEXT,             -- JSON
    attribution     TEXT,             -- JSON list of possible reasons
    attribution_text TEXT,            -- LLM/template rendered text
    rule_id         TEXT,
    detected_at     TEXT
);
CREATE INDEX IF NOT EXISTS idx_anom_year
    ON anomalies (year);
CREATE INDEX IF NOT EXISTS idx_anom_type
    ON anomalies (anomaly_type);
CREATE INDEX IF NOT EXISTS idx_anom_severity
    ON anomalies (severity);
CREATE INDEX IF NOT EXISTS idx_anom_indicator
    ON anomalies (indicator_code);
"""

_DDL_REPORTS = """
CREATE TABLE IF NOT EXISTS reports (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    year         INTEGER NOT NULL,
    report_type  TEXT NOT NULL,        -- 'brief' / 'top_inconsistencies' / 'meta_audit' / 'forecast'
    format       TEXT NOT NULL,        -- 'md' / 'html' / 'json'
    path         TEXT NOT NULL,
    generated_at TEXT,
    summary      TEXT,
    UNIQUE (year, report_type, format)
);
CREATE INDEX IF NOT EXISTS idx_reports_year
    ON reports (year);
"""

_DDL_META = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);
"""

DDL_STATEMENTS: tuple[str, ...] = (
    _DDL_INDICATORS,
    _DDL_NATIONAL_KPI_FACTS,
    _DDL_WEITONG_FACTS,
    _DDL_HOSPITAL_SRC_FACTS,
    _DDL_RECONCILIATIONS,
    _DDL_ANOMALIES,
    _DDL_REPORTS,
    _DDL_META,
)


# ---------------------------------------------------------------------------
# Connection helpers
# ---------------------------------------------------------------------------


def _enable_foreign_keys(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA foreign_keys = ON;")


def get_connection(db_path: str | os.PathLike[str]) -> sqlite3.Connection:
    """Open a SQLite connection with safe defaults.

    - enables foreign keys
    - sets row_factory = sqlite3.Row (dict-like access)
    """
    db_path = os.fspath(db_path)
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    _enable_foreign_keys(conn)
    return conn


def init_db(db_path: str | os.PathLike[str]) -> sqlite3.Connection:
    """Create all tables if not existing; record schema version.

    Safe to call repeatedly. Returns an open connection.
    """
    conn = get_connection(db_path)
    try:
        with conn:
            for ddl in DDL_STATEMENTS:
                conn.executescript(ddl)
            # 记录 schema 版本
            conn.execute(
                "INSERT OR REPLACE INTO schema_meta (key, value) VALUES (?, ?)",
                ("schema_version", SCHEMA_VERSION),
            )
    finally:
        # 注意：调用方负责关闭；这里保持打开方便链式查询
        pass
    return conn


def reset_db(db_path: str | os.PathLike[str]) -> sqlite3.Connection:
    """Drop all tables and rebuild. Intended for demos / tests only.

    1) delete existing file
    2) init fresh
    """
    db_path = os.fspath(db_path)
    if os.path.exists(db_path):
        os.remove(db_path)
    return init_db(db_path)


def list_tables(conn: sqlite3.Connection) -> list[str]:
    cur = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
    )
    return [row["name"] for row in cur.fetchall()]


def table_exists(conn: sqlite3.Connection, name: str) -> bool:
    cur = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (name,),
    )
    return cur.fetchone() is not None


def get_schema_version(conn: sqlite3.Connection) -> Optional[str]:
    if not table_exists(conn, "schema_meta"):
        return None
    row = conn.execute(
        "SELECT value FROM schema_meta WHERE key='schema_version'"
    ).fetchone()
    return row["value"] if row else None


def apply_ddl(conn: sqlite3.Connection, statements: Iterable[str]) -> None:
    """Apply a list of DDL statements (used by tests / extensions)."""
    with conn:
        for ddl in statements:
            conn.executescript(ddl)


__all__ = [
    "SCHEMA_VERSION",
    "DDL_STATEMENTS",
    "init_db",
    "reset_db",
    "get_connection",
    "list_tables",
    "table_exists",
    "get_schema_version",
    "apply_ddl",
]
