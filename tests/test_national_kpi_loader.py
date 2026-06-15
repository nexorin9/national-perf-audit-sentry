"""tests/test_national_kpi_loader.py — 国考 55 项指标数据加载器测试。

覆盖：
- 字段别名归一（中英文 / 各种叫法）
- 数值解析（含 % / 千分位逗号 / 空 / NaN / 异常）
- 年度解析（含 '年' 后缀）
- 必填列缺失报错
- upsert 行为：首次插入、二次更新、按 year+indicator_code 唯一
- 指标元数据回填：缺省 unit 时从 meta 取
- 未知 indicator_code：默认 warning，strict=True 抛错
- list_years / count_facts / fetch_facts 查询
- 端到端：CSV / Excel 文件 → SQLite
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from db import init_db  # noqa: E402
from loaders import national_kpi as nk  # noqa: E402
from indicators_meta import sync_indicators_to_db  # noqa: E402


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def conn(tmp_path: Path) -> sqlite3.Connection:
    db_path = tmp_path / "test.db"
    c = init_db(db_path)
    # 注入指标元数据，避免 FK 失败
    sync_indicators_to_db(c, meta_dir=ROOT / "meta")
    yield c
    c.close()


# ---------------------------------------------------------------------------
# 列名归一与字段解析
# ---------------------------------------------------------------------------


def test_normalize_columns_aliases():
    df = pd.DataFrame(
        {
            "年度": [2023, 2024],
            "指标编号": ["K01", "K02"],
            "数值": [35.5, 12.4],
            "单位": ["%", "%"],
            "责任科室": ["医务科", "医务科"],
            "备注": ["ok", ""],
        }
    )
    rows = nk.dataframe_to_rows(df)
    assert len(rows) == 2
    assert rows[0]["year"] == 2023
    assert rows[0]["indicator_code"] == "K01"
    assert rows[0]["value"] == 35.5
    assert rows[0]["unit"] == "%"
    assert rows[0]["responsible_dept"] == "医务科"
    assert rows[0]["note"] == "ok"
    assert rows[1]["note"] is None


def test_value_parsing_percent_and_comma():
    df = pd.DataFrame(
        {
            "year": [2023, 2023, 2023],
            "indicator_code": ["K01", "K02", "K03"],
            "value": ["12.5%", "1,234.5", 12.0],
        }
    )
    rows = nk.dataframe_to_rows(df, default_unit_lookup=False)
    assert rows[0]["value"] == 12.5
    assert rows[1]["value"] == 1234.5
    assert rows[2]["value"] == 12.0


def test_value_parsing_empty_becomes_none():
    df = pd.DataFrame(
        {
            "year": [2023, 2023],
            "indicator_code": ["K01", "K02"],
            "value": ["", "nan"],
        }
    )
    rows = nk.dataframe_to_rows(df, default_unit_lookup=False)
    assert rows[0]["value"] is None
    assert rows[1]["value"] is None


def test_value_parsing_invalid_raises():
    df = pd.DataFrame(
        {
            "year": [2023],
            "indicator_code": ["K01"],
            "value": ["abc"],
        }
    )
    with pytest.raises(nk.NationalKpiLoaderError):
        nk.dataframe_to_rows(df)


def test_year_parsing_with_chinese_suffix():
    df = pd.DataFrame(
        {
            "year": ["2023年", "2024年"],
            "indicator_code": ["K01", "K02"],
            "value": [1, 2],
        }
    )
    rows = nk.dataframe_to_rows(df, default_unit_lookup=False)
    assert rows[0]["year"] == 2023
    assert rows[1]["year"] == 2024


def test_year_empty_raises():
    df = pd.DataFrame(
        {"year": [""], "indicator_code": ["K01"], "value": [1]}
    )
    with pytest.raises(nk.NationalKpiLoaderError):
        nk.dataframe_to_rows(df)


def test_missing_required_columns_raises():
    df = pd.DataFrame({"year": [2023], "value": [1]})  # 缺 indicator_code
    with pytest.raises(nk.NationalKpiLoaderError):
        nk.dataframe_to_rows(df)


def test_empty_dataframe_ok():
    df = pd.DataFrame(columns=["year", "indicator_code", "value"])
    rows = nk.dataframe_to_rows(df)
    assert rows == []


def test_blank_rows_are_skipped():
    df = pd.DataFrame(
        {
            "year": [2023, None, 2024],
            "indicator_code": ["K01", None, "K02"],
            "value": [1.0, None, 2.0],
        }
    )
    rows = nk.dataframe_to_rows(df, default_unit_lookup=False)
    assert len(rows) == 2
    assert {r["indicator_code"] for r in rows} == {"K01", "K02"}


# ---------------------------------------------------------------------------
# 元数据回填 + 未知指标
# ---------------------------------------------------------------------------


def test_default_unit_lookup_fills_from_meta():
    df = pd.DataFrame(
        {
            "year": [2023],
            "indicator_code": ["K01"],
            "value": [10.0],
        }
    )
    rows = nk.dataframe_to_rows(df)
    # K01 unit 应为 '%'
    assert rows[0]["unit"] == "%"


def test_unknown_indicator_default_skips_row(conn: sqlite3.Connection):
    """默认（非 strict）行为：未知指标编号的行被静默跳过，避免 FK 失败。"""
    df = pd.DataFrame(
        {
            "year": [2023, 2023],
            "indicator_code": ["ZZZ", "K01"],
            "value": [1.0, 9.0],
        }
    )
    rows = nk.dataframe_to_rows(df, strict_indicator=False)
    # ZZZ 跳过，仅 K01 入库
    assert len(rows) == 1
    assert rows[0]["indicator_code"] == "K01"
    n = nk.load_from_dataframe(df, conn)
    assert n == 1
    assert nk.count_facts(conn) == 1


def test_unknown_indicator_strict_raises():
    df = pd.DataFrame(
        {
            "year": [2023],
            "indicator_code": ["ZZZ"],
            "value": [1.0],
        }
    )
    with pytest.raises(nk.NationalKpiLoaderError):
        nk.dataframe_to_rows(df, strict_indicator=True)


# ---------------------------------------------------------------------------
# upsert 与查询
# ---------------------------------------------------------------------------


def test_upsert_inserts_then_updates(conn: sqlite3.Connection):
    df = pd.DataFrame(
        {
            "year": [2023, 2023, 2024],
            "indicator_code": ["K01", "K02", "K01"],
            "value": [30.0, 12.0, 32.5],
        }
    )
    n = nk.load_from_dataframe(df, conn)
    assert n == 3
    assert nk.count_facts(conn) == 3
    assert sorted(nk.list_years(conn)) == [2023, 2024]
    assert nk.count_facts(conn, year=2023) == 2

    # 再加载一次（同 year+code）→ 应覆盖
    df2 = pd.DataFrame(
        {
            "year": [2023],
            "indicator_code": ["K01"],
            "value": [40.0],
            "note": "updated",
        }
    )
    n2 = nk.load_from_dataframe(df2, conn)
    assert n2 == 1
    assert nk.count_facts(conn) == 3  # 总数不变
    facts = nk.fetch_facts(conn, year=2023)
    k01 = [r for r in facts if r["indicator_code"] == "K01"][0]
    assert k01["value"] == 40.0
    assert k01["note"] == "updated"


def test_fetch_facts_orders_by_year_and_code(conn: sqlite3.Connection):
    df = pd.DataFrame(
        {
            "year": [2024, 2023, 2023],
            "indicator_code": ["K01", "K03", "K01"],
            "value": [1, 3, 1],
        }
    )
    nk.load_from_dataframe(df, conn)
    rows = nk.fetch_facts(conn)
    codes_year = [(r["year"], r["indicator_code"]) for r in rows]
    assert codes_year == sorted(codes_year)


def test_upsert_records_loaded_at_iso(conn: sqlite3.Connection):
    df = pd.DataFrame(
        {"year": [2023], "indicator_code": ["K01"], "value": [1]}
    )
    nk.load_from_dataframe(df, conn)
    rows = nk.fetch_facts(conn, year=2023)
    assert rows[0]["loaded_at"] is not None
    # ISO 格式包含 'T' 与 ':'
    assert "T" in rows[0]["loaded_at"]


# ---------------------------------------------------------------------------
# 端到端：CSV / Excel
# ---------------------------------------------------------------------------


def test_load_csv_end_to_end(tmp_path: Path, conn: sqlite3.Connection):
    csv_path = tmp_path / "kpi.csv"
    csv_path.write_text(
        "年度,指标编号,数值,单位,责任科室,备注\n"
        "2023,K01,30.5,%,医务科,ok\n"
        "2023,K02,12.0,%,医务科,\n"
        "2024,K01,32.0,%,医务科,\n",
        encoding="utf-8",
    )
    n = nk.load_csv(csv_path, conn)
    assert n == 3
    assert nk.count_facts(conn) == 3
    rows = nk.fetch_facts(conn, year=2024)
    assert rows[0]["indicator_code"] == "K01"
    assert rows[0]["value"] == 32.0
    assert rows[0]["source_file"].endswith("kpi.csv")


def test_load_excel_end_to_end(tmp_path: Path, conn: sqlite3.Connection):
    xlsx_path = tmp_path / "kpi.xlsx"
    df = pd.DataFrame(
        {
            "year": [2023, 2024],
            "indicator_code": ["K01", "K02"],
            "value": [10.5, 12.5],
        }
    )
    df.to_excel(xlsx_path, index=False)
    n = nk.load_excel(xlsx_path, conn)
    assert n == 2
    assert nk.count_facts(conn) == 2


def test_load_csv_with_bom(tmp_path: Path, conn: sqlite3.Connection):
    csv_path = tmp_path / "bom.csv"
    # 写入 UTF-8 BOM
    csv_path.write_bytes(
        "\ufeff年度,指标编号,数值\n2023,K01,1.0\n".encode("utf-8")
    )
    n = nk.load_csv(csv_path, conn)
    assert n == 1


def test_load_path_dispatches(tmp_path: Path, conn: sqlite3.Connection):
    csv_path = tmp_path / "x.csv"
    csv_path.write_text("year,indicator_code,value\n2023,K01,1.0\n", encoding="utf-8")
    n = nk.load_path(csv_path, conn)
    assert n == 1


def test_load_csv_unsupported_suffix_raises(tmp_path: Path, conn: sqlite3.Connection):
    p = tmp_path / "x.json"
    p.write_text("{}", encoding="utf-8")
    with pytest.raises(nk.NationalKpiLoaderError):
        nk.load_csv(p, conn)
