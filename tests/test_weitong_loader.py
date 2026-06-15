"""tests/test_weitong_loader.py — 卫统 4 表数据加载器测试。

覆盖：
- 列名别名归一（中英文 / 各种叫法）
- 数值解析（含 % / 千分位逗号 / 空 / NaN / 异常）
- 年度解析（含「年」后缀）
- 必填列缺失报错
- 卫统 → 国考 indicator_code 默认映射（WT1-01→K01 等）
- 显式 indicator_code 覆盖默认
- 未映射的卫统指标（无 indicator_code）也能写入
- 未知表号 strict_table 抛错；非严格模式不抛
- upsert 行为：首次插入、二次更新、按 year+table_no+weitong_code 唯一
- 端到端：CSV / Excel 文件 → SQLite
- load_path 推断 table_no（从文件名）
- list_years / count_facts / fetch_facts 查询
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
from loaders import weitong as wt  # noqa: E402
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
# 默认映射与表号
# ---------------------------------------------------------------------------


def test_list_supported_tables():
    assert wt.list_supported_tables() == [1, 2, 3, 4]


def test_get_table_name_known():
    assert wt.get_table_name(1) == "卫统1表-医疗业务情况"
    assert wt.get_table_name(2) == "卫统2表-抢救情况"
    assert wt.get_table_name(3) == "卫统3表-满意度"
    assert wt.get_table_name(4) == "卫统4表-床位/人力资源/设备"


def test_get_table_name_unknown_raises():
    with pytest.raises(wt.WeitongLoaderError):
        wt.get_table_name(99)


def test_lookup_default_mapping_table1():
    m = wt.lookup_mapping(1, "WT1-01")
    assert m is not None
    assert m["indicator_code"] == "K01"
    assert m["unit"] == "%"

    m = wt.lookup_mapping(1, "WT1-04")
    assert m["indicator_code"] == "Z02"


def test_lookup_default_mapping_table2():
    m = wt.lookup_mapping(2, "WT2-01")
    assert m["indicator_code"] == "K09"


def test_lookup_default_mapping_table3():
    assert wt.lookup_mapping(3, "WT3-01")["indicator_code"] == "M01"
    assert wt.lookup_mapping(3, "WT3-02")["indicator_code"] == "M02"


def test_lookup_default_mapping_table4_no_kpi():
    """卫统 4 表默认不映射到国考指标（indicator_code 为 None）。"""
    m = wt.lookup_mapping(4, "WT4-01")
    assert m is not None
    assert m["indicator_code"] is None


def test_lookup_mapping_custom_overrides_default():
    custom = {(1, "WT1-01"): {"indicator_code": "K99", "name": "x", "unit": "%"}}
    m = wt.lookup_mapping(1, "WT1-01", custom=custom)
    assert m["indicator_code"] == "K99"


def test_load_weitong_mapping_missing_returns_empty(tmp_path: Path):
    assert wt.load_weitong_mapping(tmp_path) == {}


# ---------------------------------------------------------------------------
# 列名归一与字段解析
# ---------------------------------------------------------------------------


def test_normalize_columns_aliases():
    df = pd.DataFrame(
        {
            "年度": [2023, 2024],
            "卫统指标编号": ["WT1-01", "WT1-02"],
            "数值": [35.5, 12.4],
            "单位": ["%", "%"],
            "国考指标编号": ["", ""],
            "备注": ["ok", ""],
        }
    )
    rows = wt.dataframe_to_rows(df, table_no=1)
    assert len(rows) == 2
    assert rows[0]["year"] == 2023
    assert rows[0]["weitong_code"] == "WT1-01"
    assert rows[0]["value"] == 35.5
    assert rows[0]["table_no"] == 1
    # 默认映射应回填 indicator_code
    assert rows[0]["indicator_code"] == "K01"
    assert rows[1]["indicator_code"] == "K02"
    assert rows[0]["note"] == "ok"
    assert rows[1]["note"] is None


def test_value_parsing_percent_and_comma():
    df = pd.DataFrame(
        {
            "year": [2023, 2023, 2023],
            "weitong_code": ["WT1-01", "WT1-02", "WT1-04"],
            "value": ["12.5%", "1,234.5", 12.0],
        }
    )
    rows = wt.dataframe_to_rows(df, table_no=1)
    assert rows[0]["value"] == 12.5
    assert rows[1]["value"] == 1234.5
    assert rows[2]["value"] == 12.0


def test_value_parsing_empty_becomes_none():
    df = pd.DataFrame(
        {
            "year": [2023, 2023],
            "weitong_code": ["WT1-01", "WT1-02"],
            "value": ["", "nan"],
        }
    )
    rows = wt.dataframe_to_rows(df, table_no=1)
    assert rows[0]["value"] is None
    assert rows[1]["value"] is None


def test_value_parsing_invalid_raises():
    df = pd.DataFrame(
        {"year": [2023], "weitong_code": ["WT1-01"], "value": ["abc"]}
    )
    with pytest.raises(wt.WeitongLoaderError):
        wt.dataframe_to_rows(df, table_no=1)


def test_year_parsing_with_chinese_suffix():
    df = pd.DataFrame(
        {
            "year": ["2023年", "2024年"],
            "weitong_code": ["WT1-01", "WT1-02"],
            "value": [1, 2],
        }
    )
    rows = wt.dataframe_to_rows(df, table_no=1)
    assert rows[0]["year"] == 2023
    assert rows[1]["year"] == 2024


def test_year_empty_raises():
    df = pd.DataFrame(
        {"year": [""], "weitong_code": ["WT1-01"], "value": [1]}
    )
    with pytest.raises(wt.WeitongLoaderError):
        wt.dataframe_to_rows(df, table_no=1)


def test_missing_required_columns_raises():
    df = pd.DataFrame({"year": [2023], "value": [1]})  # 缺 weitong_code
    with pytest.raises(wt.WeitongLoaderError):
        wt.dataframe_to_rows(df, table_no=1)


def test_empty_dataframe_ok():
    df = pd.DataFrame(columns=["year", "weitong_code", "value"])
    rows = wt.dataframe_to_rows(df, table_no=1)
    assert rows == []


def test_blank_rows_are_skipped():
    df = pd.DataFrame(
        {
            "year": [2023, None, 2024],
            "weitong_code": ["WT1-01", None, "WT1-02"],
            "value": [1.0, None, 2.0],
        }
    )
    rows = wt.dataframe_to_rows(df, table_no=1)
    assert len(rows) == 2
    assert {r["weitong_code"] for r in rows} == {"WT1-01", "WT1-02"}


# ---------------------------------------------------------------------------
# 表号与字段映射
# ---------------------------------------------------------------------------


def test_unknown_table_strict_raises():
    df = pd.DataFrame(
        {"year": [2023], "weitong_code": ["WT1-01"], "value": [1]}
    )
    with pytest.raises(wt.WeitongLoaderError):
        wt.dataframe_to_rows(df, table_no=99, strict_table=True)


def test_unknown_table_non_strict_allowed():
    df = pd.DataFrame(
        {"year": [2023], "weitong_code": ["WT1-01"], "value": [1]}
    )
    rows = wt.dataframe_to_rows(df, table_no=99, strict_table=False)
    assert rows[0]["table_no"] == 99


def test_explicit_indicator_code_overrides_default():
    df = pd.DataFrame(
        {
            "year": [2023],
            "weitong_code": ["WT1-01"],
            "value": [10.0],
            "indicator_code": ["K05"],  # 显式覆盖
        }
    )
    rows = wt.dataframe_to_rows(df, table_no=1)
    assert rows[0]["indicator_code"] == "K05"


def test_explicit_indicator_code_invalid_in_strict_mode():
    df = pd.DataFrame(
        {
            "year": [2023],
            "weitong_code": ["WT1-01"],
            "value": [10.0],
            "indicator_code": ["ZZZZ"],
        }
    )
    with pytest.raises(wt.WeitongLoaderError):
        wt.dataframe_to_rows(df, table_no=1, strict_indicator=True)


def test_unknown_weitong_code_in_strict_mode():
    df = pd.DataFrame(
        {
            "year": [2023],
            "weitong_code": ["WT1-99"],
            "value": [10.0],
        }
    )
    with pytest.raises(wt.WeitongLoaderError):
        wt.dataframe_to_rows(df, table_no=1, strict_indicator=True)


def test_unmapped_weitong_code_allowed_non_strict():
    """未在默认映射中且未显式给 indicator_code：允许写入（indicator_code=None）。"""
    df = pd.DataFrame(
        {
            "year": [2023],
            "weitong_code": ["WT1-99"],
            "value": [10.0],
        }
    )
    rows = wt.dataframe_to_rows(df, table_no=1, strict_indicator=False)
    assert rows[0]["indicator_code"] is None


def test_table4_default_no_indicator_code():
    df = pd.DataFrame(
        {
            "year": [2023, 2023],
            "weitong_code": ["WT4-01", "WT4-02"],
            "value": [1200, 1180],
        }
    )
    rows = wt.dataframe_to_rows(df, table_no=4)
    assert all(r["indicator_code"] is None for r in rows)
    # unit 应来自默认映射
    assert rows[0]["unit"] == "张"


# ---------------------------------------------------------------------------
# upsert 与查询
# ---------------------------------------------------------------------------


def test_upsert_inserts_then_updates(conn: sqlite3.Connection):
    df = pd.DataFrame(
        {
            "year": [2023, 2023, 2024],
            "weitong_code": ["WT1-01", "WT1-02", "WT1-01"],
            "value": [30.0, 12.0, 32.5],
        }
    )
    n = wt.load_from_dataframe(df, conn, table_no=1)
    assert n == 3
    assert wt.count_facts(conn) == 3
    assert sorted(wt.list_years(conn)) == [2023, 2024]
    assert wt.count_facts(conn, year=2023) == 2

    # 再加载一次（同 year+table_no+weitong_code）→ 应覆盖
    df2 = pd.DataFrame(
        {
            "year": [2023],
            "weitong_code": ["WT1-01"],
            "value": [40.0],
            "note": "updated",
        }
    )
    n2 = wt.load_from_dataframe(df2, conn, table_no=1)
    assert n2 == 1
    assert wt.count_facts(conn) == 3  # 总数不变
    facts = wt.fetch_facts(conn, year=2023, table_no=1)
    w01 = [r for r in facts if r["weitong_code"] == "WT1-01"][0]
    assert w01["value"] == 40.0
    assert w01["note"] == "updated"


def test_upsert_preserves_indicator_code_mapping(conn: sqlite3.Connection):
    """WT1-01 → K01 的默认映射在 upsert 后能在数据库中查到。"""
    df = pd.DataFrame(
        {
            "year": [2023],
            "weitong_code": ["WT1-01"],
            "value": [35.5],
        }
    )
    wt.load_from_dataframe(df, conn, table_no=1)
    facts = wt.fetch_facts(conn, year=2023, table_no=1)
    assert facts[0]["indicator_code"] == "K01"
    assert facts[0]["unit"] == "%"


def test_fetch_facts_filters_by_table_no(conn: sqlite3.Connection):
    df1 = pd.DataFrame(
        {"year": [2023], "weitong_code": ["WT1-01"], "value": [30.0]}
    )
    df3 = pd.DataFrame(
        {"year": [2023], "weitong_code": ["WT3-01"], "value": [88.0]}
    )
    wt.load_from_dataframe(df1, conn, table_no=1)
    wt.load_from_dataframe(df3, conn, table_no=3)
    assert wt.count_facts(conn, table_no=1) == 1
    assert wt.count_facts(conn, table_no=3) == 1
    assert wt.count_facts(conn, table_no=2) == 0
    assert wt.count_facts(conn) == 2


def test_fetch_facts_orders_by_year_table_code(conn: sqlite3.Connection):
    df = pd.DataFrame(
        {
            "year": [2024, 2023, 2023],
            "weitong_code": ["WT1-01", "WT1-03", "WT1-01"],
            "value": [1, 3, 1],
        }
    )
    wt.load_from_dataframe(df, conn, table_no=1)
    rows = wt.fetch_facts(conn)
    keys = [(r["year"], r["table_no"], r["weitong_code"]) for r in rows]
    assert keys == sorted(keys)


def test_upsert_records_loaded_at_iso(conn: sqlite3.Connection):
    df = pd.DataFrame(
        {"year": [2023], "weitong_code": ["WT1-01"], "value": [1]}
    )
    wt.load_from_dataframe(df, conn, table_no=1)
    rows = wt.fetch_facts(conn, year=2023, table_no=1)
    assert rows[0]["loaded_at"] is not None
    assert "T" in rows[0]["loaded_at"]


def test_load_4_tables_independently(conn: sqlite3.Connection):
    """4 张表都跑一遍，验证入口函数可独立调用。"""
    df1 = pd.DataFrame(
        {"year": [2023], "weitong_code": ["WT1-01"], "value": [30.0]}
    )
    df2 = pd.DataFrame(
        {"year": [2023], "weitong_code": ["WT2-01"], "value": [85.0]}
    )
    df3 = pd.DataFrame(
        {"year": [2023], "weitong_code": ["WT3-01"], "value": [88.0]}
    )
    df4 = pd.DataFrame(
        {"year": [2023], "weitong_code": ["WT4-01"], "value": [1200]}
    )
    assert wt.load_table1.__wrapped__ if hasattr(wt.load_table1, "__wrapped__") else True
    n1 = wt.load_table1(_df_to_csv(df1, "t1"), conn)
    n2 = wt.load_table2(_df_to_csv(df2, "t2"), conn)
    n3 = wt.load_table3(_df_to_csv(df3, "t3"), conn)
    n4 = wt.load_table4(_df_to_csv(df4, "t4"), conn)
    assert (n1, n2, n3, n4) == (1, 1, 1, 1)
    assert wt.count_facts(conn) == 4
    assert wt.count_facts(conn, table_no=4) == 1


def _df_to_csv(df: pd.DataFrame, name: str) -> "Path":
    """辅助：把 DataFrame 写到临时文件。返回 Path 仅用于测试。"""
    import tempfile

    p = Path(tempfile.gettempdir()) / f"weitong_{name}.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)
    return p


# ---------------------------------------------------------------------------
# 端到端：CSV / Excel
# ---------------------------------------------------------------------------


def test_load_csv_end_to_end(tmp_path: Path, conn: sqlite3.Connection):
    csv_path = tmp_path / "weitong.csv"
    csv_path.write_text(
        "年度,卫统指标编号,数值\n"
        "2023,WT1-01,30.5\n"
        "2023,WT1-02,12.0\n"
        "2024,WT1-01,32.0\n",
        encoding="utf-8",
    )
    n = wt.load_table1(csv_path, conn)
    assert n == 3
    assert wt.count_facts(conn) == 3
    rows = wt.fetch_facts(conn, year=2024, table_no=1)
    assert rows[0]["weitong_code"] == "WT1-01"
    assert rows[0]["value"] == 32.0
    assert rows[0]["source_file"].endswith("weitong.csv")


def test_load_excel_end_to_end(tmp_path: Path, conn: sqlite3.Connection):
    xlsx_path = tmp_path / "weitong.xlsx"
    df = pd.DataFrame(
        {
            "year": [2023, 2024],
            "weitong_code": ["WT1-01", "WT1-02"],
            "value": [10.5, 12.5],
        }
    )
    df.to_excel(xlsx_path, index=False)
    n = wt.load_table1(xlsx_path, conn)
    assert n == 2
    assert wt.count_facts(conn) == 2


def test_load_csv_with_bom(tmp_path: Path, conn: sqlite3.Connection):
    csv_path = tmp_path / "bom.csv"
    csv_path.write_bytes(
        "\ufeff年度,卫统指标编号,数值\n2023,WT1-01,1.0\n".encode("utf-8")
    )
    n = wt.load_table1(csv_path, conn)
    assert n == 1


def test_load_path_infer_table_no(tmp_path: Path, conn: sqlite3.Connection):
    csv_path = tmp_path / "weitong_t1_2023.csv"
    csv_path.write_text("year,weitong_code,value\n2023,WT1-01,1.0\n", encoding="utf-8")
    n = wt.load_path(csv_path, conn)
    assert n == 1
    rows = wt.fetch_facts(conn, table_no=1)
    assert rows[0]["weitong_code"] == "WT1-01"


def test_load_path_infer_table_no_chinese(tmp_path: Path, conn: sqlite3.Connection):
    csv_path = tmp_path / "卫统3_2023.csv"
    csv_path.write_text("year,weitong_code,value\n2023,WT3-01,88.0\n", encoding="utf-8")
    n = wt.load_path(csv_path, conn)
    assert n == 1
    assert wt.count_facts(conn, table_no=3) == 1


def test_load_path_no_infer_raises(tmp_path: Path, conn: sqlite3.Connection):
    csv_path = tmp_path / "data.csv"
    csv_path.write_text("year,weitong_code,value\n2023,WT1-01,1.0\n", encoding="utf-8")
    with pytest.raises(wt.WeitongLoaderError):
        wt.load_path(csv_path, conn)


def test_load_path_explicit_table_no(tmp_path: Path, conn: sqlite3.Connection):
    csv_path = tmp_path / "mystery.csv"
    csv_path.write_text("year,weitong_code,value\n2023,WT2-01,85.0\n", encoding="utf-8")
    n = wt.load_path(csv_path, conn, table_no=2)
    assert n == 1
    assert wt.count_facts(conn, table_no=2) == 1


def test_load_csv_unsupported_suffix_raises(tmp_path: Path, conn: sqlite3.Connection):
    p = tmp_path / "x.json"
    p.write_text("{}", encoding="utf-8")
    with pytest.raises(wt.WeitongLoaderError):
        wt.load_table1(p, conn)
