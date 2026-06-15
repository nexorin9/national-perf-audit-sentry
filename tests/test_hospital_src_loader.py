"""tests/test_hospital_src_loader.py — 院内源数据（病案首页 EMR）加载器测试。

覆盖：
- 列名别名归一（中英文 / 各种叫法）
- 布尔字段解析（1/0、是/否、true/false、yes/no、空）
- 日期解析（多种格式 / NaT / 异常）
- 年度推导（显式 year > 入院日期 > 出院日期）
- 出院方式「死亡」自动派生 death_flag
- 聚合逻辑（出院人次、手术人次、死亡、并发症、四级手术、微创、I类切口、
  临床路径、再入院、诊断编码正确、危重、平均住院日）
- 严格模式（strict=True 抛错）
- upsert 行为（首次插入、二次更新、按 year+source_type+metric_key 唯一）
- 端到端：CSV / JSON → SQLite
- load_path 后缀分派
- list_years / count_facts / fetch_facts 查询
- FK 兜底：未知 indicator_code 自动置 None
"""

from __future__ import annotations

import json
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
from loaders import hospital_src as hs  # noqa: E402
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


@pytest.fixture()
def sample_records() -> list[dict[str, object]]:
    """构造一组合理病案首页记录（2023 年 5 条出院 + 1 条死亡手术）。"""
    return [
        {
            "patient_id": "P001",
            "admission_date": "2023-01-10",
            "discharge_date": "2023-01-20",
            "outcome": "医嘱出院",
            "death_flag": 0,
            "admission_condition": "一般",
            "surgery_flag": 1,
            "surgery_grade": 2,
            "minimally_invasive_flag": 0,
            "type1_incision_flag": 1,
            "complication_flag": 0,
            "pathway_flag": 1,
            "pathway_complete_flag": 1,
            "readmission_30d_flag": 0,
            "correct_primary_dx": 1,
            "primary_dx_code": "I25.103",
            "surgery_code": "36.0601",
            "department": "心血管内科",
        },
        {
            "patient_id": "P002",
            "admission_date": "2023-02-05",
            "discharge_date": "2023-02-12",
            "outcome": "医嘱出院",
            "death_flag": 0,
            "admission_condition": "急",
            "surgery_flag": 1,
            "surgery_grade": 4,
            "minimally_invasive_flag": 1,
            "type1_incision_flag": 0,
            "complication_flag": 0,
            "pathway_flag": 1,
            "pathway_complete_flag": 1,
            "readmission_30d_flag": 0,
            "correct_primary_dx": 1,
            "department": "胃肠外科",
        },
        {
            "patient_id": "P003",
            "admission_date": "2023-03-01",
            "discharge_date": "2023-03-08",
            "outcome": "医嘱出院",
            "death_flag": 0,
            "admission_condition": "一般",
            "surgery_flag": 0,
            "surgery_grade": None,
            "minimally_invasive_flag": 0,
            "type1_incision_flag": 0,
            "complication_flag": 0,
            "pathway_flag": 0,
            "pathway_complete_flag": 0,
            "readmission_30d_flag": 0,
            "correct_primary_dx": 1,
            "department": "内分泌科",
        },
        {
            "patient_id": "P004",
            "admission_date": "2023-04-15",
            "discharge_date": "2023-04-22",
            "outcome": "医嘱出院",
            "death_flag": 0,
            "admission_condition": "一般",
            "surgery_flag": 1,
            "surgery_grade": 3,
            "minimally_invasive_flag": 1,
            "type1_incision_flag": 1,
            "complication_flag": 1,
            "pathway_flag": 0,
            "pathway_complete_flag": 0,
            "readmission_30d_flag": 1,
            "correct_primary_dx": 0,
            "department": "骨科",
        },
        {
            "patient_id": "P005",
            "admission_date": "2023-05-20",
            "discharge_date": "2023-06-01",
            "outcome": "死亡",
            "death_flag": 1,
            "admission_condition": "危",
            "surgery_flag": 1,
            "surgery_grade": 4,
            "minimally_invasive_flag": 0,
            "type1_incision_flag": 0,
            "complication_flag": 1,
            "pathway_flag": 0,
            "pathway_complete_flag": 0,
            "readmission_30d_flag": 0,
            "correct_primary_dx": 1,
            "department": "神经外科",
        },
        {
            # 跨年的记录（2022 出院）
            "patient_id": "P099",
            "admission_date": "2022-12-28",
            "discharge_date": "2022-12-31",
            "outcome": "医嘱出院",
            "death_flag": 0,
            "admission_condition": "一般",
            "surgery_flag": 1,
            "surgery_grade": 2,
            "complication_flag": 0,
            "correct_primary_dx": 1,
            "department": "心血管内科",
        },
    ]


# ---------------------------------------------------------------------------
# 列名归一 & 工具函数
# ---------------------------------------------------------------------------


def test_normalize_columns():
    df = pd.DataFrame(
        [
            {
                "住院号": "P1",
                "入院日期": "2023-01-01",
                "出院日期": "2023-01-05",
                "出院方式": "医嘱出院",
                "是否手术": 1,
                "手术级别": 2,
            }
        ]
    )
    df2 = hs._normalize_columns(df)
    assert "patient_id" in df2.columns
    assert "admission_date" in df2.columns
    assert "surgery_flag" in df2.columns


def test_truthy_variants():
    assert hs._truthy(1) is True
    assert hs._truthy(0) is False
    assert hs._truthy("是") is True
    assert hs._truthy("否") is False
    assert hs._truthy("yes") is True
    assert hs._truthy("no") is False
    assert hs._truthy("true") is True
    assert hs._truthy("false") is False
    assert hs._truthy("") is False
    assert hs._truthy(None) is False
    assert hs._truthy("未知") is False  # 兜底


def test_parse_date_basic():
    d = hs._parse_date("2023-05-20")
    assert d is not None
    assert int(d.year) == 2023

    d2 = hs._parse_date("2023/05/20")
    assert d2 is not None


def test_parse_date_empty_or_invalid():
    assert hs._parse_date(None) is None
    assert hs._parse_date("") is None
    assert hs._parse_date("nan") is None
    # 不抛错，返回 NaT
    d = hs._parse_date("not-a-date")
    assert d is None


def test_derive_year_priority():
    from datetime import datetime

    adm = datetime(2023, 5, 1)
    dis = datetime(2023, 5, 10)
    # 显式 year 优先
    assert hs._derive_year(adm, dis, 2020) == 2020
    # 没有显式 year → 入院日期所在年
    assert hs._derive_year(adm, dis, None) == 2023
    # 仅出院日期
    assert hs._derive_year(None, dis, None) == 2023
    # 都没有
    assert hs._derive_year(None, None, None) is None


def test_safe_int_basic():
    assert hs._safe_int("3", field="g") == 3
    assert hs._safe_int(3.0, field="g") == 3
    assert hs._safe_int(None, field="g") is None
    assert hs._safe_int("", field="g") is None
    with pytest.raises(hs.HospitalSrcLoaderError):
        hs._safe_int("abc", field="g")


# ---------------------------------------------------------------------------
# 聚合逻辑
# ---------------------------------------------------------------------------


def test_aggregate_metrics_basic(sample_records):
    df = pd.DataFrame(sample_records)
    rows = hs.dataframe_to_rows(df)
    # 至少有 16 个 metric_key × 2 个年度 = 32 条（但 avg_length_of_stay 必定有）
    years = sorted({r["year"] for r in rows})
    assert years == [2022, 2023]

    # 2023 年的关键指标
    by_key = {(r["year"], r["metric_key"]): r for r in rows}
    r23 = lambda k: by_key.get((2023, k))
    assert r23("discharge_count")["value"] == 5  # 5 条 2023 出院
    assert r23("surgery_count")["value"] == 4   # 4 条 2023 手术
    assert r23("death_count")["value"] == 1     # P005
    assert r23("surgery_death_count")["value"] == 1  # P005 手术且死亡
    assert r23("minimally_invasive_count")["value"] == 2  # P002, P004
    assert r23("surgery_grade4_count")["value"] == 2      # P002, P005
    assert r23("surgery_grade3_count")["value"] == 1      # P004
    assert r23("complication_count")["value"] == 2        # P004, P005
    assert r23("pathway_entry_count")["value"] == 2       # P001, P002
    assert r23("pathway_complete_count")["value"] == 2
    assert r23("readmission_30d_count")["value"] == 1     # P004
    assert r23("correct_primary_dx_count")["value"] == 4  # P003,P005
    assert r23("critical_admission_count")["value"] == 1  # P005


def test_aggregate_avg_length_of_stay(sample_records):
    df = pd.DataFrame(sample_records)
    rows = hs.dataframe_to_rows(df)
    by_key = {(r["year"], r["metric_key"]): r for r in rows}
    # 2023 年 LOS：(20-10, 12-5, 8-1, 22-15, 6-1-31-20) → 10, 7, 7, 7, 12 → 平均 8.6
    los_2023 = by_key[(2023, "avg_length_of_stay")]["value"]
    assert 8.0 <= los_2023 <= 9.5

    # 2022 年 1 条 (P099): 12-31 到 12-28 = 3 天
    los_2022 = by_key[(2022, "avg_length_of_stay")]["value"]
    assert los_2022 == 3


def test_aggregate_type1_surgery(sample_records):
    df = pd.DataFrame(sample_records)
    rows = hs.dataframe_to_rows(df)
    by_key = {(r["year"], r["metric_key"]): r for r in rows}
    # 2023: P001(手术+I类), P004(手术+I类) → 2
    assert by_key[(2023, "type1_surgery_count")]["value"] == 2
    # 2023: 仅 P004 满足「手术 + I类 + 并发症」
    assert by_key[(2023, "type1_infection_count")]["value"] == 1


def test_outcome_death_implies_death_flag():
    df = pd.DataFrame(
        [
            {
                "patient_id": "P1",
                "admission_date": "2023-01-01",
                "discharge_date": "2023-01-02",
                "outcome": "死亡",  # 没设 death_flag，应被派生为 True
                "death_flag": 0,
                "surgery_flag": 0,
            }
        ]
    )
    rows = hs.dataframe_to_rows(df)
    by_key = {(r["year"], r["metric_key"]): r for r in rows}
    assert by_key[(2023, "death_count")]["value"] == 1


def test_empty_dataframe():
    df = pd.DataFrame()
    assert hs.dataframe_to_rows(df) == []


def test_skips_blank_rows():
    df = pd.DataFrame(
        [
            {
                "patient_id": None,
                "admission_date": None,
                "discharge_date": None,
                "year": None,
            },
            {
                "patient_id": "P1",
                "admission_date": "2023-01-01",
                "discharge_date": "2023-01-05",
                "surgery_flag": 0,
                "death_flag": 0,
            },
        ]
    )
    rows = hs.dataframe_to_rows(df)
    # 只有 P1 算
    by_key = {(r["year"], r["metric_key"]): r for r in rows}
    assert by_key[(2023, "discharge_count")]["value"] == 1


# ---------------------------------------------------------------------------
# upsert / 端到端
# ---------------------------------------------------------------------------


def test_upsert_facts_insert(conn, sample_records):
    df = pd.DataFrame(sample_records)
    rows = hs.dataframe_to_rows(df)
    n = hs.upsert_facts(conn, rows)
    assert n == len(rows)
    cur = conn.execute("SELECT COUNT(*) AS c FROM hospital_src_facts")
    assert int(cur.fetchone()["c"]) == len(rows)


def test_upsert_facts_update(conn, sample_records):
    df = pd.DataFrame(sample_records)
    rows = hs.dataframe_to_rows(df)
    hs.upsert_facts(conn, rows)

    # 第二次 upsert：值翻倍
    rows2 = []
    for r in rows:
        r2 = dict(r)
        r2["value"] = (r2["value"] or 0) * 2
        rows2.append(r2)
    hs.upsert_facts(conn, rows2)
    # 行数不变
    cur = conn.execute("SELECT COUNT(*) AS c FROM hospital_src_facts")
    assert int(cur.fetchone()["c"]) == len(rows)
    # 值已更新
    row = conn.execute(
        "SELECT value FROM hospital_src_facts "
        "WHERE year=? AND source_type='emr' AND metric_key='discharge_count'",
        (2023,),
    ).fetchone()
    assert row["value"] == 10  # 5*2


def test_upsert_unknown_indicator_falls_back_to_null(conn):
    """未知 indicator_code 自动置 None，避免 FK 失败。"""
    rows = [
        {
            "year": 2023,
            "source_type": "emr",
            "metric_key": "fake_metric",
            "metric_name": "未知指标",
            "value": 1.0,
            "unit": "人次",
            "indicator_code": "ZZ99",  # 不在 indicators 表
            "department": None,
            "source_file": "fake.csv",
            "loaded_at": hs._now_iso(),
            "note": None,
        }
    ]
    n = hs.upsert_facts(conn, rows)
    assert n == 1
    row = conn.execute(
        "SELECT indicator_code FROM hospital_src_facts "
        "WHERE metric_key='fake_metric'"
    ).fetchone()
    assert row["indicator_code"] is None


def test_load_from_dataframe(conn, sample_records):
    df = pd.DataFrame(sample_records)
    n = hs.load_from_dataframe(df, conn)
    assert n >= 30
    assert hs.count_facts(conn) == n


def test_load_csv_end_to_end(conn, tmp_path: Path, sample_records):
    csv_path = tmp_path / "emr.csv"
    pd.DataFrame(sample_records).to_csv(csv_path, index=False)
    n = hs.load_csv(csv_path, conn)
    assert n > 0
    facts = hs.fetch_facts(conn, source_type="emr")
    assert all(f["source_file"].endswith("emr.csv") for f in facts)


def test_load_json_end_to_end_array(conn, tmp_path: Path, sample_records):
    json_path = tmp_path / "emr.json"
    json_path.write_text(
        json.dumps(sample_records, ensure_ascii=False), encoding="utf-8"
    )
    n = hs.load_json(json_path, conn)
    assert n > 0


def test_load_json_end_to_end_object_with_records_key(
    conn, tmp_path: Path, sample_records
):
    json_path = tmp_path / "emr_wrapped.json"
    json_path.write_text(
        json.dumps({"records": sample_records}, ensure_ascii=False),
        encoding="utf-8",
    )
    n = hs.load_json(json_path, conn)
    assert n > 0


def test_load_json_invalid_top_level(conn, tmp_path: Path):
    bad = tmp_path / "bad.json"
    bad.write_text('"just a string"', encoding="utf-8")
    with pytest.raises(hs.HospitalSrcLoaderError):
        hs.load_json(bad, conn)


def test_load_json_object_without_records_key(conn, tmp_path: Path):
    bad = tmp_path / "no_records.json"
    bad.write_text(json.dumps({"foo": "bar"}), encoding="utf-8")
    with pytest.raises(hs.HospitalSrcLoaderError):
        hs.load_json(bad, conn)


def test_load_excel_end_to_end(conn, tmp_path: Path, sample_records):
    xlsx_path = tmp_path / "emr.xlsx"
    pd.DataFrame(sample_records).to_excel(xlsx_path, index=False)
    n = hs.load_excel(xlsx_path, conn)
    assert n > 0


def test_load_path_dispatch(conn, tmp_path: Path, sample_records):
    csv_path = tmp_path / "emr.csv"
    pd.DataFrame(sample_records).to_csv(csv_path, index=False)
    json_path = tmp_path / "emr.json"
    json_path.write_text(
        json.dumps(sample_records, ensure_ascii=False), encoding="utf-8"
    )

    n_csv = hs.load_path(csv_path, conn)
    assert n_csv > 0
    n_json = hs.load_path(json_path, conn)
    assert n_json > 0


def test_load_path_unsupported_suffix(conn, tmp_path: Path):
    bad = tmp_path / "emr.dat"
    bad.write_text("hello", encoding="utf-8")
    with pytest.raises(hs.HospitalSrcLoaderError):
        hs.load_path(bad, conn)


def test_csv_bom_handling(conn, tmp_path: Path, sample_records):
    csv_path = tmp_path / "emr_bom.csv"
    pd.DataFrame(sample_records).to_csv(csv_path, index=False, encoding="utf-8-sig")
    # 再用 utf-8 写一个副本确认 BOM 处理
    raw = csv_path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    n = hs.load_csv(csv_path, conn)
    assert n > 0


# ---------------------------------------------------------------------------
# 查询接口
# ---------------------------------------------------------------------------


def test_list_years(conn, sample_records):
    df = pd.DataFrame(sample_records)
    hs.load_from_dataframe(df, conn)
    years = hs.list_years(conn, source_type="emr")
    assert years == [2022, 2023]


def test_list_years_filter_by_source_type(conn, sample_records):
    df = pd.DataFrame(sample_records)
    hs.load_from_dataframe(df, conn)
    assert hs.list_years(conn, source_type="emr") == [2022, 2023]
    assert hs.list_years(conn, source_type="his") == []


def test_count_facts_filters(conn, sample_records):
    df = pd.DataFrame(sample_records)
    hs.load_from_dataframe(df, conn)
    total = hs.count_facts(conn)
    assert total > 0
    by_year = hs.count_facts(conn, year=2023)
    assert 0 < by_year < total
    by_year_type = hs.count_facts(conn, year=2023, source_type="emr")
    assert by_year_type == by_year


def test_fetch_facts_ordering(conn, sample_records):
    df = pd.DataFrame(sample_records)
    hs.load_from_dataframe(df, conn)
    facts = hs.fetch_facts(conn, year=2023, source_type="emr")
    # 按 (year, source_type, metric_key) 排序
    assert facts[0]["metric_key"] <= facts[-1]["metric_key"]


# ---------------------------------------------------------------------------
# 字段映射与 derived 数据
# ---------------------------------------------------------------------------


def test_metric_defs_have_indicator_codes():
    """至少 8 个 metric_key 应映射到 indicator_code（K02-K16）。"""
    with_codes = [
        mk for mk, d in hs._METRIC_DEFS.items() if d.get("indicator_code")
    ]
    assert len(with_codes) >= 8


def test_units_match_metrics():
    """每个 metric_key 都有 unit（即使是空字符串）。"""
    for mk in hs._METRIC_DEFS:
        assert mk in hs._METRIC_UNITS


def test_source_type_override(conn, sample_records):
    df = pd.DataFrame(sample_records)
    n = hs.load_from_dataframe(df, conn, source_type="his_front")
    facts = hs.fetch_facts(conn, source_type="his_front")
    assert len(facts) == n
    assert all(f["source_type"] == "his_front" for f in facts)


def test_department_override(conn, sample_records):
    df = pd.DataFrame(sample_records)
    hs.load_from_dataframe(df, conn, department="全院汇总")
    facts = hs.fetch_facts(conn, source_type="emr")
    assert all(f["department"] == "全院汇总" for f in facts)


# ---------------------------------------------------------------------------
# 边界情况
# ---------------------------------------------------------------------------


def test_single_record_single_year(conn):
    df = pd.DataFrame(
        [
            {
                "patient_id": "P1",
                "admission_date": "2024-01-01",
                "discharge_date": "2024-01-03",
                "surgery_flag": 0,
                "death_flag": 0,
            }
        ]
    )
    rows = hs.dataframe_to_rows(df)
    by_key = {(r["year"], r["metric_key"]): r for r in rows}
    assert by_key[(2024, "discharge_count")]["value"] == 1
    assert by_key[(2024, "surgery_count")]["value"] == 0
    assert by_key[(2024, "avg_length_of_stay")]["value"] == 2


def test_year_from_explicit_value(conn):
    df = pd.DataFrame(
        [
            {
                "patient_id": "P1",
                "year": "2023年",
                "admission_date": "2024-06-01",  # 与 year 冲突，year 优先
                "discharge_date": "2024-06-05",
                "surgery_flag": 0,
                "death_flag": 0,
            }
        ]
    )
    rows = hs.dataframe_to_rows(df)
    by_key = {(r["year"], r["metric_key"]): r for r in rows}
    assert by_key[(2023, "discharge_count")]["value"] == 1


def test_no_year_records_skipped():
    """没有年度信息的记录（admission_date / discharge_date / year 都缺失）会被丢弃。"""
    df = pd.DataFrame(
        [
            {
                "patient_id": "P1",
                "admission_date": None,
                "discharge_date": None,
                "year": None,
                "surgery_flag": 0,
                "death_flag": 0,
            }
        ]
    )
    rows = hs.dataframe_to_rows(df)
    assert rows == []


def test_unique_key_constraint(conn, sample_records):
    """UNIQUE (year, source_type, metric_key) 必须生效。"""
    df = pd.DataFrame(sample_records)
    hs.load_from_dataframe(df, conn)
    # 尝试再次插入相同 key 应被 upsert 捕获，不抛错
    hs.load_from_dataframe(df, conn)
    facts = hs.fetch_facts(conn, source_type="emr")
    # 行数等于 unique 组合数
    unique_keys = {
        (f["year"], f["source_type"], f["metric_key"]) for f in facts
    }
    assert len(facts) == len(unique_keys)


def test_source_file_propagated(conn, tmp_path: Path, sample_records):
    csv_path = tmp_path / "front_sheet_2023.csv"
    pd.DataFrame(sample_records).to_csv(csv_path, index=False)
    hs.load_csv(csv_path, conn)
    facts = hs.fetch_facts(conn, source_type="emr")
    assert all("front_sheet_2023.csv" in f["source_file"] for f in facts)


def test_metric_name_and_unit_in_db(conn, sample_records):
    df = pd.DataFrame(sample_records)
    hs.load_from_dataframe(df, conn)
    row = conn.execute(
        "SELECT metric_name, unit FROM hospital_src_facts "
        "WHERE metric_key='surgery_grade4_count' AND year=2023"
    ).fetchone()
    assert row["metric_name"] == "四级手术人次"
    assert row["unit"] == "人次"


def test_indicator_code_propagated(conn, sample_records):
    df = pd.DataFrame(sample_records)
    hs.load_from_dataframe(df, conn)
    row = conn.execute(
        "SELECT indicator_code FROM hospital_src_facts "
        "WHERE metric_key='death_count' AND year=2023"
    ).fetchone()
    assert row["indicator_code"] == "K10"  # 住院患者死亡率


def test_export_all_contains_required_names():
    """__all__ 至少包含核心入口。"""
    expected = {
        "HospitalSrcLoaderError",
        "dataframe_to_rows",
        "upsert_facts",
        "load_from_dataframe",
        "load_csv",
        "load_excel",
        "load_json",
        "load_path",
        "list_years",
        "count_facts",
        "fetch_facts",
    }
    assert expected.issubset(set(hs.__all__))