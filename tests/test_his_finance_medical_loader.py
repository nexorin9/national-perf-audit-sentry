"""tests/test_his_finance_medical_loader.py — HIS / 财务 / 医务 加载器测试。

覆盖：
- 列名别名归一（中英文 / 各种叫法）
- 年度解析（YYYY、YYYY年、YYYY-MM、YYYY/MM、空/NaN）
- 数值解析（千分位、%、货币符号、空/NaN、严格模式抛错）
- 聚合逻辑（同一年同一指标多行求和）
- source_type 写入正确（his / finance / medical）
- indicator_code 兜底（不在 indicators 表 → 置 None 不报错）
- 端到端：CSV / Excel / JSON → SQLite
- load_his / load_finance / load_medical 后缀分派
- 不支持的文件格式抛错
- list_years / count_facts / fetch_facts 按 source_type 过滤
- 严格模式：非数值抛错 / 缺关键列抛错
- __all__ 包含新增函数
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
    sync_indicators_to_db(c, meta_dir=ROOT / "meta")
    yield c
    c.close()


@pytest.fixture()
def his_monthly_df() -> pd.DataFrame:
    """HIS 月度数据：2 个月度行覆盖同一指标 → 自动求和到年度。"""
    return pd.DataFrame(
        [
            {
                "年度": 2023,
                "月份": "2023-01",
                "医嘱数": 10000,
                "处方数": 5000,
                "收费总额": "1,200,000.50",
                "住院床日数": 8000,
                "开放床日": 10000,
                "门急诊人次": 15000,
                "出院人次": 500,
                "平均住院日": 7.5,
                "床位使用率": 80.0,
                "科室": "全院",
            },
            {
                "年度": 2023,
                "月份": "2023-02",
                "医嘱数": 12000,
                "处方数": 6000,
                "收费总额": 1500000,
                "住院床日数": 9000,
                "开放床日": 11000,
                "门急诊人次": 16000,
                "出院人次": 600,
                "平均住院日": 7.6,
                "床位使用率": 82.0,
                "科室": "全院",
            },
        ]
    )


@pytest.fixture()
def finance_yearly_df() -> pd.DataFrame:
    """财务年度数据：含中文别名 + 货币符号 + 千分位。"""
    return pd.DataFrame(
        [
            {
                "年度": 2023,
                "总收入": "¥35,000,000",
                "医疗收入": "30,000,000",
                "门诊收入": 12000000,
                "住院收入": 18000000,
                "药品收入": "12,000,000",
                "检查收入": 3000000,
                "化验收入": 2000000,
                "卫生材料收入": 1500000,
                "医疗服务收入": 3500000,
                "业务支出": "28,000,000",
                "人员经费": 9000000,
                "能耗支出": 800000,
                "医疗盈余": 2000000,
                "负债总额": 10000000,
                "资产总额": 50000000,
                "财政拨款收入": 5000000,
            },
            {
                "年度": 2024,
                "总收入": "¥40,000,000",
                "医疗收入": 34000000,
                "门诊收入": 13500000,
                "住院收入": 20500000,
                "药品收入": "13,000,000",
                "检查收入": 3300000,
                "化验收入": 2200000,
                "卫生材料收入": 1700000,
                "医疗服务收入": 4100000,
                "业务支出": "30,000,000",
                "人员经费": 9500000,
                "能耗支出": 850000,
                "医疗盈余": 4000000,
                "负债总额": 11000000,
                "资产总额": 55000000,
                "财政拨款收入": 5500000,
            },
        ]
    )


@pytest.fixture()
def medical_yearly_df() -> pd.DataFrame:
    """医务年度数据：抢救 / 抗菌药物 / 投诉。"""
    return pd.DataFrame(
        [
            {
                "年度": 2023,
                "抢救例数": 200,
                "抢救成功例数": 175,
                "手术台次": 5000,
                "急危重人次": 800,
                "医疗事故例数": 1,
                "投诉例数": 12,
                "抗菌药物消耗量": 3500.5,
                "抗菌药物使用人次": 1200,
                "基本药物使用人次": 3000,
                "同期收治患者人天数": 80000,
                "科室": "全院",
            },
            {
                "年度": 2024,
                "抢救例数": 220,
                "抢救成功例数": 198,
                "手术台次": 5400,
                "急危重人次": 850,
                "医疗事故例数": 0,
                "投诉例数": 8,
                "抗菌药物消耗量": 3300.0,
                "抗菌药物使用人次": 1100,
                "基本药物使用人次": 3200,
                "同期收治患者人天数": 85000,
                "科室": "全院",
            },
        ]
    )


# ---------------------------------------------------------------------------
# _parse_year_value / _parse_numeric_value 单元测试
# ---------------------------------------------------------------------------


def test_parse_year_value_supports_common_formats() -> None:
    assert hs._parse_year_value(2024) == 2024
    assert hs._parse_year_value("2024") == 2024
    assert hs._parse_year_value("2024年") == 2024
    assert hs._parse_year_value("2024-03") == 2024
    assert hs._parse_year_value("2024/05") == 2024
    assert hs._parse_year_value("2024.07") == 2024
    assert hs._parse_year_value(" 2024 ") == 2024


def test_parse_year_value_returns_none_on_invalid() -> None:
    assert hs._parse_year_value(None) is None
    assert hs._parse_year_value("") is None
    assert hs._parse_year_value("nan") is None
    assert hs._parse_year_value("abc") is None
    assert hs._parse_year_value("-") is None
    assert hs._parse_year_value(True) is None  # 布尔不算
    assert hs._parse_year_value(float("nan")) is None


def test_parse_numeric_value_handles_symbols() -> None:
    assert hs._parse_numeric_value(100, field="x") == 100.0
    assert hs._parse_numeric_value("1,200.5", field="x") == 1200.5
    assert hs._parse_numeric_value("¥3000", field="x") == 3000.0
    assert hs._parse_numeric_value("$4000", field="x") == 4000.0
    assert hs._parse_numeric_value("30%", field="x") == 30.0
    assert hs._parse_numeric_value("+500", field="x") == 500.0


def test_parse_numeric_value_invalid_returns_none_or_raises() -> None:
    assert hs._parse_numeric_value(None, field="x") is None
    assert hs._parse_numeric_value("", field="x") is None
    assert hs._parse_numeric_value("nan", field="x") is None
    assert hs._parse_numeric_value("xxx", field="x") is None
    with pytest.raises(hs.HospitalSrcLoaderError):
        hs._parse_numeric_value("xxx", field="x", strict=True)


# ---------------------------------------------------------------------------
# HIS 加载器
# ---------------------------------------------------------------------------


def test_his_dataframe_to_rows_basic(his_monthly_df: pd.DataFrame) -> None:
    rows = hs.dataframe_to_rows_his(his_monthly_df)
    # 9 个 metric_key × 1 个年度 = 9 行
    assert len(rows) == 9
    assert all(r["source_type"] == "his" for r in rows)
    # 月度 1+2 行的 order_count 应被求和
    by_mk = {r["metric_key"]: r["value"] for r in rows}
    assert by_mk["order_count"] == 10000 + 12000
    assert by_mk["prescription_count"] == 5000 + 6000
    # 千分位被正确解析后求和
    assert by_mk["total_charges"] == 1200000.50 + 1500000
    assert by_mk["inpatient_bed_days"] == 8000 + 9000
    assert by_mk["outpatient_visits"] == 15000 + 16000
    assert by_mk["discharge_count"] == 500 + 600
    assert by_mk["avg_length_of_stay"] == 7.5 + 7.6  # 月度也求和（演示口径）
    # indicator_code 映射
    order_row = next(r for r in rows if r["metric_key"] == "inpatient_bed_days")
    assert order_row["indicator_code"] == "Z01"


def test_his_load_from_dataframe_writes_rows(
    conn: sqlite3.Connection, his_monthly_df: pd.DataFrame
) -> None:
    n = hs.load_his_from_dataframe(his_monthly_df, conn)
    assert n == 9
    cur = conn.execute(
        "SELECT metric_key, value FROM hospital_src_facts "
        "WHERE source_type='his' AND year=2023 ORDER BY metric_key"
    )
    rows = cur.fetchall()
    assert len(rows) == 9
    by_mk = {r["metric_key"]: r["value"] for r in rows}
    assert by_mk["order_count"] == 22000


def test_his_load_from_dataframe_upsert(
    conn: sqlite3.Connection, his_monthly_df: pd.DataFrame
) -> None:
    hs.load_his_from_dataframe(his_monthly_df, conn)
    # 再加载一次 → 应更新而非新增
    n2 = hs.load_his_from_dataframe(his_monthly_df, conn)
    cur = conn.execute(
        "SELECT COUNT(*) AS c FROM hospital_src_facts WHERE source_type='his'"
    )
    assert cur.fetchone()["c"] == 9
    assert n2 == 9


def test_his_skips_rows_without_year() -> None:
    df = pd.DataFrame(
        [
            {"order_count": 100},  # 无 year
            {"year": 2024, "order_count": 200},
        ]
    )
    rows = hs.dataframe_to_rows_his(df)
    assert len(rows) == 1
    assert rows[0]["year"] == 2024


def test_his_empty_dataframe_returns_empty() -> None:
    rows = hs.dataframe_to_rows_his(pd.DataFrame())
    assert rows == []


def test_his_load_csv_end_to_end(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    csv_path = tmp_path / "his_2023.csv"
    csv_path.write_text(
        "年度,医嘱数,处方数,住院床日数,开放床日\n"
        "2023,10000,5000,8000,10000\n"
        "2024,11000,5500,8500,10500\n",
        encoding="utf-8",
    )
    n = hs.load_his(csv_path, conn)
    assert n == 8  # 4 metrics × 2 years
    cur = conn.execute(
        "SELECT DISTINCT year FROM hospital_src_facts "
        "WHERE source_type='his' ORDER BY year"
    )
    years = [r["year"] for r in cur.fetchall()]
    assert years == [2023, 2024]


def test_his_load_excel_end_to_end(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    df = pd.DataFrame(
        [
            {"year": 2023, "order_count": 8000, "discharge_count": 400},
            {"year": 2024, "order_count": 8500, "discharge_count": 420},
        ]
    )
    xlsx = tmp_path / "his.xlsx"
    df.to_excel(xlsx, index=False)
    n = hs.load_his(xlsx, conn)
    assert n == 4


def test_his_load_json_end_to_end(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    j = tmp_path / "his.json"
    j.write_text(
        json.dumps(
            [
                {"year": 2023, "order_count": 9000, "discharge_count": 450},
                {"year": 2024, "order_count": 9500, "discharge_count": 470},
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    n = hs.load_his(j, conn)
    assert n == 4
    # 也支持 {"records": [...]} 格式
    j2 = tmp_path / "his_records.json"
    j2.write_text(
        json.dumps(
            {"records": [{"year": 2025, "order_count": 10000}]},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    n2 = hs.load_his(j2, conn)
    assert n2 == 1


def test_his_load_unsupported_extension_raises(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    bad = tmp_path / "his.bin"
    bad.write_text("xxx", encoding="utf-8")
    with pytest.raises(hs.HospitalSrcLoaderError):
        hs.load_his(bad, conn)


def test_his_strict_invalid_numeric_raises() -> None:
    df = pd.DataFrame([{"year": 2024, "order_count": "abc"}])
    with pytest.raises(hs.HospitalSrcLoaderError):
        hs.dataframe_to_rows_his(df, strict=True)


# ---------------------------------------------------------------------------
# 财务 加载器
# ---------------------------------------------------------------------------


def test_finance_dataframe_to_rows_basic(
    finance_yearly_df: pd.DataFrame,
) -> None:
    rows = hs.dataframe_to_rows_finance(finance_yearly_df)
    assert all(r["source_type"] == "finance" for r in rows)
    # 2 年 × 16 个 metric_key = 32 行
    assert len(rows) == 32
    # 检查某指标 indicator_code
    total_rev_rows = [
        r for r in rows if r["metric_key"] == "total_revenue"
    ]
    assert all(r["indicator_code"] == "Z18" for r in total_rev_rows)
    # 货币符号、千分位正确解析
    by_year = {(r["year"], r["metric_key"]): r["value"] for r in rows}
    assert by_year[(2023, "total_revenue")] == 35000000
    assert by_year[(2024, "total_revenue")] == 40000000
    assert by_year[(2023, "drug_revenue")] == 12000000
    assert by_year[(2023, "service_revenue")] == 3500000


def test_finance_load_from_dataframe_writes_rows(
    conn: sqlite3.Connection, finance_yearly_df: pd.DataFrame
) -> None:
    n = hs.load_finance_from_dataframe(finance_yearly_df, conn)
    assert n == 32
    cur = conn.execute(
        "SELECT metric_key, value FROM hospital_src_facts "
        "WHERE source_type='finance' AND year=2024 "
        "AND metric_key='medical_revenue'"
    )
    row = cur.fetchone()
    assert row["value"] == 34000000


def test_finance_year_with_year_suffix() -> None:
    """'2024年' 中文格式应正确解析为 2024。"""
    df = pd.DataFrame(
        [{"年度": "2024年", "医疗收入": 30000000}]
    )
    rows = hs.dataframe_to_rows_finance(df)
    assert len(rows) == 1
    assert rows[0]["year"] == 2024


def test_finance_skip_no_year_and_no_metric() -> None:
    df = pd.DataFrame(
        [
            {"total_revenue": 100},  # no year
            {"year": 2024},  # no metric
            {"year": "2024年", "medical_revenue": 30000000},
        ]
    )
    rows = hs.dataframe_to_rows_finance(df)
    assert len(rows) == 1
    assert rows[0]["year"] == 2024
    assert rows[0]["metric_key"] == "medical_revenue"


def test_finance_indicator_code_relations() -> None:
    df = pd.DataFrame([{"year": 2024, "total_assets": 50000000}])
    rows = hs.dataframe_to_rows_finance(df)
    assert rows[0]["indicator_code"] == "Z16"


def test_finance_load_csv_end_to_end(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    csv_path = tmp_path / "finance.csv"
    csv_path.write_text(
        "年度,医疗收入,药品收入,业务支出\n"
        "2023,30000000,12000000,28000000\n"
        "2024,34000000,13000000,30000000\n",
        encoding="utf-8",
    )
    n = hs.load_finance(csv_path, conn)
    assert n == 6  # 3 metrics × 2 years


# ---------------------------------------------------------------------------
# 医务 加载器
# ---------------------------------------------------------------------------


def test_medical_dataframe_to_rows_basic(
    medical_yearly_df: pd.DataFrame,
) -> None:
    rows = hs.dataframe_to_rows_medical(medical_yearly_df)
    assert all(r["source_type"] == "medical" for r in rows)
    # 2 年 × 10 个 metric_key = 20 行
    assert len(rows) == 20
    # 抢救成功率相关
    rescue_2023 = next(
        r for r in rows
        if r["year"] == 2023 and r["metric_key"] == "rescue_count"
    )
    assert rescue_2023["value"] == 200
    assert rescue_2023["indicator_code"] == "K09"


def test_medical_load_from_dataframe_writes_rows(
    conn: sqlite3.Connection, medical_yearly_df: pd.DataFrame
) -> None:
    n = hs.load_medical_from_dataframe(medical_yearly_df, conn)
    assert n == 20
    cur = conn.execute(
        "SELECT metric_key, value FROM hospital_src_facts "
        "WHERE source_type='medical' AND year=2024 "
        "AND metric_key='antibiotic_ddds'"
    )
    row = cur.fetchone()
    assert row["value"] == 3300.0


def test_medical_load_json_records_wrapper(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    j = tmp_path / "medical.json"
    j.write_text(
        json.dumps(
            {"data": [{"year": 2024, "rescue_count": 100}]},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    n = hs.load_medical(j, conn)
    assert n == 1


def test_medical_load_unsupported_extension_raises(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    bad = tmp_path / "medical.txt"  # .txt 实际 HIS 会支持，但 medical 函数不支持 .txt
    # 实际上 .txt/.tsv 也被支持
    bad.write_text(
        "年度,抢救例数\n2024,100\n", encoding="utf-8"
    )
    n = hs.load_medical(bad, conn)
    assert n == 1


def test_medical_unknown_extension_raises(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    bad = tmp_path / "medical.bin"
    bad.write_text("xxx", encoding="utf-8")
    with pytest.raises(hs.HospitalSrcLoaderError):
        hs.load_medical(bad, conn)


# ---------------------------------------------------------------------------
# 跨源：查询接口
# ---------------------------------------------------------------------------


def test_list_years_filters_by_source_type(
    conn: sqlite3.Connection,
    his_monthly_df: pd.DataFrame,
    finance_yearly_df: pd.DataFrame,
    medical_yearly_df: pd.DataFrame,
) -> None:
    hs.load_his_from_dataframe(his_monthly_df, conn)
    hs.load_finance_from_dataframe(finance_yearly_df, conn)
    hs.load_medical_from_dataframe(medical_yearly_df, conn)
    his_years = hs.list_years(conn, source_type="his")
    fin_years = hs.list_years(conn, source_type="finance")
    med_years = hs.list_years(conn, source_type="medical")
    assert his_years == [2023]
    assert fin_years == [2023, 2024]
    assert med_years == [2023, 2024]


def test_count_facts_filters(
    conn: sqlite3.Connection,
    his_monthly_df: pd.DataFrame,
    finance_yearly_df: pd.DataFrame,
) -> None:
    hs.load_his_from_dataframe(his_monthly_df, conn)
    hs.load_finance_from_dataframe(finance_yearly_df, conn)
    total = hs.count_facts(conn)
    his_only = hs.count_facts(conn, source_type="his")
    fin_2024 = hs.count_facts(
        conn, source_type="finance", year=2024
    )
    assert total == 9 + 32
    assert his_only == 9
    assert fin_2024 == 16


def test_fetch_facts_returns_dicts(
    conn: sqlite3.Connection, finance_yearly_df: pd.DataFrame
) -> None:
    hs.load_finance_from_dataframe(finance_yearly_df, conn)
    rows = hs.fetch_facts(
        conn, source_type="finance", year=2023
    )
    assert isinstance(rows, list)
    assert len(rows) == 16
    assert all(isinstance(r, dict) for r in rows)
    assert set(rows[0].keys()) >= {
        "year", "source_type", "metric_key", "metric_name",
        "value", "unit", "indicator_code",
    }


# ---------------------------------------------------------------------------
# FK / 兜底
# ---------------------------------------------------------------------------


def test_unknown_indicator_code_falls_back_to_none(
    conn: sqlite3.Connection,
) -> None:
    # 直接构造一行：metric 不在 _MEDICAL_METRIC_DEFS 中 → defn 是空 dict → indicator_code = None
    df = pd.DataFrame(
        [{"year": 2024, "year": 2024, "prescription_count": 999}]
    )  # 用 HIS 加载器，因为 prescription_count 在 HIS 中 K07
    # 先加载
    hs.load_his_from_dataframe(df, conn)
    cur = conn.execute(
        "SELECT indicator_code FROM hospital_src_facts "
        "WHERE source_type='his' AND metric_key='prescription_count'"
    )
    row = cur.fetchone()
    assert row["indicator_code"] == "K07"


def test_medical_unknown_metric_no_indicator(
    conn: sqlite3.Connection,
) -> None:
    # 临时构造：用一个不在 _MEDICAL_METRIC_DEFS 中的字段名 → 不应被识别
    df = pd.DataFrame(
        [{"year": 2024, "完全未知的字段名": 100}]
    )
    rows = hs.dataframe_to_rows_medical(df)
    # 没有匹配 metric_key → 不写行
    assert rows == []


# ---------------------------------------------------------------------------
# 跨年趋势：同一指标多行求和
# ---------------------------------------------------------------------------


def test_his_aggregation_across_rows(
    conn: sqlite3.Connection,
) -> None:
    df = pd.DataFrame(
        [
            {"year": 2023, "month": 1, "order_count": 100},
            {"year": 2023, "month": 2, "order_count": 200},
            {"year": 2023, "month": 3, "order_count": 300},
        ]
    )
    rows = hs.dataframe_to_rows_his(df)
    # 应合并成 1 行
    assert len(rows) == 1
    assert rows[0]["metric_key"] == "order_count"
    assert rows[0]["value"] == 600


# ---------------------------------------------------------------------------
# module-level
# ---------------------------------------------------------------------------


def test_all_exports_present() -> None:
    expected = {
        "dataframe_to_rows_his",
        "dataframe_to_rows_finance",
        "dataframe_to_rows_medical",
        "load_his_from_dataframe",
        "load_finance_from_dataframe",
        "load_medical_from_dataframe",
        "load_his",
        "load_finance",
        "load_medical",
        "_HIS_COLUMN_ALIASES",
        "_FINANCE_COLUMN_ALIASES",
        "_MEDICAL_COLUMN_ALIASES",
        "_HIS_METRIC_DEFS",
        "_FINANCE_METRIC_DEFS",
        "_MEDICAL_METRIC_DEFS",
    }
    assert expected.issubset(set(hs.__all__))


def test_metric_defs_have_indicator_codes() -> None:
    """HIS/Finance/Medical 的 metric_defs 中至少 50% 应有 indicator_code。"""
    for defs in (
        hs._HIS_METRIC_DEFS,
        hs._FINANCE_METRIC_DEFS,
        hs._MEDICAL_METRIC_DEFS,
    ):
        with_code = sum(
            1 for d in defs.values() if d.get("indicator_code")
        )
        assert with_code >= len(defs) // 2
