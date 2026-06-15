"""Tests for src/generate_sample_data.py — 示例数据集生成器。

覆盖：

- 模块常量与默认值（DEFAULT_YEARS / DEFAULT_SEED / 文件名常量）
- :data:`ANOMALY_INJECTION`（注入清单含 5 同表 + 5 跨表 + 3 漂移 + 3 跳变 + 2 缺失）
- 工具函数 ``_baseline_for_indicator`` / ``_round_to`` / ``_yoy_growth`` /
  ``_safe_pct_diff`` / ``_is_ratio_unit``
- ``build_dataframes`` 返回 9 个 DataFrame + 行数正确
- **确定性**：同 seed → 同结果；不同 seed → 不同结果
- **异常注入可触发**（端到端：用 ``reconciler`` 跑年度违规应 ≥ 5 条同表 + ≥ 5 条跨表；
  用 ``timeseries_anomaly.aggregate_anomalies`` 跑应包含漂移 / 跳变 / 缺数）
- ``generate_all`` 写盘：9 个文件 + UTF-8 BOM + 行数与 ``rows_per_file`` 对应
- ``generate_all`` ``write_files=False`` 时不落盘
- ``SampleDataResult.to_dict`` roundtrip 字段完整
- ``__all__`` 完整

测试策略：

- 默认目录 / 文件路径均用 ``tmp_path`` 隔离，不污染 ``<project>/data/``
- 端到端冒烟：临时 DB + 真实 ``meta/``，跑 ``reconciler`` + ``aggregate_anomalies``
  验证全部 18 条异常至少能被检测器命中（intra/cross/drift/jump/missing 各 ≥ 阈值）
"""

from __future__ import annotations

import csv
import sqlite3
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

# ``generate_sample_data.py`` 在模块顶层 import indicators_meta；
# 沿用其他 loader 测试的写法，先把 src/ 加入 sys.path，确保两层都可见。
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from src import db as db_module  # noqa: E402
from src import generate_sample_data as gsd  # noqa: E402
from src import reconciler as rec_module  # noqa: E402
from src.indicators_meta import sync_indicators_to_db  # noqa: E402
from src.loaders import hospital_src, national_kpi, weitong  # noqa: E402
from src.timeseries_anomaly import aggregate_anomalies  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[1]
META_DIR = PROJECT_ROOT / "meta"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_out_dir(tmp_path: Path) -> Path:
    """临时输出目录（空）。"""
    d = tmp_path / "data"
    d.mkdir(parents=True, exist_ok=True)
    return d


@pytest.fixture
def tmp_db(tmp_path: Path) -> Path:
    """临时空 DB（已 init_db + 指标元数据同步）。"""
    db_path = tmp_path / "audit.db"
    db_module.init_db(str(db_path))
    conn = db_module.get_connection(str(db_path))
    sync_indicators_to_db(conn)
    conn.close()
    return db_path


@pytest.fixture
def loaded_db(tmp_path: Path) -> Path:
    """加载示例数据后的小型 DB（用于端到端冒烟）。"""
    db_path = tmp_path / "audit.db"
    data_dir = tmp_path / "data"
    db_module.init_db(str(db_path))
    conn = db_module.get_connection(str(db_path))
    sync_indicators_to_db(conn)
    gsd.generate_all(out_dir=data_dir)
    national_kpi.load_path(str(data_dir / gsd.KPI_FILENAME), conn)
    weitong.load_path(str(data_dir / gsd.WEITONG_T1_FILENAME), conn, table_no=1)
    weitong.load_path(str(data_dir / gsd.WEITONG_T2_FILENAME), conn, table_no=2)
    weitong.load_path(str(data_dir / gsd.WEITONG_T3_FILENAME), conn, table_no=3)
    weitong.load_path(str(data_dir / gsd.WEITONG_T4_FILENAME), conn, table_no=4)
    hospital_src.load_path(str(data_dir / gsd.HOSPITAL_SRC_SUBDIRNAME / gsd.EMR_FILENAME), conn)
    hospital_src.load_his(str(data_dir / gsd.HOSPITAL_SRC_SUBDIRNAME / gsd.HIS_FILENAME), conn)
    hospital_src.load_finance(str(data_dir / gsd.HOSPITAL_SRC_SUBDIRNAME / gsd.FINANCE_FILENAME), conn)
    hospital_src.load_medical(str(data_dir / gsd.HOSPITAL_SRC_SUBDIRNAME / gsd.MEDICAL_FILENAME), conn)
    conn.close()
    return db_path


# ---------------------------------------------------------------------------
# 常量与 ANOMALY_INJECTION
# ---------------------------------------------------------------------------


class TestConstants:
    def test_default_years(self) -> None:
        assert gsd.DEFAULT_YEARS == (2020, 2021, 2022, 2023, 2024)
        assert len(gsd.DEFAULT_YEARS) == 5

    def test_default_seed(self) -> None:
        assert gsd.DEFAULT_SEED == 42

    def test_default_out_dirname(self) -> None:
        assert gsd.DEFAULT_OUT_DIRNAME == "data"

    def test_hospital_src_subdirname(self) -> None:
        assert gsd.HOSPITAL_SRC_SUBDIRNAME == "hospital_src"

    def test_kpi_filename(self) -> None:
        assert gsd.KPI_FILENAME == "kpi_2020_2024.csv"

    def test_weitong_filenames(self) -> None:
        assert gsd.WEITONG_T1_FILENAME == "weitong_t1.csv"
        assert gsd.WEITONG_T2_FILENAME == "weitong_t2.csv"
        assert gsd.WEITONG_T3_FILENAME == "weitong_t3.csv"
        assert gsd.WEITONG_T4_FILENAME == "weitong_t4.csv"

    def test_hospital_src_filenames(self) -> None:
        assert gsd.EMR_FILENAME == "emr.csv"
        assert gsd.HIS_FILENAME == "his.csv"
        assert gsd.FINANCE_FILENAME == "finance.csv"
        assert gsd.MEDICAL_FILENAME == "medical.csv"

    def test_emr_per_year(self) -> None:
        # 每年模拟 ~200 条病案首页记录
        assert gsd.N_EMR_PER_YEAR == 200

    def test_months_per_year(self) -> None:
        assert gsd.MONTHS_PER_YEAR == tuple(range(1, 13))
        assert len(gsd.MONTHS_PER_YEAR) == 12

    def test_base_constants_positive(self) -> None:
        assert gsd.BASE_DISCHARGE_PER_YEAR > 0
        assert gsd.BASE_SURGERY_PER_YEAR > 0
        assert gsd.BASE_OUTPATIENT_PER_YEAR > 0


class TestAnomalyInjection:
    def test_count(self) -> None:
        # 5 + 5 + 3 + 3 + 2 = 18 条
        assert len(gsd.ANOMALY_INJECTION) == 18

    def test_kinds(self) -> None:
        kinds = [a["kind"] for a in gsd.ANOMALY_INJECTION]
        assert kinds.count("intra_table") == 5
        assert kinds.count("cross_table") == 5
        assert kinds.count("trend_drift") == 3
        assert kinds.count("cliff_jump") == 3
        assert kinds.count("missing") == 2

    def test_each_entry_has_required_keys(self) -> None:
        required = {"kind", "indicator_code", "year", "field", "description"}
        for a in gsd.ANOMALY_INJECTION:
            assert required.issubset(a.keys()), f"missing keys in {a}"
            assert a["kind"] in {"intra_table", "cross_table", "trend_drift", "cliff_jump", "missing"}
            assert isinstance(a["indicator_code"], str) and a["indicator_code"]
            assert isinstance(a["year"], str) and a["year"]
            assert isinstance(a["description"], str) and a["description"]

    def test_intra_table_indicators(self) -> None:
        codes = {a["indicator_code"] for a in gsd.ANOMALY_INJECTION if a["kind"] == "intra_table"}
        # 5 条 intra_table 覆盖不同指标
        assert len(codes) == 5

    def test_cross_table_indicators(self) -> None:
        codes = {a["indicator_code"] for a in gsd.ANOMALY_INJECTION if a["kind"] == "cross_table"}
        # 5 条 cross_table 覆盖不同指标
        assert len(codes) == 5

    def test_trend_drift_indicators(self) -> None:
        codes = {a["indicator_code"] for a in gsd.ANOMALY_INJECTION if a["kind"] == "trend_drift"}
        assert codes == {"K05", "Z13", "M02"}

    def test_cliff_jump_indicators(self) -> None:
        codes = {a["indicator_code"] for a in gsd.ANOMALY_INJECTION if a["kind"] == "cliff_jump"}
        assert codes == {"K10", "Z14", "Z02"}

    def test_missing_indicators(self) -> None:
        miss = [(a["indicator_code"], a["year"]) for a in gsd.ANOMALY_INJECTION if a["kind"] == "missing"]
        assert miss == [("K08", "2023"), ("K17", "2024")]


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


class TestUtils:
    def test_round_to_int(self) -> None:
        assert gsd._round_to(3, 2) == 3.0
        assert gsd._round_to(3.14159, 2) == 3.14
        assert gsd._round_to(3.14159, 4) == 3.1416

    def test_round_to_none(self) -> None:
        assert gsd._round_to(None) == 0.0

    def test_round_to_nan_inf(self) -> None:
        assert gsd._round_to(float("nan")) == 0.0
        assert gsd._round_to(float("inf")) == 0.0

    def test_safe_pct_diff(self) -> None:
        assert gsd._safe_pct_diff(10.0, 8.0) == 2.0
        assert gsd._safe_pct_diff(5.0, 10.0) == 5.0

    def test_is_ratio_unit(self) -> None:
        assert gsd._is_ratio_unit("%") is True
        assert gsd._is_ratio_unit("‰") is True
        assert gsd._is_ratio_unit("分") is True
        assert gsd._is_ratio_unit("级") is True
        assert gsd._is_ratio_unit("人") is True
        assert gsd._is_ratio_unit("人/床") is True
        assert gsd._is_ratio_unit("元") is False
        assert gsd._is_ratio_unit("") is False
        assert gsd._is_ratio_unit("DDD/百人天") is False

    def test_yoy_growth(self) -> None:
        out = gsd._yoy_growth([100.0, 110.0, 121.0])
        assert out == [0.0, 10.0, 10.0]

    def test_yoy_growth_zero_prev(self) -> None:
        out = gsd._yoy_growth([0.0, 100.0])
        assert out[0] == 0.0
        assert out[1] == 0.0  # 除零兜底

    def test_years_with_jump(self) -> None:
        # K10 cliff_jump [0.50, 0.52, 0.48, 1.90, 1.80] → 突变年=2023 (diff 1.42 最大)
        assert gsd.years_with_jump("K10") == 2023
        # Z14 [1.0, 0.8, 1.2, 0.5, 13.0] → 突变年=2024 (diff 12.5 最大)
        assert gsd.years_with_jump("Z14") == 2024
        # Z02 [93.0, 93.5, 93.0, 93.2, 68.0] → 突变年=2024 (diff 25.2 最大)
        assert gsd.years_with_jump("Z02") == 2024
        # 未知名 → -1
        assert gsd.years_with_jump("ZZZZ") == -1


# ---------------------------------------------------------------------------
# build_dataframes
# ---------------------------------------------------------------------------


class TestBuildDataframes:
    def test_returns_nine_dataframes(self) -> None:
        dfs = gsd.build_dataframes()
        expected_keys = {"kpi", "weitong_t1", "weitong_t2", "weitong_t3", "weitong_t4",
                         "emr", "his", "finance", "medical"}
        assert set(dfs.keys()) == expected_keys

    def test_kpi_rows(self) -> None:
        dfs = gsd.build_dataframes()
        # 5 年 × 55 项 - 2 缺失 = 273
        assert len(dfs["kpi"]) == 273

    def test_weitong_rows(self) -> None:
        dfs = gsd.build_dataframes()
        assert len(dfs["weitong_t1"]) == 20  # 4 codes × 5 years
        assert len(dfs["weitong_t2"]) == 5   # 1 code × 5 years
        assert len(dfs["weitong_t3"]) == 10  # 2 codes × 5 years
        assert len(dfs["weitong_t4"]) == 15  # 3 codes × 5 years

    def test_emr_rows(self) -> None:
        dfs = gsd.build_dataframes()
        # 5 年 × N_EMR_PER_YEAR=200
        assert len(dfs["emr"]) == 5 * gsd.N_EMR_PER_YEAR

    def test_his_finance_medical_rows(self) -> None:
        dfs = gsd.build_dataframes()
        # 5 年 × 12 月 = 60
        assert len(dfs["his"]) == 60
        assert len(dfs["finance"]) == 60
        assert len(dfs["medical"]) == 60

    def test_kpi_required_columns(self) -> None:
        dfs = gsd.build_dataframes()
        expected = {"year", "indicator_code", "value", "unit", "responsible_dept", "note"}
        assert expected.issubset(set(dfs["kpi"].columns))

    def test_emr_required_columns(self) -> None:
        dfs = gsd.build_dataframes()
        expected = {
            "patient_id", "admission_date", "discharge_date", "outcome",
            "death_flag", "admission_condition", "surgery_flag", "surgery_grade",
            "minimally_invasive_flag", "type1_incision_flag", "complication_flag",
            "pathway_flag", "pathway_complete_flag", "readmission_30d_flag",
            "correct_primary_dx", "primary_dx_code", "surgery_code",
            "department", "year",
        }
        assert expected.issubset(set(dfs["emr"].columns))

    def test_his_required_columns(self) -> None:
        dfs = gsd.build_dataframes()
        expected = {
            "year", "month", "order_count", "prescription_count", "total_charges",
            "inpatient_bed_days", "open_bed_days", "outpatient_visits",
            "discharge_count", "avg_length_of_stay", "bed_occupancy_rate",
            "department", "note",
        }
        assert expected.issubset(set(dfs["his"].columns))

    def test_finance_required_columns(self) -> None:
        dfs = gsd.build_dataframes()
        expected = {
            "year", "month", "total_revenue", "medical_revenue", "outpatient_revenue",
            "inpatient_revenue", "drug_revenue", "exam_revenue", "lab_revenue",
            "material_revenue", "service_revenue", "total_cost", "personnel_cost",
            "energy_cost", "medical_surplus", "total_debt", "total_assets",
            "fiscal_grant", "department", "note",
        }
        assert expected.issubset(set(dfs["finance"].columns))

    def test_medical_required_columns(self) -> None:
        dfs = gsd.build_dataframes()
        expected = {
            "year", "month", "rescue_count", "rescue_success_count", "surgery_count",
            "emergency_critical_count", "medical_incident_count", "complaint_count",
            "antibiotic_ddds", "antibiotic_user_count", "essential_drug_user_count",
            "inpatient_days_for_antibiotic", "department", "note",
        }
        assert expected.issubset(set(dfs["medical"].columns))

    def test_determinism_same_seed(self) -> None:
        r1 = gsd.build_dataframes(seed=42)
        r2 = gsd.build_dataframes(seed=42)
        for key in r1:
            pd.testing.assert_frame_equal(r1[key], r2[key])

    def test_determinism_different_seed(self) -> None:
        r1 = gsd.build_dataframes(seed=42)
        r2 = gsd.build_dataframes(seed=43)
        # 至少 kpi 与 emr 应该不同
        assert not r1["kpi"].equals(r2["kpi"])
        assert not r1["emr"].equals(r2["emr"])


# ---------------------------------------------------------------------------
# generate_all
# ---------------------------------------------------------------------------


class TestGenerateAll:
    def test_creates_nine_files(self, tmp_out_dir: Path) -> None:
        result = gsd.generate_all(out_dir=tmp_out_dir)
        expected = [
            gsd.KPI_FILENAME,
            gsd.WEITONG_T1_FILENAME,
            gsd.WEITONG_T2_FILENAME,
            gsd.WEITONG_T3_FILENAME,
            gsd.WEITONG_T4_FILENAME,
            f"{gsd.HOSPITAL_SRC_SUBDIRNAME}/{gsd.EMR_FILENAME}",
            f"{gsd.HOSPITAL_SRC_SUBDIRNAME}/{gsd.HIS_FILENAME}",
            f"{gsd.HOSPITAL_SRC_SUBDIRNAME}/{gsd.FINANCE_FILENAME}",
            f"{gsd.HOSPITAL_SRC_SUBDIRNAME}/{gsd.MEDICAL_FILENAME}",
        ]
        for fname in expected:
            assert (tmp_out_dir / fname).exists(), f"missing file: {fname}"
        assert sorted(result.files) == sorted(expected)

    def test_rows_per_file_consistent(self, tmp_out_dir: Path) -> None:
        result = gsd.generate_all(out_dir=tmp_out_dir)
        for fname, expected_rows in [
            (gsd.KPI_FILENAME, 273),
            (gsd.WEITONG_T1_FILENAME, 20),
            (gsd.WEITONG_T2_FILENAME, 5),
            (gsd.WEITONG_T3_FILENAME, 10),
            (gsd.WEITONG_T4_FILENAME, 15),
            (f"{gsd.HOSPITAL_SRC_SUBDIRNAME}/{gsd.EMR_FILENAME}", 1000),
            (f"{gsd.HOSPITAL_SRC_SUBDIRNAME}/{gsd.HIS_FILENAME}", 60),
            (f"{gsd.HOSPITAL_SRC_SUBDIRNAME}/{gsd.FINANCE_FILENAME}", 60),
            (f"{gsd.HOSPITAL_SRC_SUBDIRNAME}/{gsd.MEDICAL_FILENAME}", 60),
        ]:
            assert result.rows_per_file[fname] == expected_rows
            # 实际文件行数（不含表头）应一致
            with (tmp_out_dir / fname).open("r", encoding="utf-8-sig") as f:
                reader = csv.reader(f)
                next(reader)  # skip header
                actual_rows = sum(1 for _ in reader)
            assert actual_rows == expected_rows

    def test_csv_has_utf8_bom(self, tmp_out_dir: Path) -> None:
        result = gsd.generate_all(out_dir=tmp_out_dir)
        # 检查 kpi CSV 文件头部是 UTF-8 BOM
        raw = (tmp_out_dir / result.files[0]).read_bytes()
        assert raw.startswith(b"\xef\xbb\xbf"), "CSV 缺少 UTF-8 BOM"

    def test_write_files_false(self, tmp_path: Path) -> None:
        out_dir = tmp_path / "should_not_exist"
        result = gsd.generate_all(out_dir=out_dir, write_files=False)
        assert result.files == []
        assert not out_dir.exists()

    def test_returns_sample_data_result(self, tmp_out_dir: Path) -> None:
        result = gsd.generate_all(out_dir=tmp_out_dir)
        assert isinstance(result, gsd.SampleDataResult)
        assert result.out_dir == tmp_out_dir
        assert result.seed == 42
        assert result.years == (2020, 2021, 2022, 2023, 2024)
        assert len(result.anomalies) == 18

    def test_custom_seed(self, tmp_out_dir: Path) -> None:
        result = gsd.generate_all(out_dir=tmp_out_dir, seed=7)
        assert result.seed == 7
        # 不同 seed 应该产生不同 EMR 数据
        df1 = gsd.build_dataframes(seed=42)
        df2 = gsd.build_dataframes(seed=7)
        assert not df1["emr"].equals(df2["emr"])

    def test_custom_years(self, tmp_out_dir: Path) -> None:
        result = gsd.generate_all(out_dir=tmp_out_dir, years=(2022, 2023, 2024))
        assert result.years == (2022, 2023, 2024)
        assert result.rows_per_file[gsd.KPI_FILENAME] == 3 * 55 - 2  # 1 缺失 2023

    def test_to_dict_roundtrip(self, tmp_out_dir: Path) -> None:
        result = gsd.generate_all(out_dir=tmp_out_dir)
        d = result.to_dict()
        assert d["out_dir"] == str(tmp_out_dir)
        assert set(d["files"]) == set(result.files)
        assert d["rows_per_file"] == result.rows_per_file
        assert d["seed"] == 42
        assert tuple(d["years"]) == result.years


# ---------------------------------------------------------------------------
# SampleDataResult 数据类
# ---------------------------------------------------------------------------


class TestSampleDataResult:
    def test_frozen(self) -> None:
        with pytest.raises((AttributeError, Exception)):
            r = gsd.SampleDataResult(out_dir=Path("."), seed=42, years=(2020,))
            r.seed = 99  # type: ignore[misc]

    def test_default_fields(self) -> None:
        r = gsd.SampleDataResult(out_dir=Path("/tmp"))
        assert r.out_dir == Path("/tmp")
        assert r.files == []
        assert r.rows_per_file == {}
        assert r.anomalies == []
        assert r.seed == 42
        assert r.years == gsd.DEFAULT_YEARS

    def test_to_dict_keys(self) -> None:
        r = gsd.SampleDataResult(out_dir=Path("."), files=["a.csv"], seed=7, years=(2024,))
        d = r.to_dict()
        assert set(d.keys()) == {"out_dir", "files", "rows_per_file", "anomalies", "seed", "years"}


# ---------------------------------------------------------------------------
# 异常注入的可触发性（端到端冒烟）
# ---------------------------------------------------------------------------


class TestAnomaliesTrigger:
    def test_trend_drift_K05_monotonic(self) -> None:
        """K05 I 类切口感染率 5 年单调上升。"""
        dfs = gsd.build_dataframes()
        series = dfs["kpi"][dfs["kpi"]["indicator_code"] == "K05"].sort_values("year")
        values = series["value"].tolist()
        assert values == [0.30, 0.55, 0.80, 1.10, 1.40]
        # 单调上升
        for i in range(1, len(values)):
            assert values[i] > values[i - 1]

    def test_trend_drift_Z13_monotonic(self) -> None:
        """Z13 医疗收入增幅 5 年单调下降。"""
        dfs = gsd.build_dataframes()
        series = dfs["kpi"][dfs["kpi"]["indicator_code"] == "Z13"].sort_values("year")
        values = series["value"].tolist()
        assert values == [11.0, 9.5, 7.5, 5.0, 3.0]
        for i in range(1, len(values)):
            assert values[i] < values[i - 1]

    def test_trend_drift_M02_monotonic(self) -> None:
        """M02 住院满意度 5 年单调下降。"""
        dfs = gsd.build_dataframes()
        series = dfs["kpi"][dfs["kpi"]["indicator_code"] == "M02"].sort_values("year")
        values = series["value"].tolist()
        assert values == [92.0, 90.0, 86.0, 82.0, 78.0]
        for i in range(1, len(values)):
            assert values[i] < values[i - 1]

    def test_cliff_jump_K10(self) -> None:
        """K10 住院死亡率 2023 突跳。"""
        dfs = gsd.build_dataframes()
        series = dfs["kpi"][dfs["kpi"]["indicator_code"] == "K10"].sort_values("year")
        values = series["value"].tolist()
        # 2023 跳变 (0.48 → 1.90)
        assert values[2] < 1.0  # 2022
        assert values[3] > 1.5  # 2023

    def test_cliff_jump_Z14(self) -> None:
        """Z14 门诊次均费用增幅 2024 突跳。"""
        dfs = gsd.build_dataframes()
        series = dfs["kpi"][dfs["kpi"]["indicator_code"] == "Z14"].sort_values("year")
        values = series["value"].tolist()
        # 2024 跳变 (0.5 → 13.0)
        assert values[3] < 2.0  # 2023
        assert values[4] > 10.0  # 2024

    def test_cliff_jump_Z02(self) -> None:
        """Z02 床位使用率 2024 突降。"""
        dfs = gsd.build_dataframes()
        series = dfs["kpi"][dfs["kpi"]["indicator_code"] == "Z02"].sort_values("year")
        values = series["value"].tolist()
        # 2024 跳变 (93.2 → 63.0)
        assert values[3] > 90.0  # 2023
        assert values[4] < 70.0  # 2024

    def test_missing_K08_2023(self) -> None:
        """K08 2023 缺数。"""
        dfs = gsd.build_dataframes()
        k08 = dfs["kpi"][dfs["kpi"]["indicator_code"] == "K08"]
        years = k08["year"].tolist()
        assert 2023 not in years
        assert sorted(years) == [2020, 2021, 2022, 2024]

    def test_missing_K17_2024(self) -> None:
        """K17 2024 缺数。"""
        dfs = gsd.build_dataframes()
        k17 = dfs["kpi"][dfs["kpi"]["indicator_code"] == "K17"]
        years = k17["year"].tolist()
        assert 2024 not in years
        assert sorted(years) == [2020, 2021, 2022, 2023]

    def test_intra_table_IT012_inpatient_vs_medical(self) -> None:
        """IT-012: 2024 finance 12 月合计 inpatient_revenue > medical_revenue。"""
        dfs = gsd.build_dataframes()
        fin24 = dfs["finance"][dfs["finance"]["year"] == 2024]
        inpat_sum = fin24["inpatient_revenue"].sum()
        med_sum = fin24["medical_revenue"].sum()
        assert inpat_sum > med_sum

    def test_intra_table_IT014_personnel_vs_total(self) -> None:
        """IT-014: 2024 finance 12 月合计 personnel_cost > total_cost。"""
        dfs = gsd.build_dataframes()
        fin24 = dfs["finance"][dfs["finance"]["year"] == 2024]
        assert fin24["personnel_cost"].sum() > fin24["total_cost"].sum()

    def test_intra_table_IT015_drug_vs_medical(self) -> None:
        """IT-015: 2024 finance 12 月合计 drug_revenue > medical_revenue。"""
        dfs = gsd.build_dataframes()
        fin24 = dfs["finance"][dfs["finance"]["year"] == 2024]
        assert fin24["drug_revenue"].sum() > fin24["medical_revenue"].sum()

    def test_intra_table_IT016_rescue_success_vs_rescue(self) -> None:
        """IT-016: 2024 medical 12 月合计 rescue_success > rescue。"""
        dfs = gsd.build_dataframes()
        med24 = dfs["medical"][dfs["medical"]["year"] == 2024]
        assert med24["rescue_success_count"].sum() > med24["rescue_count"].sum()

    def test_intra_table_IT018_essential_vs_antibiotic(self) -> None:
        """IT-018: 2024 medical 12 月合计 essential > antibiotic。"""
        dfs = gsd.build_dataframes()
        med24 = dfs["medical"][dfs["medical"]["year"] == 2024]
        assert med24["essential_drug_user_count"].sum() > med24["antibiotic_user_count"].sum()


# ---------------------------------------------------------------------------
# 端到端：通过 reconciler 验证异常注入在管道中被检测到
# ---------------------------------------------------------------------------


class TestEndToEnd:
    def test_intra_table_violations_2024(self, loaded_db: Path) -> None:
        """2024 同表勾稽违规应至少 5 条（IT-012/014/015/016/018）。"""
        conn = db_module.get_connection(str(loaded_db))
        try:
            v = rec_module.run_intra_table(conn, year=2024)
            rule_ids = {x.rule_id for x in v}
            # 至少包含 IT-012/IT-014/IT-015/IT-016/IT-018
            assert "RULE-IT-012" in rule_ids
            assert "RULE-IT-014" in rule_ids
            assert "RULE-IT-015" in rule_ids
            assert "RULE-IT-016" in rule_ids
            assert "RULE-IT-018" in rule_ids
            assert len(v) >= 5
        finally:
            conn.close()

    def test_cross_table_violations_2024(self, loaded_db: Path) -> None:
        """2024 跨表勾稽违规应至少 5 条。"""
        conn = db_module.get_connection(str(loaded_db))
        try:
            v = rec_module.run_cross_table(conn, year=2024)
            assert len(v) >= 5
            # 至少命中 CT-001/002/003 等
            rule_ids = {x.rule_id for x in v}
            assert "RULE-CT-001" in rule_ids  # K01
            assert "RULE-CT-002" in rule_ids  # K09
        finally:
            conn.close()

    def test_spc_drift_jump_missing_2024(self, loaded_db: Path) -> None:
        """2024 SPC 应包含 cusum/ewma/yoy_jump 等异常。"""
        conn = db_module.get_connection(str(loaded_db))
        try:
            r = aggregate_anomalies(
                conn, year=2024, meta_dir=str(META_DIR),
                known_indicators=_known_indicators(),
            )
            assert len(r.anomalies) > 0
            # 至少命中 cusum + ewma + yoy_jump
            assert "cusum" in r.by_type
            assert "ewma" in r.by_type
            assert "yoy_jump" in r.by_type
        finally:
            conn.close()

    def test_spc_drift_K05_triggers_at_2023(self, loaded_db: Path) -> None:
        """K05 5 年单调上升 → CUSUM/EWMA 应在 2023 触发（漂移累积到阈值）。"""
        conn = db_module.get_connection(str(loaded_db))
        try:
            r = aggregate_anomalies(
                conn, year=2023, meta_dir=str(META_DIR),
                known_indicators=_known_indicators(),
            )
            codes = {a.indicator_code for a in r.anomalies}
            assert "K05" in codes
            # cusum + ewma 任一即可
            k05_types = {a.anomaly_type for a in r.anomalies if a.indicator_code == "K05"}
            assert "cusum" in k05_types or "ewma" in k05_types
        finally:
            conn.close()

    def test_missing_anomaly_K08_2023(self, loaded_db: Path) -> None:
        """K08 2023 缺数 → 应触发 missing 异常（需 known_indicators）。"""
        conn = db_module.get_connection(str(loaded_db))
        try:
            r = aggregate_anomalies(
                conn, year=2023, meta_dir=str(META_DIR),
                known_indicators=_known_indicators(),
            )
            missing_codes = {
                a.indicator_code for a in r.anomalies if a.anomaly_type == "missing"
            }
            assert "K08" in missing_codes
        finally:
            conn.close()

    def test_missing_anomaly_K17_2024(self, loaded_db: Path) -> None:
        """K17 2024 缺数 → 应触发 missing 异常（需 known_indicators）。"""
        conn = db_module.get_connection(str(loaded_db))
        try:
            r = aggregate_anomalies(
                conn, year=2024, meta_dir=str(META_DIR),
                known_indicators=_known_indicators(),
            )
            missing_codes = {
                a.indicator_code for a in r.anomalies if a.anomaly_type == "missing"
            }
            assert "K17" in missing_codes
        finally:
            conn.close()


def _known_indicators() -> list[str]:
    """返回 55 项指标的 code 列表（按 code 升序）。"""
    from src.indicators_meta import load_indicators
    table = load_indicators(str(META_DIR))
    seen: set[str] = set()
    out: list[str] = []
    for ind in table.values():
        if ind.code in seen:
            continue
        seen.add(ind.code)
        out.append(ind.code)
    out.sort()
    return out


# ---------------------------------------------------------------------------
# __all__ 完整性
# ---------------------------------------------------------------------------


class TestAllExports:
    def test_all_complete(self) -> None:
        expected = {
            "DEFAULT_YEARS", "DEFAULT_SEED", "DEFAULT_OUT_DIRNAME",
            "HOSPITAL_SRC_SUBDIRNAME",
            "KPI_FILENAME", "WEITONG_T1_FILENAME", "WEITONG_T2_FILENAME",
            "WEITONG_T3_FILENAME", "WEITONG_T4_FILENAME",
            "EMR_FILENAME", "HIS_FILENAME", "FINANCE_FILENAME", "MEDICAL_FILENAME",
            "N_EMR_PER_YEAR", "MONTHS_PER_YEAR",
            "BASE_DISCHARGE_PER_YEAR", "BASE_SURGERY_PER_YEAR",
            "BASE_OUTPATIENT_PER_YEAR",
            "ANOMALY_INJECTION",
            "SampleDataResult",
            "generate_all", "build_dataframes",
        }
        assert expected.issubset(set(gsd.__all__))
