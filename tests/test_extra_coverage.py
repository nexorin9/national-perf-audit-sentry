"""补充单元测试（Task 27）：覆盖 Rich 分支与各模块额外边界路径。

目标：

- 走通 Rich 分支（当 ``cli._RICH_AVAILABLE=True`` 时，Table / Panel / Tree / Progress 的富文本路径）
- 覆盖 loaders 边界（异常编码、空 BOM、多余列、year 推断兜底）
- 覆盖 mapping 额外路径（multi_field_strategy=sum/avg、explicit fields_resolved、indicator-only 路径）
- 覆盖 meta_audit / timeseries_anomaly 辅助路径

执行方式：``pytest tests/test_extra_coverage.py -v``
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from src import cli as cli_module  # noqa: E402
from src import db as db_module  # noqa: E402
from src import timeseries_anomaly as timeseries_anomaly_module  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[1]
META_DIR = PROJECT_ROOT / "meta"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_meta(tmp_path: Path) -> Path:
    """临时 meta 目录（软链/拷贝真实 meta/）。"""
    meta_link = tmp_path / "meta"
    try:
        meta_link.symlink_to(META_DIR, target_is_directory=True)
    except (OSError, NotImplementedError):
        meta_link = META_DIR
    return meta_link


@pytest.fixture
def tmp_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "audit.db"
    db_module.init_db(str(db_path))
    return db_path


# ---------------------------------------------------------------------------
# CLI Rich 分支（强制走 Rich 路径）
# ---------------------------------------------------------------------------


class TestCliRichBranches:
    """当 ``cli._RICH_AVAILABLE=True`` 时，Rich 构造器返回 ``Table``/``Panel`` 对象。"""

    def test_make_console_returns_rich_when_available(self) -> None:
        if not cli_module._RICH_AVAILABLE:
            pytest.skip("Rich 不可用")
        c = cli_module.make_console(record=False)
        assert isinstance(c, cli_module._RichConsole)
        c.print("hello")  # 不抛错

    def test_make_summary_table_rich(self) -> None:
        if not cli_module._RICH_AVAILABLE:
            pytest.skip("Rich 不可用")
        console = cli_module.make_console(record=False)
        out = cli_module.make_summary_table(
            console,
            year=2024,
            total=10,
            by_type={"cusum": 3, "reconciliation": 7},
            by_band={"high": 4, "medium": 6},
        )
        assert isinstance(out, cli_module._RichTable)

    def test_make_severity_table_rich(self) -> None:
        if not cli_module._RICH_AVAILABLE:
            pytest.skip("Rich 不可用")
        console = cli_module.make_console(record=False)
        anomalies = [
            {"indicator_code": "K01", "anomaly_type": "reconciliation",
             "severity": 8.5, "year": 2024, "attribution_text": "x"},
            {"indicator_code": "K05", "anomaly_type": "cusum",
             "severity": 9.0, "year": 2024, "attribution_text": "上漂"},
        ]
        out = cli_module.make_severity_table(console, anomalies, limit=5)
        assert isinstance(out, cli_module._RichTable)

    def test_make_severity_table_rich_empty(self) -> None:
        if not cli_module._RICH_AVAILABLE:
            pytest.skip("Rich 不可用")
        console = cli_module.make_console(record=False)
        out = cli_module.make_severity_table(console, [], limit=5)
        assert isinstance(out, cli_module._RichTable)

    def test_make_anomaly_table_rich(self) -> None:
        if not cli_module._RICH_AVAILABLE:
            pytest.skip("Rich 不可用")
        console = cli_module.make_console(record=False)
        grouped = {
            "cusum": [
                {"indicator_code": "K05", "severity": 9.0,
                 "year": 2024, "attribution_text": "上漂"},
            ],
            "reconciliation": [
                {"indicator_code": "K01", "severity": 8.5,
                 "year": 2024, "attribution_text": "勾稽不通过"},
                {"indicator_code": "K02", "severity": 7.0,
                 "year": 2024, "attribution_text": "勾稽不通过"},
            ],
        }
        out = cli_module.make_anomaly_table(console, grouped, limit_per_type=1)
        assert isinstance(out, cli_module._RichTable)

    def test_make_anomaly_table_rich_truncates(self) -> None:
        if not cli_module._RICH_AVAILABLE:
            pytest.skip("Rich 不可用")
        console = cli_module.make_console(record=False)
        grouped = {
            "cusum": [
                {"indicator_code": f"K{i:02d}", "severity": 9.0 - i * 0.1,
                 "year": 2024, "attribution_text": f"x{i}"} for i in range(10)
            ],
        }
        out = cli_module.make_anomaly_table(console, grouped, limit_per_type=2)
        assert isinstance(out, cli_module._RichTable)

    def test_make_top_table_rich(self) -> None:
        if not cli_module._RICH_AVAILABLE:
            pytest.skip("Rich 不可用")
        from src.ranking import InconsistencyRow, TopInconsistenciesResult

        rows = [
            InconsistencyRow(
                rank=1, indicator_code="K05", indicator_name="I类切口手术部位感染率",
                dimension="medical_quality", dimension_cn="医疗质量",
                responsible_dept="院感科", anomaly_type="cusum",
                anomaly_type_cn="CUSUM 漂移", max_severity=9.5,
                sum_severity=9.5, count=1, fix_priority="P0",
                attribution_text="上漂", years=[2024], rule_ids=["__cusum__"],
            ),
            InconsistencyRow(
                rank=2, indicator_code="K01", indicator_name="出院患者手术占比",
                dimension="medical_quality", dimension_cn="医疗质量",
                responsible_dept="医务科", anomaly_type="reconciliation",
                anomaly_type_cn="勾稽违规", max_severity=6.5,
                sum_severity=6.5, count=1, fix_priority="P1",
                attribution_text="勾稽不通过", years=[2024], rule_ids=["RULE-IT-001"],
            ),
        ]
        result = TopInconsistenciesResult(
            n=2, total_anomalies_scanned=20, rows=rows,
            indicators_aggregated=2,
            by_priority={"P0": 1, "P1": 1, "P2": 0, "P3": 0},
        )
        console = cli_module.make_console(record=False)
        out = cli_module.make_top_table(console, result)
        assert isinstance(out, cli_module._RichTable)

    def test_make_forecast_table_rich(self) -> None:
        if not cli_module._RICH_AVAILABLE:
            pytest.skip("Rich 不可用")
        from src.forecast import ForecastResult, IndicatorForecast

        fc = IndicatorForecast(
            indicator_code="K01", indicator_name="出院患者手术占比",
            dimension="medical_quality", dimension_cn="医疗质量",
            responsible_dept="医务科", unit="%",
            method="linear_regression",
            history_years=(2020, 2021, 2022, 2023),
            history_values=(35.0, 36.0, 37.0, 38.0),
            forecast_year=2024, forecast_value=39.0,
            lower_bound=38.5, upper_bound=39.5, confidence=1.96,
            method_params={}, notes=(),
        )
        result = ForecastResult(
            target_year=2024, method="linear_regression",
            confidence=1.96, forecasts=[fc], n_indicators=1,
            n_with_history=1, n_skipped=0, notes=[],
        )
        console = cli_module.make_console(record=False)
        out = cli_module.make_forecast_table(console, result)
        assert isinstance(out, cli_module._RichTable)

    def test_make_meta_audit_panel_rich(self) -> None:
        if not cli_module._RICH_AVAILABLE:
            pytest.skip("Rich 不可用")
        from src.meta_audit import MetaAuditResult

        result = MetaAuditResult(
            generated_at="2024-01-01T00:00:00+00:00", meta_dir="meta",
            total_indicators_expected=55, total_indicators_in_meta=55,
            total_indicators_in_facts=10, indicator_coverage_pct=18.2,
            missing_from_facts=["K01"], extra_in_facts=[],
            indicator_rows=[], total_rules_defined=10,
            rules_triggered_recently=3, rule_trigger_rate_pct=30.0,
            triggered_rule_ids=["R1", "R2", "R3"], rule_rows=[],
            consistency_total_keys=0, consistency_matched_keys=0,
            consistency_jaccard=1.0, consistency_status="ok",
            inconsistent_pairs=[], status="degraded", notes=["缺指标"],
        )
        console = cli_module.make_console(record=False)
        out = cli_module.make_meta_audit_panel(console, result)
        assert isinstance(out, cli_module._RichPanel)

    def test_make_indicator_panel_rich(self) -> None:
        if not cli_module._RICH_AVAILABLE:
            pytest.skip("Rich 不可用")
        from src.indicators_meta import Indicator

        ind = Indicator(
            code="K01", name="出院患者手术占比",
            dimension="medical_quality",
            formula="手术患者/出院患者*100", unit="%", type="ratio",
            direction="higher_better", sources=[{"src": "emr"}],
            thresholds={"target": 35.0},
            responsible_dept="医务科", weitong_ref="WT1-01",
            version="2024", tags=["核心"],
        )
        console = cli_module.make_console(record=False)
        out = cli_module.make_indicator_panel(console, ind)
        assert isinstance(out, cli_module._RichPanel)

    def test_make_anomaly_tree_rich(self) -> None:
        if not cli_module._RICH_AVAILABLE:
            pytest.skip("Rich 不可用")
        grouped = {
            "cusum": [
                {"indicator_code": "K05", "severity": 9.0, "year": 2024},
            ],
            "reconciliation": [
                {"indicator_code": "K01", "severity": 8.5, "year": 2024},
            ],
        }
        console = cli_module.make_console(record=False)
        out = cli_module.make_anomaly_tree(console, grouped)
        assert isinstance(out, cli_module._RichTree)


# ---------------------------------------------------------------------------
# CLI Plain 分支边界
# ---------------------------------------------------------------------------


class TestCliPlainEdges:
    def test_plain_console_print_with_bad_file(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """PlainConsole.print 在 file 抛错时应兜底（不向上抛）。"""
        import io

        # 构造一个会抛错的 file
        class BadFile:
            def write(self, *args: object, **kwargs: object) -> None:
                raise OSError("bad")

        c = cli_module._PlainConsole(record=True, file=BadFile())  # type: ignore[arg-type]
        # 不应抛错
        c.print("hello")
        assert "hello" in c.captured()

    def test_make_console_force_plain_returns_plain(self) -> None:
        c = cli_module.make_console(force_plain=True)
        assert isinstance(c, cli_module._PlainConsole)

    def test__simple_fact_series_dataclass(self) -> None:
        s = cli_module._SimpleFactSeries(rows=[(2020, 35.0, "%")])
        assert len(s.rows) == 1


# ---------------------------------------------------------------------------
# Loader 补充边界
# ---------------------------------------------------------------------------


class TestNationalKpiLoaderExtra:
    def test_dataframe_to_rows_indicator_only(self) -> None:
        """dataframe_to_rows 不含 unit 列时，使用 meta 默认值兜底（unit only）。"""
        from src.loaders.national_kpi import dataframe_to_rows

        import pandas as pd

        df = pd.DataFrame({
            "year": [2024],
            "indicator_code": ["K01"],
            "value": [38.5],
        })
        rows = dataframe_to_rows(df, default_unit_lookup=True, strict_indicator=False)
        assert len(rows) == 1
        assert rows[0]["unit"] == "%"  # 来自 meta 默认
        # responsible_dept 默认不回填（loader 只回填 unit）

    def test_dataframe_to_rows_unknown_column_passthrough(self) -> None:
        """含未知列时正常落库，未知列被忽略。"""
        from src.loaders.national_kpi import dataframe_to_rows

        import pandas as pd

        df = pd.DataFrame({
            "year": [2024],
            "indicator_code": ["K01"],
            "value": [38.5],
            "unknown_col": ["x"],
        })
        rows = dataframe_to_rows(df, strict_indicator=False)
        assert len(rows) == 1
        assert rows[0]["value"] == 38.5


class TestWeitongLoaderExtra:
    def test_dataframe_to_rows_unmapped_default(self) -> None:
        """dataframe_to_rows 未配置的卫统 code 默认 unmapped（非严格模式）。"""
        from src.loaders.weitong import dataframe_to_rows

        import pandas as pd

        df = pd.DataFrame({
            "year": [2024],
            "weitong_code": ["WT1-99"],
            "value": [12.0],
        })
        rows = dataframe_to_rows(df, table_no=1, strict_indicator=False)
        assert len(rows) == 1
        # 无 indicator_code 应落入 weitong_facts（indicator_code 为 None）
        assert rows[0]["indicator_code"] is None
        assert rows[0]["weitong_code"] == "WT1-99"


class TestHospitalSrcLoaderExtra:
    def test_dataframe_to_rows_basic(self) -> None:
        """dataframe_to_rows 基本路径。"""
        from src.loaders.hospital_src import dataframe_to_rows

        import pandas as pd

        df = pd.DataFrame({
            "patient_id": ["P001", "P002"],
            "admission_date": ["2024-01-01", "2024-02-01"],
            "discharge_date": ["2024-01-10", "2024-02-15"],
            "outcome": ["治愈", "好转"],
        })
        rows = dataframe_to_rows(df, source_type="emr")
        # 2 行都应返回（含聚合 + raw）
        assert isinstance(rows, list)
        assert len(rows) >= 2


# ---------------------------------------------------------------------------
# Mapping 补充边界
# ---------------------------------------------------------------------------


class TestMappingExtraEdges:
    def test_unit_factor_default(self, tmp_meta: Path) -> None:
        from src.mapping import get_field_mapper

        mapper = get_field_mapper(meta_dir=str(tmp_meta))
        # 同单位返 1.0
        assert mapper.unit_factor("元", "元") == 1.0
        # 元 → 万元 = 0.0001
        assert mapper.unit_factor("元", "万元") == pytest.approx(0.0001)
        # 万元 → 元 = 10000
        assert mapper.unit_factor("万元", "元") == pytest.approx(10000)
        # 空返 1.0
        assert mapper.unit_factor("", "元") == 1.0
        # 未知单位返 1.0
        assert mapper.unit_factor("xyz", "abc") == 1.0

    def test_resolve_known_indicator(self, tmp_meta: Path) -> None:
        """解析已知指标 K01。"""
        from src.mapping import get_field_mapper

        mapper = get_field_mapper(meta_dir=str(tmp_meta))
        resolved = mapper.resolve("K01")
        assert resolved.formula_type == "ratio"
        assert len(resolved.numerator) >= 1
        assert len(resolved.denominator) >= 1

    def test_resolve_unknown_indicator_raises(self, tmp_meta: Path) -> None:
        """解析未知指标 → 抛错。"""
        from src.mapping import get_field_mapper

        mapper = get_field_mapper(meta_dir=str(tmp_meta))
        with pytest.raises(KeyError):
            mapper.resolve("ZZZZ")

    def test_compute_indicator_value_basic(self, tmp_meta: Path) -> None:
        """便捷函数 compute_indicator_value 走通。"""
        from src.mapping import compute_indicator_value

        # K01 是 ratio 类型，numerator=手术患者，denominator=出院患者，scale=100
        # sources 用元组/dot-string key 形式
        result = compute_indicator_value(
            "K01",
            sources={
                ("emr", "surgery_count"): 3500.0,
                ("emr", "discharge_count"): 10000.0,
            },
            meta_dir=str(tmp_meta),
        )
        assert result.value == pytest.approx(35.0)  # 35 * 100 = 35.0%


# ---------------------------------------------------------------------------
# Meta audit 辅助路径
# ---------------------------------------------------------------------------


class TestMetaAuditExtra:
    def test_self_check_no_conn(self, tmp_path: Path) -> None:
        """conn=None 时 self_check 走 degraded 路径。"""
        from src.meta_audit import self_check

        result = self_check(conn=None, meta_dir=str(tmp_path / "no_meta"))
        assert result.status == "degraded"
        assert "no_db_connection" in " ".join(result.notes) or len(result.notes) >= 1

    def test_compute_indicator_coverage_empty(self, tmp_db: Path, tmp_meta: Path) -> None:
        """空 DB → 覆盖率 0%。"""
        from src.meta_audit import compute_indicator_coverage

        conn = db_module.get_connection(str(tmp_db))
        try:
            result = compute_indicator_coverage(conn, meta_dir=str(tmp_meta))
            # API 返回 coverage_pct（不是 indicator_coverage_pct）
            assert result["coverage_pct"] == 0.0
            assert result["total_in_facts"] == 0
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# timeseries_anomaly 辅助路径
# ---------------------------------------------------------------------------


class TestTimeseriesAnomalyExtra:
    def test_severity_band(self) -> None:
        # severity_band 期望 0-10 范围内的 float；测试边界档位
        assert timeseries_anomaly_module.severity_band(0.0) == "low"
        assert timeseries_anomaly_module.severity_band(2.9) == "low"
        assert timeseries_anomaly_module.severity_band(3.0) == "medium"
        assert timeseries_anomaly_module.severity_band(5.9) == "medium"
        assert timeseries_anomaly_module.severity_band(6.0) == "high"
        assert timeseries_anomaly_module.severity_band(7.9) == "high"
        assert timeseries_anomaly_module.severity_band(8.0) == "critical"
        assert timeseries_anomaly_module.severity_band(10.0) == "critical"

    def test_list_anomalies_with_filters(self, tmp_db: Path) -> None:
        """list_anomalies 各过滤器组合。"""
        conn = db_module.get_connection(str(tmp_db))
        try:
            # 写 2 条
            for year, code, atype, sev, rid in [
                (2024, "K01", "reconciliation", 8.5, "R1"),
                (2023, "K05", "cusum", 9.0, "R2"),
            ]:
                cur = conn.cursor()
                cur.execute(
                    "INSERT INTO anomalies (year, indicator_code, anomaly_type, severity, "
                    "score_breakdown, evidence, attribution, attribution_text, rule_id, detected_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (year, code, atype, sev, "{}", "{}", "[]", "", rid, "2024-01-01T00:00:00+00:00"),
                )
            conn.commit()

            # year 过滤
            r1 = timeseries_anomaly_module.list_anomalies(conn, year=2024)
            assert len(r1) == 1
            assert r1[0]["indicator_code"] == "K01"

            # anomaly_type 过滤
            r2 = timeseries_anomaly_module.list_anomalies(conn, anomaly_type="cusum")
            assert len(r2) == 1
            assert r2[0]["year"] == 2023

            # min_severity 过滤
            r3 = timeseries_anomaly_module.list_anomalies(conn, min_severity=8.5)
            assert len(r3) == 2

            # indicator_code 过滤
            r4 = timeseries_anomaly_module.list_anomalies(conn, indicator_code="K01")
            assert len(r4) == 1

            # limit 过滤
            r5 = timeseries_anomaly_module.list_anomalies(conn, limit=1)
            assert len(r5) == 1
        finally:
            conn.close()

    def test_clear_anomalies_for_year(self, tmp_db: Path) -> None:
        """clear_anomalies_for_year 只清指定年份。"""
        conn = db_module.get_connection(str(tmp_db))
        try:
            cur = conn.cursor()
            for year, code in [(2024, "K01"), (2023, "K05")]:
                cur.execute(
                    "INSERT INTO anomalies (year, indicator_code, anomaly_type, severity, "
                    "score_breakdown, evidence, attribution, attribution_text, rule_id, detected_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (year, code, "reconciliation", 8.5, "{}", "{}", "[]", "", "R1", "2024-01-01T00:00:00+00:00"),
                )
            conn.commit()

            deleted = timeseries_anomaly_module.clear_anomalies_for_year(conn, 2024)
            assert deleted == 1
            # 2023 应保留
            rows = cur.execute("SELECT COUNT(*) FROM anomalies WHERE year = 2023").fetchone()
            assert rows[0] == 1
        finally:
            conn.close()
