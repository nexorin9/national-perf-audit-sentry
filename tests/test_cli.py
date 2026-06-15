"""Tests for src/cli.py — Click + Rich CLI 报告器。

覆盖：

- 常量与配色
- Console 工厂（Rich vs Plain）
- 路径解析 / DB 打开
- Rich 构造器（Table / Panel / Tree）返回类型正确
- 工具函数（_safe_float / _is_float / _fmt_num / _truncate / _group_anomalies_by_type）
- 子命令 cmd_run / cmd_show_indicator / cmd_meta_audit / cmd_forecast / cmd_show_top
- Click 主入口 main_cli（CliRunner）：help / 各子命令执行 / 错误处理

测试策略：

- 全程 plain 模式（``--plain`` + ``make_plain_console``），避免 Rich 在 CI 下的 ANSI 转义
- 用临时目录 + 真实 meta/（指向项目 meta/）+ SQLite 内存库
- 通过 ``CliRunner.invoke(..., catch_exceptions=False)`` 走完整 Click 路径
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from click.testing import CliRunner

from src import cli as cli_module
from src import db as db_module


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


PROJECT_ROOT = Path(__file__).resolve().parents[1]
META_DIR = PROJECT_ROOT / "meta"


@pytest.fixture
def tmp_root(tmp_path: Path) -> Path:
    """临时项目根，含 meta/ 软链向真实 meta/。"""
    meta_link = tmp_path / "meta"
    # 软链 / 拷贝：测试机上若不支持 symlink 则 fallback 到 copy
    try:
        meta_link.symlink_to(META_DIR, target_is_directory=True)
    except (OSError, NotImplementedError):
        # Windows 上若无管理员权限，改为按需读取真实路径
        meta_link = META_DIR
    return tmp_path


@pytest.fixture
def tmp_db(tmp_path: Path) -> Path:
    """临时空 DB（已 init_db）。"""
    db_path = tmp_path / "audit.db"
    db_module.init_db(str(db_path))
    return db_path


@pytest.fixture
def populated_db(tmp_path: Path) -> Path:
    """临时 DB（带 K01/K05 多年事实 + 若干异常）。

    构造 5 年 K01/K05 数据，其中第 5 年 K05 触发 CUSUM 漂移。
    """
    db_path = tmp_path / "audit.db"
    db_module.init_db(str(db_path))
    conn = db_module.get_connection(str(db_path))
    try:
        cur = conn.cursor()
        # 把指标元数据写进库（确保 FK 校验通过）
        from src.indicators_meta import load_indicators, sync_indicators_to_db

        sync_indicators_to_db(conn, meta_dir=str(META_DIR))
        # K01 出院患者手术占比：5 年平稳上升
        k01 = [(2020, 35.0), (2021, 36.0), (2022, 37.0), (2023, 38.0), (2024, 39.0)]
        for y, v in k01:
            cur.execute(
                "INSERT INTO national_kpi_facts (year, indicator_code, value, unit) "
                "VALUES (?, ?, ?, ?)",
                (y, "K01", v, "%"),
            )
        # K05 I 类切口手术部位感染率：第 4-5 年突升（触发 CUSUM）
        k05 = [(2020, 0.020), (2021, 0.022), (2022, 0.021), (2023, 0.080), (2024, 0.090)]
        for y, v in k05:
            cur.execute(
                "INSERT INTO national_kpi_facts (year, indicator_code, value, unit) "
                "VALUES (?, ?, ?, ?)",
                (y, "K05", v, "%"),
            )
        conn.commit()
    finally:
        conn.close()
    return db_path


# ---------------------------------------------------------------------------
# 常量与配色
# ---------------------------------------------------------------------------


class TestConstants:
    def test_default_filenames(self) -> None:
        assert cli_module.DEFAULT_DB_FILENAME == "audit.db"
        assert cli_module.DEFAULT_META_DIRNAME == "meta"
        assert cli_module.DEFAULT_REPORTS_DIRNAME == "reports"

    def test_severity_color_keys(self) -> None:
        for key in ("critical", "error", "warn", "info"):
            assert key in cli_module.SEVERITY_COLOR

    def test_band_color_keys(self) -> None:
        for key in ("critical", "high", "medium", "low"):
            assert key in cli_module.BAND_COLOR

    def test_anomaly_type_color_keys(self) -> None:
        for key in (
            "reconciliation",
            "cusum",
            "ewma",
            "variance_change",
            "yoy_jump",
            "mom_jump",
            "jump",
            "missing",
        ):
            assert key in cli_module.ANOMALY_TYPE_COLOR

    def test_rich_available_flag(self) -> None:
        # _RICH_AVAILABLE 仅作内部使用，不强求 True；但必须为 bool
        assert isinstance(cli_module._RICH_AVAILABLE, bool)

    def test_all_exports(self) -> None:
        # __all__ 必须包含主要入口
        for name in (
            "main_cli",
            "cmd_run",
            "cmd_show_indicator",
            "cmd_meta_audit",
            "cmd_forecast",
            "cmd_show_top",
            "make_console",
            "resolve_paths",
            "open_db",
        ):
            assert name in cli_module.__all__


# ---------------------------------------------------------------------------
# Console 工厂
# ---------------------------------------------------------------------------


class TestConsoleFactory:
    def test_make_plain_console_captures(self) -> None:
        c = cli_module.make_plain_console()
        assert isinstance(c, cli_module._PlainConsole)
        c.print("hello")
        c.print("world")
        assert "hello" in c.captured()
        assert "world" in c.captured()

    def test_make_plain_console_no_record(self) -> None:
        c = cli_module.make_plain_console(record=False)
        c.print("x")
        assert c.captured() == ""

    def test_make_console_returns_object(self) -> None:
        c = cli_module.make_console()
        # 不论 Rich 是否可用，都必须能 print
        c.print("hello")
        # 不抛错即视为通过


# ---------------------------------------------------------------------------
# 路径解析 / DB 打开
# ---------------------------------------------------------------------------


class TestPathAndDB:
    def test_resolve_paths_defaults(self, tmp_path: Path) -> None:
        paths = cli_module.resolve_paths(None, None, None, project_root=tmp_path)
        assert paths["db"] == tmp_path / "audit.db"
        assert paths["meta"] == tmp_path / "meta"
        assert paths["reports"] == tmp_path / "reports"
        assert paths["project_root"] == tmp_path.resolve()

    def test_resolve_paths_explicit(self, tmp_path: Path) -> None:
        db = tmp_path / "x" / "y.db"
        meta = tmp_path / "x" / "meta"
        reports = tmp_path / "x" / "rep"
        paths = cli_module.resolve_paths(str(db), str(meta), str(reports), project_root=tmp_path)
        assert paths["db"] == db.resolve()
        assert paths["meta"] == meta.resolve()
        assert paths["reports"] == reports.resolve()

    def test_resolve_paths_project_root_default(self) -> None:
        paths = cli_module.resolve_paths(None, None, None)
        assert paths["project_root"] == Path.cwd().resolve()

    def test_open_db_creates_if_missing(self, tmp_path: Path) -> None:
        db_path = tmp_path / "new.db"
        assert not db_path.exists()
        conn = cli_module.open_db(db_path)
        assert isinstance(conn, sqlite3.Connection)
        assert db_path.exists()
        conn.close()

    def test_open_db_opens_existing(self, tmp_db: Path) -> None:
        conn = cli_module.open_db(tmp_db)
        assert isinstance(conn, sqlite3.Connection)
        conn.close()


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


class TestHelpers:
    def test_safe_float(self) -> None:
        assert cli_module._safe_float(None) == 0.0
        assert cli_module._safe_float("3.14") == pytest.approx(3.14)
        assert cli_module._safe_float(0) == 0.0
        assert cli_module._safe_float(float("nan")) == 0.0
        # 不可解析字符串 → 兜底 0.0（不抛错）
        assert cli_module._safe_float("not_a_number") == 0.0

    def test_is_float(self) -> None:
        assert cli_module._is_float("3.14") is True
        assert cli_module._is_float(0) is True
        assert cli_module._is_float(None) is False
        assert cli_module._is_float("abc") is False

    def test_fmt_num(self) -> None:
        assert cli_module._fmt_num(None) == "N/A"
        assert cli_module._fmt_num(3.14159) == "3.14"
        assert cli_module._fmt_num("0.5") == "0.50"
        assert cli_module._fmt_num(float("nan")) == "NaN"

    def test_truncate(self) -> None:
        assert cli_module._truncate("hi", max_len=10) == "hi"
        assert cli_module._truncate("a" * 100, max_len=10) == "a" * 9 + "…"
        assert cli_module._truncate(None) == ""

    def test_group_anomalies_by_type(self) -> None:
        anomalies = [
            {"anomaly_type": "cusum", "indicator_code": "K05"},
            {"anomaly_type": "cusum", "indicator_code": "K07"},
            {"anomaly_type": "reconciliation", "indicator_code": "K01"},
            {"anomaly_type": None, "indicator_code": "Z01"},
        ]
        grouped = cli_module._group_anomalies_by_type(anomalies)
        assert len(grouped["cusum"]) == 2
        assert len(grouped["reconciliation"]) == 1
        assert len(grouped["__unknown__"]) == 1

    def test_group_anomalies_by_type_with_objects(self) -> None:
        from src.timeseries_anomaly import Anomaly

        a1 = Anomaly(
            year=2024, indicator_code="K05", anomaly_type="cusum",
            severity=9.0, score_breakdown={"sev": 9.0}, evidence={"side": "upper"},
        )
        a2 = Anomaly(
            year=2024, indicator_code="K01", anomaly_type="reconciliation",
            severity=8.0, score_breakdown={"sev": 8.0}, evidence={"rule_id": "R1"},
        )
        grouped = cli_module._group_anomalies_by_type([a1, a2])
        assert len(grouped["cusum"]) == 1
        assert len(grouped["reconciliation"]) == 1


# ---------------------------------------------------------------------------
# Rich 构造器
# ---------------------------------------------------------------------------


class TestRichBuilders:
    def test_make_summary_table_plain(self) -> None:
        console = cli_module.make_plain_console()
        out = cli_module.make_summary_table(
            console,
            year=2024,
            total=10,
            by_type={"cusum": 3, "reconciliation": 7},
            by_band={"high": 4, "medium": 6},
        )
        assert isinstance(out, str)
        assert "审计摘要" in out
        assert "2024" in out
        assert "cusum" in out

    def test_make_severity_table_plain(self) -> None:
        console = cli_module.make_plain_console()
        anomalies = [
            {"indicator_code": "K01", "anomaly_type": "reconciliation", "severity": "8.5",
             "year": 2024, "attribution_text": "勾稽不通过"},
            {"indicator_code": "K05", "anomaly_type": "cusum", "severity": "9.0",
             "year": 2024, "attribution_text": "上漂"},
        ]
        out = cli_module.make_severity_table(console, anomalies, limit=5)
        assert isinstance(out, str)
        assert "K01" in out
        assert "K05" in out

    def test_make_severity_table_empty(self) -> None:
        console = cli_module.make_plain_console()
        out = cli_module.make_severity_table(console, [], limit=5)
        assert isinstance(out, str)
        assert "异常明细" in out

    def test_make_anomaly_table_plain(self) -> None:
        console = cli_module.make_plain_console()
        grouped = {
            "cusum": [
                {"indicator_code": "K05", "severity": 9.0, "year": 2024, "attribution_text": "x"},
            ],
            "reconciliation": [
                {"indicator_code": "K01", "severity": 8.5, "year": 2024, "attribution_text": "y"},
                {"indicator_code": "K02", "severity": 7.0, "year": 2024, "attribution_text": "z"},
            ],
        }
        out = cli_module.make_anomaly_table(console, grouped, limit_per_type=2)
        assert isinstance(out, str)
        assert "cusum" in out
        assert "reconciliation" in out
        assert "K05" in out

    def test_make_top_table_plain(self) -> None:
        from src.ranking import InconsistencyRow, TopInconsistenciesResult

        rows = [
            InconsistencyRow(
                rank=1, indicator_code="K05", indicator_name="I类切口手术部位感染率",
                dimension="medical_quality", dimension_cn="医疗质量",
                responsible_dept="院感科", anomaly_type="cusum",
                anomaly_type_cn="CUSUM 漂移", max_severity=9.0,
                sum_severity=9.0, count=1, fix_priority="P0",
                attribution_text="上漂",
                years=[2024], rule_ids=["__cusum__"],
            ),
        ]
        result = TopInconsistenciesResult(
            n=1, total_anomalies_scanned=10, rows=rows,
            indicators_aggregated=1, by_priority={"P0": 1, "P1": 0, "P2": 0, "P3": 0},
        )
        console = cli_module.make_plain_console()
        out = cli_module.make_top_table(console, result)
        assert isinstance(out, str)
        assert "K05" in out
        assert "P0" in out

    def test_make_forecast_table_plain(self) -> None:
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
        console = cli_module.make_plain_console()
        out = cli_module.make_forecast_table(console, result)
        assert isinstance(out, str)
        assert "K01" in out
        assert "39" in out

    def test_make_meta_audit_panel_plain(self) -> None:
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
        console = cli_module.make_plain_console()
        out = cli_module.make_meta_audit_panel(console, result)
        assert isinstance(out, str)
        assert "工具自检" in out
        assert "degraded" in out

    def test_make_indicator_panel_plain(self) -> None:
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
        console = cli_module.make_plain_console()
        out = cli_module.make_indicator_panel(console, ind)
        assert isinstance(out, str)
        assert "K01" in out
        assert "医务科" in out

    def test_make_indicator_panel_with_facts(self) -> None:
        from src.indicators_meta import Indicator

        ind = Indicator(
            code="K01", name="出院患者手术占比",
            dimension="medical_quality",
            formula="手术患者/出院患者*100", unit="%", type="ratio",
            direction="higher_better", sources=[{"src": "emr"}],
            thresholds={"target": 35.0},
            responsible_dept="医务科", weitong_ref="WT1-01",
            version="2024", tags=[],
        )
        fact_series = cli_module._SimpleFactSeries(
            rows=[(2020, 35.0, "%"), (2021, 36.0, "%"), (2022, 37.0, "%")]
        )
        console = cli_module.make_plain_console()
        out = cli_module.make_indicator_panel(console, ind, fact_series=fact_series)
        assert isinstance(out, str)
        assert "2020" in out
        assert "2021" in out

    def test_make_anomaly_tree_plain(self) -> None:
        grouped = {
            "cusum": [
                {"indicator_code": "K05", "severity": 9.0, "year": 2024},
            ],
        }
        console = cli_module.make_plain_console()
        out = cli_module.make_anomaly_tree(console, grouped)
        assert isinstance(out, str)
        assert "异常树" in out
        assert "cusum" in out


# ---------------------------------------------------------------------------
# 子命令实现
# ---------------------------------------------------------------------------


class TestCmdShowIndicator:
    def test_known_indicator(self, populated_db: Path, tmp_path: Path) -> None:
        console = cli_module.make_plain_console()
        exit_code = cli_module.cmd_show_indicator(
            "K01", populated_db, META_DIR, console
        )
        assert exit_code == 0
        out = console.captured()
        assert "K01" in out
        assert "医务科" in out

    def test_unknown_indicator(self, populated_db: Path) -> None:
        console = cli_module.make_plain_console()
        exit_code = cli_module.cmd_show_indicator(
            "ZZZZ", populated_db, META_DIR, console
        )
        assert exit_code == 1
        out = console.captured()
        assert "未在 meta 中找到" in out or "not found" in out.lower() or "ZZZZ" in out


class TestCmdMetaAudit:
    def test_basic(self, populated_db: Path, tmp_path: Path) -> None:
        reports = tmp_path / "reports"
        console = cli_module.make_plain_console()
        exit_code = cli_module.cmd_meta_audit(
            populated_db, META_DIR, reports, console, recent_years=3
        )
        assert exit_code == 0
        # meta_audit.json 应已写入
        assert (reports / "meta_audit.json").exists()
        out = console.captured()
        assert "工具自检" in out

    def test_meta_audit_json_content(self, populated_db: Path, tmp_path: Path) -> None:
        reports = tmp_path / "reports"
        console = cli_module.make_plain_console()
        cli_module.cmd_meta_audit(populated_db, META_DIR, reports, console, recent_years=3)
        payload = json.loads((reports / "meta_audit.json").read_text(encoding="utf-8"))
        assert "total_indicators_expected" in payload
        assert payload["total_indicators_expected"] == 55


class TestCmdForecast:
    def test_basic(self, populated_db: Path, tmp_path: Path) -> None:
        reports = tmp_path / "reports"
        console = cli_module.make_plain_console()
        exit_code = cli_module.cmd_forecast(
            populated_db,
            META_DIR,
            reports,
            console,
            method="linear_regression",
            target_year=2025,
        )
        assert exit_code == 0
        assert (reports / "forecast.json").exists()
        out = console.captured()
        assert "K01" in out or "预测" in out

    def test_unknown_method(self, populated_db: Path, tmp_path: Path) -> None:
        reports = tmp_path / "reports"
        console = cli_module.make_plain_console()
        exit_code = cli_module.cmd_forecast(
            populated_db,
            META_DIR,
            reports,
            console,
            method="bogus_method",
        )
        assert exit_code == 1
        out = console.captured()
        assert "失败" in out


class TestCmdShowTop:
    def test_empty_db(self, tmp_db: Path, tmp_path: Path) -> None:
        reports = tmp_path / "reports"
        console = cli_module.make_plain_console()
        exit_code = cli_module.cmd_show_top(tmp_db, META_DIR, reports, console, n=5)
        assert exit_code == 0
        out = console.captured()
        assert "无数据" in out

    def test_with_anomalies(self, populated_db: Path, tmp_path: Path) -> None:
        reports = tmp_path / "reports"
        # 先落库异常
        conn = db_module.get_connection(str(populated_db))
        try:
            from src.timeseries_anomaly import aggregate_and_persist

            aggregate_and_persist(conn, 2024, meta_dir=str(META_DIR), clear_first=True)
        finally:
            conn.close()

        console = cli_module.make_plain_console()
        exit_code = cli_module.cmd_show_top(
            populated_db, META_DIR, reports, console, n=5
        )
        assert exit_code == 0
        # 排行榜文件应已写入
        assert (reports / "top_inconsistencies.json").exists()


# ---------------------------------------------------------------------------
# 主入口 main_cli（CliRunner 端到端）
# ---------------------------------------------------------------------------


class TestMainCLI:
    """通过 click.testing.CliRunner 走完整 Click 路径。"""

    def test_help(self) -> None:
        runner = CliRunner()
        result = runner.invoke(cli_module.main_cli, ["--help"])
        assert result.exit_code == 0
        assert "公立医院国考报表自检工具" in result.output
        assert "run" in result.output
        assert "show-indicator" in result.output
        assert "meta-audit" in result.output
        assert "forecast" in result.output
        assert "show-top" in result.output

    def test_run_command_basic(self, populated_db: Path, tmp_path: Path) -> None:
        # 把 meta 软链到 tmp_path
        meta_link = tmp_path / "meta"
        if not meta_link.exists():
            try:
                meta_link.symlink_to(META_DIR, target_is_directory=True)
            except (OSError, NotImplementedError):
                meta_link = META_DIR  # fallback

        runner = CliRunner()
        result = runner.invoke(
            cli_module.main_cli,
            [
                "run",
                "--year", "2024",
                "--db", str(populated_db),
                "--meta-dir", str(meta_link),
                "--reports-dir", str(tmp_path / "reports"),
                "--no-meta-audit",
                "--no-forecast",
                "--no-markdown",
                "--plain",
            ],
            catch_exceptions=False,
        )
        assert result.exit_code == 0, f"output: {result.output}"
        assert "审计摘要" in result.output
        assert "异常" in result.output or "K05" in result.output

    def test_run_command_full(self, populated_db: Path, tmp_path: Path) -> None:
        meta_link = tmp_path / "meta"
        if not meta_link.exists():
            try:
                meta_link.symlink_to(META_DIR, target_is_directory=True)
            except (OSError, NotImplementedError):
                meta_link = META_DIR

        runner = CliRunner()
        result = runner.invoke(
            cli_module.main_cli,
            [
                "run",
                "--year", "2024",
                "--db", str(populated_db),
                "--meta-dir", str(meta_link),
                "--reports-dir", str(tmp_path / "reports"),
                "--plain",
            ],
            catch_exceptions=False,
        )
        assert result.exit_code == 0, f"output: {result.output}"
        # 全部产物应已生成
        assert (tmp_path / "reports" / "top_inconsistencies.json").exists()
        assert (tmp_path / "reports" / "meta_audit.json").exists()
        assert (tmp_path / "reports" / "forecast.json").exists()
        assert (tmp_path / "reports" / "national_perf_audit_2024.md").exists()

    def test_show_indicator_command(self, populated_db: Path, tmp_path: Path) -> None:
        meta_link = tmp_path / "meta"
        if not meta_link.exists():
            try:
                meta_link.symlink_to(META_DIR, target_is_directory=True)
            except (OSError, NotImplementedError):
                meta_link = META_DIR

        runner = CliRunner()
        result = runner.invoke(
            cli_module.main_cli,
            [
                "show-indicator", "K01",
                "--db", str(populated_db),
                "--meta-dir", str(meta_link),
                "--plain",
            ],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert "K01" in result.output
        assert "医务科" in result.output

    def test_show_indicator_unknown(self, populated_db: Path, tmp_path: Path) -> None:
        meta_link = tmp_path / "meta"
        if not meta_link.exists():
            try:
                meta_link.symlink_to(META_DIR, target_is_directory=True)
            except (OSError, NotImplementedError):
                meta_link = META_DIR

        runner = CliRunner()
        result = runner.invoke(
            cli_module.main_cli,
            [
                "show-indicator", "ZZZZ",
                "--db", str(populated_db),
                "--meta-dir", str(meta_link),
                "--plain",
            ],
        )
        assert result.exit_code == 1

    def test_meta_audit_command(self, populated_db: Path, tmp_path: Path) -> None:
        meta_link = tmp_path / "meta"
        if not meta_link.exists():
            try:
                meta_link.symlink_to(META_DIR, target_is_directory=True)
            except (OSError, NotImplementedError):
                meta_link = META_DIR

        runner = CliRunner()
        result = runner.invoke(
            cli_module.main_cli,
            [
                "meta-audit",
                "--db", str(populated_db),
                "--meta-dir", str(meta_link),
                "--reports-dir", str(tmp_path / "reports"),
                "--plain",
            ],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert "工具自检" in result.output

    def test_forecast_command(self, populated_db: Path, tmp_path: Path) -> None:
        meta_link = tmp_path / "meta"
        if not meta_link.exists():
            try:
                meta_link.symlink_to(META_DIR, target_is_directory=True)
            except (OSError, NotImplementedError):
                meta_link = META_DIR

        runner = CliRunner()
        result = runner.invoke(
            cli_module.main_cli,
            [
                "forecast",
                "--db", str(populated_db),
                "--meta-dir", str(meta_link),
                "--reports-dir", str(tmp_path / "reports"),
                "--method", "linear_regression",
                "--target-year", "2025",
                "--plain",
            ],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert "2025" in result.output or "K01" in result.output

    def test_show_top_command_empty(self, tmp_db: Path, tmp_path: Path) -> None:
        meta_link = tmp_path / "meta"
        if not meta_link.exists():
            try:
                meta_link.symlink_to(META_DIR, target_is_directory=True)
            except (OSError, NotImplementedError):
                meta_link = META_DIR

        runner = CliRunner()
        result = runner.invoke(
            cli_module.main_cli,
            [
                "show-top",
                "--db", str(tmp_db),
                "--meta-dir", str(meta_link),
                "--reports-dir", str(tmp_path / "reports"),
                "--plain",
            ],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert "无数据" in result.output

    def test_show_top_command_with_data(self, populated_db: Path, tmp_path: Path) -> None:
        meta_link = tmp_path / "meta"
        if not meta_link.exists():
            try:
                meta_link.symlink_to(META_DIR, target_is_directory=True)
            except (OSError, NotImplementedError):
                meta_link = META_DIR

        runner = CliRunner()
        result = runner.invoke(
            cli_module.main_cli,
            [
                "show-top",
                "--db", str(populated_db),
                "--meta-dir", str(meta_link),
                "--reports-dir", str(tmp_path / "reports"),
                "--n", "5",
                "--plain",
            ],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert "K05" in result.output or "无数据" in result.output

    def test_forecast_command_with_codes(self, populated_db: Path, tmp_path: Path) -> None:
        meta_link = tmp_path / "meta"
        if not meta_link.exists():
            try:
                meta_link.symlink_to(META_DIR, target_is_directory=True)
            except (OSError, NotImplementedError):
                meta_link = META_DIR

        runner = CliRunner()
        result = runner.invoke(
            cli_module.main_cli,
            [
                "forecast",
                "--db", str(populated_db),
                "--meta-dir", str(meta_link),
                "--reports-dir", str(tmp_path / "reports"),
                "--method", "linear_regression",
                "--codes", "K01",
                "--codes", "K05",
                "--plain",
            ],
            catch_exceptions=False,
        )
        assert result.exit_code == 0

    def test_run_with_minimal_flags(self, populated_db: Path, tmp_path: Path) -> None:
        # 仅指定 year 和 --db，其它走默认
        meta_link = tmp_path / "meta"
        if not meta_link.exists():
            try:
                meta_link.symlink_to(META_DIR, target_is_directory=True)
            except (OSError, NotImplementedError):
                meta_link = META_DIR

        # 把 db_path 指向 tmp_path/audit.db（默认相对当前目录）
        # 改为显式指定 --meta-dir 与 --reports-dir
        runner = CliRunner()
        with runner.isolated_filesystem(temp_dir=tmp_path):
            # isolated_filesystem 切到 tmp_path；但 db 与 meta 用绝对路径
            result = runner.invoke(
                cli_module.main_cli,
                [
                    "run",
                    "--year", "2024",
                    "--db", str(populated_db),
                    "--meta-dir", str(meta_link),
                    "--reports-dir", str(tmp_path / "reports"),
                    "--no-meta-audit",
                    "--no-forecast",
                    "--no-markdown",
                    "--plain",
                ],
                catch_exceptions=False,
            )
        assert result.exit_code == 0, f"output: {result.output}"


# ---------------------------------------------------------------------------
# 端到端冒烟
# ---------------------------------------------------------------------------


class TestEndToEnd:
    def test_full_pipeline_smoke(self, populated_db: Path, tmp_path: Path) -> None:
        """端到端冒烟：跑完整 run，验证 4 类产物齐全。"""
        meta_link = tmp_path / "meta"
        if not meta_link.exists():
            try:
                meta_link.symlink_to(META_DIR, target_is_directory=True)
            except (OSError, NotImplementedError):
                meta_link = META_DIR

        reports = tmp_path / "reports"
        console = cli_module.make_plain_console()
        exit_code = cli_module.cmd_run(
            2024,
            populated_db,
            meta_link,
            reports,
            console,
            include_meta_audit=True,
            include_forecast=True,
            forecast_method="linear_regression",
            write_markdown=True,
        )
        assert exit_code == 0
        # 全部 4 个产物应已生成
        assert (reports / "top_inconsistencies.json").exists()
        assert (reports / "meta_audit.json").exists()
        assert (reports / "forecast.json").exists()
        assert (reports / "national_perf_audit_2024.md").exists()
        # Markdown 内容应含至少 1 条异常
        md_text = (reports / "national_perf_audit_2024.md").read_text(encoding="utf-8")
        assert "K05" in md_text or "K01" in md_text
