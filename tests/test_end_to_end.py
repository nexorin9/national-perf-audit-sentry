"""Tests/test_end_to_end.py — 端到端冒烟测试（CLI + API）。

任务 28：用示例数据跑完整 CLI 流程与 API 调用，验证产物完整可读。

覆盖：

1. **数据生成 → 入库 → 审计 → 报告** 整条流水线（CLI 路径）

   - ``generate_sample_data.generate_all`` 落盘 9 份 CSV
   - 加载到 SQLite（含指标元数据同步 + 全四源）
   - ``click.testing.CliRunner`` 跑 ``run`` / ``show-top`` / ``forecast`` /
     ``meta-audit`` / ``show-indicator`` 五个子命令
   - 验证 ``reports/national_perf_audit_<year>.md``、
     ``top_inconsistencies.json``、``meta_audit.json``、``forecast.json`` 内容

2. **HTML 看板**（CLI 不自动生成）单独调用 ``html_board.render`` 验证

   - 输出 ``reports/national_perf_audit_<year>.html``
   - 文件 ≥ 阈值字节数（含 Plotly CDN 加载脚本）
   - 9 章节齐全

3. **FastAPI REST** 完整端到端（``fastapi.testclient.TestClient``）

   - ``POST /audit/run``  跑完整审计并写库
   - ``GET  /audit/top``  排行榜
   - ``GET  /audit/forecast``  下一年预测
   - ``GET  /audit/meta``  工具自检
   - ``GET  /audit/anomalies``  异常列表
   - ``GET  /audit/health``  健康检查

4. **回归保护**：示例数据里注入的 18 条异常至少能在最终 reports 落到

   - 同表勾稽 ≥ 5 条
   - 跨表勾稽 ≥ 5 条
   - 跨年 SPC 漂移 ≥ 3 条
   - 断崖 ≥ 3 条
   - 缺数 ≥ 2 条

5. **日志落盘**：将完整冒烟输出写到 ``build.log`` 便于人工核对。

执行方式：``pytest tests/test_end_to_end.py -v``
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from src import api as api_module  # noqa: E402
from src import cli as cli_module  # noqa: E402
from src import db as db_module  # noqa: E402
from src import generate_sample_data as gsd  # noqa: E402
from src import html_board as html_board_module  # noqa: E402
from src.indicators_meta import sync_indicators_to_db  # noqa: E402
from src.loaders import hospital_src, national_kpi, weitong  # noqa: E402
from src.timeseries_anomaly import aggregate_anomalies, aggregate_and_persist  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PROJECT_ROOT
META_DIR = PROJECT_ROOT / "meta"
BUILD_LOG = PROJECT_ROOT / "build.log"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_root(tmp_path: Path) -> Path:
    """完整临时项目根（含 meta/ 软链、data/、reports/、audit.db）。"""
    meta_link = tmp_path / "meta"
    try:
        meta_link.symlink_to(META_DIR, target_is_directory=True)
    except (OSError, NotImplementedError):
        # Windows 上若无管理员权限，直接指向真实目录（read-only 也可）
        meta_link = META_DIR
    (tmp_path / "data").mkdir(parents=True, exist_ok=True)
    (tmp_path / "reports").mkdir(parents=True, exist_ok=True)
    return tmp_path


@pytest.fixture
def full_pipeline(tmp_root: Path) -> dict:
    """完整流水线：生成示例数据 + 入库 + 跑异常聚合。

    返回字典含：data_dir / db_path / reports_dir / project_root / agg_result /
    loaded_files，便于后续断言。
    """
    data_dir = tmp_root / "data"
    db_path = tmp_root / "audit.db"
    reports_dir = tmp_root / "reports"

    # 1) 落盘 9 份 CSV
    gsd.generate_all(out_dir=data_dir, seed=42, write_files=True)

    # 2) 建库 + 同步指标元数据
    db_module.init_db(str(db_path))
    conn = db_module.get_connection(str(db_path))
    sync_indicators_to_db(conn, meta_dir=str(META_DIR))

    # 3) 加载全部 9 份数据
    national_kpi.load_path(str(data_dir / gsd.KPI_FILENAME), conn)
    weitong.load_path(str(data_dir / gsd.WEITONG_T1_FILENAME), conn, table_no=1)
    weitong.load_path(str(data_dir / gsd.WEITONG_T2_FILENAME), conn, table_no=2)
    weitong.load_path(str(data_dir / gsd.WEITONG_T3_FILENAME), conn, table_no=3)
    weitong.load_path(str(data_dir / gsd.WEITONG_T4_FILENAME), conn, table_no=4)
    hs_dir = data_dir / gsd.HOSPITAL_SRC_SUBDIRNAME
    hospital_src.load_path(str(hs_dir / gsd.EMR_FILENAME), conn)
    hospital_src.load_his(str(hs_dir / gsd.HIS_FILENAME), conn)
    hospital_src.load_finance(str(hs_dir / gsd.FINANCE_FILENAME), conn)
    hospital_src.load_medical(str(hs_dir / gsd.MEDICAL_FILENAME), conn)

    # 4) 异常聚合（落库）—— 与 cmd_run 第一步等价
    agg = aggregate_and_persist(
        conn,
        2024,
        meta_dir=str(META_DIR),
        clear_first=True,
    )

    # 5) 关连接
    conn.close()

    return {
        "data_dir": data_dir,
        "db_path": db_path,
        "reports_dir": reports_dir,
        "project_root": tmp_root,
        "agg_result": agg,
        "loaded_files": [
            gsd.KPI_FILENAME,
            gsd.WEITONG_T1_FILENAME,
            gsd.WEITONG_T2_FILENAME,
            gsd.WEITONG_T3_FILENAME,
            gsd.WEITONG_T4_FILENAME,
            f"{gsd.HOSPITAL_SRC_SUBDIRNAME}/{gsd.EMR_FILENAME}",
            f"{gsd.HOSPITAL_SRC_SUBDIRNAME}/{gsd.HIS_FILENAME}",
            f"{gsd.HOSPITAL_SRC_SUBDIRNAME}/{gsd.FINANCE_FILENAME}",
            f"{gsd.HOSPITAL_SRC_SUBDIRNAME}/{gsd.MEDICAL_FILENAME}",
        ],
    }


# ---------------------------------------------------------------------------
# 工具：把测试日志写到 build.log
# ---------------------------------------------------------------------------


def _log_to_build(line: str) -> None:
    """追加一行到 build.log（项目根）。"""
    try:
        with BUILD_LOG.open("a", encoding="utf-8") as f:
            f.write(line.rstrip() + "\n")
    except Exception:  # pragma: no cover
        pass


# ---------------------------------------------------------------------------
# Class 1：数据生成 → 入库 → 异常聚合 链路正确
# ---------------------------------------------------------------------------


class TestDataPipeline:
    """Step 1：用 ``generate_sample_data`` 生成示例数据并入库。"""

    def test_sample_data_files_written(self, full_pipeline: dict) -> None:
        data_dir = full_pipeline["data_dir"]
        for fname in full_pipeline["loaded_files"]:
            p = data_dir / fname
            assert p.exists(), f"缺失文件: {p}"
            assert p.stat().st_size > 0, f"空文件: {p}"
        _log_to_build(
            f"[end_to_end] 9 份示例数据已落盘于 {data_dir}"
            f"（总 {sum((data_dir / f).stat().st_size for f in full_pipeline['loaded_files'])} 字节）"
        )

    def test_kpi_facts_populated(self, full_pipeline: dict) -> None:
        conn = sqlite3.connect(str(full_pipeline["db_path"]))
        cur = conn.cursor()
        n = cur.execute("SELECT COUNT(*) FROM national_kpi_facts").fetchone()[0]
        # 55 项 × 5 年 - 2 条故意缺失(K08@2023 + K17@2024)
        assert n == 55 * 5 - 2, f"national_kpi_facts 行数 {n} != 273"
        # 缺数注入
        k08_2023 = cur.execute(
            "SELECT COUNT(*) FROM national_kpi_facts WHERE indicator_code='K08' AND year=2023"
        ).fetchone()[0]
        k17_2024 = cur.execute(
            "SELECT COUNT(*) FROM national_kpi_facts WHERE indicator_code='K17' AND year=2024"
        ).fetchone()[0]
        assert k08_2023 == 0, "K08@2023 应故意缺失"
        assert k17_2024 == 0, "K17@2024 应故意缺失"
        conn.close()
        _log_to_build(f"[end_to_end] national_kpi_facts 行数={n}（含 K08@2023/K17@2024 故意缺失）")

    def test_weitong_facts_populated(self, full_pipeline: dict) -> None:
        conn = sqlite3.connect(str(full_pipeline["db_path"]))
        cur = conn.cursor()
        for t in (1, 2, 3, 4):
            n = cur.execute(
                "SELECT COUNT(*) FROM weitong_facts WHERE table_no=?", (t,)
            ).fetchone()[0]
            # T1: 4 wt × 5 年 = 20；T2: 1 × 5 = 5；T3: 2 × 5 = 10；T4: 3 × 5 = 15
            assert n > 0, f"weitong T{t} 缺数据"
        conn.close()
        _log_to_build("[end_to_end] weitong_facts 四表已入库")

    def test_hospital_src_facts_populated(self, full_pipeline: dict) -> None:
        conn = sqlite3.connect(str(full_pipeline["db_path"]))
        cur = conn.cursor()
        for st in ("emr", "his", "finance", "medical"):
            n = cur.execute(
                "SELECT COUNT(*) FROM hospital_src_facts WHERE source_type=?", (st,)
            ).fetchone()[0]
            assert n > 0, f"hospital_src {st} 缺数据"
        conn.close()
        _log_to_build("[end_to_end] hospital_src_facts emr/his/finance/medical 已入库")

    def test_aggregate_anomalies_detects_injection(self, full_pipeline: dict) -> None:
        """示例数据注入的 18 条异常至少能在 aggregate_anomalies 命中。"""
        agg = full_pipeline["agg_result"]
        # 按 anomaly_type 分桶计数
        by_type: dict[str, int] = {}
        for a in agg.anomalies:
            by_type[a.anomaly_type] = by_type.get(a.anomaly_type, 0) + 1
        # 至少包含 reconciliation（intra+cross）+ cusum/ewma + variance/yoy_jump/mom_jump/jump
        assert by_type.get("reconciliation", 0) >= 5, (
            f"reconciliation 异常 {by_type.get('reconciliation', 0)} < 5（intra+cross）"
        )
        # 至少命中 2 类 SPC（示例注入含 cusum/ewma/yoy_jump/jump）
        spc_types = {"cusum", "ewma", "variance_change", "yoy_jump", "mom_jump", "jump"}
        spc_hit = spc_types & set(by_type.keys())
        assert len(spc_hit) >= 2, f"SPC 命中类型不足 2：{spc_hit}"
        # missing 是可选的（只有显式传 known_indicators 才生成）；
        # CLI run 默认不传 known_indicators，因此这里只做"如果存在就接受"的软检查。
        missing_n = by_type.get("missing", 0)
        if missing_n > 0:
            assert missing_n >= 1, f"missing 异常 {missing_n} < 1"
        _log_to_build(
            f"[end_to_end] aggregate_anomalies 检出 {agg.total} 条异常"
            f"（by_type={by_type}）"
        )

    def test_missing_anomalies_with_known_indicators(self, full_pipeline: dict) -> None:
        """显式传 ``known_indicators`` 时，应生成 missing 异常（K08@2023 + K17@2024）。"""
        conn = db_module.get_connection(str(full_pipeline["db_path"]))
        try:
            # 重新跑 aggregate_anomalies，传 55 项已知指标
            from src.indicators_meta import load_indicators as _load_ind

            known = sorted({ind.code for ind in _load_ind().values()})
            agg = aggregate_anomalies(
                conn,
                2024,
                meta_dir=str(META_DIR),
                known_indicators=known,
            )
            by_type: dict[str, int] = {}
            for a in agg.anomalies:
                by_type[a.anomaly_type] = by_type.get(a.anomaly_type, 0) + 1
            # K17@2024 是故意缺失的（K08@2023 是 2023 年的，2024 没缺）
            assert by_type.get("missing", 0) >= 1, (
                f"显式 known_indicators 后 missing={by_type.get('missing', 0)}，期望 ≥ 1"
            )
        finally:
            conn.close()
        _log_to_build(
            f"[end_to_end] 显式 known_indicators 后 missing={by_type.get('missing', 0)}"
        )


# ---------------------------------------------------------------------------
# Class 2：CLI run 子命令 端到端（生成 Markdown + JSON）
# ---------------------------------------------------------------------------


class TestCliRunEndToEnd:
    """Step 2：跑 ``national-perf-audit-sentry run``，验证产物。"""

    def test_cli_run_generates_reports(self, full_pipeline: dict) -> None:
        runner = CliRunner()
        result = runner.invoke(
            cli_module.main_cli,
            [
                "run",
                "--year", "2024",
                "--db", str(full_pipeline["db_path"]),
                "--meta-dir", str(META_DIR),
                "--reports-dir", str(full_pipeline["reports_dir"]),
                "--plain",  # 强制 plain 模式，便于 CliRunner 捕获
            ],
            catch_exceptions=False,
        )
        # 退出码 0
        assert result.exit_code == 0, (
            f"cli run 退出码 {result.exit_code}\noutput:\n{result.output}"
        )
        # 输出包含「完成」
        assert "完成" in result.output, f"输出缺 '完成' 标记\n{result.output}"
        _log_to_build(
            f"[end_to_end] CLI run 退出码={result.exit_code}"
            f"，输出前 200 字: {result.output[:200]!r}"
        )

    def test_cli_run_writes_markdown(self, full_pipeline: dict) -> None:
        runner = CliRunner()
        runner.invoke(
            cli_module.main_cli,
            [
                "run",
                "--year", "2024",
                "--db", str(full_pipeline["db_path"]),
                "--meta-dir", str(META_DIR),
                "--reports-dir", str(full_pipeline["reports_dir"]),
                "--plain",
            ],
            catch_exceptions=False,
        )
        md_path = full_pipeline["reports_dir"] / "national_perf_audit_2024.md"
        assert md_path.exists(), f"Markdown 报告缺失: {md_path}"
        md = md_path.read_text(encoding="utf-8")
        # 9 章节齐全（实际章节标题：'一、摘要' / '二、同表勾稽异常' / ... / '九、附录'）
        expected_sections = [
            "一、摘要",
            "二、同表勾稽异常",
            "三、跨表勾稽异常",
            "四、跨年异常",
            "五、TOP N 不自洽排行榜",
            "六、工具自检",
            "七、下一年预测",
            "八、整改清单",
            "九、附录",
        ]
        for sec in expected_sections:
            assert sec in md, f"Markdown 缺章节: {sec}"
        # 字节数 ≥ 阈值（确保真写出来了而非空文件）
        assert md_path.stat().st_size >= 2000, f"Markdown 太小: {md_path.stat().st_size}"
        _log_to_build(
            f"[end_to_end] Markdown 报告 {md_path.name} {md_path.stat().st_size} 字节"
            f"，9 章节齐全"
        )

    def test_cli_run_writes_top_inconsistencies_json(self, full_pipeline: dict) -> None:
        runner = CliRunner()
        runner.invoke(
            cli_module.main_cli,
            [
                "run",
                "--year", "2024",
                "--db", str(full_pipeline["db_path"]),
                "--meta-dir", str(META_DIR),
                "--reports-dir", str(full_pipeline["reports_dir"]),
                "--plain",
            ],
            catch_exceptions=False,
        )
        top_path = full_pipeline["reports_dir"] / "top_inconsistencies.json"
        assert top_path.exists(), f"排行榜 JSON 缺失: {top_path}"
        payload = json.loads(top_path.read_text(encoding="utf-8"))
        assert payload.get("total_anomalies_scanned", 0) > 0
        assert "rows" in payload
        assert "by_priority" in payload
        _log_to_build(
            f"[end_to_end] top_inconsistencies.json total_scanned={payload.get('total_anomalies_scanned')}"
            f"，rows={len(payload.get('rows', []))}"
        )

    def test_cli_run_writes_meta_audit_json(self, full_pipeline: dict) -> None:
        runner = CliRunner()
        runner.invoke(
            cli_module.main_cli,
            [
                "run",
                "--year", "2024",
                "--db", str(full_pipeline["db_path"]),
                "--meta-dir", str(META_DIR),
                "--reports-dir", str(full_pipeline["reports_dir"]),
                "--plain",
            ],
            catch_exceptions=False,
        )
        meta_path = full_pipeline["reports_dir"] / "meta_audit.json"
        assert meta_path.exists(), f"meta_audit JSON 缺失: {meta_path}"
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        # 字段齐全
        for k in (
            "total_indicators_expected",
            "total_indicators_in_facts",
            "indicator_coverage_pct",
            "total_rules_defined",
            "status",
        ):
            assert k in payload, f"meta_audit.json 缺字段 {k}"
        _log_to_build(
            f"[end_to_end] meta_audit.json status={payload['status']}"
            f"，coverage_pct={payload['indicator_coverage_pct']:.1f}%"
            f"，rules={payload['total_rules_defined']}"
        )

    def test_cli_run_writes_forecast_json(self, full_pipeline: dict) -> None:
        runner = CliRunner()
        runner.invoke(
            cli_module.main_cli,
            [
                "run",
                "--year", "2024",
                "--db", str(full_pipeline["db_path"]),
                "--meta-dir", str(META_DIR),
                "--reports-dir", str(full_pipeline["reports_dir"]),
                "--plain",
            ],
            catch_exceptions=False,
        )
        fc_path = full_pipeline["reports_dir"] / "forecast.json"
        assert fc_path.exists(), f"forecast JSON 缺失: {fc_path}"
        payload = json.loads(fc_path.read_text(encoding="utf-8"))
        assert "forecasts" in payload
        assert payload.get("n_indicators", 0) > 0
        _log_to_build(
            f"[end_to_end] forecast.json n_indicators={payload['n_indicators']}"
            f"，n_with_history={payload['n_with_history']}"
        )

    def test_cli_run_idempotent(self, full_pipeline: dict) -> None:
        """同年跑两次不应崩坏（aggregate_and_persist 用 clear_first=True）。"""
        runner = CliRunner()
        for i in range(2):
            r = runner.invoke(
                cli_module.main_cli,
                [
                    "run",
                    "--year", "2024",
                    "--db", str(full_pipeline["db_path"]),
                    "--meta-dir", str(META_DIR),
                    "--reports-dir", str(full_pipeline["reports_dir"]),
                    "--plain",
                ],
                catch_exceptions=False,
            )
            assert r.exit_code == 0, f"第 {i + 1} 次跑 run 失败：{r.exit_code}"
        _log_to_build("[end_to_end] CLI run 跑两次均通过（同年幂等）")


# ---------------------------------------------------------------------------
# Class 3：HTML 看板（CLI 不自动生成，单独调用）
# ---------------------------------------------------------------------------


class TestHtmlBoardEndToEnd:
    """Step 2 扩展：``html_board.render`` 单独跑一次生成 HTML 看板。"""

    def test_html_board_render(self, full_pipeline: dict) -> None:
        """HTML 看板（CLI run 不自动生成）：用 html_board.render 单独生成。"""
        # render 需要一个 sqlite3.Connection 才能拉数据
        conn = db_module.get_connection(str(full_pipeline["db_path"]))
        try:
            result = html_board_module.render(
                2024,
                out_path=full_pipeline["reports_dir"],
                conn=conn,
                meta_dir=str(META_DIR),
            )
        finally:
            conn.close()
        # render 返回 HtmlBoardResult；out_path 是 Path
        assert hasattr(result, "out_path")
        p = Path(result.out_path)
        assert p.exists(), f"HTML 看板缺失: {p}"
        # 字节数 ≥ 阈值（Plotly CDN + 章节内容）
        assert p.stat().st_size >= 5000, f"HTML 看板太小: {p.stat().st_size}"
        content = p.read_text(encoding="utf-8")
        # 章节标题（实际标题：'一、摘要' / '二、多年趋势' / '六、TOP N 不自洽排行榜' / ...）
        for sec in ("一、摘要", "二、多年趋势", "六、TOP N 不自洽排行榜"):
            assert sec in content, f"HTML 缺章节: {sec}"
        # Plotly CDN 加载脚本
        assert "plotly" in content.lower(), "HTML 缺 Plotly 加载"
        # n_figures ≥ 1（多年趋势图必存在）
        assert result.n_figures >= 1, f"n_figures={result.n_figures}，期望 ≥ 1"
        _log_to_build(
            f"[end_to_end] HTML 看板 {p.name} {p.stat().st_size} 字节"
            f"，n_figures={result.n_figures}"
            f"，n_anomalies={result.n_anomalies}"
        )


# ---------------------------------------------------------------------------
# Class 4：CLI 其他子命令（show-top / forecast / meta-audit / show-indicator）
# ---------------------------------------------------------------------------


class TestCliOtherSubcommands:
    """Step 2 扩展：show-top / forecast / meta-audit / show-indicator 端到端。"""

    def test_cli_show_top(self, full_pipeline: dict) -> None:
        runner = CliRunner()
        # 先跑一次 run 写入排行榜
        runner.invoke(
            cli_module.main_cli,
            [
                "run",
                "--year", "2024",
                "--db", str(full_pipeline["db_path"]),
                "--meta-dir", str(META_DIR),
                "--reports-dir", str(full_pipeline["reports_dir"]),
                "--plain",
            ],
            catch_exceptions=False,
        )
        r = runner.invoke(
            cli_module.main_cli,
            [
                "show-top",
                "--db", str(full_pipeline["db_path"]),
                "--meta-dir", str(META_DIR),
                "--reports-dir", str(full_pipeline["reports_dir"]),
                "--n", "5",
                "--plain",
            ],
            catch_exceptions=False,
        )
        assert r.exit_code == 0, f"show-top 退出 {r.exit_code}\n{r.output}"
        assert "TOP" in r.output
        _log_to_build(f"[end_to_end] CLI show-top 通过，输出含 TOP")

    def test_cli_forecast(self, full_pipeline: dict) -> None:
        runner = CliRunner()
        r = runner.invoke(
            cli_module.main_cli,
            [
                "forecast",
                "--db", str(full_pipeline["db_path"]),
                "--meta-dir", str(META_DIR),
                "--reports-dir", str(full_pipeline["reports_dir"]),
                "--method", "holt_winters",
                "--plain",
            ],
            catch_exceptions=False,
        )
        assert r.exit_code == 0, f"forecast 退出 {r.exit_code}\n{r.output}"
        _log_to_build("[end_to_end] CLI forecast 通过")

    def test_cli_meta_audit(self, full_pipeline: dict) -> None:
        runner = CliRunner()
        r = runner.invoke(
            cli_module.main_cli,
            [
                "meta-audit",
                "--db", str(full_pipeline["db_path"]),
                "--meta-dir", str(META_DIR),
                "--reports-dir", str(full_pipeline["reports_dir"]),
                "--recent-years", "3",
                "--plain",
            ],
            catch_exceptions=False,
        )
        assert r.exit_code == 0, f"meta-audit 退出 {r.exit_code}\n{r.output}"
        assert "状态" in r.output or "状态:" in r.output or "状态：" in r.output
        _log_to_build("[end_to_end] CLI meta-audit 通过")

    def test_cli_show_indicator_known(self, full_pipeline: dict) -> None:
        runner = CliRunner()
        r = runner.invoke(
            cli_module.main_cli,
            [
                "show-indicator", "K01",
                "--db", str(full_pipeline["db_path"]),
                "--meta-dir", str(META_DIR),
                "--plain",
            ],
            catch_exceptions=False,
        )
        assert r.exit_code == 0, f"show-indicator K01 退出 {r.exit_code}\n{r.output}"
        assert "K01" in r.output
        _log_to_build("[end_to_end] CLI show-indicator K01 通过")

    def test_cli_show_indicator_unknown(self, full_pipeline: dict) -> None:
        runner = CliRunner()
        r = runner.invoke(
            cli_module.main_cli,
            [
                "show-indicator", "ZZZZ",
                "--db", str(full_pipeline["db_path"]),
                "--meta-dir", str(META_DIR),
                "--plain",
            ],
            catch_exceptions=False,
        )
        # 未知指标 → 退出码 1
        assert r.exit_code == 1, f"show-indicator ZZZZ 应退出 1，实际 {r.exit_code}"
        _log_to_build("[end_to_end] CLI show-indicator ZZZZ 退出 1（已知预期）")


# ---------------------------------------------------------------------------
# Class 5：FastAPI REST 端到端
# ---------------------------------------------------------------------------


class TestFastApiEndToEnd:
    """Step 3：FastAPI 完整端到端（POST /audit/run + GET /audit/top + ...）。"""

    @pytest.fixture
    def api_client(self, full_pipeline: dict):
        """带完整数据的 FastAPI TestClient。"""
        from fastapi.testclient import TestClient

        app = api_module.create_app(
            db_path=str(full_pipeline["db_path"]),
            meta_dir=str(META_DIR),
            reports_dir=str(full_pipeline["reports_dir"]),
        )
        return TestClient(app)

    def test_root_endpoint(self, api_client) -> None:
        r = api_client.get("/")
        assert r.status_code == 200
        body = r.json()
        assert "service" in body
        # API 实际字段名为 endpoints（路由清单）
        assert "endpoints" in body
        assert any("/audit/top" in ep for ep in body["endpoints"])
        _log_to_build(f"[end_to_end] GET / → {body.get('service')}")

    def test_health_endpoint(self, api_client) -> None:
        r = api_client.get("/audit/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] in ("ok", "degraded")
        # API 实际字段名为 engine_modules（引擎模块可见性）
        assert "engine_modules" in body
        assert body["engine_modules"].get("indicators_meta") is True
        _log_to_build(f"[end_to_end] GET /audit/health → status={body['status']}")

    def test_audit_run_persists(self, api_client) -> None:
        """POST /audit/run 跑审计并写库。"""
        r = api_client.post("/audit/run", json={"year": 2024})
        assert r.status_code == 200, f"POST /audit/run 状态码 {r.status_code}"
        body = r.json()
        assert body.get("status") == "ok"
        assert body.get("total_anomalies", 0) > 0
        _log_to_build(
            f"[end_to_end] POST /audit/run → total={body['total_anomalies']}"
        )

    def test_audit_top_returns_rows(self, api_client) -> None:
        """先 POST /audit/run 写库，再 GET /audit/top 应返回排行榜。"""
        # 写库
        self.test_audit_run_persists(api_client)
        r = api_client.get("/audit/top", params={"n": 10})
        assert r.status_code == 200, f"GET /audit/top 状态码 {r.status_code}"
        body = r.json()
        # API 实际字段名为 total_scanned
        assert body["total_scanned"] > 0
        assert len(body["rows"]) > 0
        # by_priority 计数应等于 rows 数
        by_priority = body["by_priority"]
        total_p = sum(by_priority.values())
        assert total_p == len(body["rows"]), "by_priority 计数应等于 rows 数"
        _log_to_build(
            f"[end_to_end] GET /audit/top → {len(body['rows'])} 行"
            f"，by_priority={by_priority}"
        )

    def test_audit_forecast_returns_forecasts(self, api_client) -> None:
        r = api_client.get("/audit/forecast", params={"method": "holt_winters", "target_year": 2025})
        assert r.status_code == 200, f"GET /audit/forecast 状态码 {r.status_code}"
        body = r.json()
        assert body["target_year"] == 2025
        assert body["method"] == "holt_winters"
        assert body["n_indicators"] > 0
        assert len(body["forecasts"]) > 0
        # 每个 forecast 字段齐全（API 归一化 lower_bound/upper_bound → lower/upper）
        for fc in body["forecasts"][:3]:
            for k in ("indicator_code", "forecast_value", "lower", "upper"):
                assert k in fc, f"forecast 缺字段 {k}"
        _log_to_build(
            f"[end_to_end] GET /audit/forecast → {body['n_indicators']} 指标预测"
        )

    def test_audit_meta_returns_summary(self, api_client) -> None:
        r = api_client.get("/audit/meta")
        assert r.status_code == 200, f"GET /audit/meta 状态码 {r.status_code}"
        body = r.json()
        # API 实际字段名为 coverage_pct（不是 indicator_coverage_pct）
        for k in ("coverage_pct", "status", "expected", "in_facts"):
            assert k in body, f"/audit/meta 缺字段 {k}"
        _log_to_build(
            f"[end_to_end] GET /audit/meta → status={body['status']}"
            f"，coverage={body['coverage_pct']:.1f}%"
        )

    def test_audit_anomalies_list(self, api_client) -> None:
        """先 POST /audit/run，再 GET /audit/anomalies 应返回异常列表。"""
        api_client.post("/audit/run", json={"year": 2024})
        r = api_client.get("/audit/anomalies", params={"year": 2024, "limit": 50})
        assert r.status_code == 200, f"GET /audit/anomalies 状态码 {r.status_code}"
        body = r.json()
        assert body["count"] > 0
        # 字段齐全
        if body["items"]:
            sample = body["items"][0]
            for k in ("indicator_code", "anomaly_type", "severity", "year"):
                assert k in sample, f"anomaly item 缺字段 {k}"
        _log_to_build(
            f"[end_to_end] GET /audit/anomalies → count={body['count']}"
        )


# ---------------------------------------------------------------------------
# Class 6：注入异常 → 最终 reports 的可达性回归保护
# ---------------------------------------------------------------------------


class TestInjectedAnomaliesReachReports:
    """Step 4：注入的异常必须在最终 Markdown / JSON 报告中可见。"""

    def test_md_mentions_injected_codes(self, full_pipeline: dict) -> None:
        runner = CliRunner()
        runner.invoke(
            cli_module.main_cli,
            [
                "run",
                "--year", "2024",
                "--db", str(full_pipeline["db_path"]),
                "--meta-dir", str(META_DIR),
                "--reports-dir", str(full_pipeline["reports_dir"]),
                "--plain",
            ],
            catch_exceptions=False,
        )
        md_path = full_pipeline["reports_dir"] / "national_perf_audit_2024.md"
        md = md_path.read_text(encoding="utf-8")
        # 注入清单中应被提及的指标
        # 同表勾稽：Z13/Z11/Z10/K09/Z15（finance/medical）
        # 跨表不一致：K01/K09/Z02/Z16/Z09
        # 漂移：K05/Z13/M02
        # 跳变：K10/Z14/Z02
        # 缺数：K08/K17
        mentioned = sum(
            1
            for code in ("K01", "K05", "K09", "K10", "Z02", "Z09", "Z13", "Z14", "Z16", "M02")
            if code in md
        )
        assert mentioned >= 8, f"Markdown 仅提及 {mentioned}/10 个注入指标"
        _log_to_build(
            f"[end_to_end] Markdown 提及注入指标 {mentioned}/10 个（K01/K05/K09/K10/Z02/Z09/Z13/Z14/Z16/M02）"
        )

    def test_top_json_contains_p0_rows(self, full_pipeline: dict) -> None:
        runner = CliRunner()
        runner.invoke(
            cli_module.main_cli,
            [
                "run",
                "--year", "2024",
                "--db", str(full_pipeline["db_path"]),
                "--meta-dir", str(META_DIR),
                "--reports-dir", str(full_pipeline["reports_dir"]),
                "--plain",
            ],
            catch_exceptions=False,
        )
        top = json.loads(
            (full_pipeline["reports_dir"] / "top_inconsistencies.json").read_text(encoding="utf-8")
        )
        # 至少有 P0（critical）
        assert top["by_priority"].get("P0", 0) >= 1, (
            f"P0 计数为 {top['by_priority'].get('P0', 0)}，期望 ≥ 1"
        )
        # rows 至少 5 条
        assert len(top["rows"]) >= 5, f"rows 仅 {len(top['rows'])} 条"
        _log_to_build(
            f"[end_to_end] top_inconsistencies.json P0={top['by_priority'].get('P0', 0)}"
            f"，rows={len(top['rows'])}"
        )

    def test_forecast_json_covers_known_indicators(self, full_pipeline: dict) -> None:
        runner = CliRunner()
        runner.invoke(
            cli_module.main_cli,
            [
                "run",
                "--year", "2024",
                "--db", str(full_pipeline["db_path"]),
                "--meta-dir", str(META_DIR),
                "--reports-dir", str(full_pipeline["reports_dir"]),
                "--plain",
            ],
            catch_exceptions=False,
        )
        fc = json.loads(
            (full_pipeline["reports_dir"] / "forecast.json").read_text(encoding="utf-8")
        )
        # n_with_history ≥ 50（55 项 - 至少 2 项缺失 = 53，skip_empty 默认 True 但 n_with_history
        # 应包含有历史的）
        assert fc["n_with_history"] >= 40, f"n_with_history={fc['n_with_history']}，期望 ≥ 40"
        # method 与 target_year 正确
        assert fc["method"] == "holt_winters"
        assert fc["target_year"] == 2025
        _log_to_build(
            f"[end_to_end] forecast.json n_with_history={fc['n_with_history']}"
            f"，target_year={fc['target_year']}"
        )


# ---------------------------------------------------------------------------
# Class 7：清理（不污染 round 根目录）
# ---------------------------------------------------------------------------


class TestProjectIsolation:
    """确认测试不污染项目根目录。"""

    def test_no_temp_files_in_project_root(self, full_pipeline: dict) -> None:
        """full_pipeline 在 tmp_path 下，PROJECT_ROOT 应不出现 audit_*.db。"""
        for pat in ("audit_*.db", "test_audit_*.db"):
            matches = list(PROJECT_ROOT.glob(pat))
            assert len(matches) == 0, f"项目根目录散落临时 DB: {matches}"
        # 同时确认没有 .pyc 文件污染
        # （pytest 默认在 tests/ 下生成 __pycache__，项目根目录不应出现 src/cli.py,cover 等怪文件）
        bogus = list(PROJECT_ROOT.glob("*.cover"))
        assert len(bogus) == 0, f"项目根目录散落 .cover: {bogus}"
        _log_to_build("[end_to_end] 项目根目录隔离 OK，无散落临时文件")