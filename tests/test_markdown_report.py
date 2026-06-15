"""Task 22：Markdown 简报生成器（report）单元测试。

覆盖：
- 常量：DEFAULT_REPORT_DIRNAME / DEFAULT_REPORT_FILENAME / DEFAULT_TEMPLATE_FILENAME /
        DEFAULT_FIX_LIST_TOP_N / DEFAULT_FIX_LIST_MIN_COUNT
- 数据类：MarkdownBriefResult（fields）
- 工具：_normalize_anomalies / _split_anomalies_by_type / _band_for_severity /
        _safe_indicator_info / _anomaly_type_cn / _safe_int / _safe_float
- 章节构造：_build_summary_block / _build_reconciliation_section /
           _build_timeseries_section / _build_ranking_section /
           _build_meta_audit_section / _build_forecast_section /
           _build_fix_list / _build_appendix
- 上下文组装：_build_context（含 7-9 个章节全部就位 + 跳过）
- 渲染入口：render_markdown（返回字符串 / 模板缺失抛错）
- 主入口：build_markdown_report（写文件 / 章节齐备 / 含全部异常 / 含排行榜 /
            含整改清单 / 跳过 forecast / 跳过 meta_audit / conn=None / anomalies=None）
- 端到端：连通 timeseries_anomaly → ranking → meta_audit → forecast
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.db import DDL_STATEMENTS, apply_ddl  # noqa: E402
from src.report import (  # noqa: E402
    DEFAULT_FIX_LIST_MIN_COUNT,
    DEFAULT_FIX_LIST_TOP_N,
    DEFAULT_REPORT_DIRNAME,
    DEFAULT_REPORT_FILENAME,
    DEFAULT_TEMPLATE_FILENAME,
    MarkdownBriefResult,
    _anomaly_type_cn,
    _band_for_severity,
    _build_appendix,
    _build_context,
    _build_fix_list,
    _build_forecast_section,
    _build_meta_audit_section,
    _build_ranking_section,
    _build_reconciliation_section,
    _build_summary_block,
    _build_timeseries_section,
    _normalize_anomalies,
    _render_markdown,
    _reports_dir_default,
    _safe_indicator_info,
    _split_anomalies_by_type,
    _template_dir_default,
    _template_path_default,
    build_markdown_report,
    render_markdown,
)
from src.timeseries_anomaly import (  # noqa: E402
    ANOMALY_CUSUM,
    ANOMALY_EWMA,
    ANOMALY_JUMP,
    ANOMALY_MISSING,
    ANOMALY_MOM_JUMP,
    ANOMALY_RECONCILIATION,
    ANOMALY_VARIANCE_CHANGE,
    ANOMALY_YOY_JUMP,
    Anomaly,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def conn() -> sqlite3.Connection:
    """内存 SQLite + 完整 DDL。"""
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys = OFF")
    apply_ddl(c, DDL_STATEMENTS)
    return c


@pytest.fixture
def meta_dir() -> Path:
    """项目根的 meta/ 目录。"""
    return ROOT / "meta"


@pytest.fixture
def template_path() -> Path:
    """项目根的 templates/report.md.j2。"""
    p = ROOT / "templates" / "report.md.j2"
    if not p.exists():
        pytest.skip(f"模板不存在：{p}")
    return p


@pytest.fixture
def tmp_reports(tmp_path: Path) -> Path:
    return tmp_path / "reports"


def _make_anomaly_dict(
    *,
    year: int = 2024,
    indicator_code: str = "K01",
    anomaly_type: str = ANOMALY_RECONCILIATION,
    severity: float = 5.0,
    rule_id: str = "RULE-IT-001",
    attribution_text: str = "数据源不一致",
    evidence: dict | None = None,
) -> dict:
    return {
        "year": year,
        "indicator_code": indicator_code,
        "anomaly_type": anomaly_type,
        "severity": float(severity),
        "score_breakdown": {"base": 5.0},
        "evidence": evidence or {"rule_type": "intra_table", "left_value": 1.0, "right_value": 2.0},
        "attribution": ["source_inconsistency"],
        "attribution_text": attribution_text,
        "rule_id": rule_id,
        "detected_at": "2025-01-01T00:00:00+00:00",
    }


def _make_anomaly_obj(**kw) -> Anomaly:
    d = _make_anomaly_dict(**kw)
    return Anomaly(
        year=d["year"],
        indicator_code=d["indicator_code"],
        anomaly_type=d["anomaly_type"],
        severity=d["severity"],
        score_breakdown=d["score_breakdown"],
        evidence=d["evidence"],
        attribution=tuple(d["attribution"]),
        attribution_text=d["attribution_text"],
        rule_id=d["rule_id"],
        detected_at=d["detected_at"],
    )


def _sample_indicators_table(meta_dir: Path) -> dict:
    """读 indicators_meta，仅测试用。"""
    from src.indicators_meta import load_indicators

    return load_indicators(meta_dir)


# ---------------------------------------------------------------------------
# 1) 常量与数据类
# ---------------------------------------------------------------------------


def test_default_constants():
    assert DEFAULT_REPORT_DIRNAME == "reports"
    assert "{year}" in DEFAULT_REPORT_FILENAME
    assert DEFAULT_TEMPLATE_FILENAME == "report.md.j2"
    assert DEFAULT_FIX_LIST_TOP_N == 10
    assert DEFAULT_FIX_LIST_MIN_COUNT == 1


def test_markdown_brief_result_fields(tmp_path: Path):
    r = MarkdownBriefResult(
        year=2024,
        out_path=tmp_path / "r.md",
        generated_at="2025-01-01T00:00:00+00:00",
        total_anomalies=3,
        sections=("summary", "intra"),
    )
    assert r.year == 2024
    assert r.total_anomalies == 3
    assert "summary" in r.sections
    assert isinstance(r.out_path, Path)


def test_default_paths():
    rd = _reports_dir_default()
    assert rd.name == "reports"
    assert rd.parent == ROOT

    td = _template_dir_default()
    assert td.name == "templates"

    tp = _template_path_default()
    assert tp.name == "report.md.j2"
    assert tp == td / "report.md.j2"


def test_reports_dir_override(tmp_path: Path):
    out = _reports_dir_default(tmp_path)
    assert out == tmp_path


# ---------------------------------------------------------------------------
# 2) 工具
# ---------------------------------------------------------------------------


def test_anomaly_type_cn_known_and_unknown():
    assert _anomaly_type_cn(ANOMALY_RECONCILIATION) == "勾稽违规"
    assert _anomaly_type_cn(ANOMALY_CUSUM) == "CUSUM 漂移"
    # 未知名 passthrough
    assert _anomaly_type_cn("__unknown_type__") == "__unknown_type__"


def test_band_for_severity():
    assert _band_for_severity(0.0) == "low"
    assert _band_for_severity(2.99) == "low"
    assert _band_for_severity(3.0) == "medium"
    assert _band_for_severity(5.99) == "medium"
    assert _band_for_severity(6.0) == "high"
    assert _band_for_severity(7.99) == "high"
    assert _band_for_severity(8.0) == "critical"
    assert _band_for_severity(10.0) == "critical"


def test_normalize_anomalies_dict():
    items = [_make_anomaly_dict(indicator_code="K01"), _make_anomaly_dict(indicator_code="K02")]
    out = _normalize_anomalies(items)
    assert len(out) == 2
    assert all(isinstance(x, dict) for x in out)
    assert out[0]["indicator_code"] == "K01"


def test_normalize_anomalies_objects():
    items = [_make_anomaly_obj(indicator_code="K01"), _make_anomaly_obj(indicator_code="K02")]
    out = _normalize_anomalies(items)
    assert len(out) == 2
    assert out[0]["indicator_code"] == "K01"
    assert out[1]["indicator_code"] == "K02"


def test_normalize_anomalies_mixed():
    items = [_make_anomaly_dict(indicator_code="K01"), _make_anomaly_obj(indicator_code="K02")]
    out = _normalize_anomalies(items)
    assert len(out) == 2
    assert out[0]["indicator_code"] == "K01"
    assert out[1]["indicator_code"] == "K02"


def test_normalize_anomalies_none_or_empty():
    assert _normalize_anomalies(None) == []
    assert _normalize_anomalies([]) == []


def test_normalize_anomalies_invalid_skipped():
    items = [_make_anomaly_dict(indicator_code="K01"), "not a mapping", 42]
    out = _normalize_anomalies(items)
    # 异常类型不可映射的元素应被跳过
    assert len(out) == 1
    assert out[0]["indicator_code"] == "K01"


def test_split_anomalies_by_type():
    items = [
        _make_anomaly_dict(anomaly_type=ANOMALY_RECONCILIATION, indicator_code="K01"),
        _make_anomaly_dict(anomaly_type=ANOMALY_CUSUM, indicator_code="K05"),
        _make_anomaly_dict(anomaly_type=ANOMALY_RECONCILIATION, indicator_code="K02"),
        _make_anomaly_dict(anomaly_type="", indicator_code="K99"),
    ]
    bucket = _split_anomalies_by_type(items)
    assert ANOMALY_RECONCILIATION in bucket
    assert len(bucket[ANOMALY_RECONCILIATION]) == 2
    assert len(bucket[ANOMALY_CUSUM]) == 1
    assert "__unknown__" in bucket
    assert bucket["__unknown__"][0]["indicator_code"] == "K99"


def test_safe_indicator_info_known_unknown(meta_dir):
    table = _sample_indicators_table(meta_dir)
    info = _safe_indicator_info("K01", table)
    # 若 meta_dir 完整则 K01 应有名称
    assert isinstance(info, dict)
    assert {"name", "dimension_cn", "responsible_dept"} <= set(info.keys())


def test_safe_indicator_info_empty_code(meta_dir):
    table = _sample_indicators_table(meta_dir)
    info = _safe_indicator_info("", table)
    assert info == {"name": "", "dimension_cn": "", "responsible_dept": ""}


def test_safe_indicator_info_unknown_code(meta_dir):
    table = _sample_indicators_table(meta_dir)
    info = _safe_indicator_info("ZZZ_NOT_EXIST", table)
    assert info == {"name": "", "dimension_cn": "", "responsible_dept": ""}


def test_safe_indicator_info_empty_table():
    info = _safe_indicator_info("K01", {})
    assert info == {"name": "", "dimension_cn": "", "responsible_dept": ""}


# ---------------------------------------------------------------------------
# 3) 章节构造
# ---------------------------------------------------------------------------


def test_build_summary_block_basic():
    block = _build_summary_block(
        year=2024,
        anomalies=[_make_anomaly_dict()] * 3,
        by_type={ANOMALY_RECONCILIATION: 2, ANOMALY_CUSUM: 1},
        by_band={"low": 0, "medium": 2, "high": 1, "critical": 0},
        indicators_scanned=2,
        top_result=None,
        meta_audit_summary=None,
        forecast_notes=("no_history",),
        sections_present=("summary", "intra"),
    )
    assert block["year"] == 2024
    assert block["total_anomalies"] == 3
    assert block["indicators_scanned"] == 2
    assert block["meta_coverage_pct"] is None
    assert "no_history" in block["forecast_notes"]


def test_build_reconciliation_section_sorting():
    anomalies = [
        _make_anomaly_dict(indicator_code="K01", severity=5.0, rule_id="R1"),
        _make_anomaly_dict(indicator_code="K02", severity=9.0, rule_id="R2"),
        _make_anomaly_dict(indicator_code="K03", severity=2.0, rule_id="R3"),
    ]
    sec = _build_reconciliation_section(
        label="同表勾稽",
        anomalies=anomalies,
        table={},
    )
    assert sec["label"] == "同表勾稽"
    assert sec["count"] == 3
    assert sec["rows"][0]["severity"] == 9.0
    assert sec["rows"][0]["indicator_code"] == "K02"
    assert sec["rows"][-1]["severity"] == 2.0


def test_build_reconciliation_section_empty():
    sec = _build_reconciliation_section(label="空", anomalies=[], table={})
    assert sec["rows"] == []
    assert sec["count"] == 0


def test_build_timeseries_section_subgroups():
    anomalies = [
        _make_anomaly_dict(anomaly_type=ANOMALY_CUSUM, indicator_code="K05", severity=8.0),
        _make_anomaly_dict(anomaly_type=ANOMALY_EWMA, indicator_code="Z02", severity=5.0),
        _make_anomaly_dict(anomaly_type=ANOMALY_VARIANCE_CHANGE, indicator_code="Z13", severity=7.0),
        _make_anomaly_dict(anomaly_type=ANOMALY_YOY_JUMP, indicator_code="K07", severity=4.0),
        _make_anomaly_dict(anomaly_type=ANOMALY_MOM_JUMP, indicator_code="K10", severity=3.0),
        _make_anomaly_dict(anomaly_type=ANOMALY_JUMP, indicator_code="M01", severity=2.0),
        _make_anomaly_dict(anomaly_type=ANOMALY_MISSING, indicator_code="C01", severity=1.5),
    ]
    sec = _build_timeseries_section(anomalies=anomalies, table={})
    assert sec["count"] == 7
    types = [s["anomaly_type"] for s in sec["sub_sections"]]
    assert ANOMALY_CUSUM in types
    assert ANOMALY_EWMA in types
    assert ANOMALY_VARIANCE_CHANGE in types
    assert ANOMALY_YOY_JUMP in types
    assert ANOMALY_MOM_JUMP in types
    assert ANOMALY_JUMP in types
    assert ANOMALY_MISSING in types
    # 每个子节 count 等于 1
    for s in sec["sub_sections"]:
        assert s["count"] == 1


def test_build_timeseries_section_empty():
    sec = _build_timeseries_section(anomalies=[], table={})
    assert sec["sub_sections"] == []
    assert sec["count"] == 0


def test_build_ranking_section_none():
    sec = _build_ranking_section(None)
    assert sec["rows"] == []
    assert sec["total_scanned"] == 0


def test_build_ranking_section_with_rows():
    from src.ranking import InconsistencyRow, TopInconsistenciesResult

    row = InconsistencyRow(
        rank=1,
        indicator_code="K05",
        indicator_name="住院死亡率",
        dimension="quality",
        dimension_cn="医疗质量",
        responsible_dept="医务科",
        anomaly_type=ANOMALY_CUSUM,
        anomaly_type_cn="CUSUM 漂移",
        max_severity=9.0,
        sum_severity=9.0,
        count=1,
        fix_priority="P0",
        attribution_text="均值漂移",
        years=(2024,),
        rule_ids=("__none__",),
    )
    top = TopInconsistenciesResult(
        n=1,
        total_anomalies_scanned=10,
        rows=(row,),
        indicators_aggregated=1,
        by_priority={"P0": 1, "P1": 0, "P2": 0, "P3": 0},
    )
    sec = _build_ranking_section(top)
    assert sec["rows"][0]["indicator_code"] == "K05"
    assert sec["total_scanned"] == 10
    assert sec["by_priority"]["P0"] == 1


def test_build_meta_audit_section_present():
    summary = {
        "status": "ok",
        "indicator_coverage_pct": 87.3,
        "total_indicators_in_meta": 55,
        "total_indicators_in_facts": 48,
        "total_indicators_expected": 55,
        "rule_trigger_rate_pct": 35.5,
        "rules_triggered_recently": 7,
        "consistency_jaccard": 0.92,
        "consistency_status": "ok",
        "notes": ["覆盖率不足"],
    }
    sec = _build_meta_audit_section(summary)
    assert sec["present"] is True
    assert sec["status"] == "ok"
    assert sec["coverage_pct"] == 87.3
    assert sec["in_meta"] == 55
    assert sec["rules_triggered_recently"] == 7
    assert sec["consistency_jaccard"] == 0.92
    assert "覆盖率不足" in sec["notes"]


def test_build_meta_audit_section_missing():
    sec = _build_meta_audit_section(None)
    assert sec["present"] is False


def test_build_meta_audit_section_missing_fields():
    sec = _build_meta_audit_section({})
    # 空 dict 等同于 None → 不展示
    assert sec["present"] is False


def test_build_forecast_section_present():
    from src.forecast import ForecastResult, IndicatorForecast

    fc = IndicatorForecast(
        indicator_code="K01",
        indicator_name="出院人次",
        dimension="quality",
        dimension_cn="医疗质量",
        responsible_dept="医务科",
        unit="人次",
        method="holt_winters",
        history_years=(2020, 2021, 2022, 2023),
        history_values=(10000.0, 10500.0, 11000.0, 11500.0),
        forecast_year=2024,
        forecast_value=12000.0,
        lower_bound=11800.0,
        upper_bound=12200.0,
        confidence=0.95,
        method_params={},
        notes=(),
    )
    result = ForecastResult(
        target_year=2024,
        method="holt_winters",
        confidence=1.96,
        forecasts=(fc,),
        notes=(),
    )
    sec = _build_forecast_section(result)
    assert sec["present"] is True
    assert sec["target_year"] == 2024
    assert sec["method"] == "holt_winters"
    assert sec["n_indicators"] == 1
    assert len(sec["forecasts"]) == 1
    assert sec["forecasts"][0]["code"] == "K01"
    assert sec["forecasts"][0]["lower"] == 11800.0
    assert sec["forecasts"][0]["upper"] == 12200.0


def test_build_forecast_section_none():
    sec = _build_forecast_section(None)
    assert sec["present"] is False


def test_build_forecast_section_invalid_object():
    # 不是 ForecastResult 的对象也应兜底
    sec = _build_forecast_section("not a forecast")
    assert sec["present"] is True
    assert sec["target_year"] == 0
    assert sec["forecasts"] == []


def test_build_fix_list_aggregation(meta_dir):
    table = _sample_indicators_table(meta_dir)
    anomalies = [
        # K01 → 医务科 2 条 P0
        _make_anomaly_dict(indicator_code="K01", severity=9.0, rule_id="R1"),
        _make_anomaly_dict(indicator_code="K01", severity=8.5, rule_id="R2"),
        # K05 → 院感科 1 条 P1
        _make_anomaly_dict(indicator_code="K05", severity=7.0, rule_id="R3"),
        # K10 → 医务科 1 条 P2
        _make_anomaly_dict(indicator_code="K10", severity=4.0, rule_id="R4"),
        # 未知 indicator → 未指定科室 1 条 P3
        _make_anomaly_dict(indicator_code="ZZZ", severity=1.0, rule_id="R5"),
    ]
    fix = _build_fix_list(anomalies, table)
    assert fix["total_depts"] >= 2
    # 第一条应是 医务科（高/严重=2）
    assert fix["rows"][0]["high_critical"] == 2
    assert fix["rows"][0]["p0"] == 2
    assert "K01" in fix["rows"][0]["indicator_codes"]


def test_build_fix_list_min_count():
    anomalies = [_make_anomaly_dict(indicator_code="K01", severity=1.0)]
    fix = _build_fix_list(anomalies, table={}, min_count=2)
    # count=1 < min_count=2 → 全部过滤
    assert fix["rows"] == []
    assert fix["total_depts"] == 1  # 总数仍然记录


def test_build_fix_list_top_n():
    anomalies = [
        _make_anomaly_dict(indicator_code="K01", severity=9.0),
        _make_anomaly_dict(indicator_code="K02", severity=8.0),
        _make_anomaly_dict(indicator_code="K03", severity=7.0),
        _make_anomaly_dict(indicator_code="K04", severity=6.0),
        _make_anomaly_dict(indicator_code="K05", severity=5.0),
        _make_anomaly_dict(indicator_code="K06", severity=4.0),
    ]
    fix = _build_fix_list(anomalies, table={}, top_n=3)
    # 未知指标的 K01-K06 都映射到 "（未指定）" → 1 行
    assert len(fix["rows"]) == 1
    assert "K01" in fix["rows"][0]["indicator_codes"]
    assert fix["total_depts"] == 1
    # top_n 不影响单 dept 聚合
    fix2 = _build_fix_list(anomalies, table={}, top_n=10)
    assert len(fix2["rows"]) == 1


def test_build_appendix_basic(meta_dir, template_path):
    ap = _build_appendix(
        year=2024,
        meta_dir=meta_dir,
        template_path=template_path,
        sections_present=("summary", "intra"),
        sections_skipped=("meta_audit",),
    )
    assert ap["year"] == 2024
    assert ap["meta_dir"] == str(meta_dir)
    assert ap["template_path"] == str(template_path)
    assert "summary" in ap["sections_present"]
    assert "meta_audit" in ap["sections_skipped"]


# ---------------------------------------------------------------------------
# 4) 上下文组装
# ---------------------------------------------------------------------------


def test_build_context_all_sections(meta_dir, template_path):
    from src.forecast import ForecastResult, IndicatorForecast
    from src.ranking import InconsistencyRow, TopInconsistenciesResult

    fc = IndicatorForecast(
        indicator_code="K01", indicator_name="", dimension="", dimension_cn="",
        responsible_dept="", unit="",
        method="holt_winters",
        history_years=(2023,), history_values=(100.0,),
        forecast_year=2024, forecast_value=110.0, lower_bound=105.0, upper_bound=115.0,
        confidence=0.95, method_params={}, notes=(),
    )
    forecast_result = ForecastResult(
        target_year=2024, method="holt_winters", confidence=1.96,
        forecasts=(fc,), notes=(),
    )
    top_row = InconsistencyRow(
        rank=1, indicator_code="K01", indicator_name="", dimension="",
        dimension_cn="", responsible_dept="", anomaly_type=ANOMALY_CUSUM,
        anomaly_type_cn="CUSUM 漂移", max_severity=9.0, sum_severity=9.0, count=1,
        fix_priority="P0", attribution_text="", years=(2024,), rule_ids=("__none__",),
    )
    top_result = TopInconsistenciesResult(
        n=1, total_anomalies_scanned=1, rows=(top_row,),
        indicators_aggregated=1, by_priority={"P0": 1, "P1": 0, "P2": 0, "P3": 0},
    )
    meta_audit_summary = {
        "status": "ok",
        "indicator_coverage_pct": 90.0,
        "total_indicators_in_meta": 55,
        "total_indicators_in_facts": 50,
        "total_indicators_expected": 55,
        "rule_trigger_rate_pct": 40.0,
        "rules_triggered_recently": 8,
        "consistency_jaccard": 0.85,
        "consistency_status": "ok",
        "notes": [],
    }
    anomalies = [_make_anomaly_dict(indicator_code="K01", severity=9.0)]
    intra = [_make_anomaly_dict(indicator_code="K01", severity=9.0, evidence={"rule_type": "intra_table", "left_value": 1.0, "right_value": 2.0})]
    cross = [_make_anomaly_dict(indicator_code="K02", severity=7.0, evidence={"rule_type": "cross_table", "left_value": 1.0, "right_value": 2.0})]
    ts = [_make_anomaly_dict(anomaly_type=ANOMALY_CUSUM, indicator_code="K05", severity=8.0)]

    ctx = _build_context(
        year=2024, anomalies=anomalies,
        by_type={ANOMALY_RECONCILIATION: 1},
        by_band={"low": 0, "medium": 0, "high": 0, "critical": 1},
        indicators_scanned=1, top_result=top_result,
        meta_audit_summary=meta_audit_summary, forecast_result=forecast_result,
        sections_present=("summary", "intra", "cross", "timeseries", "ranking", "meta_audit", "forecast", "fix_list", "appendix"),
        sections_skipped=(),
        intra_anomalies=intra, cross_anomalies=cross, timeseries_anomalies=ts,
        table={}, meta_dir=meta_dir, template_path=template_path,
    )
    assert ctx["summary"]["year"] == 2024
    assert ctx["intra_section"]["count"] == 1
    assert ctx["cross_section"]["count"] == 1
    assert ctx["timeseries_section"]["count"] == 1
    assert ctx["ranking_section"]["total_scanned"] == 1
    assert ctx["meta_audit_section"]["present"] is True
    assert ctx["forecast_section"]["present"] is True
    assert ctx["fix_list"]["total_depts"] >= 1
    assert ctx["appendix"]["year"] == 2024


def test_build_context_skip_sections(meta_dir, template_path):
    ctx = _build_context(
        year=2024, anomalies=[], by_type={},
        by_band={"low": 0, "medium": 0, "high": 0, "critical": 0},
        indicators_scanned=0, top_result=None,
        meta_audit_summary=None, forecast_result=None,
        sections_present=("summary", "intra", "cross", "timeseries", "ranking", "fix_list", "appendix"),
        sections_skipped=("meta_audit", "forecast"),
        intra_anomalies=[], cross_anomalies=[], timeseries_anomalies=[],
        table={}, meta_dir=meta_dir, template_path=template_path,
    )
    assert ctx["meta_audit_section"]["present"] is False
    assert ctx["forecast_section"]["present"] is False


# ---------------------------------------------------------------------------
# 5) 渲染入口
# ---------------------------------------------------------------------------


def test_render_markdown_basic(meta_dir, template_path):
    md = render_markdown(
        year=2024,
        anomalies=[_make_anomaly_dict(indicator_code="K01", severity=8.0)],
        meta_dir=meta_dir,
        template_path=template_path,
    )
    assert isinstance(md, str)
    assert "# 公立医院国考报表自检" in md
    assert "2024" in md
    assert "摘要" in md
    assert "排行榜" in md
    assert "整改清单" in md


def test_render_markdown_empty_anomalies(meta_dir, template_path):
    md = render_markdown(
        year=2024, anomalies=None,
        meta_dir=meta_dir, template_path=template_path,
    )
    assert "无数据" in md or "0 条" in md or "本年同表勾稽无违规" in md


def test_render_markdown_missing_template(tmp_path, meta_dir):
    fake = tmp_path / "no_such.j2"
    with pytest.raises(FileNotFoundError):
        render_markdown(
            year=2024, anomalies=[],
            meta_dir=meta_dir, template_path=fake,
        )


def test_render_markdown_with_meta_audit_and_forecast(meta_dir, template_path):
    from src.forecast import ForecastResult, IndicatorForecast

    fc = IndicatorForecast(
        indicator_code="K01", indicator_name="", dimension="", dimension_cn="",
        responsible_dept="", unit="",
        method="linear_regression",
        history_years=(2022, 2023), history_values=(100.0, 110.0),
        forecast_year=2024, forecast_value=120.0, lower_bound=115.0, upper_bound=125.0,
        confidence=0.95, method_params={}, notes=(),
    )
    forecast_result = ForecastResult(
        target_year=2024, method="linear_regression", confidence=1.96,
        forecasts=(fc,), notes=(),
    )
    meta_audit_summary = {
        "status": "ok",
        "indicator_coverage_pct": 90.0,
        "total_indicators_in_meta": 55,
        "total_indicators_in_facts": 50,
        "total_indicators_expected": 55,
        "rule_trigger_rate_pct": 40.0,
        "rules_triggered_recently": 8,
        "notes": [],
    }
    md = render_markdown(
        year=2024,
        anomalies=[_make_anomaly_dict(indicator_code="K01", severity=8.0)],
        meta_audit_summary=meta_audit_summary,
        forecast_result=forecast_result,
        meta_dir=meta_dir,
        template_path=template_path,
    )
    assert "工具自检" in md
    assert "下一年预测" in md
    assert "linear_regression" in md
    assert "K01" in md


# ---------------------------------------------------------------------------
# 6) 主入口
# ---------------------------------------------------------------------------


def test_build_markdown_report_no_conn(meta_dir, template_path, tmp_reports):
    res = build_markdown_report(
        year=2024,
        out_path=tmp_reports / "r.md",
        conn=None,
        anomalies=[_make_anomaly_dict(indicator_code="K01", severity=8.0)],
        meta_dir=meta_dir,
        template_path=template_path,
    )
    assert isinstance(res, MarkdownBriefResult)
    assert res.year == 2024
    assert res.out_path.exists()
    assert res.total_anomalies == 1
    assert "summary" in res.sections
    md = res.out_path.read_text(encoding="utf-8")
    assert "# 公立医院国考报表自检" in md
    assert "2024" in md


def test_build_markdown_report_no_conn_no_anomalies(meta_dir, template_path, tmp_reports):
    res = build_markdown_report(
        year=2024,
        out_path=tmp_reports / "r.md",
        conn=None, anomalies=None,
        meta_dir=meta_dir, template_path=template_path,
    )
    assert res.total_anomalies == 0
    assert res.out_path.exists()


def test_build_markdown_report_creates_parent_dirs(meta_dir, template_path, tmp_path):
    nested = tmp_path / "a" / "b" / "c" / "r.md"
    res = build_markdown_report(
        year=2024, out_path=nested,
        conn=None, anomalies=None,
        meta_dir=meta_dir, template_path=template_path,
    )
    assert res.out_path.exists()


def test_build_markdown_report_default_filename(meta_dir, template_path, tmp_path):
    res = build_markdown_report(
        year=2024,
        out_path=None,
        conn=None, anomalies=None,
        meta_dir=meta_dir, template_path=template_path,
        reports_dir=tmp_path,
    )
    assert res.out_path.name == DEFAULT_REPORT_FILENAME.format(year=2024)
    assert res.out_path.parent == tmp_path


def test_build_markdown_report_out_path_dir(meta_dir, template_path, tmp_path):
    # out_path 传目录时使用默认文件名
    res = build_markdown_report(
        year=2024, out_path=tmp_path,
        conn=None, anomalies=None,
        meta_dir=meta_dir, template_path=template_path,
    )
    assert res.out_path.is_file()
    assert res.out_path.parent == tmp_path


def test_build_markdown_report_with_full_pipeline(meta_dir, template_path, tmp_reports, conn):
    """端到端：写入异常 → 跑完整 pipeline → 验证文件结构。"""
    from src.timeseries_anomaly import aggregate_and_persist
    from src.indicators_meta import sync_indicators_to_db

    sync_indicators_to_db(conn, meta_dir)
    # 插入 K01 多年数据（2024 跳跃触发 jump / cusum）
    conn.executemany(
        "INSERT INTO national_kpi_facts(year, indicator_code, value, unit, source_file, loaded_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        [
            (2020, "K01", 10000.0, "人次", "test.csv", "2026-06-15T00:00:00Z"),
            (2021, "K01", 10500.0, "人次", "test.csv", "2026-06-15T00:00:00Z"),
            (2022, "K01", 11000.0, "人次", "test.csv", "2026-06-15T00:00:00Z"),
            (2023, "K01", 11500.0, "人次", "test.csv", "2026-06-15T00:00:00Z"),
            (2024, "K01", 13000.0, "人次", "test.csv", "2026-06-15T00:00:00Z"),
        ],
    )
    conn.commit()
    aggregate_and_persist(conn, 2024, meta_dir=meta_dir, clear_first=True)

    res = build_markdown_report(
        year=2024,
        out_path=tmp_reports / "r.md",
        conn=conn,
        meta_dir=meta_dir,
        template_path=template_path,
        include_meta_audit=True,
        include_forecast=True,
    )
    assert res.out_path.exists()
    md = res.out_path.read_text(encoding="utf-8")
    assert "# 公立医院国考报表自检" in md
    # meta_audit + forecast 应该已生成
    assert "工具自检" in md
    assert "下一年预测" in md
    # 排行榜 + 整改清单
    assert "TOP N 不自洽排行榜" in md
    assert "整改清单" in md


def test_build_markdown_report_skip_optional_sections(meta_dir, template_path, tmp_reports, conn):
    res = build_markdown_report(
        year=2024,
        out_path=tmp_reports / "r.md",
        conn=conn,
        anomalies=[],
        meta_dir=meta_dir,
        template_path=template_path,
        include_meta_audit=False,
        include_forecast=False,
    )
    md = res.out_path.read_text(encoding="utf-8")
    # 「六、工具自检」 / 「七、下一年预测」 章节标题应缺失
    assert "## 六、工具自检" not in md
    assert "## 七、下一年预测" not in md
    # 跳过的章节应在附录中列出
    assert "跳过章节" in md
    assert "meta_audit" in md
    assert "forecast" in md


def test_build_markdown_report_ranking_and_fixlist_present(meta_dir, template_path, tmp_reports):
    anomalies = [
        _make_anomaly_dict(indicator_code="K01", severity=9.0),
        _make_anomaly_dict(indicator_code="K05", severity=8.0),
        _make_anomaly_dict(anomaly_type=ANOMALY_CUSUM, indicator_code="K07", severity=7.0),
    ]
    res = build_markdown_report(
        year=2024, out_path=tmp_reports / "r.md",
        conn=None, anomalies=anomalies,
        meta_dir=meta_dir, template_path=template_path, top_n=5,
    )
    md = res.out_path.read_text(encoding="utf-8")
    assert "排行榜" in md
    assert "整改清单" in md
    # 至少含 K01 / K05 / K07
    assert "K01" in md
    assert "K05" in md
    assert "K07" in md


# ---------------------------------------------------------------------------
# 7) 模板存在性
# ---------------------------------------------------------------------------


def test_template_file_exists():
    p = _template_path_default()
    assert p.exists(), f"模板必须存在：{p}"


def test_template_has_required_sections():
    p = _template_path_default()
    content = p.read_text(encoding="utf-8")
    for s in ("摘要", "同表勾稽", "跨表勾稽", "跨年异常", "TOP N", "整改清单", "附录"):
        assert s in content, f"模板缺少章节：{s}"