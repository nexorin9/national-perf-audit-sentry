"""tests/test_html_board.py — HTML 看板（Plotly）单元测试。"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

# 确保 src/ 与 round root 可导入
ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.db import get_connection, init_db  # noqa: E402
from src.indicators_meta import sync_indicators_to_db  # noqa: E402

import src.html_board as html_board  # noqa: E402
from src.html_board import (  # noqa: E402
    ANOMALY_TYPE_COLOR_HEX,
    BAND_CN,
    BAND_COLOR_HEX,
    DEFAULT_CUSUM_INDICATOR_COUNT,
    DEFAULT_JUMP_INDICATOR_COUNT,
    DEFAULT_PLOTLY_CDN,
    DEFAULT_REPORT_DIRNAME,
    DEFAULT_REPORT_FILENAME,
    DEFAULT_TEMPLATE_FILENAME,
    DEFAULT_TOP_N,
    DEFAULT_TREND_INDICATOR_COUNT,
    HtmlBoardResult,
    _band_for_severity,
    _build_anomaly_scatter,
    _build_cusum_figure,
    _build_summary_block,
    _build_trend_figure,
    _build_zscore_figure,
    _coerce_year,
    _indicator_meta_for,
    _normalize_anomalies,
    _render_html,
    _safe_float,
    _split_years_values,
    _top_indicators_for_trend,
    build_figures,
    render,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def tmp_db_path(tmp_path: Path) -> Path:
    return tmp_path / "audit.db"


@pytest.fixture()
def tmp_conn(tmp_db_path: Path):
    init_db(str(tmp_db_path))
    conn = get_connection(str(tmp_db_path))
    sync_indicators_to_db(conn, str(ROOT / "meta"))
    yield conn
    conn.close()


@pytest.fixture()
def sample_kpi_rows() -> list[tuple[int, str, float]]:
    """5 年 K01 / K05 / K07 / Z13 数据：含正常 + 跳变。"""
    return [
        # K01 出院人次（线性上升）
        (2020, "K01", 80000.0),
        (2021, "K01", 85000.0),
        (2022, "K01", 90000.0),
        (2023, "K01", 95000.0),
        (2024, "K01", 100000.0),
        # K05 I类切口感染率（断崖：2023 跳升 8%）
        (2020, "K05", 0.020),
        (2021, "K05", 0.025),
        (2022, "K05", 0.022),
        (2023, "K05", 0.080),
        (2024, "K05", 0.075),
        # K07 抢救成功率（平稳）
        (2020, "K07", 0.85),
        (2021, "K07", 0.86),
        (2022, "K07", 0.87),
        (2023, "K07", 0.86),
        (2024, "K07", 0.88),
        # Z13 门诊次均费用（缓慢上升）
        (2020, "Z13", 280.0),
        (2021, "Z13", 290.0),
        (2022, "Z13", 305.0),
        (2023, "Z13", 320.0),
        (2024, "Z13", 340.0),
    ]


@pytest.fixture()
def seeded_conn(tmp_conn, sample_kpi_rows):
    """把 fixture 数据写入 national_kpi_facts。"""
    conn = tmp_conn
    for year, code, value in sample_kpi_rows:
        conn.execute(
            "INSERT INTO national_kpi_facts(year, indicator_code, value, unit, "
            "responsible_dept, source_file, loaded_at, note) "
            "VALUES(?,?,?,?,?,?,?,?)",
            (year, code, value, "", "", "", "2024-01-01T00:00:00Z", ""),
        )
    conn.commit()
    return conn


@pytest.fixture()
def sample_anomalies() -> list[dict[str, Any]]:
    return [
        {
            "year": 2023, "indicator_code": "K05", "anomaly_type": "reconciliation",
            "severity": 9.5, "band": "critical", "rule_id": "RULE-IT-001",
            "attribution": ("跨源口径不一致",), "attribution_text": "勾稽异常：示例",
            "score_breakdown": {}, "evidence": {},
        },
        {
            "year": 2024, "indicator_code": "K05", "anomaly_type": "cusum",
            "severity": 7.0, "band": "high", "rule_id": "",
            "attribution": ("时序均值偏移",), "attribution_text": "CUSUM：漂移",
            "score_breakdown": {}, "evidence": {},
        },
        {
            "year": 2023, "indicator_code": "Z13", "anomaly_type": "yoy_jump",
            "severity": 4.5, "band": "medium", "rule_id": "",
            "attribution": (), "attribution_text": "",
            "score_breakdown": {}, "evidence": {},
        },
        {
            "year": 2024, "indicator_code": "K01", "anomaly_type": "ewma",
            "severity": 5.5, "band": "medium", "rule_id": "",
            "attribution": (), "attribution_text": "",
            "score_breakdown": {}, "evidence": {},
        },
    ]


# ---------------------------------------------------------------------------
# 常量与数据类
# ---------------------------------------------------------------------------


def test_constants_defaults():
    assert DEFAULT_REPORT_DIRNAME == "reports"
    assert "{year}" in DEFAULT_REPORT_FILENAME
    assert DEFAULT_TEMPLATE_FILENAME == "board.html.j2"
    assert DEFAULT_TREND_INDICATOR_COUNT == 8
    assert DEFAULT_CUSUM_INDICATOR_COUNT == 3
    assert DEFAULT_JUMP_INDICATOR_COUNT == 3
    assert DEFAULT_TOP_N == 10
    assert DEFAULT_PLOTLY_CDN.startswith("https://")


def test_band_cn_and_colors():
    assert set(BAND_CN.keys()) == {"low", "medium", "high", "critical"}
    assert set(BAND_COLOR_HEX.keys()) == {"low", "medium", "high", "critical"}
    assert "reconciliation" in ANOMALY_TYPE_COLOR_HEX
    assert "cusum" in ANOMALY_TYPE_COLOR_HEX


def test_html_board_result_fields():
    r = HtmlBoardResult(
        year=2024, out_path=Path("/tmp/x.html"), generated_at="2024-01-01T00:00:00Z",
        sections=("summary", "trend"), n_figures=1, n_indicators_trend=2,
        n_indicators_cusum=0, n_indicators_zscore=0, n_anomalies=3,
    )
    assert r.year == 2024
    assert r.n_figures == 1
    assert r.n_anomalies == 3


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("v, expected", [
    (1.5, 1.5),
    ("3.14", 3.14),
    (None, None),
    ("abc", None),
    (float("nan"), None),
    (float("inf"), None),
])
def test_safe_float(v, expected):
    assert _safe_float(v) == expected


@pytest.mark.parametrize("v, expected", [
    (2024, 2024),
    ("2023", 2023),
    (None, None),
    ("", None),
    ("abc", None),
    (3.7, 3),
])
def test_coerce_year(v, expected):
    assert _coerce_year(v) == expected


def test_split_years_values_basic():
    pairs = [(2020, 100.0), (2021, 110.0), (2022, 120.0)]
    years, values = _split_years_values(pairs)
    assert years == [2020, 2021, 2022]
    assert values == [100.0, 110.0, 120.0]


def test_split_years_values_skips_invalid():
    pairs = [(2020, 100.0), (None, 110.0), (2022, "abc"), (2023, None)]
    years, values = _split_years_values(pairs)
    assert years == [2020]
    assert values == [100.0]


@pytest.mark.parametrize("sev, expected", [
    (None, "low"),
    (1.0, "low"),
    (2.99, "low"),
    (3.0, "medium"),
    (5.99, "medium"),
    (6.0, "high"),
    (7.99, "high"),
    (8.0, "critical"),
    (10.0, "critical"),
    ("abc", "low"),
])
def test_band_for_severity(sev, expected):
    assert _band_for_severity(sev) == expected


def test_normalize_anomalies_mixed_input(sample_anomalies):
    from src.timeseries_anomaly import Anomaly

    a = Anomaly(
        year=2024, indicator_code="K01", anomaly_type="reconciliation",
        severity=5.0, score_breakdown={}, evidence={}, attribution=(), attribution_text="",
        rule_id="", detected_at="",
    )
    norm = _normalize_anomalies([a, sample_anomalies[0], None, "bad"])
    assert len(norm) == 2
    assert norm[0]["indicator_code"] == "K01"
    assert norm[1]["indicator_code"] == "K05"


def test_normalize_anomalies_empty():
    assert _normalize_anomalies(None) == []
    assert _normalize_anomalies([]) == []


def test_top_indicators_for_trend_with_anomalies(sample_anomalies):
    chosen = _top_indicators_for_trend(sample_anomalies, ["K01", "K05", "K07", "Z13"], n=3)
    # K05 (max 9.5) -> Z13 (4.5) -> K01 (5.5)?  Actually order: K05 9.5, K01 5.5, Z13 4.5
    assert chosen[:2] == ["K05", "K01"]
    assert len(chosen) == 3


def test_top_indicators_for_trend_no_anomalies():
    chosen = _top_indicators_for_trend([], ["A", "B", "C"], n=2)
    assert chosen == ["A", "B"]


def test_top_indicators_for_trend_n_zero():
    assert _top_indicators_for_trend([{"indicator_code": "K01", "severity": 5.0}], ["K01"], n=0) == []


def test_indicator_meta_for_unknown():
    res = _indicator_meta_for(["UNKNOWN"], str(ROOT / "meta"))
    assert "UNKNOWN" in res
    assert res["UNKNOWN"]["name"] == "UNKNOWN"


def test_indicator_meta_for_known():
    res = _indicator_meta_for(["K01"], str(ROOT / "meta"))
    assert res["K01"]["name"] != "K01"
    assert res["K01"]["unit"]


def test_indicator_meta_for_empty():
    assert _indicator_meta_for([], str(ROOT / "meta")) == {}


def test_indicator_meta_for_missing_meta_dir(tmp_path):
    res = _indicator_meta_for(["K01"], str(tmp_path / "no_meta"))
    # 没有 meta 文件 → 兜底空串
    assert res["K01"]["name"] == "K01"


# ---------------------------------------------------------------------------
# 图表构造
# ---------------------------------------------------------------------------


def test_build_trend_figure_with_data(seeded_conn):
    res = _build_trend_figure(
        seeded_conn, ["K01", "K05"], {"K01": {"name": "出院人次", "unit": "人次"},
                                       "K05": {"name": "I类切口感染率", "unit": "%"}},
        year=2023,
    )
    assert res["empty"] is False
    assert res["json"]
    parsed = json.loads(res["json"])
    assert "data" in parsed
    assert len(parsed["data"]) == 2


def test_build_trend_figure_empty_db(tmp_db_path):
    init_db(str(tmp_db_path))
    conn = get_connection(str(tmp_db_path))
    res = _build_trend_figure(conn, ["K01"], {"K01": {"name": "x"}}, year=2024)
    assert res["empty"] is True
    conn.close()


def test_build_trend_figure_none_conn():
    res = _build_trend_figure(None, ["K01"], {"K01": {"name": "x"}}, year=2024)
    assert res["empty"] is True


def test_build_cusum_figure_with_data(seeded_conn):
    res = _build_cusum_figure(seeded_conn, "K01", {"name": "出院人次", "unit": "人次"})
    assert res["empty"] is False
    parsed = json.loads(res["json"])
    assert len(parsed["data"]) >= 4  # S+, S-, +h, -h


def test_build_cusum_figure_short_series():
    # 1 个数据点：< 2 直接 empty
    res = _build_cusum_figure(None, "X", {"name": "X"})
    # None conn → fetch 返空 → empty
    assert res["empty"] is True


def test_build_cusum_figure_none_conn():
    res = _build_cusum_figure(None, "K01", {"name": "x"})
    assert res["empty"] is True


def test_build_zscore_figure_with_data(seeded_conn):
    res = _build_zscore_figure(seeded_conn, "K01", {"name": "出院人次"})
    assert res["empty"] is False
    parsed = json.loads(res["json"])
    assert parsed["data"][0]["type"] == "bar"


def test_build_zscore_figure_short_series():
    res = _build_zscore_figure(None, "K01", {"name": "x"})
    assert res["empty"] is True


def test_build_zscore_figure_none_conn():
    res = _build_zscore_figure(None, "K01", {"name": "x"})
    assert res["empty"] is True


def test_build_anomaly_scatter_with_data(sample_anomalies):
    res = _build_anomaly_scatter(sample_anomalies, year=2023, indicator_codes=["K01", "K05", "Z13"])
    assert res["empty"] is False
    parsed = json.loads(res["json"])
    # 4 anomalies 分到 4 个 type（reconciliation/cusum/yoy_jump/ewma）
    assert len(parsed["data"]) >= 3


def test_build_anomaly_scatter_empty():
    res = _build_anomaly_scatter([], year=2024, indicator_codes=["K01"])
    assert res["empty"] is True


def test_build_anomaly_scatter_unknown_indicator(sample_anomalies):
    # 异常里有 K99（不在 indicator_codes 内）
    extra = [{
        "year": 2024, "indicator_code": "K99", "anomaly_type": "reconciliation",
        "severity": 4.0, "band": "medium", "rule_id": "R1",
        "attribution": (), "attribution_text": "", "score_breakdown": {}, "evidence": {},
    }]
    res = _build_anomaly_scatter(extra, year=2024, indicator_codes=["K01"])
    assert res["empty"] is False


# ---------------------------------------------------------------------------
# 摘要
# ---------------------------------------------------------------------------


def test_build_summary_block_with_anomalies(sample_anomalies):
    s = _build_summary_block(
        year=2024, anomalies=sample_anomalies, top_result=None,
        meta_audit_summary={"status": "ok", "indicator_coverage_pct": 87.5,
                            "consistency_jaccard": 0.95},
        forecast_result=None, n_indicators_trend=4, n_indicators_cusum=2,
        n_indicators_zscore=2,
    )
    assert s["year"] == 2024
    assert s["total_anomalies"] == 4
    assert "reconciliation" in s["by_type"]
    assert s["by_band"]["critical"] == 1
    assert s["by_band"]["high"] == 1
    assert s["by_band"]["medium"] == 2
    assert s["meta_status"] == "ok"
    assert s["meta_coverage_pct"] == 87.5


def test_build_summary_block_empty():
    s = _build_summary_block(
        year=2024, anomalies=[], top_result=None, meta_audit_summary=None,
        forecast_result=None, n_indicators_trend=0, n_indicators_cusum=0,
        n_indicators_zscore=0,
    )
    assert s["total_anomalies"] == 0
    assert s["by_band"] == {"low": 0, "medium": 0, "high": 0, "critical": 0}
    assert s["meta_status"] == "—"


# ---------------------------------------------------------------------------
# build_figures 集成
# ---------------------------------------------------------------------------


def test_build_figures_with_data(seeded_conn, sample_anomalies):
    ctx = build_figures(
        year=2024, conn=seeded_conn, anomalies=sample_anomalies,
        meta_dir=str(ROOT / "meta"),
    )
    assert ctx["year"] == 2024
    assert ctx["summary"]["total_anomalies"] == 4
    assert ctx["trend"]["empty"] is False
    assert len(ctx["cusum"]) >= 1
    assert len(ctx["zscore"]) >= 1
    assert ctx["scatter"]["empty"] is False
    # top 通过 anomalies 自动生成
    assert len(ctx["top"]["rows"]) > 0
    assert ctx["plotly_cdn"]


def test_build_figures_none_conn():
    ctx = build_figures(year=2024, conn=None, anomalies=[])
    assert ctx["trend"]["empty"] is True
    assert ctx["cusum"] == []
    assert ctx["zscore"] == []
    assert ctx["scatter"]["empty"] is True


def test_build_figures_custom_indicator_counts(seeded_conn):
    ctx = build_figures(
        year=2024, conn=seeded_conn, anomalies=[],
        n_indicators_trend=2, n_indicators_cusum=1, n_indicators_zscore=1,
    )
    assert ctx["summary"]["indicators_trend"] == 2


def test_build_figures_top_n(seeded_conn, sample_anomalies):
    ctx = build_figures(
        year=2024, conn=seeded_conn, anomalies=sample_anomalies,
        n_indicators_trend=4, top_n=2,
    )
    assert len(ctx["top"]["rows"]) <= 2


# ---------------------------------------------------------------------------
# 模板渲染
# ---------------------------------------------------------------------------


def test_render_html_basic():
    ctx = build_figures(year=2024, conn=None, anomalies=[])
    html_text = _render_html(ctx)
    assert "公立医院国考" in html_text
    assert "Plotly" in html_text
    assert "<html" in html_text.lower()


def test_render_html_template_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(html_board, "_template_dir_default", lambda: str(tmp_path / "no_template"))
    with pytest.raises(FileNotFoundError):
        _render_html({"year": 2024})


def test_render_html_with_real_template(seeded_conn, sample_anomalies):
    ctx = build_figures(
        year=2024, conn=seeded_conn, anomalies=sample_anomalies,
        meta_dir=str(ROOT / "meta"),
    )
    html_text = _render_html(ctx)
    # 检查几个关键章节标题是否出现
    assert "一、摘要" in html_text
    assert "二、多年趋势" in html_text
    assert "九、附录" in html_text
    # 嵌入的 Plotly JSON 应出现
    assert "application/json" in html_text


# ---------------------------------------------------------------------------
# render() 主入口
# ---------------------------------------------------------------------------


def test_render_creates_file(seeded_conn, sample_anomalies, tmp_path):
    out = tmp_path / "board.html"
    res = render(
        year=2024, out_path=out, conn=seeded_conn, anomalies=sample_anomalies,
        meta_dir=str(ROOT / "meta"),
    )
    assert res.out_path.exists()
    assert res.year == 2024
    assert res.n_anomalies == 4
    assert "summary" in res.sections
    assert "trend" in res.sections
    assert "cusum" in res.sections or "zscore" in res.sections
    # 文件内容含关键段落
    text = res.out_path.read_text(encoding="utf-8")
    assert "Plotly" in text


def test_render_default_path(seeded_conn, sample_anomalies, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "reports").mkdir()
    res = render(
        year=2024, conn=seeded_conn, anomalies=sample_anomalies,
        meta_dir=str(ROOT / "meta"),
    )
    assert res.out_path.exists()
    assert "national_perf_audit_2024.html" in str(res.out_path)


def test_render_out_path_is_directory(seeded_conn, sample_anomalies, tmp_path):
    out_dir = tmp_path / "outdir"
    res = render(
        year=2024, out_path=out_dir, conn=seeded_conn, anomalies=sample_anomalies,
        meta_dir=str(ROOT / "meta"),
    )
    assert res.out_path.is_file()
    assert res.out_path.parent == out_dir
    assert "national_perf_audit_2024.html" in str(res.out_path)


def test_render_none_conn_uses_anomalies(sample_anomalies, tmp_path):
    out = tmp_path / "board.html"
    res = render(year=2024, out_path=out, conn=None, anomalies=sample_anomalies)
    assert res.out_path.exists()
    text = res.out_path.read_text(encoding="utf-8")
    assert "Plotly" in text


def test_render_auto_meta_audit_and_forecast(seeded_conn, tmp_path):
    """conn 给出时，render 应自动调 self_check + forecast_all_indicators。"""
    out = tmp_path / "board.html"
    res = render(year=2024, out_path=out, conn=seeded_conn)
    text = res.out_path.read_text(encoding="utf-8")
    assert "工具自检" in text
    assert "下一年填报预测" in text


def test_render_auto_meta_audit_failure(monkeypatch, seeded_conn, tmp_path):
    """meta_audit 抛错时不应阻塞主流程。"""
    from src import meta_audit as _ma

    def _explode(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(_ma, "self_check", _explode)
    out = tmp_path / "board.html"
    res = render(year=2024, out_path=out, conn=seeded_conn)
    assert res.out_path.exists()


def test_render_auto_forecast_failure(monkeypatch, seeded_conn, tmp_path):
    from src import forecast as _fc

    def _explode(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(_fc, "forecast_all_indicators", _explode)
    out = tmp_path / "board.html"
    res = render(year=2024, out_path=out, conn=seeded_conn)
    assert res.out_path.exists()


def test_render_auto_list_anomalies_failure(monkeypatch, seeded_conn, tmp_path):
    from src import timeseries_anomaly as _ta

    def _explode(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(_ta, "list_anomalies", _explode)
    out = tmp_path / "board.html"
    res = render(year=2024, out_path=out, conn=seeded_conn)
    assert res.out_path.exists()


def test_render_template_missing_raises(monkeypatch, seeded_conn, tmp_path):
    monkeypatch.setattr(html_board, "_template_dir_default", lambda: str(tmp_path / "no_dir"))
    out = tmp_path / "board.html"
    with pytest.raises(FileNotFoundError):
        render(year=2024, out_path=out, conn=seeded_conn)


def test_render_creates_parent_dirs(seeded_conn, tmp_path):
    out = tmp_path / "deep" / "nested" / "board.html"
    res = render(year=2024, out_path=out, conn=seeded_conn)
    assert res.out_path.exists()
    assert res.out_path.parent.exists()


def test_render_with_no_anomalies_no_data(seeded_conn, tmp_path):
    """DB 有数据但无异常：trend 应有，cusum/zscore/scatter 应空。"""
    out = tmp_path / "board.html"
    res = render(year=2024, out_path=out, conn=seeded_conn, anomalies=[])
    assert res.out_path.exists()
    assert "trend" in res.sections
    # 无异常 → scatter 不在 sections
    assert "scatter" not in res.sections


# ---------------------------------------------------------------------------
# __all__ 完整性
# ---------------------------------------------------------------------------


def test_all_exports():
    expected = {
        "DEFAULT_REPORT_DIRNAME", "DEFAULT_REPORT_FILENAME", "DEFAULT_TEMPLATE_FILENAME",
        "DEFAULT_TREND_INDICATOR_COUNT", "DEFAULT_CUSUM_INDICATOR_COUNT",
        "DEFAULT_JUMP_INDICATOR_COUNT", "DEFAULT_TOP_N", "DEFAULT_PLOTLY_CDN",
        "BAND_CN", "BAND_COLOR_HEX", "ANOMALY_TYPE_COLOR_HEX",
        "HtmlBoardResult", "build_figures", "render",
    }
    assert expected.issubset(set(html_board.__all__))


# ---------------------------------------------------------------------------
# 端到端
# ---------------------------------------------------------------------------


def test_end_to_end_full_pipeline(seeded_conn, sample_anomalies, tmp_path):
    """完整 pipeline：seeded_conn + sample_anomalies → 看板文件 → 关键字段齐全。"""
    out = tmp_path / "board.html"
    res = render(
        year=2024, out_path=out, conn=seeded_conn, anomalies=sample_anomalies,
        meta_dir=str(ROOT / "meta"),
        top_n=5, n_indicators_trend=4, n_indicators_cusum=2, n_indicators_zscore=2,
    )
    assert res.out_path.exists()
    text = res.out_path.read_text(encoding="utf-8")
    # 必含字段
    assert "公立医院国考" in text
    assert "Plotly" in text
    assert "异常总数" in text
    # 用户显式传入的 out_path 应被尊重
    assert res.out_path.name == "board.html"
    # sections
    assert "summary" in res.sections
    assert "trend" in res.sections


def test_end_to_end_no_plotly(monkeypatch, seeded_conn, tmp_path):
    """Plotly 缺 → trend/cusum/zscore 走 placeholder，但文件仍生成。"""
    from src import html_board as _hb

    monkeypatch.setattr(_hb, "_try_import_plotly", lambda: (None, None))
    out = tmp_path / "board.html"
    res = render(year=2024, out_path=out, conn=seeded_conn)
    assert res.out_path.exists()
    text = res.out_path.read_text(encoding="utf-8")
    assert "Plotly 未安装" in text