"""HTML 看板生成器（任务 24）。

把异常 + 排行榜 + 工具自检 + 下一年预测 + 多年时序 + SPC 控制图汇总成一份
**单文件 HTML 看板**（Plotly 嵌入 + Plotly.js CDN 离线打包），输出到
``reports/national_perf_audit_<year>.html``。可直接用浏览器打开，无需后端服务。

设计要点
========

1. **零外部 API 依赖**：使用本地 Plotly（嵌入 figure JSON）+ 内联 Plotly.js CDN；
   看板文件自包含，开箱即用，无需 Python / DB。
2. **多子图布局**：
   1. **多年趋势线**（多指标）：把多个 TOP 指标的 (year, value) 叠在同一张
      figure 上，便于一眼看出「同一时间窗内的对比」。
   2. **CUSUM 控制图**：对单一 KPI 指标画累积和 + ±h 阈值线 + 触发点高亮。
   3. **跨年 z-score**：画 YoY z 序列 + ±threshold 参考线 + 触发点高亮。
   4. **TOP N 不自洽排行榜**：把 ``ranking.TopInconsistenciesResult`` 渲染成表格。
   5. **异常散点 + 严重度着色**：把所有异常的 (year, indicator_code_idx,
      severity) 画在散点图上，便于盘点「异常密度最高的年度 / 指标」。
3. **缺数兜底**：无 conn / 无数据 / 无 Plotly 时仍输出可读 HTML（含「无数据」
   占位文案），不阻塞主流程。
4. **章节稳定**：摘要 / 多年趋势 / CUSUM 控制图 / 跨年 z-score / 异常散点 /
   TOP N 排行榜 / 工具自检 / 下一年预测 / 附录。
5. **可独立运行**：``render(year, out_path, ...)`` 一步到位；也可单独调用
   ``build_figures(...)`` 拿到 ``dict[str, str]``（每张图的 Plotly JSON 字符串）。

与项目其它模块的一致性
======================

- 不重新计算严重度：直接消费 ``timeseries_anomaly.list_anomalies`` /
  ``ranking.top_inconsistencies`` / ``meta_audit.self_check`` /
  ``forecast.forecast_all_indicators`` 的结果。
- 复用已有的数据装载函数（``fetch_indicator_timeseries`` / ``list_indicators_with_facts``）。
- 严重度分档 / 配色 / 中文标签沿用 ``timeseries_anomaly`` 与 ``cli`` 的约定。
"""
from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from jinja2 import Environment, FileSystemLoader, select_autoescape

from .indicators_meta import load_indicators
from .ranking import (
    ANOMALY_TYPE_CN,
    DEFAULT_TOP_N,
    TopInconsistenciesResult,
    top_inconsistencies,
)
from .spc.change_point import get_jump_config_for_indicator, zscore_yoy
from .spc.cusum import get_config_for_indicator as get_cusum_config
from .spc.cusum import two_sided_cusum
from .timeseries_anomaly import (
    ANOMALY_CUSUM,
    ANOMALY_EWMA,
    ANOMALY_JUMP,
    ANOMALY_MISSING,
    ANOMALY_MOM_JUMP,
    ANOMALY_RECONCILIATION,
    ANOMALY_VARIANCE_CHANGE,
    ANOMALY_YOY_JUMP,
    SEVERITY_BAND_CRITICAL,
    SEVERITY_BAND_HIGH,
    SEVERITY_BAND_LOW,
    SEVERITY_BAND_MEDIUM,
    Anomaly,
    list_anomalies,
)


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

DEFAULT_REPORT_DIRNAME = "reports"
DEFAULT_REPORT_FILENAME = "national_perf_audit_{year}.html"
DEFAULT_TEMPLATE_FILENAME = "board.html.j2"
DEFAULT_TREND_INDICATOR_COUNT = 8   # 多年趋势图最多展示指标数
DEFAULT_CUSUM_INDICATOR_COUNT = 3   # CUSUM 控制图最多展开指标数
DEFAULT_JUMP_INDICATOR_COUNT = 3    # z-score 控制图最多展开指标数
DEFAULT_TOP_N = 10                  # 排行榜 TOP N

# Plotly.js CDN（可在断网环境下替换为本地 static）
DEFAULT_PLOTLY_CDN = (
    "https://cdn.plot.ly/plotly-2.27.0.min.js"
)

# 严重度 → 中文标签 + 配色（与 cli.py 保持语义一致，但用于 Plotly 颜色）
BAND_CN: dict[str, str] = {
    SEVERITY_BAND_LOW: "低",
    SEVERITY_BAND_MEDIUM: "中",
    SEVERITY_BAND_HIGH: "高",
    SEVERITY_BAND_CRITICAL: "严重",
}

BAND_COLOR_HEX: dict[str, str] = {
    SEVERITY_BAND_LOW: "#4ea1ff",
    SEVERITY_BAND_MEDIUM: "#f6c945",
    SEVERITY_BAND_HIGH: "#ff8a3d",
    SEVERITY_BAND_CRITICAL: "#e23a3a",
}

ANOMALY_TYPE_COLOR_HEX: dict[str, str] = {
    ANOMALY_RECONCILIATION: "#c45cff",
    ANOMALY_CUSUM: "#1cb0a6",
    ANOMALY_EWMA: "#1cb0a6",
    ANOMALY_VARIANCE_CHANGE: "#3ec4d6",
    ANOMALY_YOY_JUMP: "#3a6cff",
    ANOMALY_MOM_JUMP: "#3a6cff",
    ANOMALY_JUMP: "#3a6cff",
    ANOMALY_MISSING: "#9aa0a6",
}


# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HtmlBoardResult:
    """``render`` 的结构化结果。"""

    year: int
    out_path: Path
    generated_at: str
    sections: tuple[str, ...]
    n_figures: int
    n_indicators_trend: int
    n_indicators_cusum: int
    n_indicators_zscore: int
    n_anomalies: int


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _reports_dir_default() -> str:
    return DEFAULT_REPORT_DIRNAME


def _template_dir_default() -> str:
    return "templates"


def _template_path_default() -> str:
    return DEFAULT_TEMPLATE_FILENAME


def _safe_float(v: Any) -> float | None:
    if v is None:
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(x) or math.isinf(x):
        return None
    return x


def _coerce_year(v: Any) -> int | None:
    if v is None or v == "":
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _split_years_values(pairs: Sequence[tuple[int, float]]) -> tuple[list[int], list[float]]:
    """``fetch_indicator_timeseries`` 返回 (year, value) → (years, values)。"""
    years: list[int] = []
    values: list[float] = []
    for y, v in pairs:
        fv = _safe_float(v)
        if fv is None:
            continue
        yi = _coerce_year(y)
        if yi is None:
            continue
        years.append(yi)
        values.append(fv)
    return years, values


def _normalize_anomalies(items: Sequence[Any] | None) -> list[dict[str, Any]]:
    """把 Anomaly / dict / Mapping 混合输入标准化为 dict 列表。"""
    out: list[dict[str, Any]] = []
    for a in items or ():
        if a is None:
            continue
        if isinstance(a, Anomaly):
            out.append(a.to_dict())
        elif isinstance(a, Mapping):
            out.append(dict(a))
        else:
            try:
                out.append(dict(a))  # type: ignore[arg-type]
            except (TypeError, ValueError):
                continue
    return out


def _band_for_severity(sev: float | None) -> str:
    if sev is None:
        return SEVERITY_BAND_LOW
    s = _safe_float(sev)
    if s is None:
        return SEVERITY_BAND_LOW
    if s < 3.0:
        return SEVERITY_BAND_LOW
    if s < 6.0:
        return SEVERITY_BAND_MEDIUM
    if s < 8.0:
        return SEVERITY_BAND_HIGH
    return SEVERITY_BAND_CRITICAL


def _try_import_plotly() -> tuple[Any, Any]:
    """软依赖：缺 plotly 时 ``plotly.graph_objects`` 与 ``plotly.io`` 均为 None。"""
    try:
        import plotly.graph_objects as go  # type: ignore
    except Exception:  # pragma: no cover - 缺 plotly 时
        go = None  # type: ignore
    try:
        import plotly.io as pio  # type: ignore
    except Exception:  # pragma: no cover
        pio = None  # type: ignore
    return go, pio


# ---------------------------------------------------------------------------
# 数据装载
# ---------------------------------------------------------------------------


def _fetch_indicator_timeseries_safe(conn: sqlite3.Connection | None, code: str) -> list[tuple[int, float]]:
    """对 ``fetch_indicator_timeseries`` 加 None 防御。"""
    if conn is None or not code:
        return []
    try:
        from .timeseries_anomaly import fetch_indicator_timeseries  # 局部导入避免循环
        return fetch_indicator_timeseries(conn, code)
    except Exception:
        return []


def _list_indicators_with_facts_safe(conn: sqlite3.Connection | None) -> list[str]:
    if conn is None:
        return []
    try:
        from .timeseries_anomaly import list_indicators_with_facts  # 局部导入避免循环
        codes = list_indicators_with_facts(conn)
        return sorted(codes)
    except Exception:
        return []


def _top_indicators_for_trend(
    anomalies: Sequence[dict[str, Any]],
    indicator_codes: Sequence[str],
    *,
    n: int,
) -> list[str]:
    """优先选有异常的指标（按 max severity DESC），不足时从 facts 补齐。"""
    if n <= 0:
        return []
    by_code: dict[str, float] = {}
    for a in anomalies:
        code = a.get("indicator_code")
        sev = _safe_float(a.get("severity"))
        if not code or sev is None:
            continue
        if code not in by_code or sev > by_code[code]:
            by_code[code] = sev
    ranked = sorted(by_code.items(), key=lambda kv: (-kv[1], kv[0]))
    chosen = [c for c, _ in ranked[:n]]
    if len(chosen) < n:
        for c in indicator_codes:
            if c not in chosen:
                chosen.append(c)
                if len(chosen) >= n:
                    break
    return chosen[:n]


def _indicator_meta_for(codes: Sequence[str], meta_dir: str | None) -> dict[str, dict[str, str]]:
    """拉指标的中文名 / 维度 / 单位 / 责任科室。"""
    if not codes:
        return {}
    try:
        indicators = load_indicators(meta_dir)
        out: dict[str, dict[str, str]] = {}
        for c in codes:
            ind = indicators.get(c) if hasattr(indicators, "get") else None
            if ind is None:
                # load_indicators 返回的可能不是 dict；尝试 __getitem__
                try:
                    ind = indicators[c]  # type: ignore[index]
                except (KeyError, TypeError):
                    ind = None
            if ind is None:
                out[c] = {"name": c, "dimension": "", "unit": "", "responsible_dept": ""}
                continue
            out[c] = {
                "name": getattr(ind, "name", c),
                "dimension": getattr(ind, "dimension", ""),
                "dimension_cn": getattr(ind, "dimension_cn", ""),
                "unit": getattr(ind, "unit", ""),
                "responsible_dept": getattr(ind, "responsible_dept", ""),
            }
        return out
    except Exception:
        return {c: {"name": c, "dimension": "", "unit": "", "responsible_dept": ""} for c in codes}


# ---------------------------------------------------------------------------
# 图表构造（每张图返回 Plotly JSON 字符串 + fallback 文本）
# ---------------------------------------------------------------------------


def _figure_to_json(fig: Any, pio: Any | None) -> str:
    if fig is None or pio is None:
        return ""
    try:
        return pio.to_json(fig)
    except Exception:
        try:
            return json.dumps(fig.to_plotly_json() if hasattr(fig, "to_plotly_json") else {}, ensure_ascii=False)
        except Exception:
            return ""


def _build_trend_figure(
    conn: sqlite3.Connection | None,
    codes: Sequence[str],
    indicator_meta: Mapping[str, Mapping[str, str]],
    *,
    year: int,
) -> dict[str, Any]:
    """多年趋势线（多指标 + 高亮目标年）。返回 ``{"json": str, "placeholder": str, "empty": bool}``。"""
    go, pio = _try_import_plotly()
    if go is None or pio is None:
        return {"json": "", "placeholder": "Plotly 未安装，跳过趋势图。", "empty": True}

    traces: list[Any] = []
    annotations: list[dict[str, Any]] = []
    any_data = False
    for code in codes:
        pairs = _fetch_indicator_timeseries_safe(conn, code)
        years, values = _split_years_values(pairs)
        if not years:
            continue
        any_data = True
        meta = indicator_meta.get(code, {})
        name = meta.get("name") or code
        unit = meta.get("unit") or ""
        hover = f"{name}（{code}）<br>单位：{unit or '—'}<br>%{{x}}: %{{y}}"
        traces.append(go.Scatter(
            x=years,
            y=values,
            mode="lines+markers",
            name=f"{code} {name}",
            hovertemplate=hover,
            line=dict(width=2),
            marker=dict(size=6),
        ))
        if year in years:
            idx = years.index(year)
            annotations.append(dict(
                x=year,
                y=values[idx],
                text=f"目标年 {year}",
                showarrow=True,
                arrowhead=2,
                ax=0,
                ay=-30,
                bgcolor="rgba(255,255,255,0.85)",
                bordercolor="#e23a3a",
                borderwidth=1,
                font=dict(color="#e23a3a", size=11),
            ))

    if not any_data:
        return {"json": "", "placeholder": "无多年数据可绘制。", "empty": True}

    layout = go.Layout(
        title=dict(text=f"多年趋势（目标年 {year} 高亮）", x=0.5),
        xaxis=dict(title="年度", type="linear"),
        yaxis=dict(title="数值"),
        hovermode="closest",
        template="plotly_white",
        legend=dict(orientation="h", y=-0.2),
        annotations=annotations,
        margin=dict(l=60, r=20, t=60, b=80),
    )
    fig = go.Figure(data=traces, layout=layout)
    return {
        "json": _figure_to_json(fig, pio),
        "placeholder": "",
        "empty": False,
    }


def _build_cusum_figure(
    conn: sqlite3.Connection | None,
    code: str,
    meta: Mapping[str, str],
    *,
    years_range: int = 5,
) -> dict[str, Any]:
    """单个指标的 CUSUM 控制图：累积和 + ±h 阈值线 + 触发点。"""
    go, pio = _try_import_plotly()
    if go is None or pio is None:
        return {"json": "", "placeholder": "Plotly 未安装，跳过 CUSUM 控制图。", "empty": True}

    pairs = _fetch_indicator_timeseries_safe(conn, code)
    years, values = _split_years_values(pairs)
    if len(values) < 2:
        return {"json": "", "placeholder": f"{code} 数据点不足，跳过 CUSUM。", "empty": True}

    try:
        cfg = get_cusum_config(code)
    except Exception:
        cfg = None

    k = cfg.k if cfg is not None else 0.5
    h = cfg.h if cfg is not None else 4.0
    mu0 = sum(values[: max(1, len(values) // 3)]) / max(1, len(values) // 3)
    try:
        result = two_sided_cusum(values, k=k, h=h, mu=mu0, sigma=None)
        upper, lower, _max_series, trigger_idx, _trigger_side = result
    except Exception:
        return {"json": "", "placeholder": f"{code} CUSUM 计算失败。", "empty": True}

    traces = [
        go.Scatter(
            x=years,
            y=upper,
            mode="lines",
            name="S+（上侧累积和）",
            line=dict(color="#1cb0a6", width=2),
        ),
        go.Scatter(
            x=years,
            y=[-v for v in lower],
            mode="lines",
            name="S-（下侧累积和取反）",
            line=dict(color="#3a6cff", width=2),
        ),
        go.Scatter(
            x=years,
            y=[h] * len(years),
            mode="lines",
            name=f"+h={h:.2f} 阈值",
            line=dict(color="#e23a3a", dash="dash", width=1.5),
        ),
        go.Scatter(
            x=years,
            y=[-h] * len(years),
            mode="lines",
            name=f"-h={h:.2f} 阈值",
            line=dict(color="#e23a3a", dash="dash", width=1.5),
        ),
    ]
    annotations: list[dict[str, Any]] = []
    if trigger_idx is not None:
        annotations.append(dict(
            x=years[trigger_idx],
            y=max(upper[trigger_idx], -lower[trigger_idx]),
            text=f"漂移触发 {years[trigger_idx]}",
            showarrow=True,
            arrowhead=2,
            ax=0,
            ay=-30,
            bgcolor="rgba(255,255,255,0.85)",
            bordercolor="#e23a3a",
            borderwidth=1,
            font=dict(color="#e23a3a", size=11),
        ))

    layout = go.Layout(
        title=dict(
            text=f"CUSUM 控制图：{code} {meta.get('name', code)}（k={k}, h={h}）",
            x=0.5,
        ),
        xaxis=dict(title="年度", type="linear"),
        yaxis=dict(title="累积和"),
        hovermode="closest",
        template="plotly_white",
        legend=dict(orientation="h", y=-0.2),
        annotations=annotations,
        margin=dict(l=60, r=20, t=60, b=80),
    )
    fig = go.Figure(data=traces, layout=layout)
    return {
        "json": _figure_to_json(fig, pio),
        "placeholder": "",
        "empty": False,
    }


def _build_zscore_figure(
    conn: sqlite3.Connection | None,
    code: str,
    meta: Mapping[str, str],
) -> dict[str, Any]:
    """单个指标的 YoY z-score 控制图：z 序列 + ±threshold 参考线。"""
    go, pio = _try_import_plotly()
    if go is None or pio is None:
        return {"json": "", "placeholder": "Plotly 未安装，跳过 z-score 控制图。", "empty": True}

    pairs = _fetch_indicator_timeseries_safe(conn, code)
    years, values = _split_years_values(pairs)
    if len(values) < 3:
        return {"json": "", "placeholder": f"{code} 数据点不足，跳过 z-score。", "empty": True}

    try:
        cfg = get_jump_config_for_indicator(code)
        threshold = cfg.yoy_threshold
    except Exception:
        threshold = 2.5

    try:
        points = zscore_yoy(values, years=years, threshold=threshold)
    except Exception:
        return {"json": "", "placeholder": f"{code} z-score 计算失败。", "empty": True}

    z_years = [p.year for p in points]
    z_values = [float(p.z) if _safe_float(p.z) is not None else 0.0 for p in points]
    triggered = [p.detected for p in points]

    traces = [
        go.Bar(
            x=z_years,
            y=z_values,
            name="YoY z-score",
            marker=dict(
                color=[BAND_COLOR_HEX[SEVERITY_BAND_HIGH] if t else "#9bb4c7" for t in triggered],
                line=dict(color="#445566", width=0.5),
            ),
            hovertemplate="%{x}<br>z=%{y:.2f}<br>触发：%{customdata}",
            customdata=["是" if t else "否" for t in triggered],
        ),
        go.Scatter(
            x=z_years,
            y=[threshold] * len(z_years),
            mode="lines",
            name=f"+阈值 {threshold:.2f}",
            line=dict(color="#e23a3a", dash="dash", width=1.5),
        ),
        go.Scatter(
            x=z_years,
            y=[-threshold] * len(z_years),
            mode="lines",
            name=f"-阈值 {threshold:.2f}",
            line=dict(color="#e23a3a", dash="dash", width=1.5),
        ),
    ]
    annotations: list[dict[str, Any]] = []
    for yr, zv, t in zip(z_years, z_values, triggered):
        if t:
            annotations.append(dict(
                x=yr,
                y=zv,
                text=f"{yr} z={zv:.2f}",
                showarrow=True,
                arrowhead=2,
                ax=0,
                ay=-25,
                bgcolor="rgba(255,255,255,0.85)",
                bordercolor="#e23a3a",
                borderwidth=1,
                font=dict(color="#e23a3a", size=10),
            ))
    layout = go.Layout(
        title=dict(
            text=f"YoY z-score 控制图：{code} {meta.get('name', code)}（阈值 {threshold:.2f}）",
            x=0.5,
        ),
        xaxis=dict(title="年度", type="linear"),
        yaxis=dict(title="YoY z-score"),
        hovermode="closest",
        template="plotly_white",
        legend=dict(orientation="h", y=-0.2),
        annotations=annotations,
        margin=dict(l=60, r=20, t=60, b=80),
    )
    fig = go.Figure(data=traces, layout=layout)
    return {
        "json": _figure_to_json(fig, pio),
        "placeholder": "",
        "empty": False,
    }


def _build_anomaly_scatter(
    anomalies: Sequence[dict[str, Any]],
    *,
    year: int,
    indicator_codes: Sequence[str],
) -> dict[str, Any]:
    """异常散点：(year, indicator_idx, severity)，颜色按 anomaly_type。"""
    go, pio = _try_import_plotly()
    if go is None or pio is None:
        return {"json": "", "placeholder": "Plotly 未安装，跳过异常散点。", "empty": True}
    if not anomalies:
        return {"json": "", "placeholder": "无异常可绘制。", "empty": True}

    code_to_idx = {c: i for i, c in enumerate(indicator_codes)}
    by_type: dict[str, list[dict[str, Any]]] = {}
    for a in anomalies:
        yr = _coerce_year(a.get("year"))
        code = a.get("indicator_code")
        sev = _safe_float(a.get("severity"))
        atype = a.get("anomaly_type") or "unknown"
        if yr is None or not code or sev is None:
            continue
        idx = code_to_idx.get(code, -1)
        if idx < 0:
            # 落库中存在的指标不在 indicator_codes 列表里也仍然画：补到末尾
            if code not in code_to_idx:
                code_to_idx[code] = len(code_to_idx)
                indicator_codes_list = list(indicator_codes) + [code]
            else:
                indicator_codes_list = list(indicator_codes)
            idx = code_to_idx[code]
        else:
            indicator_codes_list = list(indicator_codes)
        by_type.setdefault(atype, []).append({
            "year": yr,
            "code": code,
            "idx": idx,
            "severity": sev,
            "rule_id": a.get("rule_id") or "",
            "band": _band_for_severity(sev),
            "name_cn": ANOMALY_TYPE_CN.get(atype, atype),
        })

    if not by_type:
        return {"json": "", "placeholder": "无异常可绘制。", "empty": True}

    traces: list[Any] = []
    for atype, items in by_type.items():
        color = ANOMALY_TYPE_COLOR_HEX.get(atype, "#888888")
        traces.append(go.Scatter(
            x=[it["year"] for it in items],
            y=[it["idx"] for it in items],
            mode="markers",
            name=ANOMALY_TYPE_CN.get(atype, atype),
            marker=dict(
                size=[max(6, min(24, it["severity"] * 2.5)) for it in items],
                color=color,
                opacity=0.75,
                line=dict(color="#222", width=0.5),
            ),
            hovertemplate=(
                "<b>%{customdata[name_cn]}</b><br>"
                "指标：%{customdata[code]}<br>"
                "年度：%{x}<br>"
                "严重度：%{customdata[severity]:.2f}（%{customdata[band]}）<br>"
                "规则：%{customdata[rule_id]}"
                "<extra></extra>"
            ),
            customdata=items,
        ))

    layout = go.Layout(
        title=dict(text=f"异常散点（目标年 {year} 高亮）", x=0.5),
        xaxis=dict(title="年度", type="linear"),
        yaxis=dict(
            title="指标",
            tickmode="array",
            tickvals=list(range(len(indicator_codes_list))),
            ticktext=[f"{c}" for c in indicator_codes_list],
            automargin=True,
        ),
        hovermode="closest",
        template="plotly_white",
        legend=dict(orientation="h", y=-0.2),
        margin=dict(l=140, r=20, t=60, b=80),
        shapes=[
            dict(
                type="line",
                x0=year, x1=year,
                y0=-0.5, y1=len(indicator_codes_list) - 0.5,
                line=dict(color="#e23a3a", dash="dash", width=1.5),
            )
        ],
    )
    fig = go.Figure(data=traces, layout=layout)
    return {
        "json": _figure_to_json(fig, pio),
        "placeholder": "",
        "empty": False,
    }


# ---------------------------------------------------------------------------
# 摘要区块
# ---------------------------------------------------------------------------


def _build_summary_block(
    *,
    year: int,
    anomalies: Sequence[dict[str, Any]],
    top_result: TopInconsistenciesResult | None,
    meta_audit_summary: Mapping[str, Any] | None,
    forecast_result: Any | None,
    n_indicators_trend: int,
    n_indicators_cusum: int,
    n_indicators_zscore: int,
) -> dict[str, Any]:
    by_type: dict[str, int] = {}
    by_band: dict[str, int] = {b: 0 for b in BAND_CN}
    for a in anomalies:
        t = a.get("anomaly_type") or "unknown"
        by_type[t] = by_type.get(t, 0) + 1
        sev = _safe_float(a.get("severity"))
        band = _band_for_severity(sev)
        by_band[band] = by_band.get(band, 0) + 1
    return {
        "year": year,
        "total_anomalies": len(anomalies),
        "by_type": by_type,
        "by_type_cn": {ANOMALY_TYPE_CN.get(k, k): v for k, v in by_type.items()},
        "by_band": by_band,
        "by_band_cn": {BAND_CN[k]: v for k, v in by_band.items()},
        "indicators_trend": n_indicators_trend,
        "indicators_cusum": n_indicators_cusum,
        "indicators_zscore": n_indicators_zscore,
        "top_total_scanned": top_result.total_anomalies_scanned if top_result else 0,
        "top_indicators_aggregated": top_result.indicators_aggregated if top_result else 0,
        "top_by_priority": top_result.by_priority if top_result else {},
        "meta_status": (meta_audit_summary or {}).get("status", "—") if meta_audit_summary else "—",
        "meta_coverage_pct": (meta_audit_summary or {}).get("indicator_coverage_pct", None) if meta_audit_summary else None,
        "meta_jaccard": (meta_audit_summary or {}).get("consistency_jaccard", None) if meta_audit_summary else None,
        "forecast_n_indicators": getattr(forecast_result, "n_indicators", 0) if forecast_result else 0,
        "forecast_n_with_history": getattr(forecast_result, "n_with_history", 0) if forecast_result else 0,
        "forecast_target_year": getattr(forecast_result, "target_year", None) if forecast_result else None,
        "forecast_method": getattr(forecast_result, "method", None) if forecast_result else None,
    }


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def build_figures(
    year: int,
    *,
    conn: sqlite3.Connection | None = None,
    anomalies: Sequence[Any] | None = None,
    top_result: TopInconsistenciesResult | None = None,
    meta_audit_summary: Mapping[str, Any] | None = None,
    forecast_result: Any | None = None,
    meta_dir: str | None = None,
    n_indicators_trend: int = DEFAULT_TREND_INDICATOR_COUNT,
    n_indicators_cusum: int = DEFAULT_CUSUM_INDICATOR_COUNT,
    n_indicators_zscore: int = DEFAULT_JUMP_INDICATOR_COUNT,
    top_n: int = DEFAULT_TOP_N,
) -> dict[str, Any]:
    """把所有图表 + 摘要拼成 ``context`` 字典，供模板渲染。

    返回结构::

        {
          "year": int,
          "summary": {...},
          "trend": {"json": str, "placeholder": str, "empty": bool},
          "cusum": [{"code": str, "meta": {...}, "figure": {...}}, ...],
          "zscore": [{"code": str, "meta": {...}, "figure": {...}}, ...],
          "scatter": {"json": str, "placeholder": str, "empty": bool},
          "top": {"rows": [...], "total_scanned": int, "by_priority": {...}},
          "plotly_cdn": str,
        }
    """
    # 归一化 anomalies
    norm_anoms = _normalize_anomalies(anomalies)
    if top_result is None:
        try:
            top_result = top_inconsistencies(
                anomalies=norm_anoms or None,
                conn=conn,
                n=top_n,
                year=year,
                meta_dir=meta_dir,
            )
        except Exception:
            top_result = None

    # 多年趋势：优先有异常的指标
    all_codes = _list_indicators_with_facts_safe(conn)
    chosen = _top_indicators_for_trend(norm_anoms, all_codes, n=n_indicators_trend)
    indicator_meta = _indicator_meta_for(chosen, meta_dir)

    trend_fig = _build_trend_figure(conn, chosen, indicator_meta, year=year)

    # CUSUM 控制图：选前 N 个（默认 3 个）
    cusum_blocks: list[dict[str, Any]] = []
    cusum_codes = chosen[: max(0, n_indicators_cusum)]
    for code in cusum_codes:
        meta = indicator_meta.get(code, {"name": code})
        fig = _build_cusum_figure(conn, code, meta)
        if not fig["empty"]:
            cusum_blocks.append({"code": code, "meta": meta, "figure": fig})

    # z-score 控制图
    zscore_blocks: list[dict[str, Any]] = []
    zscore_codes = chosen[: max(0, n_indicators_zscore)]
    for code in zscore_codes:
        meta = indicator_meta.get(code, {"name": code})
        fig = _build_zscore_figure(conn, code, meta)
        if not fig["empty"]:
            zscore_blocks.append({"code": code, "meta": meta, "figure": fig})

    # 异常散点
    scatter = _build_anomaly_scatter(norm_anoms, year=year, indicator_codes=chosen)

    # TOP N 表格
    if top_result is not None:
        top_dict = top_result.to_dict()
        top_rows = top_dict.get("rows", [])
    else:
        top_rows = []

    summary = _build_summary_block(
        year=year,
        anomalies=norm_anoms,
        top_result=top_result,
        meta_audit_summary=meta_audit_summary,
        forecast_result=forecast_result,
        n_indicators_trend=len(chosen),
        n_indicators_cusum=len(cusum_blocks),
        n_indicators_zscore=len(zscore_blocks),
    )

    return {
        "year": year,
        "summary": summary,
        "trend": trend_fig,
        "cusum": cusum_blocks,
        "zscore": zscore_blocks,
        "scatter": scatter,
        "top": {
            "rows": top_rows,
            "total_scanned": summary["top_total_scanned"],
            "indicators_aggregated": summary["top_indicators_aggregated"],
            "by_priority": summary["top_by_priority"],
        },
        "plotly_cdn": DEFAULT_PLOTLY_CDN,
        "indicators_in_meta": indicator_meta,
    }


def _render_html(
    context: Mapping[str, Any],
    *,
    template_path: str | None = None,
) -> str:
    """把 context 用 Jinja2 模板渲染成 HTML 字符串。"""
    template_dir = Path(_template_dir_default())
    template_name = template_path or _template_path_default()
    if not template_dir.exists():
        # 在脚本所在目录查找
        alt = Path(__file__).resolve().parent.parent / _template_dir_default()
        template_dir = alt if alt.exists() else template_dir
    env = Environment(
        loader=FileSystemLoader(str(template_dir)),
        autoescape=select_autoescape(disabled_extensions=("html",)),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    try:
        tpl = env.get_template(template_name)
    except Exception as e:
        raise FileNotFoundError(
            f"HTML 看板模板未找到：{template_dir / template_name}（{e}）"
        ) from e
    return tpl.render(**context)


def render(
    year: int,
    out_path: str | Path | None = None,
    *,
    conn: sqlite3.Connection | None = None,
    anomalies: Sequence[Any] | None = None,
    top_result: TopInconsistenciesResult | None = None,
    meta_audit_summary: Mapping[str, Any] | None = None,
    forecast_result: Any | None = None,
    meta_dir: str | None = None,
    reports_dir: str | None = None,
    template_path: str | None = None,
    n_indicators_trend: int = DEFAULT_TREND_INDICATOR_COUNT,
    n_indicators_cusum: int = DEFAULT_CUSUM_INDICATOR_COUNT,
    n_indicators_zscore: int = DEFAULT_JUMP_INDICATOR_COUNT,
    top_n: int = DEFAULT_TOP_N,
) -> HtmlBoardResult:
    """生成单文件 HTML 看板（Plotly + 内联 Plotly.js CDN）。

    参数
    ----
    year : int
        目标年度（高亮在散点 / 趋势线上）。
    out_path : str | Path | None
        完整输出路径；为 None 时 ``reports/national_perf_audit_<year>.html``。
    conn : sqlite3.Connection | None
        数据库连接；为 None 时只消费 ``anomalies`` / ``top_result`` 等外部输入。
    anomalies : Sequence | None
        Anomaly / dict 混合输入；缺省从 conn 通过 ``list_anomalies`` 拉取。
    其余参数与 ``build_figures`` / ``report.build_markdown_report`` 一致。

    返回
    ----
    HtmlBoardResult
    """
    # 1) 加载 anomalies（conn 给定时）
    norm_anoms: list[dict[str, Any]] = []
    if anomalies is None and conn is not None:
        try:
            norm_anoms = list_anomalies(conn, year=year) or []
        except Exception:
            norm_anoms = []
    else:
        norm_anoms = _normalize_anomalies(anomalies)

    # 2) 拉 meta_audit / forecast（如缺省）
    if meta_audit_summary is None and conn is not None:
        try:
            from .meta_audit import self_check as _self_check  # 局部导入避免循环
            res = _self_check(conn, meta_dir=meta_dir)
            meta_audit_summary = res.to_dict()
        except Exception:
            meta_audit_summary = None

    if forecast_result is None and conn is not None:
        try:
            from .forecast import forecast_all_indicators  # 局部导入
            forecast_result = forecast_all_indicators(
                conn,
                target_year=year + 1,
                meta_dir=meta_dir,
            )
        except Exception:
            forecast_result = None

    # 3) 拼 context
    context = build_figures(
        year=year,
        conn=conn,
        anomalies=norm_anoms,
        top_result=top_result,
        meta_audit_summary=meta_audit_summary,
        forecast_result=forecast_result,
        meta_dir=meta_dir,
        n_indicators_trend=n_indicators_trend,
        n_indicators_cusum=n_indicators_cusum,
        n_indicators_zscore=n_indicators_zscore,
        top_n=top_n,
    )

    # 4) 渲染
    html_text = _render_html(context, template_path=template_path)

    # 5) 落盘
    if out_path is None:
        out_dir = Path(reports_dir or _reports_dir_default())
        out_path = out_dir / DEFAULT_REPORT_FILENAME.format(year=year)
    out_path = Path(out_path)
    if out_path.is_dir() or (not out_path.exists() and out_path.suffix == ""):
        # 传入的是目录（或预期为目录但尚未存在）→ 拼上默认文件名
        out_path = out_path / DEFAULT_REPORT_FILENAME.format(year=year)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_text, encoding="utf-8")

    sections_present = ["summary", "trend"]
    if context["cusum"]:
        sections_present.append("cusum")
    if context["zscore"]:
        sections_present.append("zscore")
    if not context["scatter"]["empty"]:
        sections_present.append("scatter")
    if context["top"]["rows"]:
        sections_present.append("top")
    if meta_audit_summary:
        sections_present.append("meta_audit")
    if forecast_result is not None:
        sections_present.append("forecast")

    return HtmlBoardResult(
        year=year,
        out_path=out_path,
        generated_at=_now_iso(),
        sections=tuple(sections_present),
        n_figures=1 + len(context["cusum"]) + len(context["zscore"]) + (0 if context["scatter"]["empty"] else 1),
        n_indicators_trend=context["summary"]["indicators_trend"],
        n_indicators_cusum=context["summary"]["indicators_cusum"],
        n_indicators_zscore=context["summary"]["indicators_zscore"],
        n_anomalies=context["summary"]["total_anomalies"],
    )


# ---------------------------------------------------------------------------
# __all__
# ---------------------------------------------------------------------------

__all__ = [
    # 常量
    "DEFAULT_REPORT_DIRNAME",
    "DEFAULT_REPORT_FILENAME",
    "DEFAULT_TEMPLATE_FILENAME",
    "DEFAULT_TREND_INDICATOR_COUNT",
    "DEFAULT_CUSUM_INDICATOR_COUNT",
    "DEFAULT_JUMP_INDICATOR_COUNT",
    "DEFAULT_TOP_N",
    "DEFAULT_PLOTLY_CDN",
    "BAND_CN",
    "BAND_COLOR_HEX",
    "ANOMALY_TYPE_COLOR_HEX",
    # 数据类
    "HtmlBoardResult",
    # 主入口
    "build_figures",
    "render",
    # 子构造器（便于测试 / CLI 复用）
    "_build_trend_figure",
    "_build_cusum_figure",
    "_build_zscore_figure",
    "_build_anomaly_scatter",
    "_build_summary_block",
    # 工具
    "_normalize_anomalies",
    "_band_for_severity",
    "_split_years_values",
    "_coerce_year",
    "_safe_float",
    "_top_indicators_for_trend",
    "_indicator_meta_for",
    "_render_html",
]