"""Markdown 简报生成器（任务 22）。

把异常 + 排行榜 + 工具自检 + 预测 + 整改建议汇总成一份 **Markdown 简报**
（可粘贴进院长办公会 / 医务科周会 / 信息科例会），输出到 ``reports/national_perf_audit_<year>.md``。

设计要点
========

1. **多源汇总，不重新计算严重度**：直接消费 ``timeseries_anomaly.list_anomalies``
   返回的 dict 列表 + ``ranking.top_inconsistencies`` 的 TOP N + ``meta_audit.self_check``
   的工具自检结果 + ``forecast.forecast_all_indicators`` 的下一年预测。
2. **零外部 API 依赖**：纯本地 Python + Jinja2 模板 ``templates/report.md.j2``，
   无 LLM 调用，无网络。
3. **章节稳定**：摘要 / 同表异常 / 跨表异常 / 跨年异常 / 排行榜 / 工具自检 /
   下一年预测 / 整改清单 / 附录。空章节输出 ``_no_data.md`` 子模板块兜底。
4. **可独立运行**：``build_markdown_report(year, out_path, ...)`` 一步到位；
   也可单独使用 ``render_markdown(context)`` 拿到 Markdown 字符串。
5. **异常缺失兜底**：``conn=None`` 或 ``anomalies`` 为空时仍输出可读 Markdown，
   各章节标题保留并标注「无数据」。
6. **防御性序列化**：``list_anomalies`` 返回的 dict 已含 JSON 化字段
   （``score_breakdown`` / ``evidence`` / ``attribution``），直接转字符串即可。
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from jinja2 import Environment, FileSystemLoader, select_autoescape

from .indicators_meta import load_indicators
from .ranking import (
    ANOMALY_TYPE_CN,
    DEFAULT_TOP_N,
    TopInconsistenciesResult,
    top_inconsistencies,
)
from .timeseries_anomaly import (
    ANOMALY_CUSUM,
    ANOMALY_EWMA,
    ANOMALY_JUMP,
    ANOMALY_MISSING,
    ANOMALY_MOM_JUMP,
    ANOMALY_RECONCILIATION,
    ANOMALY_VARIANCE_CHANGE,
    ANOMALY_YOY_JUMP,
    Anomaly,
    list_anomalies,
)


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

DEFAULT_REPORT_DIRNAME = "reports"
DEFAULT_REPORT_FILENAME = "national_perf_audit_{year}.md"
DEFAULT_TEMPLATE_FILENAME = "report.md.j2"
DEFAULT_FIX_LIST_TOP_N = 10  # 整改清单 TOP N（按异常数排序）
DEFAULT_FIX_LIST_MIN_COUNT = 1  # 至少 1 条异常才纳入整改清单

# 异常类型 → 章节分桶
_INTRA_TABLE_TYPES: frozenset[str] = frozenset({ANOMALY_RECONCILIATION})
_CROSS_TABLE_TYPES: frozenset[str] = frozenset({ANOMALY_RECONCILIATION})
_TIMESERIES_TYPES: frozenset[str] = frozenset(
    {
        ANOMALY_CUSUM,
        ANOMALY_EWMA,
        ANOMALY_VARIANCE_CHANGE,
        ANOMALY_YOY_JUMP,
        ANOMALY_MOM_JUMP,
        ANOMALY_JUMP,
        ANOMALY_MISSING,
    }
)


# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MarkdownBriefResult:
    """``build_markdown_report`` 的结构化结果。"""

    year: int
    out_path: Path
    generated_at: str
    total_anomalies: int
    sections: tuple[str, ...]


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _reports_dir_default(out_dir: str | Path | None = None) -> Path:
    if out_dir is None:
        return Path(__file__).resolve().parent.parent / DEFAULT_REPORT_DIRNAME
    return Path(out_dir)


def _template_dir_default() -> Path:
    return Path(__file__).resolve().parent.parent / "templates"


def _template_path_default() -> Path:
    return _template_dir_default() / DEFAULT_TEMPLATE_FILENAME


def _anomaly_type_cn(at: str) -> str:
    return ANOMALY_TYPE_CN.get(at, at)


def _normalize_anomalies(
    anomalies: Sequence[Anomaly | Mapping[str, Any]] | None,
) -> list[dict[str, Any]]:
    """把 Anomaly / dict 列表统一转 dict 列表。"""
    out: list[dict[str, Any]] = []
    if not anomalies:
        return out
    for a in anomalies:
        if isinstance(a, Anomaly):
            out.append(a.to_dict())
        elif isinstance(a, Mapping):
            out.append(dict(a))
        else:
            # 防御性：未知类型尝试 dict() 转换
            try:
                out.append(dict(a))
            except Exception:
                continue
    return out


def _split_anomalies_by_type(
    anomalies: Sequence[Mapping[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """按 anomaly_type 分桶；空类型归 __unknown__。"""
    bucket: dict[str, list[dict[str, Any]]] = {}
    for a in anomalies:
        t = (a.get("anomaly_type") or "").strip() or "__unknown__"
        bucket.setdefault(t, []).append(dict(a))
    return bucket


def _safe_int(v: Any, default: int = 0) -> int:
    try:
        if v is None or v == "":
            return default
        return int(v)
    except (TypeError, ValueError):
        return default


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        if v is None or v == "":
            return default
        x = float(v)
        if x != x:  # NaN
            return default
        return x
    except (TypeError, ValueError):
        return default


def _band_for_severity(severity: float) -> str:
    s = _safe_float(severity, 0.0)
    if s < 3.0:
        return "low"
    if s < 6.0:
        return "medium"
    if s < 8.0:
        return "high"
    return "critical"


def _safe_indicator_info(code: str, table: Mapping[str, Any]) -> dict[str, str]:
    """从 indicators_meta 查 名称 / 中文维度 / 责任科室；缺失返空串。"""
    if not code:
        return {"name": "", "dimension_cn": "", "responsible_dept": ""}
    ind = table.get(code)
    if ind is None:
        return {"name": "", "dimension_cn": "", "responsible_dept": ""}
    return {
        "name": getattr(ind, "name", "") or "",
        "dimension_cn": getattr(ind, "dimension_cn", "") or "",
        "responsible_dept": getattr(ind, "responsible_dept", "") or "",
    }


# ---------------------------------------------------------------------------
# 章节构造
# ---------------------------------------------------------------------------


def _build_summary_block(
    *,
    year: int,
    anomalies: Sequence[Mapping[str, Any]],
    by_type: Mapping[str, int],
    by_band: Mapping[str, int],
    indicators_scanned: int,
    top_result: TopInconsistenciesResult | None,
    meta_audit_summary: Mapping[str, Any] | None,
    forecast_notes: tuple[str, ...],
    sections_present: tuple[str, ...],
) -> dict[str, Any]:
    """构造「摘要」章节 context。"""
    return {
        "year": year,
        "total_anomalies": len(anomalies),
        "by_type": [
            {"type": k, "type_cn": _anomaly_type_cn(k), "count": v}
            for k, v in sorted(by_type.items(), key=lambda kv: -kv[1])
        ],
        "by_band": [
            {"band": k, "count": v}
            for k, v in by_band.items()
        ],
        "indicators_scanned": indicators_scanned,
        "top_n": len(top_result.rows) if top_result is not None else 0,
        "top_p0_count": (top_result.by_priority.get("P0", 0) if top_result is not None else 0),
        "meta_coverage_pct": (
            _safe_float(meta_audit_summary.get("coverage_pct"), 0.0)
            if meta_audit_summary
            else None
        ),
        "meta_status": (meta_audit_summary.get("status") if meta_audit_summary else None),
        "forecast_notes": list(forecast_notes),
        "sections_present": list(sections_present),
    }


def _build_reconciliation_section(
    *,
    label: str,
    anomalies: Sequence[Mapping[str, Any]],
    table: Mapping[str, Any],
) -> dict[str, Any]:
    """同表/跨表勾稽章节 context。"""
    rows = []
    for a in anomalies:
        sev = _safe_float(a.get("severity"), 0.0)
        info = _safe_indicator_info(a.get("indicator_code", ""), table)
        rows.append(
            {
                "indicator_code": a.get("indicator_code", ""),
                "indicator_name": info["name"],
                "dimension_cn": info["dimension_cn"],
                "responsible_dept": info["responsible_dept"],
                "rule_id": a.get("rule_id", ""),
                "severity": round(sev, 2),
                "band": _band_for_severity(sev),
                "attribution_text": a.get("attribution_text", ""),
                "year": a.get("year", ""),
            }
        )
    rows.sort(
        key=lambda r: (-float(r["severity"]), r["indicator_code"], r["rule_id"])
    )
    return {"label": label, "rows": rows, "count": len(rows)}


def _build_timeseries_section(
    *,
    anomalies: Sequence[Mapping[str, Any]],
    table: Mapping[str, Any],
) -> dict[str, Any]:
    """跨年 SPC / 缺数 章节 context（按异常类型分小节）。"""
    grouped = _split_anomalies_by_type(anomalies)
    sub_sections = []
    for t in (
        ANOMALY_CUSUM,
        ANOMALY_EWMA,
        ANOMALY_VARIANCE_CHANGE,
        ANOMALY_YOY_JUMP,
        ANOMALY_MOM_JUMP,
        ANOMALY_JUMP,
        ANOMALY_MISSING,
    ):
        items = grouped.get(t, [])
        if not items:
            continue
        rows = []
        for a in items:
            sev = _safe_float(a.get("severity"), 0.0)
            info = _safe_indicator_info(a.get("indicator_code", ""), table)
            rows.append(
                {
                    "indicator_code": a.get("indicator_code", ""),
                    "indicator_name": info["name"],
                    "dimension_cn": info["dimension_cn"],
                    "responsible_dept": info["responsible_dept"],
                    "severity": round(sev, 2),
                    "band": _band_for_severity(sev),
                    "attribution_text": a.get("attribution_text", ""),
                    "year": a.get("year", ""),
                    "rule_id": a.get("rule_id", ""),
                }
            )
        rows.sort(
            key=lambda r: (-float(r["severity"]), r["indicator_code"])
        )
        sub_sections.append(
            {
                "anomaly_type": t,
                "anomaly_type_cn": _anomaly_type_cn(t),
                "rows": rows,
                "count": len(rows),
            }
        )
    return {"sub_sections": sub_sections, "count": len(anomalies)}


def _build_ranking_section(
    top_result: TopInconsistenciesResult | None,
) -> dict[str, Any]:
    """TOP N 章节 context。"""
    if top_result is None:
        return {"rows": [], "total_scanned": 0, "indicators_aggregated": 0, "by_priority": {}}
    rows = [r.to_dict() for r in top_result.rows]
    return {
        "rows": rows,
        "total_scanned": top_result.total_anomalies_scanned,
        "indicators_aggregated": top_result.indicators_aggregated,
        "by_priority": dict(top_result.by_priority),
    }


def _build_meta_audit_section(
    meta_audit_result: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """工具自检章节 context（meta_audit.self_check 返回的 to_dict）。"""
    if not meta_audit_result:
        return {"present": False}
    return {
        "present": True,
        "status": meta_audit_result.get("status", ""),
        "coverage_pct": _safe_float(meta_audit_result.get("indicator_coverage_pct"), 0.0),
        "in_meta": _safe_int(meta_audit_result.get("total_indicators_in_meta"), 0),
        "in_facts": _safe_int(meta_audit_result.get("total_indicators_in_facts"), 0),
        "expected": _safe_int(meta_audit_result.get("total_indicators_expected"), 0),
        "trigger_rate_pct": _safe_float(meta_audit_result.get("rule_trigger_rate_pct"), 0.0),
        "rules_triggered_recently": _safe_int(meta_audit_result.get("rules_triggered_recently"), 0),
        "consistency_jaccard": (
            _safe_float(meta_audit_result.get("consistency_jaccard"), 0.0)
            if meta_audit_result.get("consistency_jaccard") is not None
            else None
        ),
        "consistency_status": meta_audit_result.get("consistency_status", ""),
        "notes": list(meta_audit_result.get("notes", []) or []),
    }


def _build_forecast_section(
    forecast_result: Any,  # ForecastResult | None
) -> dict[str, Any]:
    """下一年预测章节 context。"""
    if forecast_result is None:
        return {"present": False}
    forecasts: list[dict[str, Any]] = []
    for fc in getattr(forecast_result, "forecasts", ()) or ():
        try:
            d = fc.to_dict()
        except Exception:
            continue
        # 字段归一：把 indicator_forecast.to_dict() 的字段映射到模板字段
        forecasts.append(
            {
                "code": d.get("indicator_code", ""),
                "name": d.get("indicator_name", ""),
                "dimension_cn": d.get("dimension_cn", ""),
                "dept": d.get("responsible_dept", ""),
                "unit": d.get("unit", ""),
                "method": d.get("method", ""),
                "history_years": d.get("history_years", []) or [],
                "history_values": d.get("history_values", []) or [],
                "forecast_year": d.get("forecast_year", 0),
                "forecast_value": d.get("forecast_value"),
                "lower": d.get("lower_bound"),
                "upper": d.get("upper_bound"),
                "confidence": d.get("confidence"),
            }
        )
    # 默认按 forecast_value 降序；None 排末
    forecasts.sort(
        key=lambda d: (
            _safe_float(d.get("forecast_value"), float("-inf")) * -1
            if d.get("forecast_value") is not None
            else float("inf"),
        )
    )
    return {
        "present": True,
        "target_year": getattr(forecast_result, "target_year", 0),
        "method": getattr(forecast_result, "method", ""),
        "confidence": _safe_float(getattr(forecast_result, "confidence", 0.0), 0.0),
        "n_indicators": _safe_int(getattr(forecast_result, "n_indicators", 0), 0),
        "n_with_history": _safe_int(getattr(forecast_result, "n_with_history", 0), 0),
        "n_skipped": _safe_int(getattr(forecast_result, "n_skipped", 0), 0),
        "notes": list(getattr(forecast_result, "notes", ()) or ()),
        "forecasts": forecasts,
    }


def _build_fix_list(
    anomalies: Sequence[Mapping[str, Any]],
    table: Mapping[str, Any],
    top_n: int = DEFAULT_FIX_LIST_TOP_N,
    min_count: int = DEFAULT_FIX_LIST_MIN_COUNT,
) -> dict[str, Any]:
    """整改清单：按责任科室聚合异常，给出 P0/P1 重点 + 措施建议。"""
    bucket: dict[str, dict[str, Any]] = {}
    for a in anomalies:
        code = (a.get("indicator_code") or "").strip()
        info = _safe_indicator_info(code, table)
        dept = info["responsible_dept"] or "（未指定）"
        sev = _safe_float(a.get("severity"), 0.0)
        band = _band_for_severity(sev)
        d = bucket.setdefault(
            dept,
            {
                "dept": dept,
                "count": 0,
                "max_severity": 0.0,
                "sum_severity": 0.0,
                "indicators": set(),
                "indicator_names": set(),
                "anomaly_types": set(),
                "p0": 0,
                "p1": 0,
                "p2": 0,
                "p3": 0,
                "high_critical": 0,
            },
        )
        d["count"] += 1
        d["sum_severity"] += sev
        if sev > d["max_severity"]:
            d["max_severity"] = sev
        if code:
            d["indicators"].add(code)
            if info["name"]:
                d["indicator_names"].add(info["name"])
        at = (a.get("anomaly_type") or "").strip()
        if at:
            d["anomaly_types"].add(at)
        if sev >= 8.0:
            d["p0"] += 1
            d["high_critical"] += 1
        elif sev >= 6.0:
            d["p1"] += 1
            d["high_critical"] += 1
        elif sev >= 3.0:
            d["p2"] += 1
        else:
            d["p3"] += 1

    rows = []
    for d in bucket.values():
        if d["count"] < min_count:
            continue
        # 整改建议：根据 high_critical / 异常类型 给一句通用模板（无 LLM）
        if d["high_critical"] >= 1:
            priority = "P0（48 小时内反馈）"
            suggestion = (
                f"含 {d['high_critical']} 条高 / 严重异常，建议分管院长牵头，"
                "48 小时内召集医务科 / 信息科 / 病案室复核数据源头，"
                "出具书面整改方案并报院长办公会。"
            )
        elif d["p2"] >= 3:
            priority = "P1（一周内整改）"
            suggestion = (
                f"共 {d['count']} 条异常（中风险为主），建议责任科室一周内"
                "提交整改清单并报信息科备案。"
            )
        else:
            priority = "P2（两周内整改）"
            suggestion = (
                f"共 {d['count']} 条异常（多为提示级），建议责任科室两周内"
                "排查并在下月简报中反馈整改进度。"
            )
        rows.append(
            {
                "dept": d["dept"],
                "count": d["count"],
                "max_severity": round(d["max_severity"], 2),
                "p0": d["p0"],
                "p1": d["p1"],
                "p2": d["p2"],
                "p3": d["p3"],
                "high_critical": d["high_critical"],
                "indicator_codes": sorted(d["indicators"]),
                "indicator_names": sorted(d["indicator_names"]),
                "anomaly_types_cn": sorted(_anomaly_type_cn(t) for t in d["anomaly_types"]),
                "priority": priority,
                "suggestion": suggestion,
            }
        )
    rows.sort(
        key=lambda r: (
            -r["high_critical"],
            -r["p0"],
            -float(r["max_severity"]),
            -r["count"],
            r["dept"],
        )
    )
    rows = rows[: max(0, int(top_n))]
    return {"rows": rows, "total_depts": len(bucket)}


def _build_appendix(
    *,
    year: int,
    meta_dir: Path | None,
    template_path: Path,
    sections_present: tuple[str, ...],
    sections_skipped: tuple[str, ...],
) -> dict[str, Any]:
    return {
        "year": year,
        "meta_dir": str(meta_dir) if meta_dir else "",
        "template_path": str(template_path),
        "sections_present": list(sections_present),
        "sections_skipped": list(sections_skipped),
    }


# ---------------------------------------------------------------------------
# 渲染入口
# ---------------------------------------------------------------------------


def _build_context(
    *,
    year: int,
    anomalies: Sequence[Mapping[str, Any]],
    by_type: Mapping[str, int],
    by_band: Mapping[str, int],
    indicators_scanned: int,
    top_result: TopInconsistenciesResult | None,
    meta_audit_summary: Mapping[str, Any] | None,
    forecast_result: Any,
    sections_present: tuple[str, ...],
    sections_skipped: tuple[str, ...],
    intra_anomalies: Sequence[Mapping[str, Any]],
    cross_anomalies: Sequence[Mapping[str, Any]],
    timeseries_anomalies: Sequence[Mapping[str, Any]],
    table: Mapping[str, Any],
    meta_dir: Path | None,
    template_path: Path,
) -> dict[str, Any]:
    """组装完整 context，供 Jinja2 模板渲染。"""
    fix_list = _build_fix_list(anomalies, table)
    return {
        "generated_at": _now_iso(),
        "summary": _build_summary_block(
            year=year,
            anomalies=anomalies,
            by_type=by_type,
            by_band=by_band,
            indicators_scanned=indicators_scanned,
            top_result=top_result,
            meta_audit_summary=meta_audit_summary,
            forecast_notes=tuple(getattr(forecast_result, "notes", ()) or ())
            if forecast_result is not None
            else (),
            sections_present=sections_present,
        ),
        "intra_section": _build_reconciliation_section(
            label="同表勾稽",
            anomalies=intra_anomalies,
            table=table,
        ),
        "cross_section": _build_reconciliation_section(
            label="跨表勾稽",
            anomalies=cross_anomalies,
            table=table,
        ),
        "timeseries_section": _build_timeseries_section(
            anomalies=timeseries_anomalies,
            table=table,
        ),
        "ranking_section": _build_ranking_section(top_result),
        "meta_audit_section": _build_meta_audit_section(meta_audit_summary),
        "forecast_section": _build_forecast_section(forecast_result),
        "fix_list": fix_list,
        "appendix": _build_appendix(
            year=year,
            meta_dir=meta_dir,
            template_path=template_path,
            sections_present=sections_present,
            sections_skipped=sections_skipped,
        ),
    }


def _render_markdown(context: Mapping[str, Any], template_path: Path) -> str:
    """用 Jinja2 渲染 Markdown 字符串。"""
    if not template_path.exists():
        raise FileNotFoundError(f"模板不存在：{template_path}")
    env = Environment(
        loader=FileSystemLoader(str(template_path.parent)),
        autoescape=select_autoescape(disabled_extensions=("md",), default=False),
        trim_blocks=False,
        lstrip_blocks=False,
    )
    tpl = env.get_template(template_path.name)
    return tpl.render(**context)


def render_markdown(
    *,
    year: int,
    anomalies: Sequence[Anomaly | Mapping[str, Any]] | None = None,
    top_result: TopInconsistenciesResult | None = None,
    meta_audit_summary: Mapping[str, Any] | None = None,
    forecast_result: Any = None,
    indicators_scanned: int = 0,
    meta_dir: str | Path | None = None,
    template_path: str | Path | None = None,
) -> str:
    """返回 Markdown 字符串（不写文件）。"""
    norm = _normalize_anomalies(anomalies)
    by_type: dict[str, int] = {}
    by_band: dict[str, int] = {"low": 0, "medium": 0, "high": 0, "critical": 0}
    for a in norm:
        t = (a.get("anomaly_type") or "").strip() or "__unknown__"
        by_type[t] = by_type.get(t, 0) + 1
        sev = _safe_float(a.get("severity"), 0.0)
        by_band[_band_for_severity(sev)] += 1

    grouped = _split_anomalies_by_type(norm)
    intra_anomalies = grouped.get(ANOMALY_RECONCILIATION, [])  # 注：勾稽合并存储
    cross_anomalies = []  # 同 anomaly_type 字段，没有细分 intra/cross 列
    timeseries_anomalies = []
    for t in _TIMESERIES_TYPES:
        timeseries_anomalies.extend(grouped.get(t, []))

    # 区分同表 / 跨表勾稽：依据 evidence['rule_type'] 是否为 'cross_table'
    bucket_intra: list[dict[str, Any]] = []
    bucket_cross: list[dict[str, Any]] = []
    for a in intra_anomalies:
        ev = a.get("evidence") or {}
        rule_type = ev.get("rule_type") if isinstance(ev, dict) else None
        if rule_type == "cross_table":
            bucket_cross.append(a)
        else:
            bucket_intra.append(a)

    try:
        table = load_indicators(meta_dir)
    except Exception:
        table = {}

    sections_present = ("summary", "intra", "cross", "timeseries", "ranking", "fix_list", "appendix")
    sections_skipped: list[str] = []
    if meta_audit_summary:
        sections_present = sections_present + ("meta_audit",)
    else:
        sections_skipped.append("meta_audit")
    if forecast_result is not None:
        sections_present = sections_present + ("forecast",)
    else:
        sections_skipped.append("forecast")

    template_path_p = Path(template_path) if template_path else _template_path_default()
    context = _build_context(
        year=int(year),
        anomalies=norm,
        by_type=by_type,
        by_band=by_band,
        indicators_scanned=int(indicators_scanned),
        top_result=top_result,
        meta_audit_summary=meta_audit_summary,
        forecast_result=forecast_result,
        sections_present=tuple(sections_present),
        sections_skipped=tuple(sections_skipped),
        intra_anomalies=bucket_intra,
        cross_anomalies=bucket_cross,
        timeseries_anomalies=timeseries_anomalies,
        table=table,
        meta_dir=Path(meta_dir) if meta_dir else None,
        template_path=template_path_p,
    )
    return _render_markdown(context, template_path_p)


def build_markdown_report(
    year: int,
    out_path: str | Path | None = None,
    *,
    conn: sqlite3.Connection | None = None,
    anomalies: Sequence[Anomaly | Mapping[str, Any]] | None = None,
    top_n: int = DEFAULT_TOP_N,
    meta_dir: str | Path | None = None,
    template_path: str | Path | None = None,
    reports_dir: str | Path | None = None,
    include_forecast: bool = True,
    include_meta_audit: bool = True,
    forecast_method: str = "holt_winters",
    forecast_target_year: int | None = None,
) -> MarkdownBriefResult:
    """一步生成并写出 Markdown 简报。

    参数
    ----
    year:        审计年度。
    out_path:    输出路径（缺省 = ``reports/national_perf_audit_<year>.md``）。
    conn:        SQLite 连接；为 None 时仅消费 ``anomalies``。
    anomalies:   显式传入的异常列表（Anomaly 或 dict）。
    top_n:       TOP N 排行榜条数。
    meta_dir:    元数据目录（含 kpi_indicators.yaml）。
    template_path: 自定义模板路径（缺省 = templates/report.md.j2）。
    reports_dir: 输出目录（缺省 = 项目根 reports/）。
    include_forecast: 是否生成下一年预测（需 conn）。
    include_meta_audit: 是否生成工具自检（需 conn）。
    forecast_method: 预测方法（默认 holt_winters）。
    forecast_target_year: 预测目标年（缺省由 forecast 模块自动推断）。

    返回
    ----
    MarkdownBriefResult（含 out_path / 总异常数 / 章节列表）。
    """
    year_int = int(year)

    # 1) 汇总异常：anomalies 优先，缺省从 conn 读
    if anomalies is None:
        if conn is None:
            norm: list[dict[str, Any]] = []
        else:
            norm = list_anomalies(conn, year=year_int, order_by="severity", descending=True)
    else:
        norm = _normalize_anomalies(anomalies)

    # 2) TOP N 排行榜
    try:
        top_result = top_inconsistencies(
            anomalies=norm,
            n=top_n,
            year=year_int,
            meta_dir=meta_dir,
        )
    except Exception:
        top_result = None

    # 3) 工具自检（可选）
    meta_audit_summary: Mapping[str, Any] | None = None
    if include_meta_audit and conn is not None:
        try:
            from .meta_audit import self_check  # 延迟导入避免循环依赖

            ma = self_check(conn, meta_dir=meta_dir)
            meta_audit_summary = ma.to_dict()
        except Exception:
            meta_audit_summary = None

    # 4) 下一年预测（可选）
    forecast_result: Any = None
    if include_forecast and conn is not None:
        try:
            from .forecast import forecast_all_indicators  # 延迟导入

            forecast_result = forecast_all_indicators(
                conn,
                target_year=forecast_target_year,
                method=forecast_method,
                meta_dir=meta_dir,
                skip_empty=True,
            )
        except Exception:
            forecast_result = None

    # 5) 统计
    by_type: dict[str, int] = {}
    by_band: dict[str, int] = {"low": 0, "medium": 0, "high": 0, "critical": 0}
    indicators_scanned = 0
    for a in norm:
        t = (a.get("anomaly_type") or "").strip() or "__unknown__"
        by_type[t] = by_type.get(t, 0) + 1
        sev = _safe_float(a.get("severity"), 0.0)
        by_band[_band_for_severity(sev)] += 1
        code = (a.get("indicator_code") or "").strip()
        if code:
            indicators_scanned += 1
    indicators_scanned = len({a.get("indicator_code") for a in norm if a.get("indicator_code")})

    # 6) 区分同表 / 跨表 / 跨年
    grouped = _split_anomalies_by_type(norm)
    recon_all = grouped.get(ANOMALY_RECONCILIATION, [])
    bucket_intra: list[dict[str, Any]] = []
    bucket_cross: list[dict[str, Any]] = []
    for a in recon_all:
        ev = a.get("evidence") or {}
        rule_type = ev.get("rule_type") if isinstance(ev, dict) else None
        if rule_type == "cross_table":
            bucket_cross.append(a)
        else:
            bucket_intra.append(a)
    timeseries_anomalies: list[dict[str, Any]] = []
    for t in _TIMESERIES_TYPES:
        timeseries_anomalies.extend(grouped.get(t, []))

    # 7) 加载指标元数据
    try:
        table = load_indicators(meta_dir)
    except Exception:
        table = {}

    # 8) 输出路径
    if out_path is None:
        reports_dir_p = _reports_dir_default(reports_dir)
        out_path_p = reports_dir_p / DEFAULT_REPORT_FILENAME.format(year=year_int)
    else:
        out_path_p = Path(out_path)
        if out_path_p.is_dir():
            out_path_p = out_path_p / DEFAULT_REPORT_FILENAME.format(year=year_int)
    out_path_p.parent.mkdir(parents=True, exist_ok=True)

    sections_present: tuple[str, ...] = (
        "summary", "intra", "cross", "timeseries", "ranking", "fix_list", "appendix",
    )
    sections_skipped: list[str] = []
    if meta_audit_summary:
        sections_present = sections_present + ("meta_audit",)
    else:
        sections_skipped.append("meta_audit")
    if forecast_result is not None:
        sections_present = sections_present + ("forecast",)
    else:
        sections_skipped.append("forecast")

    template_path_p = Path(template_path) if template_path else _template_path_default()

    context = _build_context(
        year=year_int,
        anomalies=norm,
        by_type=by_type,
        by_band=by_band,
        indicators_scanned=indicators_scanned,
        top_result=top_result,
        meta_audit_summary=meta_audit_summary,
        forecast_result=forecast_result,
        sections_present=tuple(sections_present),
        sections_skipped=tuple(sections_skipped),
        intra_anomalies=bucket_intra,
        cross_anomalies=bucket_cross,
        timeseries_anomalies=timeseries_anomalies,
        table=table,
        meta_dir=Path(meta_dir) if meta_dir else None,
        template_path=template_path_p,
    )

    md = _render_markdown(context, template_path_p)
    out_path_p.write_text(md, encoding="utf-8")

    return MarkdownBriefResult(
        year=year_int,
        out_path=out_path_p,
        generated_at=context["generated_at"],
        total_anomalies=len(norm),
        sections=sections_present,
    )


# ---------------------------------------------------------------------------
# 包内导出
# ---------------------------------------------------------------------------


__all__ = [
    # 常量
    "DEFAULT_REPORT_DIRNAME",
    "DEFAULT_REPORT_FILENAME",
    "DEFAULT_TEMPLATE_FILENAME",
    "DEFAULT_FIX_LIST_TOP_N",
    "DEFAULT_FIX_LIST_MIN_COUNT",
    # 数据类
    "MarkdownBriefResult",
    # 工具
    "render_markdown",
    "build_markdown_report",
    # 内部工具（测试可调）
    "_normalize_anomalies",
    "_split_anomalies_by_type",
    "_band_for_severity",
    "_safe_indicator_info",
    "_build_summary_block",
    "_build_reconciliation_section",
    "_build_timeseries_section",
    "_build_ranking_section",
    "_build_meta_audit_section",
    "_build_forecast_section",
    "_build_fix_list",
    "_build_appendix",
    "_build_context",
    "_render_markdown",
    "_anomaly_type_cn",
    "_reports_dir_default",
    "_template_dir_default",
    "_template_path_default",
    "_INTRA_TABLE_TYPES",
    "_CROSS_TABLE_TYPES",
    "_TIMESERIES_TYPES",
]