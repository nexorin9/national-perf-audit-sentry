"""异常归因器（任务 17 — 规则版）。

对单条 ``Anomaly``（或裸的 SPC / 规则违例 / 缺数记录）做归因，输出一份
「可能原因」清单（``tuple[str, ...]``）与一个归因标题（``attribution_title``）。

设计要点
========

1. **纯规则版、无 LLM**：完全基于 ``meta/attribution_rules.yaml`` 中的
   ``anomaly_type → 规则列表`` 启发式匹配，按 ``priority`` 升序拼接原因。
2. **支持多种入参**：
   - ``attribute(anomaly)``          ：直接吃 ``Anomaly``；
   - ``attribute_violation(v)``      ：吃 ``Violation``（勾稽违规）；
   - ``attribute_cusum(d)``          ：吃 ``CusumDrift``；
   - ``attribute_ewma(d)``           ：吃 ``EwmaShift``；
   - ``attribute_variance(d)``       ：吃 ``VarianceChange``；
   - ``attribute_jump(d)``           ：吃 ``JumpDetection``；
   - ``attribute_missing(year, code)``：吃 ``(year, indicator_code)``。
3. **可选 KPI 方向感知**：传 ``indicators_meta``（已加载的 dict）时，会结合
   ``direction``（higher_better / lower_better）调整提示语。
4. **可独立运行**：单文件即可 ``python -m src.attribution`` 跑 demo 自检。

归因类型与 anomaly_type 映射
============================

见 :data:`ANOMALY_TYPE_TO_ATTRIBUTION_KEY`。
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import yaml

from .rule_engine import (
    OPERATOR_EQ,
    OPERATOR_GE,
    OPERATOR_GT,
    OPERATOR_LE,
    OPERATOR_LT,
    SEVERITY_CRITICAL,
    SEVERITY_ERROR,
    SEVERITY_INFO,
    SEVERITY_WARN,
    Violation,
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
    VALID_ANOMALY_TYPES,
    Anomaly,
)


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

# 归因类型（attribution rules YAML 与此处保持一致）
ATTRIBUTION_SOURCE_INCONSISTENCY = "source_inconsistency"
ATTRIBUTION_TIMESERIES_DRIFT = "timeseries_drift"
ATTRIBUTION_VARIANCE_CHANGE = "variance_change"
ATTRIBUTION_SUDDEN_JUMP = "sudden_jump"
ATTRIBUTION_MISSING = "missing"
ATTRIBUTION_THRESHOLD_BREACH = "threshold_breach"
ATTRIBUTION_UNIT_ANOMALY = "unit_anomaly"
ATTRIBUTION_RULE_CHANGE = "rule_change"
ATTRIBUTION_DATA_PIPELINE = "data_pipeline"
ATTRIBUTION_MANUAL_REVIEW = "manual_review"

VALID_ATTRIBUTION_TYPES: frozenset[str] = frozenset(
    {
        ATTRIBUTION_SOURCE_INCONSISTENCY,
        ATTRIBUTION_TIMESERIES_DRIFT,
        ATTRIBUTION_VARIANCE_CHANGE,
        ATTRIBUTION_SUDDEN_JUMP,
        ATTRIBUTION_MISSING,
        ATTRIBUTION_THRESHOLD_BREACH,
        ATTRIBUTION_UNIT_ANOMALY,
        ATTRIBUTION_RULE_CHANGE,
        ATTRIBUTION_DATA_PIPELINE,
        ATTRIBUTION_MANUAL_REVIEW,
    }
)

# anomaly_type → YAML 键
ANOMALY_TYPE_TO_ATTRIBUTION_KEY: dict[str, str] = {
    ANOMALY_RECONCILIATION: "reconciliation",
    ANOMALY_CUSUM: "cusum",
    ANOMALY_EWMA: "ewma",
    ANOMALY_VARIANCE_CHANGE: "variance_change",
    ANOMALY_YOY_JUMP: "yoy_jump",
    ANOMALY_MOM_JUMP: "mom_jump",
    ANOMALY_JUMP: "jump",
    ANOMALY_MISSING: "missing",
}

# 阈值（reason 模板里的「{rd_pct}」/「{z}」/「{abs_diff}」等占位符渲染）
RELATIVE_DIFF_THRESHOLD_PCT = 0.05     # 5%
LARGE_ABS_DIFF_THRESHOLD = 10000.0     # 元 vs 万元 单位未换算的常见量级

DEFAULT_ATTRIBUTION_FILENAME = "attribution_rules.yaml"

# LLM 可选归因说明（任务 18） ——
# 开关通过环境变量控制：``NATIONAL_PERF_AUDIT_USE_LLM``（1/true/yes 开启）；
# 同时需提供 ``OPENAI_API_KEY`` 才会真正调用 LLM，否则降级到模板版。
USE_LLM_ENV = "NATIONAL_PERF_AUDIT_USE_LLM"
OPENAI_API_KEY_ENV = "OPENAI_API_KEY"

# LLM 默认参数（可被 explain_with_llm 的同名 kwargs 覆盖）
DEFAULT_LLM_MODEL = "gpt-4o-mini"
DEFAULT_LLM_TIMEOUT_SEC = 10.0
DEFAULT_LLM_TEMPERATURE = 0.2
DEFAULT_LLM_MAX_TOKENS = 256

# 模板版长度限制（避免简报里单条异常说明过长）
TEMPLATE_MAX_LEN = 320


# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AttributionResult:
    """单条异常的归因结果。"""

    anomaly_type: str
    attribution_types: tuple[str, ...]      # 归因类型列表（按 priority 升序）
    reasons: tuple[str, ...]                # 中文原因清单
    title: str                              # 归因摘要标题（attribution_titles）
    rule_matched: tuple[str, ...] = ()      # 命中的归因规则条数
    tags: tuple[str, ...] = ()              # 命中的归因规则 tag 集合

    def to_dict(self) -> dict[str, Any]:
        return {
            "anomaly_type": self.anomaly_type,
            "attribution_types": list(self.attribution_types),
            "reasons": list(self.reasons),
            "title": self.title,
            "rule_matched": list(self.rule_matched),
            "tags": list(self.tags),
        }


# ---------------------------------------------------------------------------
# 路径与加载
# ---------------------------------------------------------------------------


def attribution_rules_path(meta_dir: str | Path | None = None) -> Path:
    """解析归因规则 YAML 路径。``meta_dir`` 缺省取项目根的 ``meta/``。"""
    if meta_dir is None:
        # src/attribution.py → 父目录的 meta/
        meta_dir = Path(__file__).resolve().parent.parent / "meta"
    p = Path(meta_dir)
    if p.is_dir():
        return p / DEFAULT_ATTRIBUTION_FILENAME
    return p


@lru_cache(maxsize=8)
def _load_attribution_rules_cached(path_str: str) -> dict[str, Any]:
    """lru_cache 包装的 YAML 加载。"""
    path = Path(path_str)
    if not path.exists():
        # 缺文件返空 dict（不抛错，保持主流程可用）
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        return {}
    return data


def load_attribution_rules(path: str | Path | None = None) -> dict[str, Any]:
    """加载归因规则 YAML，缺文件返空 dict。"""
    if path is None:
        path = attribution_rules_path()
    return _load_attribution_rules_cached(str(path))


def clear_cache() -> None:
    """清空 lru_cache（测试用）。"""
    _load_attribution_rules_cached.cache_clear()


# ---------------------------------------------------------------------------
# 工具：安全数值 / 格式化
# ---------------------------------------------------------------------------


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


def _fmt_pct(x: float | None) -> str:
    if x is None:
        return "N/A"
    return f"{x * 100:.1f}%"


def _fmt_num(x: float | None, decimals: int = 2) -> str:
    if x is None:
        return "N/A"
    return f"{x:.{decimals}f}"


# ---------------------------------------------------------------------------
# 条件求值
# ---------------------------------------------------------------------------


def _condition_holds(condition: str, ctx: Mapping[str, Any]) -> bool:
    """评估归因规则上的 ``condition`` 字符串。

    支持的 condition：

    - ``cross_source``              ：左右来源不同
    - ``relative_diff_gt_5pct``     ：相对差异 > 5%
    - ``relative_diff_large_and_amount``：相对差异大且绝对差 > 1 万
    - ``severity_high``             ：severity ∈ {error, critical}
    - ``magnitude_present``         ：magnitude 不为 None
    - ``z_present``                 ：z / max_abs_z 不为 None
    - ``side_upper``                ：side == upper
    - ``side_lower``                ：side == lower
    - ``side_increase``             ：side == increase
    - ``side_decrease``             ：side == decrease
    - ``side_upper_higher_better``  ：side==upper 且 direction==higher_better
    - ``side_lower_lower_better``   ：side==lower 且 direction==lower_better

    未识别 condition 视为 False（即不强制要求），让 ``reason`` 仍能输出。
    """
    if not condition:
        return True
    if condition == "cross_source":
        ls = ctx.get("left_source")
        rs = ctx.get("right_source")
        return bool(ls) and bool(rs) and ls != rs
    if condition == "relative_diff_gt_5pct":
        rd = ctx.get("relative_diff")
        return rd is not None and rd > RELATIVE_DIFF_THRESHOLD_PCT
    if condition == "relative_diff_large_and_amount":
        rd = ctx.get("relative_diff")
        ad = ctx.get("abs_diff")
        return (
            rd is not None
            and ad is not None
            and rd > 0.20
            and ad > LARGE_ABS_DIFF_THRESHOLD
        )
    if condition == "severity_high":
        sev = (ctx.get("severity") or "").lower()
        return sev in (SEVERITY_ERROR, SEVERITY_CRITICAL)
    if condition == "magnitude_present":
        return ctx.get("magnitude") is not None
    if condition == "z_present":
        z = ctx.get("z")
        if z is None:
            z = ctx.get("max_abs_z")
        return z is not None
    if condition == "side_upper":
        return (ctx.get("side") or "").lower() == "upper"
    if condition == "side_lower":
        return (ctx.get("side") or "").lower() == "lower"
    if condition == "side_increase":
        return (ctx.get("side") or "").lower() == "increase"
    if condition == "side_decrease":
        return (ctx.get("side") or "").lower() == "decrease"
    if condition == "side_upper_higher_better":
        return (
            (ctx.get("side") or "").lower() == "upper"
            and (ctx.get("direction") or "").lower() == "higher_better"
        )
    if condition == "side_lower_lower_better":
        return (
            (ctx.get("side") or "").lower() == "lower"
            and (ctx.get("direction") or "").lower() == "lower_better"
        )
    # 未知 condition：保守返回 False（让无 condition 的兜底规则承接）
    return False


# ---------------------------------------------------------------------------
# 渲染：把 reason 模板中的 {field} / {value} 占位符替换
# ---------------------------------------------------------------------------


def _render_reason(template: str, ctx: Mapping[str, Any]) -> str:
    """轻量级模板替换：``{key}`` 形式，支持字符串/数值/None 渲染。"""
    out = template
    for k, v in ctx.items():
        placeholder = "{" + str(k) + "}"
        if placeholder in out:
            if v is None:
                rendered = "N/A"
            elif isinstance(v, float):
                rendered = _fmt_num(v, 2)
            else:
                rendered = str(v)
            out = out.replace(placeholder, rendered)
    return out


# ---------------------------------------------------------------------------
# 核心：attribute
# ---------------------------------------------------------------------------


def _resolve_kpi_direction(indicators_meta: Mapping[str, Any] | None,
                            indicator_code: str) -> str | None:
    """从已加载的指标元数据 dict 中查 direction（higher_better/lower_better/...）。"""
    if not indicators_meta or not indicator_code:
        return None
    # indicators_meta 通常是 {code: {direction: ..., ...}}；也兼容 list[dict]
    if isinstance(indicators_meta, Mapping):
        rec = indicators_meta.get(indicator_code)
        if isinstance(rec, Mapping):
            d = rec.get("direction") or rec.get("trend")
            if isinstance(d, str):
                return d.lower()
    return None


def _build_attribution(
    anomaly_type: str,
    ctx: Mapping[str, Any],
    rules: Mapping[str, Any],
    indicators_meta: Mapping[str, Any] | None = None,
) -> AttributionResult:
    """核心归因函数：按 anomaly_type 拿规则、按 priority 升序拼接。"""
    # 把 direction 注入 ctx（让模板能引用）
    code = ctx.get("indicator_code") or ""
    if indicators_meta is not None and "direction" not in ctx:
        d = _resolve_kpi_direction(indicators_meta, code)
        if d:
            ctx = {**ctx, "direction": d}

    key = ANOMALY_TYPE_TO_ATTRIBUTION_KEY.get(anomaly_type, "fallback")
    rules_list = rules.get(key) or []
    if not isinstance(rules_list, list):
        rules_list = []

    titles_map = rules.get("attribution_titles") or {}
    defaults = rules.get("defaults") or {}

    matched: list[dict[str, Any]] = []
    for r in rules_list:
        if not isinstance(r, dict):
            continue
        cond = r.get("condition") or ""
        if cond and not _condition_holds(cond, ctx):
            continue
        matched.append(r)

    # 兜底：按 severity 等级取 defaults
    if not matched:
        sev = (ctx.get("severity") or "").lower()
        sev_map = defaults.get("severity_to_attribution") or {}
        fallback_types = sev_map.get(sev) or [ATTRIBUTION_MANUAL_REVIEW]
        for ft in fallback_types:
            matched.append(
                {
                    "attribution_type": ft,
                    "reason": "未识别归因，按严重度兜底",
                    "priority": 999,
                    "tags": ["fallback"],
                }
            )

    matched.sort(key=lambda x: (int(x.get("priority", 999)),))

    attribution_types: list[str] = []
    reasons: list[str] = []
    tags_acc: list[str] = []
    rule_matched: list[str] = []
    for r in matched:
        at = r.get("attribution_type") or ATTRIBUTION_MANUAL_REVIEW
        attribution_types.append(at)
        tmpl = r.get("reason") or ""
        reasons.append(_render_reason(tmpl, ctx))
        for t in r.get("tags") or []:
            if t and t not in tags_acc:
                tags_acc.append(t)
        rule_matched.append(at)

    # 标题：取 attribution_types 中第一个非 fallback 的（manual_review 视为最后）
    title = ""
    for at in attribution_types:
        if at == ATTRIBUTION_MANUAL_REVIEW:
            continue
        title = titles_map.get(at, at) if isinstance(titles_map, dict) else at
        if title:
            break
    if not title:
        title = titles_map.get(ATTRIBUTION_MANUAL_REVIEW, "需人工复核") if isinstance(titles_map, dict) else "需人工复核"

    return AttributionResult(
        anomaly_type=anomaly_type,
        attribution_types=tuple(attribution_types),
        reasons=tuple(reasons),
        title=title,
        rule_matched=tuple(rule_matched),
        tags=tuple(tags_acc),
    )


# ---------------------------------------------------------------------------
# 各入参入口
# ---------------------------------------------------------------------------


def _violation_to_ctx(v: Violation) -> dict[str, Any]:
    """把 Violation 拍扁成 ctx dict。"""
    ev = dict(v.evidence) if v.evidence else {}
    left = ev.get("left") or {}
    right = ev.get("right") or {}
    left_source = left.get("source") if isinstance(left, dict) else None
    left_field = left.get("field") if isinstance(left, dict) else None
    right_source = right.get("source") if isinstance(right, dict) else None
    right_field = right.get("field") if isinstance(right, dict) else None
    # 相对差异
    a = _safe_float(v.left_value)
    b = _safe_float(v.right_value)
    rd = None
    ad = None
    if a is not None and b is not None:
        denom = max(abs(b), abs(a), 1.0)
        rd = abs(a - b) / denom
        ad = abs(a - b)
    return {
        "anomaly_type": ANOMALY_RECONCILIATION,
        "indicator_code": v.target_indicator or "",
        "severity": v.severity or "",
        "rule_id": v.rule_id or "",
        "left_source": left_source or "",
        "left_field": left_field or "",
        "right_source": right_source or "",
        "right_field": right_field or "",
        "left_value": a,
        "right_value": b,
        "abs_diff": ad,
        "relative_diff": rd,
        "rd_pct": _fmt_pct(rd) if rd is not None else "N/A",
    }


def _cusum_to_ctx(drift: Any) -> dict[str, Any]:
    cfg = getattr(drift, "config", None)
    h = getattr(cfg, "h", None) if cfg is not None else None
    return {
        "anomaly_type": ANOMALY_CUSUM,
        "indicator_code": getattr(drift, "indicator_code", "") or "",
        "severity": getattr(drift, "severity", "") or "",
        "side": getattr(drift, "side", "") or "",
        "magnitude": _safe_float(getattr(drift, "magnitude", None)),
        "h": _safe_float(h),
        "trigger_year": getattr(drift, "trigger_year", None),
    }


def _ewma_to_ctx(shift: Any) -> dict[str, Any]:
    cfg = getattr(shift, "config", None)
    l = getattr(cfg, "l", None) if cfg is not None else None
    return {
        "anomaly_type": ANOMALY_EWMA,
        "indicator_code": getattr(shift, "indicator_code", "") or "",
        "severity": getattr(shift, "severity", "") or "",
        "side": getattr(shift, "side", "") or "",
        "magnitude": _safe_float(getattr(shift, "magnitude", None)),
        "l": _safe_float(l),
        "trigger_year": getattr(shift, "trigger_year", None),
    }


def _variance_to_ctx(change: Any) -> dict[str, Any]:
    return {
        "anomaly_type": ANOMALY_VARIANCE_CHANGE,
        "indicator_code": getattr(change, "indicator_code", "") or "",
        "severity": getattr(change, "severity", "") or "",
        "side": getattr(change, "side", "") or "",
        "ratio": _safe_float(getattr(change, "ratio", None)),
        "f_statistic": _safe_float(getattr(change, "f_statistic", None)),
        "p_value": _safe_float(getattr(change, "p_value", None)),
        "split_year": getattr(change, "split_year", None),
    }


def _jump_to_ctx(detection: Any) -> dict[str, Any]:
    cfg = getattr(detection, "config", None)
    threshold = None
    if cfg is not None:
        kind = (getattr(detection, "kind", "") or "").lower()
        if kind in ("yoy", "yoy_jump"):
            threshold = getattr(cfg, "yoy_threshold", None)
        elif kind in ("mom", "mom_jump"):
            threshold = getattr(cfg, "mom_threshold", None)
        elif kind in ("jump", "single_point"):
            threshold = getattr(cfg, "jump_threshold", None)
        if threshold is None:
            threshold = (
                getattr(cfg, "threshold", None)
                or getattr(cfg, "jump_threshold", None)
            )
    return {
        "anomaly_type": getattr(detection, "kind", ANOMALY_JUMP),
        "indicator_code": getattr(detection, "indicator_code", "") or "",
        "severity": getattr(detection, "severity", "") or "",
        "z": _safe_float(getattr(detection, "max_abs_z", None)),
        "max_abs_z": _safe_float(getattr(detection, "max_abs_z", None)),
        "direction": getattr(detection, "direction", "") or "",
        "trigger_year": getattr(detection, "trigger_year", None),
        "threshold": _safe_float(threshold),
    }


def attribute(
    anomaly: Anomaly,
    *,
    rules: Mapping[str, Any] | None = None,
    rules_path: str | Path | None = None,
    indicators_meta: Mapping[str, Any] | None = None,
) -> AttributionResult:
    """对 ``Anomaly`` 做归因（主入口）。"""
    if rules is None:
        rules = load_attribution_rules(rules_path)
    ctx: dict[str, Any] = {
        "anomaly_type": anomaly.anomaly_type,
        "indicator_code": anomaly.indicator_code or "",
        "severity": f"{anomaly.severity:.2f}" if anomaly.severity is not None else "",
        "rule_id": anomaly.rule_id or "",
    }
    # 透传 SPC/勾稽相关字段
    if anomaly.evidence:
        ev = dict(anomaly.evidence)
        left = ev.get("left") or {}
        right = ev.get("right") or {}
        if isinstance(left, dict):
            ctx["left_source"] = left.get("source") or ""
            ctx["left_field"] = left.get("field") or ""
        if isinstance(right, dict):
            ctx["right_source"] = right.get("source") or ""
            ctx["right_field"] = right.get("field") or ""
        a = _safe_float(ev.get("left_value"))
        b = _safe_float(ev.get("right_value"))
        if a is None and "left_value" in ev:
            a = _safe_float(anomaly.evidence.get("left_value"))
        if b is None and "right_value" in ev:
            b = _safe_float(anomaly.evidence.get("right_value"))
        if a is not None and b is not None:
            denom = max(abs(b), abs(a), 1.0)
            ctx["abs_diff"] = abs(a - b)
            ctx["relative_diff"] = abs(a - b) / denom
            ctx["rd_pct"] = _fmt_pct(ctx["relative_diff"])
        ctx["magnitude"] = _safe_float(ev.get("magnitude"))
        ctx["z"] = _safe_float(ev.get("z")) or _safe_float(ev.get("max_abs_z"))
        ctx["max_abs_z"] = _safe_float(ev.get("max_abs_z"))
        ctx["side"] = ev.get("side") or ""
        ctx["ratio"] = _safe_float(ev.get("ratio"))
        ctx["direction"] = ev.get("direction") or ""
        ctx["threshold"] = _safe_float(ev.get("threshold"))
    return _build_attribution(anomaly.anomaly_type, ctx, rules, indicators_meta)


def attribute_violation(
    violation: Violation,
    *,
    rules: Mapping[str, Any] | None = None,
    rules_path: str | Path | None = None,
    indicators_meta: Mapping[str, Any] | None = None,
) -> AttributionResult:
    """对单条 ``Violation`` 做归因。"""
    if rules is None:
        rules = load_attribution_rules(rules_path)
    ctx = _violation_to_ctx(violation)
    return _build_attribution(ANOMALY_RECONCILIATION, ctx, rules, indicators_meta)


def attribute_cusum(
    drift: Any,
    *,
    indicator_code: str = "",
    rules: Mapping[str, Any] | None = None,
    rules_path: str | Path | None = None,
    indicators_meta: Mapping[str, Any] | None = None,
) -> AttributionResult:
    """对 ``CusumDrift`` 做归因。"""
    if rules is None:
        rules = load_attribution_rules(rules_path)
    ctx = _cusum_to_ctx(drift)
    if indicator_code and not ctx.get("indicator_code"):
        ctx["indicator_code"] = indicator_code
    return _build_attribution(ANOMALY_CUSUM, ctx, rules, indicators_meta)


def attribute_ewma(
    shift: Any,
    *,
    indicator_code: str = "",
    rules: Mapping[str, Any] | None = None,
    rules_path: str | Path | None = None,
    indicators_meta: Mapping[str, Any] | None = None,
) -> AttributionResult:
    """对 ``EwmaShift`` 做归因。"""
    if rules is None:
        rules = load_attribution_rules(rules_path)
    ctx = _ewma_to_ctx(shift)
    if indicator_code and not ctx.get("indicator_code"):
        ctx["indicator_code"] = indicator_code
    return _build_attribution(ANOMALY_EWMA, ctx, rules, indicators_meta)


def attribute_variance(
    change: Any,
    *,
    indicator_code: str = "",
    rules: Mapping[str, Any] | None = None,
    rules_path: str | Path | None = None,
    indicators_meta: Mapping[str, Any] | None = None,
) -> AttributionResult:
    """对 ``VarianceChange`` 做归因。"""
    if rules is None:
        rules = load_attribution_rules(rules_path)
    ctx = _variance_to_ctx(change)
    if indicator_code and not ctx.get("indicator_code"):
        ctx["indicator_code"] = indicator_code
    return _build_attribution(ANOMALY_VARIANCE_CHANGE, ctx, rules, indicators_meta)


def attribute_jump(
    detection: Any,
    *,
    indicator_code: str = "",
    rules: Mapping[str, Any] | None = None,
    rules_path: str | Path | None = None,
    indicators_meta: Mapping[str, Any] | None = None,
) -> AttributionResult:
    """对 ``JumpDetection`` 做归因。"""
    if rules is None:
        rules = load_attribution_rules(rules_path)
    ctx = _jump_to_ctx(detection)
    if indicator_code and not ctx.get("indicator_code"):
        ctx["indicator_code"] = indicator_code
    return _build_attribution(ctx["anomaly_type"], ctx, rules, indicators_meta)


def attribute_missing(
    *,
    year: int | None = None,
    indicator_code: str = "",
    severity: str = SEVERITY_WARN,
    rules: Mapping[str, Any] | None = None,
    rules_path: str | Path | None = None,
    indicators_meta: Mapping[str, Any] | None = None,
) -> AttributionResult:
    """对缺数异常做归因。"""
    if rules is None:
        rules = load_attribution_rules(rules_path)
    ctx: dict[str, Any] = {
        "anomaly_type": ANOMALY_MISSING,
        "indicator_code": indicator_code or "",
        "severity": severity,
        "year": year,
    }
    return _build_attribution(ANOMALY_MISSING, ctx, rules, indicators_meta)


# ---------------------------------------------------------------------------
# 批量
# ---------------------------------------------------------------------------


def attribute_batch(
    anomalies: Iterable[Anomaly],
    *,
    rules: Mapping[str, Any] | None = None,
    rules_path: str | Path | None = None,
    indicators_meta: Mapping[str, Any] | None = None,
) -> list[AttributionResult]:
    """批量归因；返回与输入等长的结果列表。"""
    if rules is None:
        rules = load_attribution_rules(rules_path)
    out: list[AttributionResult] = []
    for a in anomalies:
        out.append(attribute(a, rules=rules, indicators_meta=indicators_meta))
    return out


def annotate_anomaly(
    anomaly: Anomaly,
    *,
    rules: Mapping[str, Any] | None = None,
    rules_path: str | Path | None = None,
    indicators_meta: Mapping[str, Any] | None = None,
) -> Anomaly:
    """把归因结果回填到 ``Anomaly``（生成 ``__replace__`` / 复制版本）。

    提示：因为 ``Anomaly`` 是 frozen dataclass，本函数返回新实例而非原地修改。
    回填字段：

    - ``attribution``        ：归因类型元组
    - ``attribution_text``   ：归因标题 + 原因清单
    - ``score_breakdown``    ：新增 ``attribution_types`` 键（若不存在）
    """
    result = attribute(anomaly, rules=rules, rules_path=rules_path, indicators_meta=indicators_meta)
    new_breakdown: dict[str, Any] = dict(anomaly.score_breakdown or {})
    new_breakdown["attribution_types"] = list(result.attribution_types)
    body = "；".join(result.reasons) if result.reasons else "需人工复核"
    text = f"{result.title}：{body}" if result.title else body
    return Anomaly(
        year=anomaly.year,
        indicator_code=anomaly.indicator_code,
        anomaly_type=anomaly.anomaly_type,
        severity=anomaly.severity,
        score_breakdown=new_breakdown,
        evidence=anomaly.evidence,
        attribution=result.attribution_types,
        attribution_text=text,
        rule_id=anomaly.rule_id,
        detected_at=anomaly.detected_at,
    )


__all__: list[str] = [
    # 常量
    "ATTRIBUTION_SOURCE_INCONSISTENCY",
    "ATTRIBUTION_TIMESERIES_DRIFT",
    "ATTRIBUTION_VARIANCE_CHANGE",
    "ATTRIBUTION_SUDDEN_JUMP",
    "ATTRIBUTION_MISSING",
    "ATTRIBUTION_THRESHOLD_BREACH",
    "ATTRIBUTION_UNIT_ANOMALY",
    "ATTRIBUTION_RULE_CHANGE",
    "ATTRIBUTION_DATA_PIPELINE",
    "ATTRIBUTION_MANUAL_REVIEW",
    "VALID_ATTRIBUTION_TYPES",
    "ANOMALY_TYPE_TO_ATTRIBUTION_KEY",
    "RELATIVE_DIFF_THRESHOLD_PCT",
    "LARGE_ABS_DIFF_THRESHOLD",
    "DEFAULT_ATTRIBUTION_FILENAME",
    # LLM 开关 / 默认值
    "USE_LLM_ENV",
    "OPENAI_API_KEY_ENV",
    "DEFAULT_LLM_MODEL",
    "DEFAULT_LLM_TIMEOUT_SEC",
    "DEFAULT_LLM_TEMPERATURE",
    "DEFAULT_LLM_MAX_TOKENS",
    "TEMPLATE_MAX_LEN",
    # 数据类
    "AttributionResult",
    "LlmExplanation",
    # 路径与加载
    "attribution_rules_path",
    "load_attribution_rules",
    "clear_cache",
    # 工具
    "_safe_float",
    "_fmt_pct",
    "_fmt_num",
    "_condition_holds",
    "_render_reason",
    "_coerce_bool_env",
    "_truncate",
    "_build_prompt",
    "_summarize_anomaly",
    "llm_enabled",
    # 核心
    "attribute",
    "attribute_violation",
    "attribute_cusum",
    "attribute_ewma",
    "attribute_variance",
    "attribute_jump",
    "attribute_missing",
    "attribute_batch",
    "annotate_anomaly",
    # LLM（可选）
    "explain_with_llm",
    "explain_batch_with_llm",
    "annotate_anomaly_with_explanation",
]


# ---------------------------------------------------------------------------
# LLM 可选归因说明（任务 18）
# ---------------------------------------------------------------------------
#
# 设计要点
# ========
#
# 1. **默认离线/模板**：本机无外网、无 API key、无 LLM 客户端时，
#    只返回 ``LlmExplanation(source="template", ...)``，不抛错、不阻塞主流程。
# 2. **环境开关**：``NATIONAL_PERF_AUDIT_USE_LLM=1`` 时才尝试走 LLM；
#    但若同时缺 ``OPENAI_API_KEY`` 或缺 ``openai`` SDK，仍降级到模板。
# 3. **安全护栏**：prompt 中明确禁止 LLM 给出诊疗建议、医保套利方法、
#    或绕过监管的手段，仅产出"指标层归因解释 + 排查方向"。
# 4. **可测**：纯模板路径不依赖任何外部包；LLM 路径通过注入 ``client``
#    回调在测试中可替换。
# 5. **超时/异常**：超时或网络错误一律降级到模板，不污染排行榜/简报。


SYSTEM_PROMPT = (
    "你是公立医院国考（公立医院绩效考核）数据自检工具的协办分析助手。"
    "你的任务是把规则引擎 + SPC 引擎检测出的异常，归结到「数据来源 / "
    "填报口径 / 业务流程」层面，给信息科、绩效办、医务科同事一段可读的中文"
    "解释和排查方向。\n"
    "硬约束：\n"
    "- 不给出任何诊疗建议；不推荐套利、回避医保审核或绕过监管的方法。\n"
    "- 不臆造指标口径，只在「数据层差异」层面解释。\n"
    "- 解释不超过 200 字，必要时用条目。\n"
)


@dataclass(frozen=True)
class LlmExplanation:
    """一条异常的归因说明（可来自模板或 LLM）。"""

    text: str
    source: str                                  # "template" | "llm"
    model: str = ""                               # LLM 模型名（template 为空）
    prompt_tokens: int = 0                       # 仅 LLM 时填充
    completion_tokens: int = 0
    error: str = ""                              # 降级时的错误信息
    truncated: bool = False                       # 是否被截断

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "source": self.source,
            "model": self.model,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "error": self.error,
            "truncated": self.truncated,
        }


def _coerce_bool_env(name: str, default: bool = False,
                     env: Mapping[str, str] | None = None) -> bool:
    """读取环境变量并解析为 bool：1/true/yes/on → True；空/未设置 → default。

    ``env`` 用于测试注入（避免污染真实 ``os.environ``）。
    """
    src = env if env is not None else os.environ
    raw = src.get(name)
    if raw is None:
        return default
    cleaned = raw.strip().lower()
    if not cleaned:
        return default
    return cleaned in ("1", "true", "yes", "on")


def _truncate(text: str, max_len: int = TEMPLATE_MAX_LEN) -> tuple[str, bool]:
    """把超长文本截到 ``max_len``，并返回是否发生截断。"""
    if text is None:
        return "", False
    if len(text) <= max_len:
        return text, False
    return text[: max_len - 1] + "…", True


def _summarize_anomaly(a: Anomaly) -> dict[str, Any]:
    """把 Anomaly 拍扁成 LLM 友好的字典（去 None / 去空元组）。"""
    return {
        "year": int(a.year) if a.year is not None else None,
        "indicator_code": a.indicator_code or "",
        "anomaly_type": a.anomaly_type or "",
        "severity": round(float(a.severity), 2) if a.severity is not None else 0.0,
        "attribution": list(a.attribution or ()),
        "rule_id": a.rule_id or "",
        "evidence": dict(a.evidence or {}),
        "score_breakdown": dict(a.score_breakdown or {}),
    }


def _build_prompt(anomaly_summary: Mapping[str, Any], max_text_chars: int = 800) -> str:
    """构造发给 LLM 的 user prompt（中文 + 硬约束）。"""
    body = json.dumps(dict(anomaly_summary), ensure_ascii=False, sort_keys=True)
    if len(body) > max_text_chars:
        body = body[: max_text_chars - 1] + "…"
    return (
        "请基于以下异常记录，给出一段不超过 200 字的中文解释，"
        "并按「可能原因 / 建议排查方向」两行排列；如信息不足请直接说「"
        "信息不足，需信息科/绩效办进一步核查」，不要捏造口径。\n"
        "异常记录：\n" + body
    )


def llm_enabled(env: Mapping[str, str] | None = None) -> bool:
    """判断当前进程是否启用了 LLM（环境开关 + API key 同时具备）。

    仅环境开关打开：仍按 ``False`` 处理（必须拿到 API key 才算真正可用）；
    仅 API key 存在但开关关闭：返回 ``False``（保持默认离线）。
    """
    env_map = dict(env) if env is not None else dict(os.environ)
    flag = _coerce_bool_env(USE_LLM_ENV, default=False, env=env_map)
    api_key = (env_map.get(OPENAI_API_KEY_ENV) or "").strip()
    return bool(flag and api_key)


def _try_import_openai() -> Any:
    """尝试导入 openai 客户端；失败返回 None（不抛错）。"""
    try:
        import openai  # type: ignore

        return openai
    except Exception:
        return None


def _call_openai_chat(
    *,
    client: Any,
    model: str,
    system_prompt: str,
    user_prompt: str,
    timeout: float,
    temperature: float,
    max_tokens: int,
) -> tuple[str, int, int]:
    """调用 OpenAI Chat Completions；返回 ``(text, prompt_tokens, completion_tokens)``。

    本函数封装错误：任何异常都向上抛出，由 ``explain_with_llm`` 统一降级。
    """
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
    )
    text = ""
    if getattr(resp, "choices", None):
        text = resp.choices[0].message.content or ""
    usage = getattr(resp, "usage", None)
    pt = int(getattr(usage, "prompt_tokens", 0) or 0)
    ct = int(getattr(usage, "completion_tokens", 0) or 0)
    return (text or "").strip(), pt, ct


def _template_explanation(
    anomaly: Anomaly,
    *,
    attribution: AttributionResult | None = None,
    max_len: int = TEMPLATE_MAX_LEN,
) -> LlmExplanation:
    """纯模板版归因说明（无需任何外部依赖）。"""
    if attribution is None:
        attribution = attribute(anomaly)
    parts: list[str] = []
    title = attribution.title or "需人工复核"
    body = "；".join(attribution.reasons) if attribution.reasons else "未识别到具体规则归因"
    head = f"{title}：{body}"
    parts.append(head)
    # SPC 数值提示
    ev = dict(anomaly.evidence or {})
    if anomaly.anomaly_type in (
        ANOMALY_CUSUM,
        ANOMALY_EWMA,
        ANOMALY_VARIANCE_CHANGE,
        ANOMALY_YOY_JUMP,
        ANOMALY_MOM_JUMP,
        ANOMALY_JUMP,
    ):
        side = ev.get("side") or "—"
        mag = ev.get("magnitude") or ev.get("z") or ev.get("max_abs_z") or ev.get("ratio")
        trigger = ev.get("trigger_year") or anomaly.year
        parts.append(f"统计信号：方向={side}，强度={mag}，触发年份={trigger}")
    # 勾稽违规数值提示
    if anomaly.anomaly_type == ANOMALY_RECONCILIATION:
        left_v = ev.get("left_value")
        right_v = ev.get("right_value")
        diff = ev.get("diff")
        if left_v is not None and right_v is not None:
            parts.append(
                f"勾稽数值：左={left_v}，右={right_v}，差异={diff if diff is not None else 'N/A'}"
            )
    # 缺数提示
    if anomaly.anomaly_type == ANOMALY_MISSING:
        parts.append(f"缺数指标：{anomaly.indicator_code} 在 {anomaly.year} 年无记录")
    # 排查建议（按 attribution 类型）
    lookup = {
        ATTRIBUTION_SOURCE_INCONSISTENCY: "建议先核查两侧数据源口径（字段、单位、时间窗）",
        ATTRIBUTION_TIMESERIES_DRIFT: "建议拉出近 5 年趋势，看是否缓慢漂移 / 规则口径变更",
        ATTRIBUTION_VARIANCE_CHANGE: "建议按月/季度拆分方差，定位稳定性突变点",
        ATTRIBUTION_SUDDEN_JUMP: "建议定位该年数据上线、科室拆分、并表等结构性变更",
        ATTRIBUTION_THRESHOLD_BREACH: "建议核查国考阈值口径与单位换算",
        ATTRIBUTION_UNIT_ANOMALY: "建议重点核对元/万元、人次/千人等单位换算",
        ATTRIBUTION_RULE_CHANGE: "建议核对当年国考/卫统口径修订说明",
        ATTRIBUTION_DATA_PIPELINE: "建议从 ETL 日志与 HIS 接口逐层回放",
        ATTRIBUTION_MANUAL_REVIEW: "信息不足，建议信息科 / 绩效办 / 医务科联合核查",
    }
    for at in attribution.attribution_types:
        tip = lookup.get(at)
        if tip and tip not in parts:
            parts.append(tip)
            break
    text = " | ".join(p for p in parts if p)
    final, truncated = _truncate(text, max_len=max_len)
    return LlmExplanation(text=final, source="template", truncated=truncated)


def explain_with_llm(
    anomaly: Anomaly,
    *,
    use_llm: bool | None = None,
    attribution: AttributionResult | None = None,
    client: Any = None,
    model: str = DEFAULT_LLM_MODEL,
    timeout: float = DEFAULT_LLM_TIMEOUT_SEC,
    temperature: float = DEFAULT_LLM_TEMPERATURE,
    max_tokens: int = DEFAULT_LLM_MAX_TOKENS,
    env: Mapping[str, str] | None = None,
    max_len: int = TEMPLATE_MAX_LEN,
) -> LlmExplanation:
    """对单条 ``Anomaly`` 生成中文归因说明。

    决策顺序：

    1. ``use_llm is False`` 或环境开关关闭 → 模板版。
    2. ``use_llm is True`` 但 API key/SDK/网络异常 → 降级到模板（带 error 字段）。
    3. 注入 ``client`` 时优先使用（便于测试）。
    """
    env_map = dict(env) if env is not None else dict(os.environ)
    if attribution is None:
        attribution = attribute(anomaly)
    # 1) 是否启用 LLM？
    if use_llm is None:
        enabled = llm_enabled(env=env_map)
    else:
        # 显式 use_llm=True 时仍需检查 API key，避免误用空 key 调用
        enabled = bool(use_llm) and bool(
            (env_map.get(OPENAI_API_KEY_ENV) or "").strip()
        )
    if not enabled:
        return _template_explanation(anomaly, attribution=attribution, max_len=max_len)
    # 2) 准备 SDK / 客户端
    chosen_client = client
    if chosen_client is None:
        openai_mod = _try_import_openai()
        if openai_mod is None:
            return LlmExplanation(
                text=_template_explanation(anomaly, attribution=attribution, max_len=max_len).text,
                source="template",
                error="openai SDK 未安装，已降级到模板",
                truncated=False,
            )
        try:
            # 兼容 openai>=1.x 与 旧版
            api_key = (env_map.get(OPENAI_API_KEY_ENV) or "").strip()
            if hasattr(openai_mod, "OpenAI"):
                chosen_client = openai_mod.OpenAI(api_key=api_key)
            else:  # pragma: no cover — 旧版 fallback
                openai_mod.api_key = api_key
                chosen_client = openai_mod
        except Exception as exc:  # pragma: no cover — 客户端构造失败
            tmpl = _template_explanation(anomaly, attribution=attribution, max_len=max_len)
            return LlmExplanation(
                text=tmpl.text,
                source="template",
                error=f"LLM 客户端初始化失败: {exc}",
                truncated=tmpl.truncated,
            )
    # 3) 真正调用
    prompt = _build_prompt(_summarize_anomaly(anomaly))
    try:
        text, pt, ct = _call_openai_chat(
            client=chosen_client,
            model=model,
            system_prompt=SYSTEM_PROMPT,
            user_prompt=prompt,
            timeout=timeout,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    except Exception as exc:
        tmpl = _template_explanation(anomaly, attribution=attribution, max_len=max_len)
        return LlmExplanation(
            text=tmpl.text,
            source="template",
            error=f"LLM 调用失败: {exc}",
            truncated=tmpl.truncated,
        )
    if not text:
        tmpl = _template_explanation(anomaly, attribution=attribution, max_len=max_len)
        return LlmExplanation(
            text=tmpl.text,
            source="template",
            error="LLM 返回空，已降级到模板",
            truncated=tmpl.truncated,
        )
    final, truncated = _truncate(text, max_len=max_len)
    return LlmExplanation(
        text=final,
        source="llm",
        model=model,
        prompt_tokens=pt,
        completion_tokens=ct,
        truncated=truncated,
    )


def explain_batch_with_llm(
    anomalies: Iterable[Anomaly],
    *,
    use_llm: bool | None = None,
    client: Any = None,
    model: str = DEFAULT_LLM_MODEL,
    timeout: float = DEFAULT_LLM_TIMEOUT_SEC,
    env: Mapping[str, str] | None = None,
    max_len: int = TEMPLATE_MAX_LEN,
) -> list[LlmExplanation]:
    """批量归因说明；失败/关闭的逐条降级到模板。"""
    out: list[LlmExplanation] = []
    for a in anomalies:
        out.append(
            explain_with_llm(
                a,
                use_llm=use_llm,
                client=client,
                model=model,
                timeout=timeout,
                env=env,
                max_len=max_len,
            )
        )
    return out


def annotate_anomaly_with_explanation(
    anomaly: Anomaly,
    *,
    use_llm: bool | None = None,
    client: Any = None,
    model: str = DEFAULT_LLM_MODEL,
    timeout: float = DEFAULT_LLM_TIMEOUT_SEC,
    env: Mapping[str, str] | None = None,
    max_len: int = TEMPLATE_MAX_LEN,
) -> Anomaly:
    """生成归因说明并以 ``attribution_text_explain`` 形式回填到 ``Anomaly``。

    注意：原 ``Anomaly.attribution_text`` 字段已被规则版归因占用；这里把
    LLM 说明作为附加字段落到 ``score_breakdown['llm_explanation']``，
    避免与规则归因冲突，且可在简报/HTML 中单独引用。
    """
    expl = explain_with_llm(
        anomaly,
        use_llm=use_llm,
        client=client,
        model=model,
        timeout=timeout,
        env=env,
        max_len=max_len,
    )
    new_breakdown: dict[str, Any] = dict(anomaly.score_breakdown or {})
    new_breakdown["llm_explanation"] = expl.to_dict()
    return Anomaly(
        year=anomaly.year,
        indicator_code=anomaly.indicator_code,
        anomaly_type=anomaly.anomaly_type,
        severity=anomaly.severity,
        score_breakdown=new_breakdown,
        evidence=anomaly.evidence,
        attribution=anomaly.attribution,
        attribution_text=anomaly.attribution_text,
        rule_id=anomaly.rule_id,
        detected_at=anomaly.detected_at,
    )
