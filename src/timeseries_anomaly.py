"""跨年异常聚合层（任务 16）。

把同表/跨表勾稽违规、跨年 SPC 漂移（CUSUM / EWMA / 方差突变 / 断崖 / 同比 / 环比）
聚合为一份统一的异常列表（``Anomaly``），落库到 ``anomalies`` 表，供后续排行榜
（任务 19）、Markdown 简报（任务 22）、HTML 看板（任务 24）消费。

设计要点
========

1. **不重新实现已有算法**：直接复用
   ``reconciler.run_intra_table`` / ``run_cross_table`` / ``spc.detect_drift`` /
   ``spc.detect_shift`` / ``spc.detect_variance_change`` / ``spc.detect_jumps``。
2. **统一严重度评分 0–10**：规则违例强度、SPC 漂移幅度、断崖 z 值各自映射到
   同一区间，方便排行榜排序与分级着色。
3. **per-indicator 隔离**：单条指标 SPC 抛错不阻塞其它指标聚合（``try/except``
   包住每条指标的处理）。
4. **DB 落库幂等**：(year, anomaly_type, indicator_code, rule_id) 唯一键
   ``ON CONFLICT DO UPDATE``，可重复跑同一年的聚合。
5. **可独立运行**：
   - ``aggregate_anomalies``：纯计算 + 返回 ``AggregateAnomaliesResult``，不写 DB；
   - ``aggregate_and_persist``：聚合 + 写库；
   - ``score_*`` 系列：可单独 import 用于 CLI / 报告着色。

异常类型
========

- ``reconciliation``  ：同表 / 跨表勾稽违规（每条 Violation → 1 条 Anomaly）。
- ``cusum``           ：CUSUM 漂移（CusumDrift.detected 为 True）。
- ``ewma``            ：EWMA 位移（EwmaShift.detected 为 True）。
- ``variance_change`` ：方差突变 F-test 显著。
- ``yoy_jump``        ：同比 z-score 超阈。
- ``mom_jump``        ：环比 z-score 超阈。
- ``jump``            ：单点跳跃（robust MAD 异常）超阈。
- ``missing``         ：该年度该指标在 national_kpi_facts 中无值。
"""
from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from .reconciler import run_cross_table, run_intra_table
from .rule_engine import (
    RULE_CROSS_TABLE,
    RULE_INTRA_TABLE,
    SEVERITY_CRITICAL,
    SEVERITY_ERROR,
    SEVERITY_INFO,
    SEVERITY_WARN,
    Violation,
)
from .spc import (
    detect_drift,
    detect_jumps,
    detect_shift,
    detect_variance_change,
)
from .spc.change_point import (
    get_config_for_indicator as get_f_test_config,
    get_jump_config_for_indicator,
)
from .spc.cusum import get_config_for_indicator as get_cusum_config
from .spc.ewma import get_config_for_indicator as get_ewma_config


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

# 异常类型常量
ANOMALY_RECONCILIATION = "reconciliation"
ANOMALY_CUSUM = "cusum"
ANOMALY_EWMA = "ewma"
ANOMALY_VARIANCE_CHANGE = "variance_change"
ANOMALY_YOY_JUMP = "yoy_jump"
ANOMALY_MOM_JUMP = "mom_jump"
ANOMALY_JUMP = "jump"
ANOMALY_MISSING = "missing"

VALID_ANOMALY_TYPES: frozenset[str] = frozenset(
    {
        ANOMALY_RECONCILIATION,
        ANOMALY_CUSUM,
        ANOMALY_EWMA,
        ANOMALY_VARIANCE_CHANGE,
        ANOMALY_YOY_JUMP,
        ANOMALY_MOM_JUMP,
        ANOMALY_JUMP,
        ANOMALY_MISSING,
    }
)

# 严重度字符串 → 评分（0–10）
_SEVERITY_BASE_SCORE: dict[str, float] = {
    SEVERITY_INFO: 2.0,
    SEVERITY_WARN: 5.0,
    SEVERITY_ERROR: 7.0,
    SEVERITY_CRITICAL: 10.0,
}

# 用于排行榜着色的分档阈值
SEVERITY_BAND_LOW = "low"        # < 3
SEVERITY_BAND_MEDIUM = "medium"  # 3–6
SEVERITY_BAND_HIGH = "high"      # 6–8
SEVERITY_BAND_CRITICAL = "critical"  # > 8


# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Anomaly:
    """单条统一异常记录（写入 anomalies 表 / 排行榜 / 简报共用）。"""

    year: int
    indicator_code: str
    anomaly_type: str
    severity: float                        # 0–10
    score_breakdown: dict[str, Any]
    evidence: dict[str, Any]
    attribution: tuple[str, ...] = ()
    attribution_text: str = ""
    rule_id: str = ""
    detected_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "year": self.year,
            "indicator_code": self.indicator_code,
            "anomaly_type": self.anomaly_type,
            "severity": round(float(self.severity), 2),
            "score_breakdown": dict(self.score_breakdown),
            "evidence": dict(self.evidence),
            "attribution": list(self.attribution),
            "attribution_text": self.attribution_text,
            "rule_id": self.rule_id,
            "detected_at": self.detected_at,
        }

    @property
    def band(self) -> str:
        """返回排行榜分档：low/medium/high/critical。"""
        s = float(self.severity)
        if s < 3.0:
            return SEVERITY_BAND_LOW
        if s < 6.0:
            return SEVERITY_BAND_MEDIUM
        if s < 8.0:
            return SEVERITY_BAND_HIGH
        return SEVERITY_BAND_CRITICAL


@dataclass(frozen=True)
class AggregateAnomaliesResult:
    """一次 ``aggregate_anomalies`` 调用的结构化结果。"""

    year: int
    anomalies: tuple[Anomaly, ...]
    by_type: dict[str, int]
    by_severity_band: dict[str, int]
    indicators_scanned: int
    anomalies_by_indicator: dict[str, int]

    @property
    def total(self) -> int:
        return len(self.anomalies)

    def to_dict(self) -> dict[str, Any]:
        return {
            "year": self.year,
            "total": self.total,
            "anomalies": [a.to_dict() for a in self.anomalies],
            "by_type": dict(self.by_type),
            "by_severity_band": dict(self.by_severity_band),
            "indicators_scanned": self.indicators_scanned,
            "anomalies_by_indicator": dict(self.anomalies_by_indicator),
        }


# ---------------------------------------------------------------------------
# 工具：安全数值 / 缺数 / 时间戳
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe_float(v: Any) -> float | None:
    """把任意输入转 float；非数值 / None / NaN / inf 返回 None。"""
    if v is None:
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(x) or math.isinf(x):
        return None
    return x


def _abs_diff(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return abs(a - b)


def _relative_diff(a: float | None, b: float | None) -> float | None:
    """相对差异 = |a-b| / max(|b|, |a|, 1)  避免除零；缺数返回 None。"""
    if a is None or b is None:
        return None
    denom = max(abs(b), abs(a), 1.0)
    return abs(a - b) / denom


def severity_band(severity: float) -> str:
    """把 0–10 评分映射到分档字符串。"""
    if severity < 3.0:
        return SEVERITY_BAND_LOW
    if severity < 6.0:
        return SEVERITY_BAND_MEDIUM
    if severity < 8.0:
        return SEVERITY_BAND_HIGH
    return SEVERITY_BAND_CRITICAL


# ---------------------------------------------------------------------------
# 严重度评分（每个检测器 → 0–10）
# ---------------------------------------------------------------------------


def _clamp(x: float, lo: float = 0.0, hi: float = 10.0) -> float:
    return max(lo, min(hi, x))


def score_reconciliation(violation: Violation) -> float:
    """把规则违例打分到 0–10：基础分（按 severity 等级）+ 相对差异 boost。"""
    base = _SEVERITY_BASE_SCORE.get(violation.severity, 5.0)
    rd = _relative_diff(violation.left_value, violation.right_value)
    if rd is None:
        return _clamp(base)
    # 相对差异 0 → 不加；1.0（数量级差） → +2 分
    boost = min(rd, 1.0) * 2.0
    return _clamp(base + boost)


def _score_from_named_severity(sev_str: str | None, *, extra: float = 0.0) -> float:
    """SPC 子模块返回的 severity 字符串 → 0–10。"""
    base = _SEVERITY_BASE_SCORE.get(sev_str or "", 5.0)
    return _clamp(base + extra)


def score_cusum(drift: Any) -> float:
    """把 CusumDrift 打分到 0–10。"""
    extra = 0.0
    cfg = getattr(drift, "config", None)
    h = getattr(cfg, "h", None) if cfg is not None else None
    mag = getattr(drift, "magnitude", None)
    if h and mag:
        try:
            ratio = abs(float(mag)) / float(h)
            extra = min(ratio, 1.0) * 2.0
        except (TypeError, ValueError):
            extra = 0.0
    return _score_from_named_severity(getattr(drift, "severity", None), extra=extra)


def score_ewma(shift: Any) -> float:
    """把 EwmaShift 打分到 0–10。"""
    return _score_from_named_severity(getattr(shift, "severity", None))


def score_variance(variance: Any) -> float:
    """把 VarianceChange 打分到 0–10。"""
    return _score_from_named_severity(getattr(variance, "severity", None))


def score_jump(detection: Any) -> float:
    """把 JumpDetection 打分到 0–10（额外用 max_abs_z 加成）。"""
    extra = 0.0
    z = getattr(detection, "max_abs_z", None)
    if z is not None:
        try:
            extra = min(abs(float(z)) / 4.0, 1.0) * 2.0
        except (TypeError, ValueError):
            extra = 0.0
    return _score_from_named_severity(getattr(detection, "severity", None), extra=extra)


def score_missing(*, year: int | None, indicator_code: str | None) -> float:
    """缺数异常的默认评分（较低，1.5）。"""
    return 1.5


# ---------------------------------------------------------------------------
# 归因（规则版，任务 17 会扩展）
# ---------------------------------------------------------------------------


def _attribute_reconciliation(v: Violation) -> tuple[str, ...]:
    """简单规则版归因（任务 17 会替换为更完整版本）。"""
    ev = dict(v.evidence) if v.evidence else {}
    reasons: list[str] = []
    left = ev.get("left") or {}
    right = ev.get("right") or {}
    if isinstance(left, dict) and isinstance(right, dict):
        ls = left.get("source")
        rs = right.get("source")
        if ls and rs and ls != rs:
            reasons.append(
                f"跨源口径不一致：{ls}.{left.get('field')} vs {rs}.{right.get('field')}"
            )
    rd = _relative_diff(v.left_value, v.right_value)
    if rd is not None and rd > 0.05:
        reasons.append(f"相对差异 {rd:.1%} 超过 5% 容忍线")
    if v.severity in (SEVERITY_ERROR, SEVERITY_CRITICAL):
        reasons.append(f"高严重度（{v.severity}），需人工复核")
    if not reasons:
        reasons.append("需人工核对原始数据与字段定义")
    return tuple(reasons)


def _attribute_spc(kind: str, *, magnitude: float | None = None,
                   max_z: float | None = None) -> tuple[str, ...]:
    reasons: list[str] = []
    if kind in (ANOMALY_CUSUM, ANOMALY_EWMA):
        if magnitude is not None:
            reasons.append(f"时序均值出现持续偏移（幅度 {magnitude:.3f}）")
        else:
            reasons.append("时序均值出现持续偏移")
        reasons.append("可能为规则改版 / 填报口径变更 / 数据源切换")
    elif kind == ANOMALY_VARIANCE_CHANGE:
        reasons.append("时序方差出现显著突变")
        reasons.append("可能为数据稳定性下降 / 抽样口径调整 / 录入异常")
    elif kind in (ANOMALY_YOY_JUMP, ANOMALY_MOM_JUMP, ANOMALY_JUMP):
        if max_z is not None:
            reasons.append(f"出现单点/同比/环比剧烈跳变（|z|={max_z:.2f}）")
        else:
            reasons.append("出现单点/同比/环比剧烈跳变")
        reasons.append("可能为一次性事件 / 填报错误 / 临时政策影响")
    else:
        reasons.append("未识别归因，需人工核对")
    return tuple(reasons)


def _attribute_text(anomaly_type: str, reasons: Sequence[str]) -> str:
    head = {
        ANOMALY_RECONCILIATION: "勾稽异常",
        ANOMALY_CUSUM: "CUSUM 漂移",
        ANOMALY_EWMA: "EWMA 位移",
        ANOMALY_VARIANCE_CHANGE: "方差突变",
        ANOMALY_YOY_JUMP: "同比跳变",
        ANOMALY_MOM_JUMP: "环比跳变",
        ANOMALY_JUMP: "单点跳跃",
        ANOMALY_MISSING: "数据缺失",
    }.get(anomaly_type, anomaly_type)
    body = "；".join(reasons) if reasons else "需人工复核"
    return f"{head}：{body}"


# ---------------------------------------------------------------------------
# 数据装载：从 DB 拉时序
# ---------------------------------------------------------------------------


def fetch_indicator_timeseries(
    conn: sqlite3.Connection,
    indicator_code: str,
) -> list[tuple[int, float]]:
    """从 ``national_kpi_facts`` 拉取某指标的 (year, value) 升序序列，缺数跳过。"""
    if conn is None or not indicator_code:
        return []
    try:
        rows = conn.execute(
            "SELECT year, value FROM national_kpi_facts "
            "WHERE indicator_code=? ORDER BY year ASC",
            (indicator_code,),
        ).fetchall()
    except sqlite3.OperationalError:
        return []
    out: list[tuple[int, float]] = []
    for r in rows:
        v = _safe_float(r["value"])
        if v is None:
            continue
        out.append((int(r["year"]), v))
    return out


def list_indicators_with_facts(conn: sqlite3.Connection) -> list[str]:
    """返回 national_kpi_facts 中出现过的所有 indicator_code（去重 + 升序）。"""
    if conn is None:
        return []
    try:
        rows = conn.execute(
            "SELECT DISTINCT indicator_code FROM national_kpi_facts "
            "WHERE indicator_code IS NOT NULL AND indicator_code != '' "
            "ORDER BY indicator_code ASC"
        ).fetchall()
    except sqlite3.OperationalError:
        return []
    return [str(r["indicator_code"]) for r in rows]


def list_years_in_facts(conn: sqlite3.Connection) -> list[int]:
    """返回 national_kpi_facts 中所有出现过的年度（升序）。"""
    if conn is None:
        return []
    try:
        rows = conn.execute(
            "SELECT DISTINCT year FROM national_kpi_facts ORDER BY year ASC"
        ).fetchall()
    except sqlite3.OperationalError:
        return []
    return [int(r["year"]) for r in rows]


# ---------------------------------------------------------------------------
# Violation → Anomaly 转换
# ---------------------------------------------------------------------------


def _violation_to_anomaly(
    v: Violation,
    *,
    year: int,
    meta_dir: str | Path | None,
) -> Anomaly:
    """把单条 Violation 转 Anomaly。"""
    ev = dict(v.evidence) if v.evidence else {}
    score = score_reconciliation(v)
    breakdown = {
        "components": {
            "base_severity": v.severity,
            "base_score": _SEVERITY_BASE_SCORE.get(v.severity, 5.0),
            "relative_diff": _relative_diff(v.left_value, v.right_value),
            "abs_diff": _abs_diff(v.left_value, v.right_value),
        },
        "formula": "base + min(relative_diff, 1.0) * 2.0",
    }
    reasons = _attribute_reconciliation(v)
    return Anomaly(
        year=year,
        indicator_code=v.target_indicator or "",
        anomaly_type=ANOMALY_RECONCILIATION,
        severity=score,
        score_breakdown=breakdown,
        evidence={
            "rule_id": v.rule_id,
            "rule_name": v.rule_name,
            "rule_type": v.rule_type,
            "left_value": v.left_value,
            "right_value": v.right_value,
            "diff": v.diff,
            "abs_diff": v.abs_diff,
            "message": v.message,
            "rule_evidence": ev,
        },
        attribution=reasons,
        attribution_text=_attribute_text(ANOMALY_RECONCILIATION, reasons),
        rule_id=v.rule_id or "",
        detected_at=_now_iso(),
    )


# ---------------------------------------------------------------------------
# SPC → Anomaly 转换
# ---------------------------------------------------------------------------


def _cusum_to_anomaly(
    drift: Any,
    *,
    year: int,
    indicator_code: str,
) -> Anomaly:
    score = score_cusum(drift)
    cfg = getattr(drift, "config", None)
    breakdown = {
        "components": {
            "severity": getattr(drift, "severity", None),
            "base_score": _SEVERITY_BASE_SCORE.get(getattr(drift, "severity", ""), 5.0),
            "magnitude": getattr(drift, "magnitude", None),
            "h_threshold": getattr(cfg, "h", None) if cfg is not None else None,
            "side": getattr(cfg, "side", None) if cfg is not None else None,
        },
        "formula": "base + min(|magnitude|/h, 1.0) * 2.0",
    }
    reasons = _attribute_spc(
        ANOMALY_CUSUM, magnitude=getattr(drift, "magnitude", None)
    )
    evidence = {
        "detected": getattr(drift, "detected", None),
        "trigger_index": getattr(drift, "trigger_index", None),
        "trigger_year": getattr(drift, "trigger_year", None),
        "side": getattr(drift, "side", None),
        "magnitude": getattr(drift, "magnitude", None),
        "baseline_mean": getattr(drift, "baseline_mean", None),
        "baseline_sigma": getattr(drift, "baseline_sigma", None),
        "baseline_indices": list(getattr(drift, "baseline_indices", []) or []),
    }
    return Anomaly(
        year=year,
        indicator_code=indicator_code,
        anomaly_type=ANOMALY_CUSUM,
        severity=score,
        score_breakdown=breakdown,
        evidence=evidence,
        attribution=reasons,
        attribution_text=_attribute_text(ANOMALY_CUSUM, reasons),
        rule_id="",
        detected_at=_now_iso(),
    )


def _ewma_to_anomaly(shift: Any, *, year: int, indicator_code: str) -> Anomaly:
    score = score_ewma(shift)
    cfg = getattr(shift, "config", None)
    breakdown = {
        "components": {
            "severity": getattr(shift, "severity", None),
            "base_score": _SEVERITY_BASE_SCORE.get(getattr(shift, "severity", ""), 5.0),
            "magnitude": getattr(shift, "magnitude", None),
            "l_coefficient": getattr(cfg, "l", None) if cfg is not None else None,
        },
        "formula": "base（按 severity 等级）",
    }
    reasons = _attribute_spc(ANOMALY_EWMA)
    evidence = {
        "detected": getattr(shift, "detected", None),
        "trigger_index": getattr(shift, "trigger_index", None),
        "trigger_year": getattr(shift, "trigger_year", None),
        "side": getattr(shift, "side", None),
        "magnitude": getattr(shift, "magnitude", None),
        "baseline_mean": getattr(shift, "baseline_mean", None),
        "baseline_sigma": getattr(shift, "baseline_sigma", None),
    }
    return Anomaly(
        year=year,
        indicator_code=indicator_code,
        anomaly_type=ANOMALY_EWMA,
        severity=score,
        score_breakdown=breakdown,
        evidence=evidence,
        attribution=reasons,
        attribution_text=_attribute_text(ANOMALY_EWMA, reasons),
        rule_id="",
        detected_at=_now_iso(),
    )


def _variance_to_anomaly(
    variance: Any,
    *,
    year: int,
    indicator_code: str,
) -> Anomaly:
    score = score_variance(variance)
    breakdown = {
        "components": {
            "severity": getattr(variance, "severity", None),
            "base_score": _SEVERITY_BASE_SCORE.get(getattr(variance, "severity", ""), 5.0),
            "f_statistic": getattr(variance, "f_statistic", None),
            "p_value": getattr(variance, "p_value", None),
            "ratio": getattr(variance, "ratio", None),
        },
        "formula": "base（按 severity 等级）",
    }
    reasons = _attribute_spc(ANOMALY_VARIANCE_CHANGE)
    evidence = {
        "detected": getattr(variance, "detected", None),
        "split_index": getattr(variance, "split_index", None),
        "split_year": getattr(variance, "split_year", None),
        "side": getattr(variance, "side", None),
        "f_statistic": getattr(variance, "f_statistic", None),
        "p_value": getattr(variance, "p_value", None),
        "prior_var": getattr(variance, "prior_var", None),
        "post_var": getattr(variance, "post_var", None),
        "ratio": getattr(variance, "ratio", None),
    }
    return Anomaly(
        year=year,
        indicator_code=indicator_code,
        anomaly_type=ANOMALY_VARIANCE_CHANGE,
        severity=score,
        score_breakdown=breakdown,
        evidence=evidence,
        attribution=reasons,
        attribution_text=_attribute_text(ANOMALY_VARIANCE_CHANGE, reasons),
        rule_id="",
        detected_at=_now_iso(),
    )


def _jump_to_anomaly(
    detection: Any,
    *,
    year: int,
    indicator_code: str,
) -> Anomaly:
    score = score_jump(detection)
    kind = getattr(detection, "kind", None)
    anomaly_type = {
        "yoy": ANOMALY_YOY_JUMP,
        "mom": ANOMALY_MOM_JUMP,
        "jump": ANOMALY_JUMP,
    }.get(kind, ANOMALY_JUMP)
    breakdown = {
        "components": {
            "severity": getattr(detection, "severity", None),
            "base_score": _SEVERITY_BASE_SCORE.get(getattr(detection, "severity", ""), 5.0),
            "max_abs_z": getattr(detection, "max_abs_z", None),
            "kind": kind,
        },
        "formula": "base + min(|z|/4, 1.0) * 2.0",
    }
    reasons = _attribute_spc(anomaly_type, max_z=getattr(detection, "max_abs_z", None))
    evidence = {
        "detected": getattr(detection, "detected", None),
        "n_points": getattr(detection, "n_points", None),
        "n_detected": getattr(detection, "n_detected", None),
        "trigger_index": getattr(detection, "trigger_index", None),
        "trigger_year": getattr(detection, "trigger_year", None),
        "direction": getattr(detection, "direction", None),
        "max_abs_z": getattr(detection, "max_abs_z", None),
        "kind": kind,
    }
    return Anomaly(
        year=year,
        indicator_code=indicator_code,
        anomaly_type=anomaly_type,
        severity=score,
        score_breakdown=breakdown,
        evidence=evidence,
        attribution=reasons,
        attribution_text=_attribute_text(anomaly_type, reasons),
        rule_id="",
        detected_at=_now_iso(),
    )


# ---------------------------------------------------------------------------
# 单指标 SPC 聚合
# ---------------------------------------------------------------------------


def _timeseries_to_arrays(
    pairs: list[tuple[int, float]],
    target_year: int,
) -> tuple[list[float], list[int]]:
    """时序 → (values, years) 数组；按升序。"""
    pairs_sorted = sorted(pairs, key=lambda x: x[0])
    years = [int(p[0]) for p in pairs_sorted]
    values = [float(p[1]) for p in pairs_sorted]
    return values, years


def _sliced_to_year(
    values: list[float],
    years: list[int],
    target_year: int,
) -> tuple[list[float], list[int]]:
    """把时序裁剪到 [min_year, target_year] 区间（含）。"""
    if not values:
        return [], []
    pairs = sorted(zip(years, values), key=lambda x: x[0])
    pairs = [p for p in pairs if p[0] <= target_year]
    ys = [int(p[0]) for p in pairs]
    vs = [float(p[1]) for p in pairs]
    return vs, ys


def _aggregate_spc_for_indicator(
    conn: sqlite3.Connection,
    indicator_code: str,
    year: int,
    meta_dir: str | Path | None,
) -> list[Anomaly]:
    """对单条指标做 SPC 四件套（CUSUM + EWMA + F-test + jump），返回触发列表。"""
    pairs = fetch_indicator_timeseries(conn, indicator_code)
    if not pairs:
        return []
    values_all, years_all = _timeseries_to_arrays(pairs, year)
    if year not in years_all:
        return []  # 该年度无值 → 跳过 SPC（缺数异常另外处理）
    values, years = _sliced_to_year(values_all, years_all, year)
    if len(values) < 2:
        return []

    out: list[Anomaly] = []
    # ---- CUSUM ----
    try:
        cfg = get_cusum_config(indicator_code, meta_dir)
        drift = detect_drift(values, cfg=cfg, years=years)
        if getattr(drift, "detected", False) and getattr(drift, "trigger_year", None) == year:
            out.append(_cusum_to_anomaly(drift, year=year, indicator_code=indicator_code))
    except Exception:
        pass

    # ---- EWMA ----
    try:
        cfg = get_ewma_config(indicator_code, meta_dir)
        shift = detect_shift(values, cfg=cfg, years=years)
        if getattr(shift, "detected", False) and getattr(shift, "trigger_year", None) == year:
            out.append(_ewma_to_anomaly(shift, year=year, indicator_code=indicator_code))
    except Exception:
        pass

    # ---- F-test ----
    try:
        cfg = get_f_test_config(indicator_code, meta_dir)
        var = detect_variance_change(values, cfg=cfg, years=years)
        if getattr(var, "detected", False) and getattr(var, "split_year", None) == year:
            out.append(_variance_to_anomaly(var, year=year, indicator_code=indicator_code))
    except Exception:
        pass

    # ---- 断崖 / 同比 / 环比（任选其一，最强一条入库）----
    try:
        jcfg = get_jump_config_for_indicator(indicator_code, meta_dir)
        for kind in ("yoy", "mom", "jump"):
            det = detect_jumps(values, kind=kind, cfg=jcfg, years=years)
            if getattr(det, "detected", False) and getattr(det, "trigger_year", None) == year:
                out.append(_jump_to_anomaly(det, year=year, indicator_code=indicator_code))
                break  # 同年同指标只入最强一条
    except Exception:
        pass

    return out


# ---------------------------------------------------------------------------
# 缺数异常
# ---------------------------------------------------------------------------


def _missing_anomalies_for_year(
    conn: sqlite3.Connection,
    year: int,
    *,
    known_indicators: Sequence[str] | None = None,
) -> list[Anomaly]:
    """对该年度未在 national_kpi_facts 中出现的指标发缺数异常（仅当 known_indicators 提供时）。"""
    if known_indicators is None:
        return []
    present: set[str] = set()
    try:
        rows = conn.execute(
            "SELECT DISTINCT indicator_code FROM national_kpi_facts WHERE year=?",
            (int(year),),
        ).fetchall()
    except sqlite3.OperationalError:
        rows = []
    for r in rows:
        code = r["indicator_code"]
        if code:
            present.add(str(code))
    out: list[Anomaly] = []
    for code in known_indicators:
        if code in present:
            continue
        score = score_missing(year=year, indicator_code=code)
        reasons = ("该年度该指标在 national_kpi_facts 中无值", "需核对填报系统 / 上报流程")
        out.append(
            Anomaly(
                year=int(year),
                indicator_code=code,
                anomaly_type=ANOMALY_MISSING,
                severity=score,
                score_breakdown={
                    "components": {"base_score": score},
                    "formula": "constant(1.5)",
                },
                evidence={"indicator_code": code, "year": int(year)},
                attribution=reasons,
                attribution_text=_attribute_text(ANOMALY_MISSING, reasons),
                rule_id="",
                detected_at=_now_iso(),
            )
        )
    return out


# ---------------------------------------------------------------------------
# 主入口：聚合
# ---------------------------------------------------------------------------


def aggregate_anomalies(
    conn: sqlite3.Connection,
    year: int,
    meta_dir: str | Path | None = None,
    *,
    include_missing: bool = True,
    include_spc: bool = True,
    include_reconciliation: bool = True,
    known_indicators: Sequence[str] | None = None,
) -> AggregateAnomaliesResult:
    """聚合 ``year`` 年的全部异常（不写库）。

    - ``include_reconciliation``：是否跑同表/跨表勾稽违规。
    - ``include_spc``           ：是否跑 CUSUM/EWMA/F-test/同比/环比/断崖。
    - ``include_missing``      ：是否生成缺数异常（需提供 ``known_indicators``）。
    - ``known_indicators``     ：完整 55 项指标列表；提供时启用缺数检测。
    """
    if conn is None or year is None:
        return AggregateAnomaliesResult(
            year=int(year) if year is not None else 0,
            anomalies=(),
            by_type={},
            by_severity_band={},
            indicators_scanned=0,
            anomalies_by_indicator={},
        )

    year = int(year)
    anomalies: list[Anomaly] = []
    indicator_codes = list_indicators_with_facts(conn)
    if not indicator_codes:
        indicator_codes = list(known_indicators or [])

    # 1) 同表/跨表勾稽（按指标分批跑 → 1 个指标的所有 violation 一起收集）
    if include_reconciliation:
        for code in indicator_codes:
            try:
                intra = run_intra_table(conn, indicator=code, year=year)
            except Exception:
                intra = []
            try:
                cross = run_cross_table(conn, indicator=code, year=year)
            except Exception:
                cross = []
            for v in intra:
                anomalies.append(_violation_to_anomaly(v, year=year, meta_dir=meta_dir))
            for v in cross:
                anomalies.append(_violation_to_anomaly(v, year=year, meta_dir=meta_dir))

    # 2) 跨年 SPC（按指标分批跑）
    if include_spc:
        for code in indicator_codes:
            try:
                anomalies.extend(
                    _aggregate_spc_for_indicator(conn, code, year, meta_dir)
                )
            except Exception:
                # 单指标 SPC 抛错不阻塞整轮
                continue

    # 3) 缺数异常（仅在传 known_indicators 时）
    if include_missing and known_indicators:
        try:
            anomalies.extend(
                _missing_anomalies_for_year(
                    conn, year, known_indicators=known_indicators
                )
            )
        except Exception:
            pass

    # 摘要
    by_type: dict[str, int] = {}
    by_band: dict[str, int] = {}
    by_indicator: dict[str, int] = {}
    for a in anomalies:
        by_type[a.anomaly_type] = by_type.get(a.anomaly_type, 0) + 1
        band = a.band
        by_band[band] = by_band.get(band, 0) + 1
        if a.indicator_code:
            by_indicator[a.indicator_code] = by_indicator.get(a.indicator_code, 0) + 1

    return AggregateAnomaliesResult(
        year=year,
        anomalies=tuple(anomalies),
        by_type=by_type,
        by_severity_band=by_band,
        indicators_scanned=len(indicator_codes),
        anomalies_by_indicator=by_indicator,
    )


# ---------------------------------------------------------------------------
# DB 落库
# ---------------------------------------------------------------------------


_INSERT_SQL = """
INSERT INTO anomalies
    (year, indicator_code, anomaly_type, severity, score_breakdown,
     evidence, attribution, attribution_text, rule_id, detected_at)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""

_UPDATE_SQL = """
UPDATE anomalies SET
    severity         = ?,
    score_breakdown  = ?,
    evidence         = ?,
    attribution      = ?,
    attribution_text = ?,
    detected_at      = ?
WHERE year = ? AND anomaly_type = ?
  AND IFNULL(indicator_code, '') = ?
  AND IFNULL(rule_id, '') = ?
"""

_LOOKUP_SQL = """
SELECT id FROM anomalies
WHERE year = ? AND anomaly_type = ?
  AND IFNULL(indicator_code, '') = ?
  AND IFNULL(rule_id, '') = ?
LIMIT 1
"""


def _ensure_unique_index(conn: sqlite3.Connection) -> None:
    """确保 ``anomalies`` 表有 ``(year, anomaly_type, indicator_code, rule_id)`` 唯一索引。

    幂等：``CREATE UNIQUE INDEX IF NOT EXISTS`` 不会抛错。
    """
    try:
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_anomalies_unique_key "
            "ON anomalies (year, anomaly_type, indicator_code, rule_id)"
        )
    except sqlite3.OperationalError:
        # 表未建时跳过
        pass


def upsert_anomalies(
    conn: sqlite3.Connection,
    anomalies: Iterable[Anomaly],
) -> int:
    """把 Anomaly 列表 upsert 到 ``anomalies`` 表，返回写入条数。

    - 业务唯一键：``(year, anomaly_type, indicator_code, rule_id)``。
    - 缺 rule_id 时使用 ``__none__`` 兜底，避免 Python 端 None 比较歧义。
    - 首次调用会惰性创建 ``idx_anomalies_unique_key`` 唯一索引。
    - 写入采用「先 SELECT 再 UPDATE/INSERT」策略，避免依赖
      ``ON CONFLICT`` 唯一约束（DB schema 在任务 3 中未声明 UNIQUE）。
    """
    if conn is None:
        return 0
    items = list(anomalies)
    if not items:
        return 0
    _ensure_unique_index(conn)
    n_written = 0
    with conn:
        for a in items:
            row_tuple = (
                int(a.year),
                a.anomaly_type,
                a.indicator_code or "",
                a.rule_id or "__none__",
            )
            sb = json.dumps(a.score_breakdown, ensure_ascii=False, default=str)
            ev = json.dumps(a.evidence, ensure_ascii=False, default=str)
            at = json.dumps(list(a.attribution), ensure_ascii=False)
            text = a.attribution_text or ""
            detected = a.detected_at or _now_iso()
            existing = conn.execute(_LOOKUP_SQL, row_tuple).fetchone()
            if existing is None:
                conn.execute(
                    _INSERT_SQL,
                    (
                        int(a.year),
                        a.indicator_code or "",
                        a.anomaly_type,
                        float(a.severity),
                        sb,
                        ev,
                        at,
                        text,
                        a.rule_id or "__none__",
                        detected,
                    ),
                )
            else:
                conn.execute(
                    _UPDATE_SQL,
                    (
                        float(a.severity),
                        sb,
                        ev,
                        at,
                        text,
                        detected,
                        *row_tuple,
                    ),
                )
            n_written += 1
    return n_written


def clear_anomalies_for_year(
    conn: sqlite3.Connection,
    year: int,
    *,
    anomaly_type: str | None = None,
) -> int:
    """删除 ``anomalies`` 表中某年（可选指定 type）的全部记录，返回删除条数。"""
    if conn is None:
        return 0
    if anomaly_type is None:
        cur = conn.execute("DELETE FROM anomalies WHERE year=?", (int(year),))
    else:
        cur = conn.execute(
            "DELETE FROM anomalies WHERE year=? AND anomaly_type=?",
            (int(year), anomaly_type),
        )
    conn.commit()
    return int(cur.rowcount or 0)


def aggregate_and_persist(
    conn: sqlite3.Connection,
    year: int,
    meta_dir: str | Path | None = None,
    *,
    clear_first: bool = True,
    known_indicators: Sequence[str] | None = None,
) -> AggregateAnomaliesResult:
    """聚合 + 写库一条龙。

    - ``clear_first=True`` 时先 ``clear_anomalies_for_year`` 再写，避免重复行。
    - 返回 ``AggregateAnomaliesResult``（与 ``aggregate_anomalies`` 同结构）。
    """
    if conn is None:
        raise ValueError("conn 不能为 None")
    result = aggregate_anomalies(
        conn,
        year,
        meta_dir=meta_dir,
        known_indicators=known_indicators,
    )
    if clear_first:
        clear_anomalies_for_year(conn, year)
    upsert_anomalies(conn, result.anomalies)
    return result


def list_anomalies(
    conn: sqlite3.Connection,
    *,
    year: int | None = None,
    anomaly_type: str | None = None,
    indicator_code: str | None = None,
    min_severity: float | None = None,
    order_by: str = "severity",
    descending: bool = True,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """从 ``anomalies`` 表查询记录（返回 dict 列表，便于序列化）。"""
    if conn is None:
        return []
    clauses: list[str] = []
    params: list[Any] = []
    if year is not None:
        clauses.append("year=?")
        params.append(int(year))
    if anomaly_type is not None:
        clauses.append("anomaly_type=?")
        params.append(anomaly_type)
    if indicator_code is not None:
        clauses.append("indicator_code=?")
        params.append(indicator_code)
    if min_severity is not None:
        clauses.append("severity>=?")
        params.append(float(min_severity))
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    valid_order = {"severity", "year", "anomaly_type", "indicator_code", "detected_at"}
    order_col = order_by if order_by in valid_order else "severity"
    order_dir = "DESC" if descending else "ASC"
    sql = (
        "SELECT id, year, indicator_code, anomaly_type, severity, score_breakdown, "
        "evidence, attribution, attribution_text, rule_id, detected_at "
        "FROM anomalies" + where + f" ORDER BY {order_col} {order_dir}"
    )
    if limit is not None and int(limit) > 0:
        sql += f" LIMIT {int(limit)}"
    try:
        rows = conn.execute(sql, params).fetchall()
    except sqlite3.OperationalError:
        return []
    out: list[dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        # 还原 JSON 字段
        for k in ("score_breakdown", "evidence", "attribution"):
            v = d.get(k)
            if isinstance(v, str) and v:
                try:
                    d[k] = json.loads(v)
                except (TypeError, ValueError):
                    pass
        out.append(d)
    return out


# ---------------------------------------------------------------------------
# 包内导出
# ---------------------------------------------------------------------------


__all__ = [
    # 常量
    "ANOMALY_RECONCILIATION",
    "ANOMALY_CUSUM",
    "ANOMALY_EWMA",
    "ANOMALY_VARIANCE_CHANGE",
    "ANOMALY_YOY_JUMP",
    "ANOMALY_MOM_JUMP",
    "ANOMALY_JUMP",
    "ANOMALY_MISSING",
    "VALID_ANOMALY_TYPES",
    "SEVERITY_BAND_LOW",
    "SEVERITY_BAND_MEDIUM",
    "SEVERITY_BAND_HIGH",
    "SEVERITY_BAND_CRITICAL",
    # 数据类
    "Anomaly",
    "AggregateAnomaliesResult",
    # 评分
    "score_reconciliation",
    "score_cusum",
    "score_ewma",
    "score_variance",
    "score_jump",
    "score_missing",
    "severity_band",
    # 装载
    "fetch_indicator_timeseries",
    "list_indicators_with_facts",
    "list_years_in_facts",
    # 主入口
    "aggregate_anomalies",
    "aggregate_and_persist",
    # DB
    "upsert_anomalies",
    "clear_anomalies_for_year",
    "list_anomalies",
]
