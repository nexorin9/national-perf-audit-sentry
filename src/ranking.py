"""不自洽排行榜（任务 19）。

按 (indicator_code, anomaly_type) 维度聚合 ``anomalies`` 表中的异常，
按 ``max_severity`` 降序输出 TOP N，附指标名称/维度/责任科室/整改优先级
（基于 ``max_severity`` 阈值：P0 ≥ 8 / P1 ≥ 6 / P2 ≥ 3 / P3 < 3）。

设计要点
========

1. **不重新评分**：直接消费 ``anomalies`` 表或 ``Anomaly`` 列表，调用方已落库的
   ``severity``（0-10）作为排序键。
2. **聚合粒度**：(indicator_code, anomaly_type) 一组 → 一行；同一指标的多个
   异常类型独立排行，便于「跨表勾稽 + 时序漂移」并列出现。
3. **指标元数据**  从 ``indicators_meta.load_indicators`` 补齐中文名 / 维度 /
   责任科室；查不到时降级为空串。
4. **DataFrame 友好**：除 ``to_dict`` 之外另提供 ``to_dataframe_dict`` 返回
   dict-of-lists，可直接 ``pd.DataFrame(...)`` 构造。
5. **持久化**  ``write_top_inconsistencies_json`` 把结果写到
   ``reports/top_inconsistencies.json``，含 generated_at / year 上下文。
6. **零外部 API 依赖**  不依赖 LLM；纯规则 + 排序。
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from .indicators_meta import load_indicators
from .timeseries_anomaly import Anomaly, list_anomalies


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

DEFAULT_TOP_N = 10
DEFAULT_REPORT_FILENAME = "top_inconsistencies.json"
DEFAULT_REPORT_DIRNAME = "reports"

# 整改优先级等级（按严重度降序）
PRIORITY_CRITICAL = "P0"
PRIORITY_HIGH = "P1"
PRIORITY_MEDIUM = "P2"
PRIORITY_LOW = "P3"

PRIORITY_ORDER: tuple[str, ...] = (
    PRIORITY_CRITICAL,
    PRIORITY_HIGH,
    PRIORITY_MEDIUM,
    PRIORITY_LOW,
)
VALID_PRIORITIES: frozenset[str] = frozenset(PRIORITY_ORDER)

# 严重度 → 优先级阈值（自高到低，命中第一条即返回）
SEVERITY_PRIORITY_THRESHOLDS: tuple[tuple[float, str], ...] = (
    (8.0, PRIORITY_CRITICAL),  # ≥ 8.0  P0
    (6.0, PRIORITY_HIGH),      # ≥ 6.0  P1
    (3.0, PRIORITY_MEDIUM),    # ≥ 3.0  P2
    (0.0, PRIORITY_LOW),       # <  3.0 P3
)

# 异常类型 → 中文标签
ANOMALY_TYPE_CN: dict[str, str] = {
    "reconciliation": "勾稽违规",
    "cusum": "CUSUM 漂移",
    "ewma": "EWMA 位移",
    "variance_change": "方差突变",
    "yoy_jump": "同比跳变",
    "mom_jump": "环比跳变",
    "jump": "单点跳跃",
    "missing": "数据缺失",
}


# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InconsistencyRow:
    """排行榜单行（按 indicator × anomaly_type 聚合）。"""

    rank: int
    indicator_code: str
    indicator_name: str
    dimension: str
    dimension_cn: str
    responsible_dept: str
    anomaly_type: str
    anomaly_type_cn: str
    max_severity: float
    sum_severity: float
    count: int
    fix_priority: str
    attribution_text: str
    years: tuple[int, ...]
    rule_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "indicator_code": self.indicator_code,
            "indicator_name": self.indicator_name,
            "dimension": self.dimension,
            "dimension_cn": self.dimension_cn,
            "responsible_dept": self.responsible_dept,
            "anomaly_type": self.anomaly_type,
            "anomaly_type_cn": self.anomaly_type_cn,
            "max_severity": round(float(self.max_severity), 2),
            "sum_severity": round(float(self.sum_severity), 2),
            "count": int(self.count),
            "fix_priority": self.fix_priority,
            "attribution_text": self.attribution_text,
            "years": list(self.years),
            "rule_ids": list(self.rule_ids),
        }


@dataclass(frozen=True)
class TopInconsistenciesResult:
    """``top_inconsistencies`` 的结构化结果。"""

    n: int
    total_anomalies_scanned: int
    rows: tuple[InconsistencyRow, ...]
    indicators_aggregated: int
    by_priority: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "total_anomalies_scanned": self.total_anomalies_scanned,
            "indicators_aggregated": self.indicators_aggregated,
            "by_priority": dict(self.by_priority),
            "rows": [r.to_dict() for r in self.rows],
        }

    def to_dataframe_dict(self) -> dict[str, list[Any]]:
        """返回 ``pd.DataFrame(...)`` 友好的 dict-of-lists。

        列：rank / indicator_code / indicator_name / dimension / dimension_cn /
            responsible_dept / anomaly_type / anomaly_type_cn / max_severity /
            sum_severity / count / fix_priority / attribution_text / years
        """
        return {
            "rank": [r.rank for r in self.rows],
            "indicator_code": [r.indicator_code for r in self.rows],
            "indicator_name": [r.indicator_name for r in self.rows],
            "dimension": [r.dimension for r in self.rows],
            "dimension_cn": [r.dimension_cn for r in self.rows],
            "responsible_dept": [r.responsible_dept for r in self.rows],
            "anomaly_type": [r.anomaly_type for r in self.rows],
            "anomaly_type_cn": [r.anomaly_type_cn for r in self.rows],
            "max_severity": [round(r.max_severity, 2) for r in self.rows],
            "sum_severity": [round(r.sum_severity, 2) for r in self.rows],
            "count": [r.count for r in self.rows],
            "fix_priority": [r.fix_priority for r in self.rows],
            "attribution_text": [r.attribution_text for r in self.rows],
            "years": [", ".join(str(y) for y in r.years) for r in self.rows],
        }


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def severity_to_priority(severity: float) -> str:
    """把 0-10 严重度映射到整改优先级 P0/P1/P2/P3。"""
    try:
        s = float(severity)
    except (TypeError, ValueError):
        return PRIORITY_LOW
    for threshold, priority in SEVERITY_PRIORITY_THRESHOLDS:
        if s >= threshold:
            return priority
    return PRIORITY_LOW


def anomaly_type_cn(anomaly_type: str) -> str:
    """异常类型英文 → 中文标签；未知名直接返回原文。"""
    return ANOMALY_TYPE_CN.get(anomaly_type, anomaly_type)


def _safe_indicator_info(
    code: str,
    meta_dir: str | Path | None = None,
) -> dict[str, str]:
    """从 indicators_meta 查指标名称/维度/责任科室；查不到给空串。"""
    if not code:
        return {
            "name": "",
            "dimension": "",
            "dimension_cn": "",
            "responsible_dept": "",
        }
    try:
        table = load_indicators(meta_dir)
    except Exception:
        return {
            "name": "",
            "dimension": "",
            "dimension_cn": "",
            "responsible_dept": "",
        }
    ind = table.get(code)
    if ind is None:
        return {
            "name": "",
            "dimension": "",
            "dimension_cn": "",
            "responsible_dept": "",
        }
    return {
        "name": ind.name,
        "dimension": ind.dimension,
        "dimension_cn": ind.dimension_cn,
        "responsible_dept": ind.responsible_dept,
    }


def _coerce_severity(v: Any) -> float:
    try:
        s = float(v)
    except (TypeError, ValueError):
        return 0.0
    if s != s:  # NaN
        return 0.0
    return s


def _coerce_year(v: Any) -> int | None:
    try:
        if v is None or v == "":
            return None
        return int(v)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# 聚合：把多条异常按 (indicator_code, anomaly_type) 分组
# ---------------------------------------------------------------------------


def _aggregate_by_indicator_type(
    anomalies: Iterable[dict[str, Any]],
) -> dict[tuple[str, str], dict[str, Any]]:
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    for a in anomalies:
        ind = (a.get("indicator_code") or "").strip()
        atype = (a.get("anomaly_type") or "").strip()
        if not ind or not atype:
            continue
        key = (ind, atype)
        g = groups.setdefault(
            key,
            {
                "indicator_code": ind,
                "anomaly_type": atype,
                "severities": [],
                "years": set(),
                "rule_ids": set(),
                "attribution_texts": [],
                "anomalies": [],
            },
        )
        g["severities"].append(_coerce_severity(a.get("severity")))
        yr = _coerce_year(a.get("year"))
        if yr is not None:
            g["years"].add(yr)
        rid = (a.get("rule_id") or "").strip()
        if rid and rid != "__none__":
            g["rule_ids"].add(rid)
        text = (a.get("attribution_text") or "").strip()
        if text and text not in g["attribution_texts"]:
            g["attribution_texts"].append(text)
        g["anomalies"].append(a)
    return groups


def _pick_top_attribution_text(anomalies: list[dict[str, Any]]) -> str:
    """从分组内多条 anomaly 中挑最严重一条的 attribution_text。"""
    if not anomalies:
        return ""
    top = max(anomalies, key=lambda x: _coerce_severity(x.get("severity")))
    return (top.get("attribution_text") or "").strip()


def _build_rows(
    groups: dict[tuple[str, str], dict[str, Any]],
    n: int,
    *,
    meta_dir: str | Path | None = None,
) -> list[InconsistencyRow]:
    """把分组结果转为 InconsistencyRow 列表（已排序 + 截断 + 填 rank）。"""
    rows: list[InconsistencyRow] = []
    for (_ind_code, _atype), g in groups.items():
        severities = g["severities"]
        if not severities:
            continue
        max_sev = max(severities)
        sum_sev = sum(severities)
        cnt = len(severities)
        info = _safe_indicator_info(g["indicator_code"], meta_dir)
        attr_text = _pick_top_attribution_text(g["anomalies"])
        years_sorted = tuple(sorted(g["years"]))
        rule_ids_sorted = tuple(sorted(g["rule_ids"]))
        rows.append(
            InconsistencyRow(
                rank=0,  # 占位
                indicator_code=g["indicator_code"],
                indicator_name=info["name"],
                dimension=info["dimension"],
                dimension_cn=info["dimension_cn"],
                responsible_dept=info["responsible_dept"],
                anomaly_type=g["anomaly_type"],
                anomaly_type_cn=anomaly_type_cn(g["anomaly_type"]),
                max_severity=max_sev,
                sum_severity=sum_sev,
                count=cnt,
                fix_priority=severity_to_priority(max_sev),
                attribution_text=attr_text,
                years=years_sorted,
                rule_ids=rule_ids_sorted,
            )
        )

    # 排序：max_severity DESC → sum_severity DESC → count DESC → code ASC → type ASC
    rows.sort(
        key=lambda r: (
            -r.max_severity,
            -r.sum_severity,
            -r.count,
            r.indicator_code,
            r.anomaly_type,
        )
    )
    rows = rows[: max(0, int(n))]

    # 填 rank（不可变 dataclass 需重建）
    final: list[InconsistencyRow] = []
    for i, r in enumerate(rows):
        final.append(
            InconsistencyRow(
                rank=i + 1,
                indicator_code=r.indicator_code,
                indicator_name=r.indicator_name,
                dimension=r.dimension,
                dimension_cn=r.dimension_cn,
                responsible_dept=r.responsible_dept,
                anomaly_type=r.anomaly_type,
                anomaly_type_cn=r.anomaly_type_cn,
                max_severity=r.max_severity,
                sum_severity=r.sum_severity,
                count=r.count,
                fix_priority=r.fix_priority,
                attribution_text=r.attribution_text,
                years=r.years,
                rule_ids=r.rule_ids,
            )
        )
    return final


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def top_inconsistencies(
    anomalies: Sequence[Anomaly | dict[str, Any]] | None = None,
    *,
    conn: sqlite3.Connection | None = None,
    n: int = DEFAULT_TOP_N,
    year: int | None = None,
    anomaly_type: str | None = None,
    min_severity: float | None = None,
    meta_dir: str | Path | None = None,
) -> TopInconsistenciesResult:
    """TOP N 不自洽指标聚合。

    数据来源：
    - ``anomalies`` 优先（Sequence[Anomaly] 或 Sequence[dict]）；
    - 缺省时若 ``conn`` 不为空，从 ``anomalies`` 表读；
    - 两者都为空时返回空结果。

    过滤：
    - ``year``          限定年度（None 表示不限）；
    - ``anomaly_type``  限定异常类型（None 表示不限）；
    - ``min_severity``  最低严重度（None 表示不限）。

    排序：max_severity DESC → sum_severity DESC → count DESC → code/type ASC。

    截断：保留 ``n`` 行（默认 10）。``n <= 0`` 截断为空。
    """
    n_int = int(n) if n is not None else DEFAULT_TOP_N
    n_int = max(0, n_int)

    if anomalies is None and conn is None:
        return TopInconsistenciesResult(
            n=n_int,
            total_anomalies_scanned=0,
            rows=(),
            indicators_aggregated=0,
            by_priority={p: 0 for p in PRIORITY_ORDER},
        )

    if anomalies is not None:
        # Sequence[Anomaly] → dict；已为 dict 直接拷贝
        norm: list[dict[str, Any]] = []
        for a in anomalies:
            if isinstance(a, Anomaly):
                norm.append(a.to_dict())
            else:
                norm.append(dict(a))
        # 过滤
        if year is not None:
            try:
                y_int = int(year)
                norm = [r for r in norm if _coerce_year(r.get("year")) == y_int]
            except (TypeError, ValueError):
                pass
        if anomaly_type is not None:
            norm = [r for r in norm if (r.get("anomaly_type") or "") == anomaly_type]
        if min_severity is not None:
            try:
                m = float(min_severity)
                norm = [r for r in norm if _coerce_severity(r.get("severity")) >= m]
            except (TypeError, ValueError):
                pass
    else:
        norm = list_anomalies(
            conn,
            year=year,
            anomaly_type=anomaly_type,
            min_severity=min_severity,
            order_by="severity",
            descending=True,
        )

    total = len(norm)
    groups = _aggregate_by_indicator_type(norm)
    out_rows = _build_rows(groups, n_int, meta_dir=meta_dir)

    by_priority: dict[str, int] = {p: 0 for p in PRIORITY_ORDER}
    for r in out_rows:
        by_priority[r.fix_priority] = by_priority.get(r.fix_priority, 0) + 1

    return TopInconsistenciesResult(
        n=n_int,
        total_anomalies_scanned=total,
        rows=tuple(out_rows),
        indicators_aggregated=len({r.indicator_code for r in out_rows}),
        by_priority=by_priority,
    )


# ---------------------------------------------------------------------------
# 持久化
# ---------------------------------------------------------------------------


def write_top_inconsistencies_json(
    result: TopInconsistenciesResult,
    out_dir: str | Path,
    *,
    filename: str = DEFAULT_REPORT_FILENAME,
    year: int | None = None,
) -> Path:
    """把 ``TopInconsistenciesResult`` 写到 JSON。

    返回写入文件的绝对路径。父目录会自动创建。
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename
    payload: dict[str, Any] = {
        "generated_at": _now_iso(),
        "year": int(year) if year is not None else None,
    }
    payload.update(result.to_dict())
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return out_path


# ---------------------------------------------------------------------------
# 便捷封装：run-and-write
# ---------------------------------------------------------------------------


def run_and_write(
    out_dir: str | Path,
    *,
    anomalies: Sequence[Anomaly | dict[str, Any]] | None = None,
    conn: sqlite3.Connection | None = None,
    n: int = DEFAULT_TOP_N,
    year: int | None = None,
    anomaly_type: str | None = None,
    min_severity: float | None = None,
    meta_dir: str | Path | None = None,
    filename: str = DEFAULT_REPORT_FILENAME,
) -> tuple[TopInconsistenciesResult, Path]:
    """``top_inconsistencies`` + ``write_top_inconsistencies_json`` 一步到位。"""
    result = top_inconsistencies(
        anomalies=anomalies,
        conn=conn,
        n=n,
        year=year,
        anomaly_type=anomaly_type,
        min_severity=min_severity,
        meta_dir=meta_dir,
    )
    path = write_top_inconsistencies_json(
        result, out_dir, filename=filename, year=year
    )
    return result, path


# ---------------------------------------------------------------------------
# 包内导出
# ---------------------------------------------------------------------------


__all__ = [
    # 常量
    "DEFAULT_TOP_N",
    "DEFAULT_REPORT_FILENAME",
    "DEFAULT_REPORT_DIRNAME",
    "PRIORITY_CRITICAL",
    "PRIORITY_HIGH",
    "PRIORITY_MEDIUM",
    "PRIORITY_LOW",
    "PRIORITY_ORDER",
    "VALID_PRIORITIES",
    "SEVERITY_PRIORITY_THRESHOLDS",
    "ANOMALY_TYPE_CN",
    # 数据类
    "InconsistencyRow",
    "TopInconsistenciesResult",
    # 工具
    "severity_to_priority",
    "anomaly_type_cn",
    # 主入口
    "top_inconsistencies",
    # 持久化
    "write_top_inconsistencies_json",
    "run_and_write",
]
