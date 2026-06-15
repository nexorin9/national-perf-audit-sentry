"""工具自检（meta-audit，任务 20 / 反向创意「主体客体互换」落地）。

对自检工具本身做体检，避免「用错误工具检验错误数据」式的循环论证：

1. **指标覆盖率**  ``meta/kpi_indicators.yaml`` 中定义的指标相对 55 项「应填总数」
   的覆盖比例；以及 ``national_kpi_facts`` 中已入库指标相对 meta 的覆盖率
   （即「定义 → 落地」比例）。
2. **规则触发率**  ``meta/rules.yaml`` + ``meta/rules_intra_table.yaml`` +
   ``meta/rules_cross_table.yaml`` 中定义的规则，在最近 ``recent_years`` 年的
   ``anomalies`` 表中至少被触发过一条的占比（按 ``rule_id`` 唯一统计）。
3. **报告一致性**  对同一组数据，重复跑一遍审计，比对两次异常的
   ``(indicator_code, anomaly_type, rule_id)`` 三元组集合的 Jaccard 相似度；
   若一致性不足，往往意味着 SPC/规则存在随机性 / 时间敏感 bug。

输出：``MetaAuditResult`` 结构化结果 + ``reports/meta_audit.json`` 落盘。

设计要点
========

- **不重新评分**：直接消费 ``anomalies`` 表与 ``kpi_indicators.yaml``，与
  ``ranking`` / ``timeseries_anomaly`` 保持一致的「纯派生计算」。
- **零外部 API 依赖**：纯规则 + SQL + 集合运算；不调 LLM。
- **幂等**  ``write_meta_audit_json`` 覆盖写；再次 ``run_and_write`` 不阻塞。
- **可单独 import**：每个 ``compute_*`` 函数均独立可测；``self_check``
  是一站式编排。
- **缺数兜底**  conn/meta_dir/rules/anomalies 任一缺失都不会抛错，返回空结果
  并在 ``status`` 字段标注 ``degraded``。
"""
from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .indicators_meta import (
    DIMENSION_CN,
    load_indicators,
)
from .reconciler import (
    CROSS_TABLE_SOURCES,
    HOSPITAL_SOURCE_TYPES,
    load_cross_table_rules,
    load_intra_table_rules,
)
from .rule_engine import (
    RULE_CROSS_TABLE,
    RULE_INTRA_TABLE,
    RULE_THRESHOLD,
    load_rules,
)
from .timeseries_anomaly import (
    Anomaly,
    VALID_ANOMALY_TYPES,
    list_anomalies,
)


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

DEFAULT_REPORT_FILENAME = "meta_audit.json"
DEFAULT_REPORT_DIRNAME = "reports"

# 国考官方 55 项指标总数（与 meta/kpi_indicators.yaml 的预期条目数对齐）。
DEFAULT_TOTAL_INDICATORS = 55

# 「最近 N 年」触发统计窗口（用于规则触发率 / 一致性比对）。
DEFAULT_RECENT_YEARS = 3

# 一致性比对：Jaccard 阈值低于此值即视为「不一致」。
CONSISTENCY_JACCARD_WARN = 0.80
CONSISTENCY_JACCARD_ERROR = 0.50

# 状态字面量（供 CLI / 报告着色）
STATUS_OK = "ok"
STATUS_DEGRADED = "degraded"
STATUS_ERROR = "error"
VALID_STATUSES: frozenset[str] = frozenset({STATUS_OK, STATUS_DEGRADED, STATUS_ERROR})

# 全部三条 YAML 规则文件名（用于加载与汇总）
_RULES_YAML_FILES: tuple[str, ...] = (
    "rules.yaml",
    "rules_intra_table.yaml",
    "rules_cross_table.yaml",
)

# 指标编号格式：单字母前缀 + 两位数字（K/Z/C/M）
_INDICATOR_CODE_RE = re.compile(r"^[A-Z]\d{2}$")


# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IndicatorCoverageRow:
    """单条指标的覆盖详情。"""

    code: str
    name: str
    dimension: str
    dimension_cn: str
    in_meta: bool
    in_facts: bool
    fact_years: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "name": self.name,
            "dimension": self.dimension,
            "dimension_cn": self.dimension_cn,
            "in_meta": self.in_meta,
            "in_facts": self.in_facts,
            "fact_years": list(self.fact_years),
        }


@dataclass(frozen=True)
class RuleTriggerRow:
    """单条规则的触发情况。"""

    rule_id: str
    rule_name: str
    rule_type: str
    severity: str
    triggered_count: int
    triggered_recently: bool
    last_triggered_year: int | None = None
    triggered_anomaly_types: tuple[str, ...] = ()
    source_yaml: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "rule_name": self.rule_name,
            "rule_type": self.rule_type,
            "severity": self.severity,
            "triggered_count": self.triggered_count,
            "triggered_recently": self.triggered_recently,
            "last_triggered_year": self.last_triggered_year,
            "triggered_anomaly_types": list(self.triggered_anomaly_types),
            "source_yaml": self.source_yaml,
        }


@dataclass(frozen=True)
class ConsistencyPair:
    """两次审计之间 (indicator × anomaly_type × rule_id) 三元组的命中差异。"""

    key: str  # "INDICATOR|ANOMALY_TYPE|RULE_ID"
    indicator_code: str
    anomaly_type: str
    rule_id: str
    in_first: bool
    in_second: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "indicator_code": self.indicator_code,
            "anomaly_type": self.anomaly_type,
            "rule_id": self.rule_id,
            "in_first": self.in_first,
            "in_second": self.in_second,
        }


@dataclass(frozen=True)
class MetaAuditResult:
    """工具自检的完整结果。"""

    generated_at: str
    meta_dir: str
    total_indicators_expected: int
    total_indicators_in_meta: int
    total_indicators_in_facts: int
    indicator_coverage_pct: float  # in_facts / expected  0-1
    missing_from_facts: tuple[str, ...]
    extra_in_facts: tuple[str, ...]
    indicator_rows: tuple[IndicatorCoverageRow, ...]
    total_rules_defined: int
    rules_triggered_recently: int
    rule_trigger_rate_pct: float  # triggered_recently / total  0-1
    triggered_rule_ids: tuple[str, ...]
    rule_rows: tuple[RuleTriggerRow, ...]
    consistency_total_keys: int
    consistency_matched_keys: int
    consistency_jaccard: float  # matched / union  0-1
    consistency_status: str  # ok/degraded/error
    inconsistent_pairs: tuple[ConsistencyPair, ...]
    status: str  # overall: ok/degraded/error
    notes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_at": self.generated_at,
            "meta_dir": self.meta_dir,
            "total_indicators_expected": self.total_indicators_expected,
            "total_indicators_in_meta": self.total_indicators_in_meta,
            "total_indicators_in_facts": self.total_indicators_in_facts,
            "indicator_coverage_pct": round(self.indicator_coverage_pct, 4),
            "missing_from_facts": list(self.missing_from_facts),
            "extra_in_facts": list(self.extra_in_facts),
            "indicator_rows": [r.to_dict() for r in self.indicator_rows],
            "total_rules_defined": self.total_rules_defined,
            "rules_triggered_recently": self.rules_triggered_recently,
            "rule_trigger_rate_pct": round(self.rule_trigger_rate_pct, 4),
            "triggered_rule_ids": list(self.triggered_rule_ids),
            "rule_rows": [r.to_dict() for r in self.rule_rows],
            "consistency_total_keys": self.consistency_total_keys,
            "consistency_matched_keys": self.consistency_matched_keys,
            "consistency_jaccard": round(self.consistency_jaccard, 4),
            "consistency_status": self.consistency_status,
            "inconsistent_pairs": [p.to_dict() for p in self.inconsistent_pairs],
            "status": self.status,
            "notes": list(self.notes),
        }


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _meta_dir_default(meta_dir: str | Path | None) -> Path:
    """默认 meta_dir 解析：项目根目录的 meta/。"""
    if meta_dir is not None:
        return Path(meta_dir)
    here = Path(__file__).resolve().parent
    return here.parent / "meta"


def _reports_dir_default(out_dir: str | Path | None) -> Path:
    """默认 reports/ 输出目录：项目根目录的 reports/。"""
    if out_dir is not None:
        return Path(out_dir)
    here = Path(__file__).resolve().parent
    return here.parent / DEFAULT_REPORT_DIRNAME


def _safe_str(v: Any) -> str:
    if v is None:
        return ""
    s = str(v)
    return s.strip()


def _pair_key(indicator_code: str, anomaly_type: str, rule_id: str) -> str:
    """构造 (indicator, anomaly_type, rule_id) 三元组的字符串键。"""
    return f"{indicator_code or ''}|{anomaly_type or ''}|{rule_id or '__none__'}"


def _jaccard(a: set[str], b: set[str]) -> float:
    """集合 Jaccard 相似度；两集合均为空时返 1.0（完美一致）。"""
    if not a and not b:
        return 1.0
    union = a | b
    if not union:
        return 1.0
    inter = a & b
    return len(inter) / len(union)


# ---------------------------------------------------------------------------
# 指标覆盖率
# ---------------------------------------------------------------------------


def _list_facts_indicator_codes(conn: sqlite3.Connection) -> tuple[str, ...]:
    """拉取 ``national_kpi_facts`` 中出现过的指标编号（去重升序）。"""
    if conn is None:
        return ()
    try:
        cur = conn.execute(
            "SELECT DISTINCT indicator_code FROM national_kpi_facts "
            "WHERE indicator_code IS NOT NULL ORDER BY indicator_code"
        )
        rows = cur.fetchall()
    except sqlite3.OperationalError:
        return ()
    return tuple(str(r[0]) for r in rows if r[0] is not None and str(r[0]).strip())


def _list_facts_indicator_years(
    conn: sqlite3.Connection,
) -> dict[str, tuple[int, ...]]:
    """拉取每个指标在 facts 中出现过的年度集合（升序）。"""
    if conn is None:
        return {}
    try:
        cur = conn.execute(
            "SELECT indicator_code, year FROM national_kpi_facts "
            "WHERE indicator_code IS NOT NULL AND year IS NOT NULL "
            "ORDER BY indicator_code, year"
        )
        rows = cur.fetchall()
    except sqlite3.OperationalError:
        return {}
    out: dict[str, list[int]] = {}
    for code, year in rows:
        if code is None or year is None:
            continue
        out.setdefault(str(code), []).append(int(year))
    return {k: tuple(sorted(set(v))) for k, v in out.items()}


def compute_indicator_coverage(
    conn: sqlite3.Connection,
    meta_dir: str | Path | None = None,
    *,
    total_indicators: int = DEFAULT_TOTAL_INDICATORS,
) -> dict[str, Any]:
    """指标覆盖率统计。

    返回 dict（包含 ``coverage_pct`` / ``rows`` / ``missing_from_facts`` /
    ``extra_in_facts``），便于 ``self_check`` 聚合与单元测试断言。
    """
    notes: list[str] = []
    indicators: dict[str, Any] = {}
    if meta_dir is None or Path(meta_dir).exists() or _meta_dir_default(meta_dir).exists():
        try:
            indicators = load_indicators(meta_dir)
        except FileNotFoundError:
            notes.append("meta/kpi_indicators.yaml 不存在；指标覆盖按空计算")
            indicators = {}

    # load_indicators() 返回 dict 同时按 code 和 name 索引；
    # 仅保留 code 前缀（K\d+|Z\d+|C\d+|M\d+）作为元数据集合，避免 name 重复计入。
    meta_codes = sorted(
        code for code in indicators.keys() if _INDICATOR_CODE_RE.match(code)
    )
    fact_codes = list(_list_facts_indicator_codes(conn))
    facts_year_map = _list_facts_indicator_years(conn)

    meta_set = set(meta_codes)
    fact_set = set(fact_codes)

    # 把 meta 与 facts 并集全部展开成 IndicatorCoverageRow
    all_codes = sorted(meta_set | fact_set)
    rows: list[IndicatorCoverageRow] = []
    for code in all_codes:
        ind = indicators.get(code)
        in_meta = code in meta_set
        in_facts = code in fact_set
        if ind is not None:
            name = ind.name
            dim = ind.dimension
            dim_cn = ind.dimension_cn
        else:
            name = ""
            dim = ""
            dim_cn = ""
        rows.append(
            IndicatorCoverageRow(
                code=code,
                name=name,
                dimension=dim,
                dimension_cn=dim_cn,
                in_meta=in_meta,
                in_facts=in_facts,
                fact_years=tuple(facts_year_map.get(code, ())),
            )
        )

    coverage_pct = (
        len(fact_set & meta_set) / max(total_indicators, 1) if total_indicators > 0 else 0.0
    )
    # 若 meta 中实际定义不足 55 项，覆盖率也按 fact∩meta / expected 算，
    # 缺项通过 missing_from_facts 体现
    missing = tuple(sorted(meta_set - fact_set))
    extra = tuple(sorted(fact_set - meta_set))

    return {
        "total_expected": total_indicators,
        "total_in_meta": len(meta_set),
        "total_in_facts": len(fact_set),
        "coverage_pct": coverage_pct,
        "missing_from_facts": missing,
        "extra_in_facts": extra,
        "rows": tuple(rows),
        "notes": tuple(notes),
    }


# ---------------------------------------------------------------------------
# 规则触发率
# ---------------------------------------------------------------------------


def _load_all_rules(meta_dir: Path) -> list[Any]:
    """从三个 YAML 文件汇总所有规则；缺文件跳过，不抛错。"""
    all_rules: list[Any] = []
    for fname in _RULES_YAML_FILES:
        path = meta_dir / fname
        if not path.exists():
            continue
        try:
            rules = load_rules(path)
        except (ValueError, OSError):
            continue
        all_rules.extend(rules)
    return all_rules


def _all_defined_rules(meta_dir: Path) -> list[Any]:
    """加载全部三份 YAML 中的规则（去重 by id）。"""
    seen: dict[str, Any] = {}
    # rules.yaml 是通用 YAML（可能含三类）；intra/cross 是专表
    for fname in _RULES_YAML_FILES:
        path = meta_dir / fname
        if not path.exists():
            continue
        try:
            rules = load_rules(path)
        except (ValueError, OSError):
            continue
        for r in rules:
            rid = getattr(r, "id", "") or ""
            if rid and rid not in seen:
                seen[rid] = r
    return list(seen.values())


def _resolve_source_yaml(meta_dir: Path) -> dict[str, str]:
    """返回 rule_id → 源 YAML 文件名；便于溯源。"""
    out: dict[str, str] = {}
    for fname in _RULES_YAML_FILES:
        path = meta_dir / fname
        if not path.exists():
            continue
        try:
            rules = load_rules(path)
        except (ValueError, OSError):
            continue
        for r in rules:
            rid = getattr(r, "id", "") or ""
            if rid and rid not in out:
                out[rid] = fname
    return out


def _recent_years_from_anomalies(
    anomalies: Sequence[Mapping[str, Any]],
    recent_years: int,
    now_year: int | None = None,
) -> set[int]:
    """从 anomalies 列表中提取最近 N 年的年份集合。

    若 anomalies 为空，回退到 ``now_year`` 单年。
    """
    years = set()
    for a in anomalies:
        y = a.get("year")
        if y is None:
            continue
        try:
            years.add(int(y))
        except (TypeError, ValueError):
            continue
    if not years:
        if now_year is not None:
            return {int(now_year)}
        return set()
    years_sorted = sorted(years, reverse=True)
    return set(years_sorted[: max(recent_years, 1)])


def compute_rule_trigger_stats(
    anomalies: Sequence[Mapping[str, Any]] | None = None,
    *,
    meta_dir: str | Path | None = None,
    recent_years: int = DEFAULT_RECENT_YEARS,
    conn: sqlite3.Connection | None = None,
) -> dict[str, Any]:
    """规则触发率统计。

    参数
    ----
    anomalies:  直接传入的 anomaly 字典列表（来自 ``Anomaly.to_dict`` 或
                 ``list_anomalies``）。
    meta_dir:   meta 目录路径；用于加载 YAML 规则定义。
    recent_years: 「最近 N 年」窗口。
    conn:       当 ``anomalies`` 为 None 时，从 ``anomalies`` 表拉取全部；
                 再按 ``recent_years`` 过滤（基于 anomaly.year）。
    """
    notes: list[str] = []
    meta_path = _meta_dir_default(meta_dir)
    rules = _all_defined_rules(meta_path)
    source_map = _resolve_source_yaml(meta_path)

    if anomalies is None and conn is not None:
        try:
            rows = list_anomalies(conn=conn, order_by="year", descending=True)
            anomalies = rows  # rows 是 dict 列表（list_anomalies 返回 dict）
        except Exception:
            anomalies = []
            notes.append("从 DB 拉取 anomalies 失败")
    anomalies = anomalies or ()

    # 过滤最近 N 年的 anomaly
    window = _recent_years_from_anomalies(anomalies, recent_years)
    recent = [a for a in anomalies if a.get("year") in window]

    # 统计每条规则的触发情况
    rule_stats: dict[str, dict[str, Any]] = {}
    for r in rules:
        rid = getattr(r, "id", "") or ""
        if not rid:
            continue
        rule_stats[rid] = {
            "rule": r,
            "triggered_count": 0,
            "last_triggered_year": None,
            "triggered_anomaly_types": set(),
        }
    for a in recent:
        rid = _safe_str(a.get("rule_id")) or "__none__"
        if rid not in rule_stats:
            # 未在 YAML 中定义的 rule_id（异常聚合时 rule_id 缺省 '__none__'
            # 或自定义）→ 单独 bucket
            rule_stats.setdefault(
                rid,
                {
                    "rule": None,
                    "triggered_count": 0,
                    "last_triggered_year": None,
                    "triggered_anomaly_types": set(),
                },
            )
        st = rule_stats[rid]
        st["triggered_count"] += 1
        y = a.get("year")
        if y is not None:
            try:
                y_int = int(y)
            except (TypeError, ValueError):
                y_int = None
            if y_int is not None:
                cur = st["last_triggered_year"]
                st["last_triggered_year"] = y_int if cur is None else max(cur, y_int)
        at = _safe_str(a.get("anomaly_type"))
        if at:
            st["triggered_anomaly_types"].add(at)

    rows: list[RuleTriggerRow] = []
    triggered_ids: list[str] = []
    for rid, st in rule_stats.items():
        r = st["rule"]
        if r is not None:
            rows.append(
                RuleTriggerRow(
                    rule_id=rid,
                    rule_name=getattr(r, "name", "") or "",
                    rule_type=getattr(r, "rule_type", "") or "",
                    severity=getattr(r, "severity", "") or "",
                    triggered_count=st["triggered_count"],
                    triggered_recently=st["triggered_count"] > 0,
                    last_triggered_year=st["last_triggered_year"],
                    triggered_anomaly_types=tuple(sorted(st["triggered_anomaly_types"])),
                    source_yaml=source_map.get(rid, ""),
                )
            )
        else:
            rows.append(
                RuleTriggerRow(
                    rule_id=rid,
                    rule_name="(未在 YAML 中定义)",
                    rule_type="",
                    severity="",
                    triggered_count=st["triggered_count"],
                    triggered_recently=st["triggered_count"] > 0,
                    last_triggered_year=st["last_triggered_year"],
                    triggered_anomaly_types=tuple(sorted(st["triggered_anomaly_types"])),
                    source_yaml="",
                )
            )
        if st["triggered_count"] > 0:
            triggered_ids.append(rid)

    # 排序：triggered_count DESC, last_triggered_year DESC, rule_id ASC
    rows.sort(
        key=lambda x: (-x.triggered_count, -(x.last_triggered_year or 0), x.rule_id)
    )

    # 仅在 YAML 中定义且 recent 触发的规则视为「正常触发」；
    # 未在 YAML 中定义的 rule_id（如 '__none__'）不计入 trigger_rate 分母
    defined_ids = {getattr(r, "id", "") for r in rules if getattr(r, "id", "")}
    defined_triggered = [
        rid for rid in triggered_ids if rid in defined_ids or rid == "__none__"
    ]
    # '__none__' 不计入分母（它是 anomaly rule_id 缺省的兜底），故过滤掉
    defined_triggered = [rid for rid in defined_triggered if rid != "__none__"]
    trigger_rate = (
        len(set(defined_triggered)) / max(len(defined_ids), 1) if defined_ids else 0.0
    )

    return {
        "total_rules_defined": len(defined_ids),
        "triggered_recently": len(set(defined_triggered)),
        "trigger_rate_pct": trigger_rate,
        "triggered_rule_ids": tuple(sorted(set(defined_triggered))),
        "rule_rows": tuple(rows),
        "recent_window": tuple(sorted(window, reverse=True)),
        "notes": tuple(notes),
    }


# ---------------------------------------------------------------------------
# 报告一致性
# ---------------------------------------------------------------------------


def _to_pair_keys(
    anomalies: Sequence[Mapping[str, Any]],
) -> set[str]:
    """anomaly dict 列表 → (indicator, anomaly_type, rule_id) 三元组集合。"""
    out: set[str] = set()
    for a in anomalies:
        code = _safe_str(a.get("indicator_code"))
        at = _safe_str(a.get("anomaly_type"))
        rid = _safe_str(a.get("rule_id")) or "__none__"
        out.add(_pair_key(code, at, rid))
    return out


def compute_report_consistency(
    anomalies_first: Sequence[Mapping[str, Any]],
    anomalies_second: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """两次审计的 Jaccard 一致性比对。

    返回
    ----
    dict 包含 ``total_keys`` / ``matched_keys`` / ``jaccard`` /
    ``status`` / ``inconsistent_pairs``。
    """
    first_set = _to_pair_keys(anomalies_first)
    second_set = _to_pair_keys(anomalies_second)
    union = first_set | second_set
    inter = first_set & second_set
    matched = len(inter)
    total = len(union)
    jaccard = _jaccard(first_set, second_set)

    if total == 0:
        status = STATUS_OK  # 两次都为空 = 一致
    elif jaccard >= CONSISTENCY_JACCARD_WARN:
        status = STATUS_OK
    elif jaccard >= CONSISTENCY_JACCARD_ERROR:
        status = STATUS_DEGRADED
    else:
        status = STATUS_ERROR

    pairs: list[ConsistencyPair] = []
    for k in sorted(union):
        in_f = k in first_set
        in_s = k in second_set
        if in_f == in_s:
            # 两边都命中或都不命中 → 不算「不一致」，跳过
            continue
        parts = k.split("|")
        # key 格式: "CODE|AT|RID"  → 防御性兜底
        code = parts[0] if len(parts) > 0 else ""
        at = parts[1] if len(parts) > 1 else ""
        rid = parts[2] if len(parts) > 2 else "__none__"
        pairs.append(
            ConsistencyPair(
                key=k,
                indicator_code=code,
                anomaly_type=at,
                rule_id=rid,
                in_first=in_f,
                in_second=in_s,
            )
        )

    return {
        "total_keys": total,
        "matched_keys": matched,
        "jaccard": jaccard,
        "status": status,
        "inconsistent_pairs": tuple(pairs),
    }


# ---------------------------------------------------------------------------
# 主入口：self_check
# ---------------------------------------------------------------------------


def self_check(
    conn: sqlite3.Connection | None = None,
    *,
    meta_dir: str | Path | None = None,
    recent_years: int = DEFAULT_RECENT_YEARS,
    total_indicators: int = DEFAULT_TOTAL_INDICATORS,
    anomalies_first: Sequence[Mapping[str, Any]] | None = None,
    anomalies_second: Sequence[Mapping[str, Any]] | None = None,
) -> MetaAuditResult:
    """一站式工具自检。

    优先级
    ------
    1. 若 ``anomalies_first`` / ``anomalies_second`` 均显式传入，跑一致性比对；
       否则跳过（不会自动跑两次 SPC，因为 SPC 计算可能耗时）。
    2. 规则触发率：优先用传入的 ``anomalies_first``；否则从 ``conn`` 拉取。
    3. 指标覆盖率：直接查 ``conn`` 与 ``meta_dir``。
    """
    meta_path = _meta_dir_default(meta_dir)
    notes: list[str] = []

    # 1. 指标覆盖率
    coverage = compute_indicator_coverage(
        conn, meta_dir=meta_path, total_indicators=total_indicators
    )
    if coverage["notes"]:
        notes.extend(coverage["notes"])

    # 2. 规则触发率
    trigger = compute_rule_trigger_stats(
        anomalies=anomalies_first,
        meta_dir=meta_path,
        recent_years=recent_years,
        conn=conn if anomalies_first is None else None,
    )
    if trigger["notes"]:
        notes.extend(trigger["notes"])
    if trigger["total_rules_defined"] == 0:
        notes.append("未加载任何 YAML 规则文件；规则触发率按 0/0 计算")

    # 3. 报告一致性（仅在两次都显式传入时计算）
    if anomalies_first is not None and anomalies_second is not None:
        consistency = compute_report_consistency(anomalies_first, anomalies_second)
        consistency_total = consistency["total_keys"]
        consistency_matched = consistency["matched_keys"]
        consistency_jaccard = consistency["jaccard"]
        consistency_status = consistency["status"]
        inconsistent_pairs = consistency["inconsistent_pairs"]
    else:
        consistency_total = 0
        consistency_matched = 0
        consistency_jaccard = 1.0
        consistency_status = STATUS_OK
        inconsistent_pairs = ()
        notes.append("未提供两次 anomaly 列表，跳过一致性比对")

    # overall status
    overall = STATUS_OK
    if conn is None:
        overall = STATUS_DEGRADED
        notes.append("未提供 conn；覆盖率/触发率按有限信息估算")
    if (
        coverage["total_in_meta"] < total_indicators
        and coverage["total_in_facts"] < coverage["total_in_meta"]
    ):
        # facts 中指标数远少于 meta 中定义 → 视为 degraded
        if overall == STATUS_OK:
            overall = STATUS_DEGRADED
    if consistency_status == STATUS_ERROR:
        overall = STATUS_ERROR
    elif consistency_status == STATUS_DEGRADED and overall == STATUS_OK:
        overall = STATUS_DEGRADED

    return MetaAuditResult(
        generated_at=_now_iso(),
        meta_dir=str(meta_path),
        total_indicators_expected=total_indicators,
        total_indicators_in_meta=coverage["total_in_meta"],
        total_indicators_in_facts=coverage["total_in_facts"],
        indicator_coverage_pct=coverage["coverage_pct"],
        missing_from_facts=coverage["missing_from_facts"],
        extra_in_facts=coverage["extra_in_facts"],
        indicator_rows=coverage["rows"],
        total_rules_defined=trigger["total_rules_defined"],
        rules_triggered_recently=trigger["triggered_recently"],
        rule_trigger_rate_pct=trigger["trigger_rate_pct"],
        triggered_rule_ids=trigger["triggered_rule_ids"],
        rule_rows=trigger["rule_rows"],
        consistency_total_keys=consistency_total,
        consistency_matched_keys=consistency_matched,
        consistency_jaccard=consistency_jaccard,
        consistency_status=consistency_status,
        inconsistent_pairs=inconsistent_pairs,
        status=overall,
        notes=tuple(notes),
    )


# ---------------------------------------------------------------------------
# 持久化
# ---------------------------------------------------------------------------


def write_meta_audit_json(
    result: MetaAuditResult,
    out_dir: str | Path | None = None,
    filename: str = DEFAULT_REPORT_FILENAME,
) -> Path:
    """把 ``MetaAuditResult`` 写到 ``reports/meta_audit.json``。"""
    out_path = _reports_dir_default(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    target = out_path / filename
    payload: dict[str, Any] = result.to_dict()
    payload["filename"] = filename
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return target


def run_and_write(
    conn: sqlite3.Connection | None = None,
    *,
    meta_dir: str | Path | None = None,
    recent_years: int = DEFAULT_RECENT_YEARS,
    total_indicators: int = DEFAULT_TOTAL_INDICATORS,
    anomalies_first: Sequence[Mapping[str, Any]] | None = None,
    anomalies_second: Sequence[Mapping[str, Any]] | None = None,
    out_dir: str | Path | None = None,
    filename: str = DEFAULT_REPORT_FILENAME,
) -> Path:
    """``self_check`` + ``write_meta_audit_json`` 一站式入口。"""
    result = self_check(
        conn=conn,
        meta_dir=meta_dir,
        recent_years=recent_years,
        total_indicators=total_indicators,
        anomalies_first=anomalies_first,
        anomalies_second=anomalies_second,
    )
    return write_meta_audit_json(result, out_dir=out_dir, filename=filename)


# ---------------------------------------------------------------------------
# __all__
# ---------------------------------------------------------------------------

__all__ = (
    "DEFAULT_TOTAL_INDICATORS",
    "DEFAULT_RECENT_YEARS",
    "DEFAULT_REPORT_FILENAME",
    "DEFAULT_REPORT_DIRNAME",
    "CONSISTENCY_JACCARD_WARN",
    "CONSISTENCY_JACCARD_ERROR",
    "STATUS_OK",
    "STATUS_DEGRADED",
    "STATUS_ERROR",
    "VALID_STATUSES",
    "IndicatorCoverageRow",
    "RuleTriggerRow",
    "ConsistencyPair",
    "MetaAuditResult",
    "compute_indicator_coverage",
    "compute_rule_trigger_stats",
    "compute_report_consistency",
    "self_check",
    "write_meta_audit_json",
    "run_and_write",
)
