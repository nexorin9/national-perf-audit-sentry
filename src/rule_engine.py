"""通用规则引擎骨架（meta/rules.yaml 配套）。

支持三类规则：
- 同表规则（intra_table）：同一数据源内两个字段的勾稽 / 一致性。
- 跨表规则（cross_table）：跨数据源同名字段或同指标字段的勾稽。
- 阈值规则（threshold）  ：单字段对照阈值上下限/目标值。

数据约定：
- 引擎只负责"规则匹配 + 评估 + 违规输出"，**不**负责从 DB 拉数。
- 调用方需把数据组装为 ``data: Mapping[str_source, Mapping[field, value]]``。
  字段值为 ``None`` 表示缺数；缺数时阈值规则不报违规（视为「无据可查」），
  同表/跨表规则视 operator 而定：若需要非零比较而缺数则报违规。
- 阈值规则的 direction 决定"在区间内"还是"在区间外"算违规。
- 同表/跨表规则的 ``operator`` 决定"满足条件"还是"违反条件"算违规：
  若实际为 True 则**无违规**，若为 False 则产生一条违规。

中文化注释：本模块只搭骨架，第十、十一任务会基于本骨架填充国考/卫统/院内的
具体规则集与差异容忍度。
"""

from __future__ import annotations

import operator as _op
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import yaml


# ---------------------------------------------------------------------------
# 常量：规则类型、严重度、操作符
# ---------------------------------------------------------------------------

# 规则类型
RULE_INTRA_TABLE = "intra_table"
RULE_CROSS_TABLE = "cross_table"
RULE_THRESHOLD = "threshold"

VALID_RULE_TYPES: frozenset[str] = frozenset(
    {RULE_INTRA_TABLE, RULE_CROSS_TABLE, RULE_THRESHOLD}
)

# 严重度（用于排行榜/简报着色）
SEVERITY_INFO = "info"
SEVERITY_WARN = "warn"
SEVERITY_ERROR = "error"
SEVERITY_CRITICAL = "critical"

VALID_SEVERITIES: frozenset[str] = frozenset(
    {SEVERITY_INFO, SEVERITY_WARN, SEVERITY_ERROR, SEVERITY_CRITICAL}
)

SEVERITY_ORDER: dict[str, int] = {
    SEVERITY_INFO: 1,
    SEVERITY_WARN: 2,
    SEVERITY_ERROR: 3,
    SEVERITY_CRITICAL: 4,
}

# 比较操作符
OPERATOR_EQ = "=="
OPERATOR_NE = "!="
OPERATOR_LT = "<"
OPERATOR_LE = "<="
OPERATOR_GT = ">"
OPERATOR_GE = ">="

VALID_OPERATORS: frozenset[str] = frozenset(
    {OPERATOR_EQ, OPERATOR_NE, OPERATOR_LT, OPERATOR_LE, OPERATOR_GT, OPERATOR_GE}
)

# 阈值规则的 direction
THRESHOLD_IN_RANGE = "in_range"          # 在 [min, max] 内才合规，越界算违规
THRESHOLD_OUT_OF_RANGE = "out_of_range"  # 在 [min, max] 外才合规（区间内算违规）
THRESHOLD_HIT_TARGET = "hit_target"      # |value - target| <= tolerance 才合规
THRESHOLD_HIGHER_BETTER = "higher_better"  # value >= min 才合规
THRESHOLD_LOWER_BETTER = "lower_better"    # value <= max 才合规

VALID_THRESHOLD_DIRECTIONS: frozenset[str] = frozenset(
    {
        THRESHOLD_IN_RANGE,
        THRESHOLD_OUT_OF_RANGE,
        THRESHOLD_HIT_TARGET,
        THRESHOLD_HIGHER_BETTER,
        THRESHOLD_LOWER_BETTER,
    }
)


# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Rule:
    """单条规则定义（不可变，便于哈希缓存与多线程复用）。

    字段按规则类型分组：
    - intra_table / cross_table 使用：
        left_source, left_field, right_source, right_field, operator, tolerance
    - threshold 使用：
        source, field, threshold_min, threshold_max, threshold_target, direction
    """

    id: str
    name: str
    rule_type: str
    severity: str = SEVERITY_WARN
    description: str = ""
    target_indicator: str = ""
    enabled: bool = True
    tags: tuple[str, ...] = ()

    # 同表 / 跨表 字段
    left_source: str = ""
    left_field: str = ""
    right_source: str = ""
    right_field: str = ""
    operator: str = OPERATOR_EQ
    tolerance: float = 0.0

    # 阈值 字段
    source: str = ""
    field: str = ""
    threshold_min: float | None = None
    threshold_max: float | None = None
    threshold_target: float | None = None
    direction: str = THRESHOLD_IN_RANGE

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "rule_type": self.rule_type,
            "severity": self.severity,
            "description": self.description,
            "target_indicator": self.target_indicator,
            "enabled": self.enabled,
            "tags": list(self.tags),
            "left_source": self.left_source,
            "left_field": self.left_field,
            "right_source": self.right_source,
            "right_field": self.right_field,
            "operator": self.operator,
            "tolerance": self.tolerance,
            "source": self.source,
            "field": self.field,
            "threshold_min": self.threshold_min,
            "threshold_max": self.threshold_max,
            "threshold_target": self.threshold_target,
            "direction": self.direction,
        }


@dataclass(frozen=True)
class Violation:
    """单条违规记录。"""

    rule_id: str
    rule_name: str
    rule_type: str
    severity: str
    target_indicator: str
    year: int | None
    left_value: float | None
    right_value: float | None
    diff: float | None
    abs_diff: float | None
    message: str
    description: str
    timestamp: str
    evidence: tuple[tuple[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "rule_id": self.rule_id,
            "rule_name": self.rule_name,
            "rule_type": self.rule_type,
            "severity": self.severity,
            "target_indicator": self.target_indicator,
            "year": self.year,
            "left_value": self.left_value,
            "right_value": self.right_value,
            "diff": self.diff,
            "abs_diff": self.abs_diff,
            "message": self.message,
            "description": self.description,
            "timestamp": self.timestamp,
        }
        if self.evidence:
            d["evidence"] = dict(self.evidence)
        return d


# ---------------------------------------------------------------------------
# 规则引擎
# ---------------------------------------------------------------------------


class RuleEngine:
    """通用规则引擎。

    使用方式::

        engine = RuleEngine()
        engine.load_from_yaml("meta/rules.yaml")
        data = {"emr": {"surgery_count": 100, "discharge_count": 200}}
        violations = engine.run(data, year=2024)
    """

    def __init__(self, rules: Sequence[Rule] | None = None) -> None:
        self._rules: list[Rule] = []
        if rules:
            for r in rules:
                self.add_rule(r)

    # ---- 规则管理 ----

    @property
    def rules(self) -> list[Rule]:
        """返回内部规则列表的拷贝。"""
        return list(self._rules)

    def __len__(self) -> int:
        return len(self._rules)

    def __iter__(self):
        return iter(self._rules)

    def add_rule(self, rule: Rule) -> None:
        """添加规则。id 不能为空或重复，rule_type 必须合法。"""
        if not isinstance(rule, Rule):
            raise TypeError(f"rule 必须是 Rule 实例，得到 {type(rule).__name__}")
        if not rule.id or not rule.id.strip():
            raise ValueError("rule.id 不能为空")
        if rule.id in {r.id for r in self._rules}:
            raise ValueError(f"规则 id 重复：{rule.id}")
        if rule.rule_type not in VALID_RULE_TYPES:
            raise ValueError(
                f"未知 rule_type：{rule.rule_type!r}，"
                f"允许值：{sorted(VALID_RULE_TYPES)}"
            )
        if rule.severity not in VALID_SEVERITIES:
            raise ValueError(
                f"未知 severity：{rule.severity!r}，"
                f"允许值：{sorted(VALID_SEVERITIES)}"
            )
        self._rules.append(rule)

    def get_rule(self, rule_id: str) -> Rule | None:
        for r in self._rules:
            if r.id == rule_id:
                return r
        return None

    def remove_rule(self, rule_id: str) -> bool:
        for i, r in enumerate(self._rules):
            if r.id == rule_id:
                del self._rules[i]
                return True
        return False

    def clear(self) -> None:
        self._rules = []

    def filter_rules(
        self,
        rule_type: str | None = None,
        target_indicator: str | None = None,
        enabled_only: bool = True,
        tag: str | None = None,
    ) -> list[Rule]:
        out: list[Rule] = []
        for r in self._rules:
            if enabled_only and not r.enabled:
                continue
            if rule_type is not None and r.rule_type != rule_type:
                continue
            if (
                target_indicator is not None
                and r.target_indicator != target_indicator
            ):
                continue
            if tag is not None and tag not in r.tags:
                continue
            out.append(r)
        return out

    # ---- 评估 ----

    def evaluate(
        self,
        rule: Rule,
        data: Mapping[str, Mapping[str, Any]],
        year: int | None = None,
    ) -> list[Violation]:
        """评估单条规则。返回违规列表（0/1/N 条）。

        对同表/跨表规则返回 0 或 1 条；对阈值规则同样返回 0 或 1 条。
        出现 schema 错误（rule_type 未知）时返回空列表。
        """
        if rule.rule_type == RULE_INTRA_TABLE:
            return _evaluate_intra_or_cross(rule, data, year, is_cross=False)
        if rule.rule_type == RULE_CROSS_TABLE:
            return _evaluate_intra_or_cross(rule, data, year, is_cross=True)
        if rule.rule_type == RULE_THRESHOLD:
            return _evaluate_threshold(rule, data, year)
        return []

    def run(
        self,
        data: Mapping[str, Mapping[str, Any]],
        year: int | None = None,
        rule_type: str | None = None,
        target_indicator: str | None = None,
        tag: str | None = None,
    ) -> list[Violation]:
        """运行所有规则（按过滤器），返回所有违规。"""
        rules = self.filter_rules(
            rule_type=rule_type,
            target_indicator=target_indicator,
            enabled_only=True,
            tag=tag,
        )
        out: list[Violation] = []
        for r in rules:
            out.extend(self.evaluate(r, data, year=year))
        return out

    def run_with_summary(
        self,
        data: Mapping[str, Mapping[str, Any]],
        year: int | None = None,
        rule_type: str | None = None,
        target_indicator: str | None = None,
    ) -> dict[str, Any]:
        """运行并返回带摘要的结果（用于 CLI 报告）。"""
        violations = self.run(
            data,
            year=year,
            rule_type=rule_type,
            target_indicator=target_indicator,
        )
        by_sev = violations_by_severity(violations)
        return {
            "year": year,
            "rule_type": rule_type,
            "target_indicator": target_indicator,
            "total_rules": len(self._rules),
            "applied_rules": len(
                self.filter_rules(
                    rule_type=rule_type,
                    target_indicator=target_indicator,
                    enabled_only=True,
                )
            ),
            "violation_count": len(violations),
            "by_severity": {k: len(v) for k, v in by_sev.items()},
            "violations": violations_to_dicts(violations),
        }

    # ---- YAML 加载 ----

    def load_from_yaml(self, path: str | Path) -> int:
        """从 YAML 加载规则追加到引擎，返回新增条数。已存在 id 抛错。"""
        rules = load_rules(path)
        before = len(self._rules)
        for r in rules:
            self.add_rule(r)
        return len(self._rules) - before

    def load_from_dicts(self, dicts: Sequence[Mapping[str, Any]]) -> int:
        """从字典列表加载。"""
        before = len(self._rules)
        for d in dicts:
            self.add_rule(_coerce_rule(dict(d)))
        return len(self._rules) - before


# ---------------------------------------------------------------------------
# 内部：评估函数
# ---------------------------------------------------------------------------


def _lookup(
    data: Mapping[str, Mapping[str, Any]], source: str, field_name: str
) -> tuple[bool, float | None]:
    """从 data 中取 (source, field) 对应的数值。

    返回 (found, value)。found=False 时 value=None。
    支持 data[source] 缺失、data[source][field] 缺失、value 为 None 三种"缺数"。
    """
    if source not in data:
        return False, None
    bucket = data[source]
    if field_name not in bucket:
        return False, None
    raw = bucket[field_name]
    if raw is None:
        return True, None
    try:
        return True, float(raw)
    except (TypeError, ValueError):
        # 非数值（字符串/对象）视为缺数
        return True, None


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _make_violation(
    rule: Rule,
    year: int | None,
    left_value: float | None,
    right_value: float | None,
    message: str,
    evidence: dict[str, Any] | None = None,
) -> Violation:
    diff: float | None = None
    abs_diff: float | None = None
    if left_value is not None and right_value is not None:
        diff = left_value - right_value
        abs_diff = abs(diff)
    return Violation(
        rule_id=rule.id,
        rule_name=rule.name,
        rule_type=rule.rule_type,
        severity=rule.severity,
        target_indicator=rule.target_indicator,
        year=year,
        left_value=left_value,
        right_value=right_value,
        diff=diff,
        abs_diff=abs_diff,
        message=message,
        description=rule.description,
        timestamp=_now_iso(),
        evidence=tuple(sorted((evidence or {}).items())),
    )


def _compare_with_tolerance(a: float, b: float, op: str, tol: float) -> bool:
    """带容差的比较。容差用于 == / != / <= / >= 的「绝对差 ≤ tol」放宽。

    对严格序 < / >，容差不生效（避免语义混淆）。
    """
    if op == OPERATOR_EQ:
        if tol > 0:
            return abs(a - b) <= tol
        return a == b
    if op == OPERATOR_NE:
        if tol > 0:
            return abs(a - b) > tol
        return a != b
    if op == OPERATOR_LT:
        return a < b
    if op == OPERATOR_LE:
        if tol > 0:
            return a < b or abs(a - b) <= tol
        return a <= b
    if op == OPERATOR_GT:
        return a > b
    if op == OPERATOR_GE:
        if tol > 0:
            return a > b or abs(a - b) <= tol
        return a >= b
    raise ValueError(f"未知操作符：{op}")


def _evaluate_intra_or_cross(
    rule: Rule,
    data: Mapping[str, Mapping[str, Any]],
    year: int | None,
    is_cross: bool,
) -> list[Violation]:
    if rule.operator not in VALID_OPERATORS:
        return []
    lf, lv = _lookup(data, rule.left_source, rule.left_field)
    rf, rv = _lookup(data, rule.right_source, rule.right_field)
    if not lf or not rf:
        # 缺数：不做评估（无据可查）
        return []
    if lv is None or rv is None:
        return []
    satisfied = _compare_with_tolerance(lv, rv, rule.operator, rule.tolerance)
    if satisfied:
        return []
    # 违规
    diff = lv - rv
    label = "跨表" if is_cross else "同表"
    msg = (
        f"[{label}] {rule.name} 违规：{rule.left_source}.{rule.left_field}={lv} "
        f"{rule.operator} {rule.right_source}.{rule.right_field}={rv}（差={diff:g}）"
    )
    return [
        _make_violation(
            rule,
            year=year,
            left_value=lv,
            right_value=rv,
            message=msg,
            evidence={
                "left": {"source": rule.left_source, "field": rule.left_field, "value": lv},
                "right": {"source": rule.right_source, "field": rule.right_field, "value": rv},
                "operator": rule.operator,
                "tolerance": rule.tolerance,
            },
        )
    ]


def _evaluate_threshold(
    rule: Rule,
    data: Mapping[str, Any],
    year: int | None,
) -> list[Violation]:
    if rule.direction not in VALID_THRESHOLD_DIRECTIONS:
        return []
    f, v = _lookup(data, rule.source, rule.field)
    if not f or v is None:
        return []  # 缺数不报违规
    violated = _threshold_violated(rule, v)
    if not violated:
        return []
    msg = _threshold_message(rule, v)
    return [
        _make_violation(
            rule,
            year=year,
            left_value=v,
            right_value=rule.threshold_target,
            message=msg,
            evidence={
                "source": rule.source,
                "field": rule.field,
                "value": v,
                "min": rule.threshold_min,
                "max": rule.threshold_max,
                "target": rule.threshold_target,
                "direction": rule.direction,
            },
        )
    ]


def _threshold_violated(rule: Rule, v: float) -> bool:
    d = rule.direction
    lo = rule.threshold_min
    hi = rule.threshold_max
    target = rule.threshold_target
    if d == THRESHOLD_IN_RANGE:
        if lo is not None and v < lo:
            return True
        if hi is not None and v > hi:
            return True
        return False
    if d == THRESHOLD_OUT_OF_RANGE:
        # 区间内算违规
        if lo is not None and v >= lo and hi is not None and v <= hi:
            return True
        return False
    if d == THRESHOLD_HIT_TARGET:
        if target is None:
            return False
        return abs(v - target) > max(rule.tolerance, 0.0)
    if d == THRESHOLD_HIGHER_BETTER:
        if lo is None:
            return False
        return v < lo
    if d == THRESHOLD_LOWER_BETTER:
        if hi is None:
            return False
        return v > hi
    return False


def _threshold_message(rule: Rule, v: float) -> str:
    d = rule.direction
    if d == THRESHOLD_IN_RANGE:
        if rule.threshold_min is not None and v < rule.threshold_min:
            return (
                f"[阈值] {rule.name} 违规：{rule.source}.{rule.field}={v} "
                f"小于下限 {rule.threshold_min}"
            )
        if rule.threshold_max is not None and v > rule.threshold_max:
            return (
                f"[阈值] {rule.name} 违规：{rule.source}.{rule.field}={v} "
                f"大于上限 {rule.threshold_max}"
            )
    if d == THRESHOLD_OUT_OF_RANGE:
        return (
            f"[阈值] {rule.name} 违规：{rule.source}.{rule.field}={v} "
            f"落在区间 [{rule.threshold_min}, {rule.threshold_max}] 内（要求在区间外）"
        )
    if d == THRESHOLD_HIT_TARGET and rule.threshold_target is not None:
        return (
            f"[阈值] {rule.name} 违规：{rule.source}.{rule.field}={v} "
            f"与目标值 {rule.threshold_target} 偏差 {abs(v - rule.threshold_target):g} "
            f"（容差 {rule.tolerance}）"
        )
    if d == THRESHOLD_HIGHER_BETTER and rule.threshold_min is not None:
        return (
            f"[阈值] {rule.name} 违规：{rule.source}.{rule.field}={v} "
            f"低于下限 {rule.threshold_min}（要求越高越好）"
        )
    if d == THRESHOLD_LOWER_BETTER and rule.threshold_max is not None:
        return (
            f"[阈值] {rule.name} 违规：{rule.source}.{rule.field}={v} "
            f"高于上限 {rule.threshold_max}（要求越低越好）"
        )
    return f"[阈值] {rule.name} 违规：{rule.source}.{rule.field}={v}"


# ---------------------------------------------------------------------------
# YAML 加载
# ---------------------------------------------------------------------------


def _coerce_rule(raw: Mapping[str, Any]) -> Rule:
    """把 YAML 字典条目转成 Rule。容错处理：tags 缺省、severity 缺省、tolerance 字符串。"""
    rid = str(raw.get("id", "")).strip()
    if not rid:
        raise ValueError(f"规则缺少 id：{raw}")
    name = str(raw.get("name", "")).strip()
    if not name:
        raise ValueError(f"规则 {rid} 缺少 name")
    rtype = str(raw.get("rule_type", "")).strip()
    if rtype not in VALID_RULE_TYPES:
        raise ValueError(
            f"规则 {rid} rule_type 非法：{rtype!r}，允许值 {sorted(VALID_RULE_TYPES)}"
        )
    severity = str(raw.get("severity", SEVERITY_WARN)).strip().lower() or SEVERITY_WARN
    if severity not in VALID_SEVERITIES:
        raise ValueError(
            f"规则 {rid} severity 非法：{severity!r}，允许值 {sorted(VALID_SEVERITIES)}"
        )
    tags_raw = raw.get("tags") or []
    if not isinstance(tags_raw, (list, tuple)):
        raise ValueError(f"规则 {rid} tags 必须是列表")
    tags = tuple(str(t) for t in tags_raw)

    tol = raw.get("tolerance", 0.0) or 0.0
    try:
        tol = float(tol)
    except (TypeError, ValueError):
        raise ValueError(f"规则 {rid} tolerance 无法解析为浮点数：{tol!r}")

    def _opt_float(v: Any) -> float | None:
        if v is None or v == "":
            return None
        try:
            return float(v)
        except (TypeError, ValueError):
            raise ValueError(f"规则 {rid} 阈值无法解析为浮点数：{v!r}")

    return Rule(
        id=rid,
        name=name,
        rule_type=rtype,
        severity=severity,
        description=str(raw.get("description", "") or ""),
        target_indicator=str(raw.get("target_indicator", "") or ""),
        enabled=bool(raw.get("enabled", True)),
        tags=tags,
        left_source=str(raw.get("left_source", "") or ""),
        left_field=str(raw.get("left_field", "") or ""),
        right_source=str(raw.get("right_source", "") or ""),
        right_field=str(raw.get("right_field", "") or ""),
        operator=str(raw.get("operator", OPERATOR_EQ) or OPERATOR_EQ),
        tolerance=tol,
        source=str(raw.get("source", "") or ""),
        field=str(raw.get("field", "") or ""),
        threshold_min=_opt_float(raw.get("threshold_min")),
        threshold_max=_opt_float(raw.get("threshold_max")),
        threshold_target=_opt_float(raw.get("threshold_target")),
        direction=str(raw.get("direction", THRESHOLD_IN_RANGE) or THRESHOLD_IN_RANGE),
    )


def rules_path(meta_dir: str | Path | None = None) -> Path:
    """返回 meta/rules.yaml 的路径。"""
    if meta_dir is None:
        meta_dir = Path(__file__).resolve().parent.parent / "meta"
    return Path(meta_dir) / "rules.yaml"


@lru_cache(maxsize=4)
def _load_rules_cached(path_str: str) -> tuple[Rule, ...]:
    p = Path(path_str)
    if not p.exists():
        raise FileNotFoundError(f"rules.yaml 不存在：{p}")
    with p.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if raw is None:
        raw = []
    if not isinstance(raw, list):
        raise ValueError(f"rules.yaml 顶层必须是列表，得到 {type(raw).__name__}")
    seen: set[str] = set()
    out: list[Rule] = []
    for item in raw:
        r = _coerce_rule(item)
        if r.id in seen:
            raise ValueError(f"规则 id 重复：{r.id}")
        seen.add(r.id)
        out.append(r)
    return tuple(out)


def load_rules(path: str | Path | None = None) -> list[Rule]:
    """从 YAML 加载规则列表。path 默认为 ``meta/rules.yaml``。"""
    if path is None:
        path = rules_path()
    return list(_load_rules_cached(str(path)))


def get_engine_from_yaml(path: str | Path | None = None) -> RuleEngine:
    """便捷函数：直接加载 YAML 构造 RuleEngine。"""
    return RuleEngine(load_rules(path))


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def violations_to_dicts(violations: Sequence[Violation]) -> list[dict[str, Any]]:
    return [v.to_dict() for v in violations]


def violations_by_severity(
    violations: Sequence[Violation],
) -> dict[str, list[Violation]]:
    out: dict[str, list[Violation]] = {s: [] for s in VALID_SEVERITIES}
    for v in violations:
        out.setdefault(v.severity, []).append(v)
    return out


def severity_rank(severity: str) -> int:
    return SEVERITY_ORDER.get(severity, 0)


__all__ = [
    # 常量
    "RULE_INTRA_TABLE",
    "RULE_CROSS_TABLE",
    "RULE_THRESHOLD",
    "VALID_RULE_TYPES",
    "SEVERITY_INFO",
    "SEVERITY_WARN",
    "SEVERITY_ERROR",
    "SEVERITY_CRITICAL",
    "VALID_SEVERITIES",
    "SEVERITY_ORDER",
    "OPERATOR_EQ",
    "OPERATOR_NE",
    "OPERATOR_LT",
    "OPERATOR_LE",
    "OPERATOR_GT",
    "OPERATOR_GE",
    "VALID_OPERATORS",
    "THRESHOLD_IN_RANGE",
    "THRESHOLD_OUT_OF_RANGE",
    "THRESHOLD_HIT_TARGET",
    "THRESHOLD_HIGHER_BETTER",
    "THRESHOLD_LOWER_BETTER",
    "VALID_THRESHOLD_DIRECTIONS",
    # 数据类
    "Rule",
    "Violation",
    # 引擎
    "RuleEngine",
    # 加载
    "load_rules",
    "rules_path",
    "get_engine_from_yaml",
    # 工具
    "violations_to_dicts",
    "violations_by_severity",
    "severity_rank",
]
