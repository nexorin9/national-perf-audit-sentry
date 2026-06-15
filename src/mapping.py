"""字段映射层（指标 ↔ 多源字段）。

国考 55 项指标需要从多个源数据（病案首页 / HIS / 财务 / 医务 / 卫统 / 国考填报）中
取数并按公式计算。本模块负责：

- :class:`FieldMapper` ：加载 meta/field_mapping.yaml，把指标解析为 (numerator, denominator, ...)
- :func:`compute_indicator_value` ：从 ``sources`` 字典统一取数 + 单位换算 + 公式计算
- :func:`fetch_value_from_db`    ：从 SQLite 直接取数（生产路径）

数据约定：

- ``sources`` 字典的 key 为 ``(source_type, field_name)`` 二元组或带分隔符的字符串
  （如 ``"emr.surgery_count"`` 或 ``("emr", "surgery_count")``），value 为数值。
- field_aliases 会把指标 YAML 中的 ``sources[*].field`` 翻译为 loader 用的 metric_key。
- 单位换算按 ``unit_conversions`` 表应用。
- 公式类型由 ``field_mapping.yaml`` 的 ``indicator_mappings`` 决定；缺失时按默认启发式。

中文化注释：本模块涉及「分子/分母/单位换算/同比变化」等概念；与 SQL 计算相比，
这里的逻辑是「把不同源按公式粘起来」。
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import yaml

from .indicators_meta import Indicator, load_indicators


# 公式类型常量
FORMULA_RATIO = "ratio"
FORMULA_COUNT = "count"
FORMULA_WEIGHTED_SUM = "weighted_sum"
FORMULA_YOY_CHANGE = "yoy_change"
FORMULA_SUBTRACTION = "subtraction"

_VALID_FORMULAS = {
    FORMULA_RATIO,
    FORMULA_COUNT,
    FORMULA_WEIGHTED_SUM,
    FORMULA_YOY_CHANGE,
    FORMULA_SUBTRACTION,
}

# 默认 scale
DEFAULT_RATIO_SCALE = 100.0
DEFAULT_COUNT_SCALE = 1.0


# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FieldRef:
    """单个字段引用：(source_type, field_name, role, factor)."""

    source: str
    field: str
    role: str = "value"          # 'numerator' / 'denominator' / 'value' / 'plus' / 'minus'
    factor: float = 1.0          # 单位换算 / 缩放因子
    resolved_field: str | None = None  # 应用 field_aliases 后的实际 metric_key

    def resolve_alias(self, aliases: Mapping[str, Mapping[str, str]]) -> "FieldRef":
        """根据 field_aliases 解析 field 为 loader 用的 metric_key。"""
        src_aliases = aliases.get(self.source, {})
        resolved = src_aliases.get(self.field, self.field)
        return FieldRef(
            source=self.source,
            field=self.field,
            role=self.role,
            factor=self.factor,
            resolved_field=resolved,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "field": self.field,
            "role": self.role,
            "factor": self.factor,
            "resolved_field": self.resolved_field,
        }


@dataclass(frozen=True)
class ResolvedMapping:
    """指标 → 公式 + 字段引用解析结果。"""

    indicator_code: str
    formula_type: str
    scale: float
    numerator: tuple[FieldRef, ...] = ()
    denominator: tuple[FieldRef, ...] = ()
    parts: tuple[FieldRef, ...] = ()           # subtraction 公式的 + / - 部分
    target_source: FieldRef | None = None      # yoy_change 的对照字段
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "indicator_code": self.indicator_code,
            "formula_type": self.formula_type,
            "scale": self.scale,
            "numerator": [r.to_dict() for r in self.numerator],
            "denominator": [r.to_dict() for r in self.denominator],
            "parts": [r.to_dict() for r in self.parts],
            "target_source": self.target_source.to_dict() if self.target_source else None,
            "raw": dict(self.raw),
        }


@dataclass(frozen=True)
class ComputeResult:
    """compute_indicator_value 的返回值。"""

    indicator_code: str
    formula_type: str
    value: float | None
    numerator_value: float | None
    denominator_value: float | None
    used_sources: dict[str, float]
    missing: tuple[str, ...] = ()
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "indicator_code": self.indicator_code,
            "formula_type": self.formula_type,
            "value": self.value,
            "numerator_value": self.numerator_value,
            "denominator_value": self.denominator_value,
            "used_sources": dict(self.used_sources),
            "missing": list(self.missing),
            "note": self.note,
        }


# ---------------------------------------------------------------------------
# 配置加载（缓存）
# ---------------------------------------------------------------------------


@lru_cache(maxsize=4)
def _load_mapping_cached(meta_dir_str: str) -> dict[str, Any]:
    meta_dir = Path(meta_dir_str)
    yaml_path = meta_dir / "field_mapping.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(f"field_mapping.yaml 不存在：{yaml_path}")
    with yaml_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError("field_mapping.yaml 顶层必须是字典")
    return data


def load_field_mapping(meta_dir: str | Path | None = None) -> dict[str, Any]:
    """加载 meta/field_mapping.yaml，返回原始字典。"""
    if meta_dir is None:
        meta_dir = Path(__file__).resolve().parent.parent / "meta"
    return _load_mapping_cached(str(Path(meta_dir)))


def field_mapping_path(meta_dir: str | Path | None = None) -> Path:
    """返回 field_mapping.yaml 路径。"""
    if meta_dir is None:
        meta_dir = Path(__file__).resolve().parent.parent / "meta"
    return Path(meta_dir) / "field_mapping.yaml"


# ---------------------------------------------------------------------------
# FieldMapper
# ---------------------------------------------------------------------------


class FieldMapper:
    """把国考指标解析为公式 + 字段引用，支持 compute_indicator_value 计算。"""

    def __init__(
        self,
        meta_dir: str | Path | None = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        if config is None:
            self.config = load_field_mapping(meta_dir)
        else:
            self.config = config
        self.field_aliases: dict[str, dict[str, str]] = self.config.get("field_aliases", {}) or {}
        self.unit_conversions: list[dict[str, Any]] = self.config.get("unit_conversions", []) or []
        self.indicator_mappings: dict[str, dict[str, Any]] = (
            self.config.get("indicator_mappings", {}) or {}
        )
        self.default_mapping: dict[str, Any] = self.config.get("default_mapping", {}) or {}
        self.source_priority: dict[str, int] = self.config.get("source_priority", {}) or {}
        self.source_types: dict[str, dict[str, Any]] = self.config.get("source_types", {}) or {}
        self.multi_field_strategy: str = self.config.get("multi_field_strategy", "first")

    # ---- 字段别名 ---------------------------------------------------

    def resolve_field(self, source: str, field_name: str) -> str:
        """根据 field_aliases 把 field 翻译成 loader 用的 metric_key。

        防御性写法：source 不在 field_aliases 中（alias 配置不全或新 source_type），
        仍能返回原 field_name，不抛错。
        """
        return (self.field_aliases.get(source) or {}).get(field_name, field_name)

    # ---- 单位换算 ---------------------------------------------------

    def unit_factor(self, from_unit: str | None, to_unit: str | None) -> float:
        """查询 from_unit → to_unit 的换算因子；找不到返回 1.0。"""
        if not from_unit or not to_unit or from_unit == to_unit:
            return 1.0
        for conv in self.unit_conversions:
            if conv.get("from_unit") == from_unit and conv.get("to_unit") == to_unit:
                try:
                    return float(conv.get("factor", 1.0))
                except (TypeError, ValueError):
                    return 1.0
        return 1.0

    # ---- 指标 → 公式解析 -------------------------------------------

    def resolve(self, indicator: Indicator | str) -> ResolvedMapping:
        """把指标解析为 ResolvedMapping。

        优先使用 ``indicator_mappings[code]`` 显式配置；缺失时按 ``default_mapping``
        启发式推断。
        """
        if isinstance(indicator, str):
            indicator = _lookup_indicator(indicator)

        code = indicator.code
        explicit = self.indicator_mappings.get(code)
        if explicit:
            return self._build_resolved_from_explicit(code, explicit)

        return self._build_resolved_from_default(code, indicator)

    def _build_resolved_from_explicit(
        self, code: str, explicit: dict[str, Any]
    ) -> ResolvedMapping:
        formula_type = str(explicit.get("formula_type", FORMULA_RATIO))
        if formula_type not in _VALID_FORMULAS:
            raise ValueError(
                f"指标 {code} 显式 mapping 公式类型非法：{formula_type}（可选：{_VALID_FORMULAS}）"
            )

        try:
            scale = float(explicit.get("scale", DEFAULT_RATIO_SCALE))
        except (TypeError, ValueError):
            scale = DEFAULT_RATIO_SCALE

        def _to_refs(items: Iterable[dict[str, Any]]) -> tuple[FieldRef, ...]:
            out: list[FieldRef] = []
            for it in items or []:
                src = str(it.get("source", "")).strip()
                fld = str(it.get("field", "")).strip()
                role = str(it.get("role", "value"))
                factor = float(it.get("factor", 1.0))
                ref = FieldRef(source=src, field=fld, role=role, factor=factor)
                out.append(ref.resolve_alias(self.field_aliases))
            return tuple(out)

        numerator = _to_refs(explicit.get("numerator", []) or [])
        denominator = _to_refs(explicit.get("denominator", []) or [])
        parts = _to_refs(explicit.get("parts", []) or [])

        target_source: FieldRef | None = None
        ts = explicit.get("target_source")
        if ts:
            ref = FieldRef(
                source=str(ts.get("source", "")).strip(),
                field=str(ts.get("field", "")).strip(),
                role="value",
                factor=float(ts.get("factor", 1.0)),
            ).resolve_alias(self.field_aliases)
            target_source = ref

        return ResolvedMapping(
            indicator_code=code,
            formula_type=formula_type,
            scale=scale,
            numerator=numerator,
            denominator=denominator,
            parts=parts,
            target_source=target_source,
            raw=explicit,
        )

    def _build_resolved_from_default(
        self, code: str, indicator: Indicator
    ) -> ResolvedMapping:
        type_to_formula = self.default_mapping.get("type_to_formula", {}) or {}
        formula_type = type_to_formula.get(indicator.type, FORMULA_RATIO)
        if formula_type not in _VALID_FORMULAS:
            formula_type = FORMULA_RATIO

        try:
            ratio_scale = float(self.default_mapping.get("ratio_scale", DEFAULT_RATIO_SCALE))
        except (TypeError, ValueError):
            ratio_scale = DEFAULT_RATIO_SCALE

        # 从 indicator.sources 构造 FieldRef 列表（容错：忽略 source/field 为空的）
        refs: list[FieldRef] = []
        for src in indicator.sources or []:
            source_name = str(src.get("source", "")).strip()
            field_name = str(src.get("field", "")).strip()
            if not source_name or not field_name:
                continue
            ref = FieldRef(source=source_name, field=field_name, role="value")
            refs.append(ref.resolve_alias(self.field_aliases))

        scale = ratio_scale if formula_type == FORMULA_RATIO else DEFAULT_COUNT_SCALE

        if formula_type == FORMULA_COUNT and len(refs) >= 1:
            return ResolvedMapping(
                indicator_code=code,
                formula_type=formula_type,
                scale=scale,
                numerator=(refs[0],),
                raw={"default": True, "rationale": "count 单值取第一个源"},
            )

        if formula_type == FORMULA_WEIGHTED_SUM:
            return ResolvedMapping(
                indicator_code=code,
                formula_type=formula_type,
                scale=scale,
                numerator=tuple(refs),
                raw={"default": True, "rationale": "weighted_sum 对所有源求和"},
            )

        # ratio / rate / duration / monetary / score（默认 ratio 处理）
        if len(refs) >= 2:
            half = len(refs) // 2
            numerator = tuple(refs[:half]) if half >= 1 else (refs[0],)
            denominator = tuple(refs[half:]) if half < len(refs) else ()
            return ResolvedMapping(
                indicator_code=code,
                formula_type=FORMULA_RATIO,
                scale=ratio_scale,
                numerator=numerator,
                denominator=denominator,
                raw={"default": True, "rationale": "split_half 启发式"},
            )
        if len(refs) == 1:
            return ResolvedMapping(
                indicator_code=code,
                formula_type=FORMULA_COUNT,
                scale=DEFAULT_COUNT_SCALE,
                numerator=(refs[0],),
                raw={"default": True, "rationale": "ratio 但仅有 1 个源，退化为 count"},
            )
        return ResolvedMapping(
            indicator_code=code,
            formula_type=formula_type,
            scale=scale,
            raw={"default": True, "rationale": "无 sources 配置"},
        )

    # ---- 计算 -------------------------------------------------------

    def compute(
        self,
        indicator: Indicator | str,
        sources: Mapping[Any, float | int | None],
        *,
        prior_sources: Mapping[Any, float | int | None] | None = None,
    ) -> ComputeResult:
        """根据 sources 字典计算指标值。

        参数：
            indicator:    Indicator 实例或编号
            sources:      当前期 sources（key 为 (source_type, field) 元组 或 "source.field" 字符串）
            prior_sources: 上一期 sources（仅 yoy_change 公式使用）

        返回：ComputeResult（value=None 表示无法计算）
        """
        if isinstance(indicator, str):
            indicator = _lookup_indicator(indicator)

        resolved = self.resolve(indicator)
        code = resolved.indicator_code

        if resolved.formula_type == FORMULA_RATIO:
            return self._compute_ratio(resolved, sources)
        if resolved.formula_type == FORMULA_COUNT:
            return self._compute_count(resolved, sources)
        if resolved.formula_type == FORMULA_WEIGHTED_SUM:
            return self._compute_weighted_sum(resolved, sources)
        if resolved.formula_type == FORMULA_YOY_CHANGE:
            return self._compute_yoy_change(resolved, sources, prior_sources or {})
        if resolved.formula_type == FORMULA_SUBTRACTION:
            return self._compute_subtraction(resolved, sources)

        return ComputeResult(
            indicator_code=code,
            formula_type=resolved.formula_type,
            value=None,
            numerator_value=None,
            denominator_value=None,
            used_sources={},
            missing=(),
            note=f"未实现的公式类型：{resolved.formula_type}",
        )

    # ---- 公式实现 ---------------------------------------------------

    def _lookup_value(
        self,
        ref: FieldRef,
        sources: Mapping[Any, float | int | None],
    ) -> tuple[float | None, str]:
        """在 sources 中查找 (source, field) 对应的值。

        返回 (value, key_str)。value 为 None 表示未找到。
        """
        candidates = [
            (ref.source, ref.field),
            (ref.source, ref.resolved_field) if ref.resolved_field else (ref.source, ref.field),
            f"{ref.source}.{ref.field}",
        ]
        if ref.resolved_field and ref.resolved_field != ref.field:
            candidates.append(f"{ref.source}.{ref.resolved_field}")

        for key in candidates:
            if key in sources:
                v = sources[key]
                if v is None:
                    continue
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    return None, _key_to_str(key)
                if ref.factor != 1.0:
                    fv *= ref.factor
                return fv, _key_to_str(key)
        return None, ""

    def _compute_ratio(
        self, resolved: ResolvedMapping, sources: Mapping[Any, float | int | None]
    ) -> ComputeResult:
        num_val, num_used = self._aggregate_numerator(resolved.numerator, sources)
        den_val, den_used = self._aggregate_numerator(resolved.denominator, sources)
        used: dict[str, float] = {}
        missing: list[str] = []

        if num_used:
            used[num_used] = num_val if num_val is not None else 0.0
        if den_used:
            used[den_used] = den_val if den_val is not None else 0.0

        if num_val is None:
            missing.append("numerator")
        if den_val is None:
            missing.append("denominator")

        value: float | None = None
        note = ""
        if num_val is not None and den_val is not None:
            if den_val == 0:
                value = None
                note = "denominator=0，无法计算"
            else:
                value = num_val / den_val * resolved.scale

        return ComputeResult(
            indicator_code=resolved.indicator_code,
            formula_type=resolved.formula_type,
            value=value,
            numerator_value=num_val,
            denominator_value=den_val,
            used_sources=used,
            missing=tuple(missing),
            note=note,
        )

    def _compute_count(
        self, resolved: ResolvedMapping, sources: Mapping[Any, float | int | None]
    ) -> ComputeResult:
        val, used = self._aggregate_numerator(resolved.numerator, sources)
        missing: tuple[str, ...] = () if val is not None else ("value",)
        used_d: dict[str, float] = {}
        if used:
            used_d[used] = val if val is not None else 0.0
        return ComputeResult(
            indicator_code=resolved.indicator_code,
            formula_type=resolved.formula_type,
            value=val,
            numerator_value=val,
            denominator_value=None,
            used_sources=used_d,
            missing=missing,
        )

    def _compute_weighted_sum(
        self, resolved: ResolvedMapping, sources: Mapping[Any, float | int | None]
    ) -> ComputeResult:
        total = 0.0
        used: dict[str, float] = {}
        missing: list[str] = []
        any_found = False
        for ref in resolved.numerator:
            v, key = self._lookup_value(ref, sources)
            if v is None:
                missing.append(f"{ref.source}.{ref.resolved_field or ref.field}")
                continue
            total += v
            used[key] = v
            any_found = True
        value = total if any_found else None
        return ComputeResult(
            indicator_code=resolved.indicator_code,
            formula_type=resolved.formula_type,
            value=value,
            numerator_value=total,
            denominator_value=None,
            used_sources=used,
            missing=tuple(missing),
        )

    def _compute_yoy_change(
        self,
        resolved: ResolvedMapping,
        sources: Mapping[Any, float | int | None],
        prior_sources: Mapping[Any, float | int | None],
    ) -> ComputeResult:
        if resolved.target_source is None:
            return ComputeResult(
                indicator_code=resolved.indicator_code,
                formula_type=resolved.formula_type,
                value=None,
                numerator_value=None,
                denominator_value=None,
                used_sources={},
                missing=("target_source",),
                note="yoy_change 但未配置 target_source",
            )
        cur, cur_used = self._lookup_value(resolved.target_source, sources)
        pri, pri_used = self._lookup_value(resolved.target_source, prior_sources or {})
        used: dict[str, float] = {}
        if cur_used:
            used[cur_used] = cur if cur is not None else 0.0
        if pri_used:
            used[pri_used] = pri if pri is not None else 0.0
        missing: list[str] = []
        if cur is None:
            missing.append("current")
        if pri is None:
            missing.append("prior")
        value: float | None = None
        note = ""
        if cur is not None and pri is not None:
            if pri == 0:
                value = None
                note = "prior=0，无法计算同比"
            else:
                value = (cur - pri) / pri * resolved.scale
        return ComputeResult(
            indicator_code=resolved.indicator_code,
            formula_type=resolved.formula_type,
            value=value,
            numerator_value=cur,
            denominator_value=pri,
            used_sources=used,
            missing=tuple(missing),
            note=note,
        )

    def _compute_subtraction(
        self, resolved: ResolvedMapping, sources: Mapping[Any, float | int | None]
    ) -> ComputeResult:
        """parts 列表按 role + / - 计算净值，再除以 denominator（如果有）并乘 scale。"""
        net = 0.0
        used: dict[str, float] = {}
        missing: list[str] = []
        any_found = False
        for ref in resolved.parts:
            v, key = self._lookup_value(ref, sources)
            if v is None:
                missing.append(f"{ref.source}.{ref.resolved_field or ref.field}")
                continue
            if ref.role == "minus":
                net -= v
            else:
                net += v
            used[key] = v
            any_found = True

        den_val, den_used = self._aggregate_numerator(resolved.denominator, sources)
        if den_used:
            used[den_used] = den_val if den_val is not None else 0.0
        if den_val is None:
            missing.append("denominator")

        value: float | None = None
        note = ""
        if any_found and den_val is not None:
            if den_val == 0:
                value = None
                note = "denominator=0，无法计算"
            else:
                value = net / den_val * resolved.scale

        return ComputeResult(
            indicator_code=resolved.indicator_code,
            formula_type=resolved.formula_type,
            value=value,
            numerator_value=net,
            denominator_value=den_val,
            used_sources=used,
            missing=tuple(missing),
            note=note,
        )

    # ---- 聚合 -------------------------------------------------------

    def _aggregate_numerator(
        self, refs: Sequence[FieldRef], sources: Mapping[Any, float | int | None]
    ) -> tuple[float | None, str]:
        """按 multi_field_strategy 聚合多个 FieldRef 的取值。

        - first  : 取第一个非空
        - sum    : 求和
        - max    : 取最大
        - avg    : 平均
        """
        if not refs:
            return None, ""

        values: list[tuple[float, str]] = []
        for ref in refs:
            v, key = self._lookup_value(ref, sources)
            if v is None:
                continue
            values.append((v, key))

        if not values:
            return None, ""

        strategy = self.multi_field_strategy
        if strategy == "sum":
            total = sum(v for v, _ in values)
            # 用最后一个 key 表示（聚合结果）
            return total, ",".join(k for _, k in values)
        if strategy == "max":
            v, k = max(values, key=lambda x: x[0])
            return v, k
        if strategy == "avg":
            avg = sum(v for v, _ in values) / len(values)
            return avg, ",".join(k for _, k in values)

        # default: first
        v, k = values[0]
        return v, k


# ---------------------------------------------------------------------------
# 便捷函数
# ---------------------------------------------------------------------------


def _key_to_str(key: Any) -> str:
    if isinstance(key, tuple):
        return ".".join(str(p) for p in key)
    return str(key)


def _lookup_indicator(name_or_code: str) -> Indicator:
    table = load_indicators()
    key = name_or_code.strip()
    if key not in table:
        raise KeyError(f"未找到指标：{name_or_code!r}")
    return table[key]


def get_field_mapper(meta_dir: str | Path | None = None) -> FieldMapper:
    """便捷工厂：构造 FieldMapper。"""
    return FieldMapper(meta_dir=meta_dir)


def compute_indicator_value(
    indicator: Indicator | str,
    sources: Mapping[Any, float | int | None],
    *,
    prior_sources: Mapping[Any, float | int | None] | None = None,
    meta_dir: str | Path | None = None,
) -> ComputeResult:
    """便捷函数：使用默认 FieldMapper 计算指标值。"""
    mapper = get_field_mapper(meta_dir=meta_dir)
    return mapper.compute(indicator, sources, prior_sources=prior_sources)


# ---------------------------------------------------------------------------
# 从 SQLite 取数（生产路径）
# ---------------------------------------------------------------------------


def fetch_value_from_db(
    conn: sqlite3.Connection,
    source_type: str,
    field: str,
    year: int,
    *,
    mapper: FieldMapper | None = None,
) -> float | None:
    """从 hospital_src_facts / weitong_facts / national_kpi_facts 取某 (source_type, field, year) 的值。

    - source_type ∈ {emr, his, finance, medical, ris} → hospital_src_facts
    - source_type == 'weitong'                       → weitong_facts（按 weitong_code）
    - source_type == 'national_kpi'                  → national_kpi_facts（按 indicator_code）
    - 其他                                         → 返回 None
    """
    mapper = mapper or get_field_mapper()
    resolved_field = mapper.resolve_field(source_type, field)

    src_meta = mapper.source_types.get(source_type) or {}
    table = src_meta.get("table")
    if not table:
        return None

    if table == "hospital_src_facts":
        filter_type = src_meta.get("source_type_filter", source_type)
        row = conn.execute(
            f"SELECT value FROM {table} "
            "WHERE year=? AND source_type=? AND metric_key=? "
            "ORDER BY id DESC LIMIT 1",
            (year, filter_type, resolved_field),
        ).fetchone()
        if row is None:
            return None
        return _row_value(row)

    if table == "weitong_facts":
        # field 在此场景下被当作 weitong_code；接受 "WT1-01" 形式
        row = conn.execute(
            f"SELECT value FROM {table} "
            "WHERE year=? AND weitong_code=? "
            "ORDER BY id DESC LIMIT 1",
            (year, resolved_field),
        ).fetchone()
        if row is None:
            return None
        return _row_value(row)

    if table == "national_kpi_facts":
        row = conn.execute(
            f"SELECT value FROM {table} "
            "WHERE year=? AND indicator_code=? "
            "ORDER BY id DESC LIMIT 1",
            (year, resolved_field),
        ).fetchone()
        if row is None:
            return None
        return _row_value(row)

    return None


def fetch_indicator_from_db(
    conn: sqlite3.Connection,
    indicator: Indicator | str,
    year: int,
    *,
    prior_year: int | None = None,
    mapper: FieldMapper | None = None,
) -> ComputeResult:
    """从 SQLite 直接计算指标的当前年（+上年）值。

    内部：先 resolve 出公式 + 字段引用，再逐个 fetch_value_from_db 取数。
    """
    mapper = mapper or get_field_mapper()
    if isinstance(indicator, str):
        indicator = _lookup_indicator(indicator)
    resolved = mapper.resolve(indicator)

    cur_sources: dict[Any, float] = {}
    prior_sources: dict[Any, float] = {}

    refs_to_fetch: list[tuple[str, FieldRef]] = []
    for ref in resolved.numerator:
        refs_to_fetch.append(("cur", ref))
    for ref in resolved.denominator:
        refs_to_fetch.append(("cur", ref))
    for ref in resolved.parts:
        refs_to_fetch.append(("cur", ref))
    if resolved.target_source is not None:
        refs_to_fetch.append(("cur", resolved.target_source))
        if prior_year is not None:
            refs_to_fetch.append(("prior", resolved.target_source))

    for slot, ref in refs_to_fetch:
        year_for_fetch = year if slot == "cur" else (prior_year or year)
        v = fetch_value_from_db(conn, ref.source, ref.field, year_for_fetch, mapper=mapper)
        if v is None:
            continue
        key = (ref.source, ref.resolved_field or ref.field)
        target = cur_sources if slot == "cur" else prior_sources
        target[key] = v

    return mapper.compute(indicator, cur_sources, prior_sources=prior_sources)


def _row_value(row: Any) -> float | None:
    """从 sqlite3.Row 安全读取 value 字段。"""
    try:
        val = row["value"] if hasattr(row, "keys") else row[0]
    except (IndexError, KeyError):
        return None
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# 校验
# ---------------------------------------------------------------------------


def validate_mapping(
    mapper: FieldMapper,
    meta_dir: str | Path | None = None,
) -> dict[str, list[str]]:
    """校验 indicator_mappings 中所有显式配置的指标都存在；返回 warnings。"""
    table = load_indicators(meta_dir)
    warnings: dict[str, list[str]] = {"unknown_codes": [], "missing_refs": []}

    by_code: dict[str, Indicator] = {}
    for ind in table.values():
        if ind.code not in by_code:
            by_code[ind.code] = ind

    for code, cfg in mapper.indicator_mappings.items():
        if code not in by_code:
            warnings["unknown_codes"].append(code)
            continue
        ft = cfg.get("formula_type")
        if ft not in _VALID_FORMULAS:
            warnings["missing_refs"].append(f"{code}: unknown formula_type={ft}")
        if ft in (FORMULA_RATIO, FORMULA_SUBTRACTION):
            if ft == FORMULA_RATIO:
                if not cfg.get("numerator") or not cfg.get("denominator"):
                    warnings["missing_refs"].append(f"{code}: ratio 缺 numerator/denominator")
            if ft == FORMULA_SUBTRACTION:
                if not cfg.get("parts") or not cfg.get("denominator"):
                    warnings["missing_refs"].append(f"{code}: subtraction 缺 parts/denominator")
        if ft == FORMULA_YOY_CHANGE and not cfg.get("target_source"):
            warnings["missing_refs"].append(f"{code}: yoy_change 缺 target_source")

    return warnings


__all__ = [
    "FORMULA_RATIO",
    "FORMULA_COUNT",
    "FORMULA_WEIGHTED_SUM",
    "FORMULA_YOY_CHANGE",
    "FORMULA_SUBTRACTION",
    "FieldRef",
    "ResolvedMapping",
    "ComputeResult",
    "FieldMapper",
    "load_field_mapping",
    "field_mapping_path",
    "get_field_mapper",
    "compute_indicator_value",
    "fetch_value_from_db",
    "fetch_indicator_from_db",
    "validate_mapping",
]
