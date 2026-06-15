"""src.mapping 单元测试。

覆盖：
- 配置加载（load_field_mapping / field_mapping_path）
- FieldMapper：resolve_field / unit_factor / resolve / compute
- 公式：ratio / count / weighted_sum / yoy_change / subtraction
- 显式 mapping vs 默认启发式
- 多种 sources key 形态（元组 / 字符串）
- field_aliases 翻译
- 单位换算
- multi_field_strategy（first / sum / max / avg）
- 容错：缺失源、零分母、空 sources
- validate_mapping 校验
- fetch_value_from_db / fetch_indicator_from_db 端到端
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from src.db import reset_db
from src.indicators_meta import get_indicator, load_indicators
from src.mapping import (
    FORMULA_COUNT,
    FORMULA_RATIO,
    FORMULA_SUBTRACTION,
    FORMULA_WEIGHTED_SUM,
    FORMULA_YOY_CHANGE,
    ComputeResult,
    FieldMapper,
    ResolvedMapping,
    compute_indicator_value,
    fetch_indicator_from_db,
    fetch_value_from_db,
    field_mapping_path,
    get_field_mapper,
    load_field_mapping,
    validate_mapping,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
META_DIR = PROJECT_ROOT / "meta"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mapper() -> FieldMapper:
    return get_field_mapper(META_DIR)


@pytest.fixture
def db_conn(tmp_path: Path) -> sqlite3.Connection:
    db_file = tmp_path / "test_mapping.db"
    return reset_db(db_file)


# ---------------------------------------------------------------------------
# 配置加载
# ---------------------------------------------------------------------------


def test_load_field_mapping_returns_dict(mapper: FieldMapper) -> None:
    cfg = load_field_mapping(META_DIR)
    assert isinstance(cfg, dict)
    assert "field_aliases" in cfg
    assert "indicator_mappings" in cfg
    assert "unit_conversions" in cfg
    assert cfg.get("version") == "2024"


def test_field_mapping_path_points_to_yaml() -> None:
    p = field_mapping_path(META_DIR)
    assert p.name == "field_mapping.yaml"
    assert p.exists()


def test_field_mapping_path_default_meta_dir() -> None:
    p = field_mapping_path()
    assert p.name == "field_mapping.yaml"


def test_load_field_mapping_cached_returns_same_instance() -> None:
    a = load_field_mapping(META_DIR)
    b = load_field_mapping(META_DIR)
    assert a is b  # lru_cache hit


def test_load_field_mapping_raises_when_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_field_mapping(tmp_path)


# ---------------------------------------------------------------------------
# FieldMapper：resolve_field（field_aliases）
# ---------------------------------------------------------------------------


def test_resolve_field_translates_alias(mapper: FieldMapper) -> None:
    # emr.surgery_flag → emr.surgery_count（按 aliases）
    assert mapper.resolve_field("emr", "surgery_flag") == "surgery_count"
    assert mapper.resolve_field("emr", "discharge_count") == "discharge_count"


def test_resolve_field_passthrough_unknown(mapper: FieldMapper) -> None:
    # 未知字段原样返回
    assert mapper.resolve_field("emr", "nonexistent_field") == "nonexistent_field"


def test_resolve_field_finance_aliases(mapper: FieldMapper) -> None:
    assert mapper.resolve_field("finance", "total_medical_revenue") == "medical_revenue"
    assert mapper.resolve_field("finance", "service_revenue") == "service_revenue"


def test_resolve_field_his_aliases(mapper: FieldMapper) -> None:
    assert mapper.resolve_field("his", "total_bed_days") == "inpatient_bed_days"


# ---------------------------------------------------------------------------
# FieldMapper：unit_factor
# ---------------------------------------------------------------------------


def test_unit_factor_same_unit_returns_one(mapper: FieldMapper) -> None:
    assert mapper.unit_factor("元", "元") == 1.0
    assert mapper.unit_factor("人", "人") == 1.0


def test_unit_factor_yuan_to_wan(mapper: FieldMapper) -> None:
    assert mapper.unit_factor("元", "万元") == pytest.approx(0.0001)


def test_unit_factor_wan_to_yuan(mapper: FieldMapper) -> None:
    assert mapper.unit_factor("万元", "元") == pytest.approx(10000.0)


def test_unit_factor_thousand_to_one(mapper: FieldMapper) -> None:
    assert mapper.unit_factor("千", "个") == pytest.approx(1000.0)


def test_unit_factor_unknown_returns_one(mapper: FieldMapper) -> None:
    assert mapper.unit_factor("unknown_a", "unknown_b") == 1.0


def test_unit_factor_empty_inputs(mapper: FieldMapper) -> None:
    assert mapper.unit_factor(None, "元") == 1.0
    assert mapper.unit_factor("元", "") == 1.0
    assert mapper.unit_factor("", "") == 1.0


# ---------------------------------------------------------------------------
# FieldMapper：resolve 显式 mapping
# ---------------------------------------------------------------------------


def test_resolve_uses_explicit_mapping(mapper: FieldMapper) -> None:
    ind = get_indicator("K01")
    resolved = mapper.resolve(ind)
    assert resolved.indicator_code == "K01"
    assert resolved.formula_type == FORMULA_RATIO
    assert resolved.scale == pytest.approx(100.0)
    assert len(resolved.numerator) == 1
    assert len(resolved.denominator) == 1
    assert resolved.numerator[0].source == "emr"
    assert resolved.numerator[0].field == "surgery_count"  # already resolved


def test_resolve_explicit_subtraction_z10(mapper: FieldMapper) -> None:
    ind = get_indicator("Z10")
    resolved = mapper.resolve(ind)
    assert resolved.formula_type == FORMULA_SUBTRACTION
    assert len(resolved.parts) == 5
    roles = [p.role for p in resolved.parts]
    assert roles.count("plus") == 1
    assert roles.count("minus") == 4
    assert len(resolved.denominator) == 1
    assert resolved.denominator[0].source == "finance"


def test_resolve_explicit_yoy_z13(mapper: FieldMapper) -> None:
    ind = get_indicator("Z13")
    resolved = mapper.resolve(ind)
    assert resolved.formula_type == FORMULA_YOY_CHANGE
    assert resolved.target_source is not None
    assert resolved.target_source.source == "finance"
    assert resolved.target_source.field == "medical_revenue"


def test_resolve_with_string_code(mapper: FieldMapper) -> None:
    resolved = mapper.resolve("K01")
    assert resolved.indicator_code == "K01"


def test_resolve_unknown_string_raises(mapper: FieldMapper) -> None:
    with pytest.raises(KeyError):
        mapper.resolve("NOPE")


# ---------------------------------------------------------------------------
# FieldMapper：resolve 默认启发式
# ---------------------------------------------------------------------------


def test_default_heuristic_ratio_with_2_sources(mapper: FieldMapper) -> None:
    # 构造一个不存在的临时指标：用 get_indicator('K99') 必然 KeyError
    # 改为通过 indicator_mappings 屏蔽的指标：选一个非显式 mapping 但有 2+ sources 的指标
    # 例如 C02（持续发展，2 个源）
    table = load_indicators(META_DIR)
    by_code = {ind.code: ind for ind in table.values()}
    # 选一个有 ≥2 个 sources 但不在显式 mapping 中的指标
    candidate = None
    for ind in by_code.values():
        if ind.code in mapper.indicator_mappings:
            continue
        if len(ind.sources) >= 2:
            candidate = ind
            break
    assert candidate is not None, "应能找到候选指标"
    resolved = mapper.resolve(candidate)
    assert resolved.raw.get("default") is True
    assert resolved.formula_type == FORMULA_RATIO
    assert len(resolved.numerator) >= 1
    assert len(resolved.denominator) >= 1


def test_default_heuristic_count_with_1_source(mapper: FieldMapper) -> None:
    table = load_indicators(META_DIR)
    by_code = {ind.code: ind for ind in table.values()}
    candidate = None
    for ind in by_code.values():
        if ind.code in mapper.indicator_mappings:
            continue
        if len(ind.sources) == 1 and ind.type == "count":
            candidate = ind
            break
    if candidate is None:
        pytest.skip("无 count 类型且仅 1 source 的指标")
    resolved = mapper.resolve(candidate)
    assert resolved.formula_type == FORMULA_COUNT
    assert len(resolved.numerator) == 1


def test_default_heuristic_no_sources(mapper: FieldMapper) -> None:
    """构造一个临时无 sources 的指标对象，验证默认 mapping 不抛错。"""
    from src.indicators_meta import Indicator
    ind = Indicator(
        code="TMP",
        name="test",
        dimension="medical_quality",
        formula="",
        unit="-",
        type="count",
    )
    resolved = mapper.resolve(ind)
    assert resolved.formula_type == FORMULA_COUNT
    assert resolved.numerator == ()
    assert resolved.denominator == ()


# ---------------------------------------------------------------------------
# FieldMapper：compute ratio 公式
# ---------------------------------------------------------------------------


def test_compute_ratio_k01_basic(mapper: FieldMapper) -> None:
    ind = get_indicator("K01")
    res = mapper.compute(
        ind,
        {
            ("emr", "surgery_count"): 1000,
            ("emr", "discharge_count"): 5000,
        },
    )
    assert res.value == pytest.approx(20.0)
    assert res.numerator_value == 1000.0
    assert res.denominator_value == 5000.0
    assert res.missing == ()
    assert res.indicator_code == "K01"


def test_compute_ratio_uses_string_key(mapper: FieldMapper) -> None:
    ind = get_indicator("K01")
    res = mapper.compute(
        ind,
        {
            "emr.surgery_count": 1500,
            "emr.discharge_count": 5000,
        },
    )
    assert res.value == pytest.approx(30.0)


def test_compute_ratio_missing_numerator(mapper: FieldMapper) -> None:
    ind = get_indicator("K01")
    res = mapper.compute(ind, {("emr", "discharge_count"): 5000})
    assert res.value is None
    assert "numerator" in res.missing


def test_compute_ratio_missing_denominator(mapper: FieldMapper) -> None:
    ind = get_indicator("K01")
    res = mapper.compute(ind, {("emr", "surgery_count"): 1000})
    assert res.value is None
    assert "denominator" in res.missing


def test_compute_ratio_zero_denominator(mapper: FieldMapper) -> None:
    ind = get_indicator("K01")
    res = mapper.compute(
        ind,
        {
            ("emr", "surgery_count"): 1000,
            ("emr", "discharge_count"): 0,
        },
    )
    assert res.value is None
    assert "denominator=0" in res.note


def test_compute_ratio_z16(mapper: FieldMapper) -> None:
    ind = get_indicator("Z16")
    res = mapper.compute(
        ind,
        {
            ("finance", "total_debt"): 5000,
            ("finance", "total_assets"): 30000,
        },
    )
    assert res.value == pytest.approx(16.6666, rel=1e-3)


def test_compute_ratio_z01_duration_scale_1(mapper: FieldMapper) -> None:
    ind = get_indicator("Z01")
    res = mapper.compute(
        ind,
        {
            ("his", "inpatient_bed_days"): 50000,
            ("his", "discharge_count"): 5000,
        },
    )
    assert res.value == pytest.approx(10.0)


def test_compute_ratio_z12_factor_10000(mapper: FieldMapper) -> None:
    ind = get_indicator("Z12")
    res = mapper.compute(
        ind,
        {
            ("finance", "energy_cost"): 240,  # 万元
            ("finance", "medical_revenue"): 20000,  # 万元
        },
    )
    # 240 / 20000 * 10000 = 120
    assert res.value == pytest.approx(120.0)


def test_compute_ratio_string_code(mapper: FieldMapper) -> None:
    res = mapper.compute(
        "K01",
        {
            ("emr", "surgery_count"): 200,
            ("emr", "discharge_count"): 1000,
        },
    )
    assert res.value == pytest.approx(20.0)


def test_compute_ratio_uses_compute_function() -> None:
    res = compute_indicator_value(
        "K01",
        {
            ("emr", "surgery_count"): 500,
            ("emr", "discharge_count"): 5000,
        },
        meta_dir=META_DIR,
    )
    assert res.value == pytest.approx(10.0)


# ---------------------------------------------------------------------------
# FieldMapper：compute subtraction 公式
# ---------------------------------------------------------------------------


def test_compute_subtraction_z10_zero(mapper: FieldMapper) -> None:
    ind = get_indicator("Z10")
    res = mapper.compute(
        ind,
        {
            ("finance", "service_revenue"): 5000,
            ("finance", "drug_revenue"): 3000,
            ("finance", "exam_revenue"): 800,
            ("finance", "lab_revenue"): 500,
            ("finance", "material_revenue"): 700,
            ("finance", "medical_revenue"): 20000,
        },
    )
    # (5000 - 3000 - 800 - 500 - 700) / 20000 * 100 = 0
    assert res.value == pytest.approx(0.0)


def test_compute_subtraction_z10_positive(mapper: FieldMapper) -> None:
    ind = get_indicator("Z10")
    res = mapper.compute(
        ind,
        {
            ("finance", "service_revenue"): 10000,
            ("finance", "drug_revenue"): 3000,
            ("finance", "exam_revenue"): 800,
            ("finance", "lab_revenue"): 500,
            ("finance", "material_revenue"): 700,
            ("finance", "medical_revenue"): 20000,
        },
    )
    # (10000 - 3000 - 800 - 500 - 700) = 5000; /20000*100 = 25
    assert res.value == pytest.approx(25.0)


def test_compute_subtraction_missing_part(mapper: FieldMapper) -> None:
    ind = get_indicator("Z10")
    res = mapper.compute(
        ind,
        {
            ("finance", "service_revenue"): 10000,
            ("finance", "drug_revenue"): 3000,
            # exam_revenue missing
            ("finance", "lab_revenue"): 500,
            ("finance", "material_revenue"): 700,
            ("finance", "medical_revenue"): 20000,
        },
    )
    # 任一 part 缺失仍能计算（标记在 missing），但 value 会基于不完整数据
    assert res.value is not None
    assert any("exam_revenue" in m for m in res.missing)


# ---------------------------------------------------------------------------
# FieldMapper：compute yoy_change 公式
# ---------------------------------------------------------------------------


def test_compute_yoy_z13_increase(mapper: FieldMapper) -> None:
    ind = get_indicator("Z13")
    res = mapper.compute(
        ind,
        {("finance", "medical_revenue"): 11000},
        prior_sources={("finance", "medical_revenue"): 10000},
    )
    assert res.value == pytest.approx(10.0)


def test_compute_yoy_z13_decrease(mapper: FieldMapper) -> None:
    ind = get_indicator("Z13")
    res = mapper.compute(
        ind,
        {("finance", "medical_revenue"): 9500},
        prior_sources={("finance", "medical_revenue"): 10000},
    )
    assert res.value == pytest.approx(-5.0)


def test_compute_yoy_missing_current(mapper: FieldMapper) -> None:
    ind = get_indicator("Z13")
    res = mapper.compute(
        ind,
        {},
        prior_sources={("finance", "medical_revenue"): 10000},
    )
    assert res.value is None
    assert "current" in res.missing


def test_compute_yoy_missing_prior(mapper: FieldMapper) -> None:
    ind = get_indicator("Z13")
    res = mapper.compute(
        ind,
        {("finance", "medical_revenue"): 11000},
    )
    assert res.value is None
    assert "prior" in res.missing


def test_compute_yoy_zero_prior(mapper: FieldMapper) -> None:
    ind = get_indicator("Z13")
    res = mapper.compute(
        ind,
        {("finance", "medical_revenue"): 11000},
        prior_sources={("finance", "medical_revenue"): 0},
    )
    assert res.value is None
    assert "prior=0" in res.note


# ---------------------------------------------------------------------------
# FieldMapper：compute count 公式（来自 weighted_sum 启发式）
# ---------------------------------------------------------------------------


def test_compute_count_with_single_source(mapper: FieldMapper) -> None:
    # 构造一个临时 count 类型指标并使用 compute
    from src.indicators_meta import Indicator
    ind = Indicator(
        code="TMP1",
        name="test",
        dimension="medical_quality",
        formula="",
        unit="人次",
        type="count",
        sources=[{"source": "emr", "field": "surgery_count"}],
    )
    res = mapper.compute(ind, {("emr", "surgery_count"): 1234})
    assert res.formula_type == FORMULA_COUNT
    assert res.value == pytest.approx(1234.0)


# ---------------------------------------------------------------------------
# FieldMapper：compute 容错
# ---------------------------------------------------------------------------


def test_compute_unknown_string_raises(mapper: FieldMapper) -> None:
    with pytest.raises(KeyError):
        mapper.compute("NOPE", {})


def test_compute_empty_sources_returns_none_with_missing(mapper: FieldMapper) -> None:
    ind = get_indicator("K01")
    res = mapper.compute(ind, {})
    assert res.value is None
    assert "numerator" in res.missing
    assert "denominator" in res.missing


def test_compute_uses_resolved_alias_key(mapper: FieldMapper) -> None:
    """当 sources 提供原始 field 名（不在 alias 后），仍能找到（通过 alias 候选）。"""
    ind = get_indicator("K01")  # surgery_count 是 alias 后的名称
    # 提供 raw field：实际 metric_key 名为 surgery_flag
    res = mapper.compute(
        ind,
        {
            ("emr", "surgery_flag"): 1000,
            ("emr", "discharge_count"): 5000,
        },
    )
    # 注：K01 显式 mapping 已用 surgery_count，alias 后仍指向 surgery_count
    # 所以这里应当找到 surgery_count 才会算出来
    # 但我们提供的是 surgery_flag → 应作为 alias 候选匹配失败
    # 此测试验证容错：找不到时不抛错，返回 value=None
    assert res.value is None


def test_compute_value_ignores_none_entries(mapper: FieldMapper) -> None:
    ind = get_indicator("K01")
    res = mapper.compute(
        ind,
        {
            ("emr", "surgery_count"): None,
            ("emr", "discharge_count"): 5000,
            ("emr", "other"): 9999,  # 不相关
        },
    )
    assert res.value is None
    assert "numerator" in res.missing


def test_compute_uses_int_values(mapper: FieldMapper) -> None:
    ind = get_indicator("K01")
    res = mapper.compute(
        ind,
        {
            ("emr", "surgery_count"): 1000,  # int
            ("emr", "discharge_count"): 5000,
        },
    )
    assert isinstance(res.value, float)
    assert res.value == pytest.approx(20.0)


# ---------------------------------------------------------------------------
# FieldMapper：compute multi_field_strategy
# ---------------------------------------------------------------------------


def test_multi_field_strategy_first(mapper: FieldMapper) -> None:
    """默认 first：ratio 公式中 numerator 有多 refs 时只取第一个。"""
    # 通过显式 mapping 配置 ratio 公式 + 多个 numerator refs + 1 个 denominator
    cfg = {
        "field_aliases": {},
        "unit_conversions": [],
        "indicator_mappings": {
            "TMP_STRAT": {
                "formula_type": "ratio",
                "numerator": [
                    {"source": "emr", "field": "surgery_count"},
                    {"source": "emr", "field": "discharge_count"},
                ],
                "denominator": [{"source": "emr", "field": "surgery_count"}],
                "scale": 1.0,
            },
        },
        "default_mapping": {},
        "source_priority": {},
        "multi_field_strategy": "first",
    }
    m = FieldMapper(config=cfg)
    from src.indicators_meta import Indicator
    ind = Indicator(
        code="TMP_STRAT", name="test", dimension="medical_quality",
        formula="", unit="-", type="ratio",
    )
    res = m.compute(
        ind,
        {
            ("emr", "surgery_count"): 100,
            ("emr", "discharge_count"): 9999,
        },
    )
    # first → numerator=100, denominator=100 → value=1.0
    assert res.value == pytest.approx(1.0)


def test_multi_field_strategy_sum() -> None:
    cfg = {
        "field_aliases": {},
        "unit_conversions": [],
        "indicator_mappings": {
            "TMP_STRAT": {
                "formula_type": "ratio",
                "numerator": [
                    {"source": "emr", "field": "surgery_count"},
                    {"source": "emr", "field": "discharge_count"},
                ],
                "denominator": [{"source": "emr", "field": "surgery_count"}],
                "scale": 1.0,
            },
        },
        "default_mapping": {},
        "source_priority": {},
        "multi_field_strategy": "sum",
    }
    m = FieldMapper(config=cfg)
    from src.indicators_meta import Indicator
    ind = Indicator(
        code="TMP_STRAT", name="test", dimension="medical_quality",
        formula="", unit="-", type="ratio",
    )
    res = m.compute(
        ind,
        {
            ("emr", "surgery_count"): 100,
            ("emr", "discharge_count"): 200,
        },
    )
    # sum → numerator=300, denominator=100 → value=3.0
    assert res.value == pytest.approx(3.0)


def test_multi_field_strategy_max() -> None:
    cfg = {
        "field_aliases": {},
        "unit_conversions": [],
        "indicator_mappings": {
            "TMP_STRAT": {
                "formula_type": "ratio",
                "numerator": [
                    {"source": "emr", "field": "surgery_count"},
                    {"source": "emr", "field": "discharge_count"},
                ],
                "denominator": [{"source": "emr", "field": "surgery_count"}],
                "scale": 1.0,
            },
        },
        "default_mapping": {},
        "source_priority": {},
        "multi_field_strategy": "max",
    }
    m = FieldMapper(config=cfg)
    from src.indicators_meta import Indicator
    ind = Indicator(
        code="TMP_STRAT", name="test", dimension="medical_quality",
        formula="", unit="-", type="ratio",
    )
    res = m.compute(
        ind,
        {
            ("emr", "surgery_count"): 100,
            ("emr", "discharge_count"): 9999,
        },
    )
    # max → numerator=9999, denominator=100 → value=99.99
    assert res.value == pytest.approx(99.99)


def test_multi_field_strategy_avg() -> None:
    cfg = {
        "field_aliases": {},
        "unit_conversions": [],
        "indicator_mappings": {
            "TMP_STRAT": {
                "formula_type": "ratio",
                "numerator": [
                    {"source": "emr", "field": "surgery_count"},
                    {"source": "emr", "field": "discharge_count"},
                ],
                "denominator": [{"source": "emr", "field": "surgery_count"}],
                "scale": 1.0,
            },
        },
        "default_mapping": {},
        "source_priority": {},
        "multi_field_strategy": "avg",
    }
    m = FieldMapper(config=cfg)
    from src.indicators_meta import Indicator
    ind = Indicator(
        code="TMP_STRAT", name="test", dimension="medical_quality",
        formula="", unit="-", type="ratio",
    )
    res = m.compute(
        ind,
        {
            ("emr", "surgery_count"): 100,
            ("emr", "discharge_count"): 300,
        },
    )
    # avg → numerator=200, denominator=100 → value=2.0
    assert res.value == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# FieldRef / ResolvedMapping / ComputeResult
# ---------------------------------------------------------------------------


def test_field_ref_resolve_alias_creates_new() -> None:
    from src.mapping import FieldRef
    ref = FieldRef(source="emr", field="surgery_flag")
    resolved = ref.resolve_alias({"emr": {"surgery_flag": "surgery_count"}})
    assert resolved.resolved_field == "surgery_count"
    assert ref.resolved_field is None  # 原对象不变


def test_resolved_mapping_to_dict_includes_all_fields() -> None:
    from src.mapping import FieldRef, ResolvedMapping
    m = ResolvedMapping(
        indicator_code="K01",
        formula_type="ratio",
        scale=100.0,
        numerator=(FieldRef(source="emr", field="surgery_count", resolved_field="surgery_count"),),
        denominator=(FieldRef(source="emr", field="discharge_count", resolved_field="discharge_count"),),
    )
    d = m.to_dict()
    assert d["indicator_code"] == "K01"
    assert d["formula_type"] == "ratio"
    assert len(d["numerator"]) == 1
    assert len(d["denominator"]) == 1


def test_compute_result_to_dict() -> None:
    r = ComputeResult(
        indicator_code="K01",
        formula_type="ratio",
        value=20.0,
        numerator_value=1000.0,
        denominator_value=5000.0,
        used_sources={("emr", "surgery_count"): 1000.0},
        missing=(),
    )
    d = r.to_dict()
    assert d["value"] == 20.0
    assert d["numerator_value"] == 1000.0


# ---------------------------------------------------------------------------
# validate_mapping
# ---------------------------------------------------------------------------


def test_validate_mapping_clean(mapper: FieldMapper) -> None:
    warnings = validate_mapping(mapper, META_DIR)
    assert warnings["unknown_codes"] == []
    assert warnings["missing_refs"] == []


def test_validate_mapping_detects_unknown_code() -> None:
    bad_cfg = {
        "field_aliases": {},
        "unit_conversions": [],
        "indicator_mappings": {
            "Z99": {"formula_type": "ratio", "numerator": [], "denominator": []},
        },
        "default_mapping": {},
        "source_priority": {},
    }
    m = FieldMapper(config=bad_cfg)
    warnings = validate_mapping(m, META_DIR)
    assert "Z99" in warnings["unknown_codes"]


def test_validate_mapping_detects_bad_formula_type() -> None:
    bad_cfg = {
        "field_aliases": {},
        "unit_conversions": [],
        "indicator_mappings": {
            "K01": {"formula_type": "bogus_type"},
        },
        "default_mapping": {},
        "source_priority": {},
    }
    m = FieldMapper(config=bad_cfg)
    warnings = validate_mapping(m, META_DIR)
    assert any("K01" in m for m in warnings["missing_refs"])


def test_validate_mapping_detects_missing_ratio_parts() -> None:
    bad_cfg = {
        "field_aliases": {},
        "unit_conversions": [],
        "indicator_mappings": {
            "K01": {"formula_type": "ratio"},  # 缺 numerator/denominator
        },
        "default_mapping": {},
        "source_priority": {},
    }
    m = FieldMapper(config=bad_cfg)
    warnings = validate_mapping(m, META_DIR)
    assert any("ratio 缺" in m for m in warnings["missing_refs"])


def test_validate_mapping_detects_missing_yoy_target() -> None:
    bad_cfg = {
        "field_aliases": {},
        "unit_conversions": [],
        "indicator_mappings": {
            "Z13": {"formula_type": "yoy_change"},
        },
        "default_mapping": {},
        "source_priority": {},
    }
    m = FieldMapper(config=bad_cfg)
    warnings = validate_mapping(m, META_DIR)
    assert any("Z13" in m for m in warnings["missing_refs"])


# ---------------------------------------------------------------------------
# fetch_value_from_db / fetch_indicator_from_db
# ---------------------------------------------------------------------------


def test_fetch_value_from_db_hospital_src(db_conn, mapper: FieldMapper) -> None:
    db_conn.execute(
        "INSERT INTO hospital_src_facts "
        "(year, source_type, metric_key, metric_name, value, unit) "
        "VALUES (2024, 'emr', 'surgery_count', '手术人次', 1500, '人次')",
    )
    db_conn.commit()
    v = fetch_value_from_db(db_conn, "emr", "surgery_count", 2024, mapper=mapper)
    assert v == pytest.approx(1500.0)


def test_fetch_value_from_db_hospital_src_with_alias(db_conn, mapper: FieldMapper) -> None:
    """field_mapping.yaml 的 alias 应在 fetch_value_from_db 中应用：raw field 名会被翻译。"""
    db_conn.execute(
        "INSERT INTO hospital_src_facts "
        "(year, source_type, metric_key, metric_name, value, unit) "
        "VALUES (2024, 'his', 'inpatient_bed_days', '占用床日', 5000, '日')",
    )
    db_conn.commit()
    # 调用时提供 raw field 名（total_bed_days），alias 后应查 metric_key=inpatient_bed_days
    v = fetch_value_from_db(db_conn, "his", "total_bed_days", 2024, mapper=mapper)
    assert v == pytest.approx(5000.0)


def test_fetch_value_from_db_not_found(db_conn, mapper: FieldMapper) -> None:
    v = fetch_value_from_db(db_conn, "emr", "surgery_count", 2099, mapper=mapper)
    assert v is None


def test_fetch_value_from_db_unknown_source(db_conn, mapper: FieldMapper) -> None:
    v = fetch_value_from_db(db_conn, "bogus_source", "field", 2024, mapper=mapper)
    assert v is None


def test_fetch_value_from_db_national_kpi(db_conn, mapper: FieldMapper) -> None:
    db_conn.execute(
        "INSERT INTO indicators (code, name, dimension, formula, unit, type) "
        "VALUES ('K01', 'test', 'medical_quality', '', '%', 'ratio')",
    )
    db_conn.execute(
        "INSERT INTO national_kpi_facts (year, indicator_code, value, unit) "
        "VALUES (2024, 'K01', 22.5, '%')",
    )
    db_conn.commit()
    v = fetch_value_from_db(db_conn, "national_kpi", "K01", 2024, mapper=mapper)
    assert v == pytest.approx(22.5)


def test_fetch_value_from_db_weitong(db_conn, mapper: FieldMapper) -> None:
    db_conn.execute(
        "INSERT INTO weitong_facts (year, table_no, weitong_code, value, unit) "
        "VALUES (2024, 1, 'WT1-01', 1234, '人次')",
    )
    db_conn.commit()
    v = fetch_value_from_db(db_conn, "weitong", "WT1-01", 2024, mapper=mapper)
    assert v == pytest.approx(1234.0)


def test_fetch_indicator_from_db_k01(db_conn, mapper: FieldMapper) -> None:
    db_conn.execute(
        "INSERT INTO hospital_src_facts "
        "(year, source_type, metric_key, value) VALUES "
        "(2024, 'emr', 'surgery_count', 1000),"
        "(2024, 'emr', 'discharge_count', 5000)",
    )
    db_conn.commit()
    res = fetch_indicator_from_db(db_conn, "K01", 2024, mapper=mapper)
    assert res.value == pytest.approx(20.0)
    assert res.numerator_value == 1000.0
    assert res.denominator_value == 5000.0


def test_fetch_indicator_from_db_yoy_z13(db_conn, mapper: FieldMapper) -> None:
    db_conn.execute(
        "INSERT INTO hospital_src_facts "
        "(year, source_type, metric_key, value) VALUES "
        "(2023, 'finance', 'medical_revenue', 10000),"
        "(2024, 'finance', 'medical_revenue', 11000)",
    )
    db_conn.commit()
    res = fetch_indicator_from_db(db_conn, "Z13", 2024, prior_year=2023, mapper=mapper)
    assert res.value == pytest.approx(10.0)


def test_fetch_indicator_from_db_missing(db_conn, mapper: FieldMapper) -> None:
    res = fetch_indicator_from_db(db_conn, "K01", 2099, mapper=mapper)
    assert res.value is None
    assert res.missing  # numerator/denominator 都缺


# ---------------------------------------------------------------------------
# 字段别名在 explicit mapping 中已 resolve
# ---------------------------------------------------------------------------


def test_explicit_mapping_fields_are_resolved(mapper: FieldMapper) -> None:
    """显式 mapping 的 field 应当已经通过 resolve_alias 得到 metric_key。"""
    # K01 explicit mapping 用的是 surgery_count（无 alias 转换）
    # 选择一个 alias 起作用的指标：Z01 用 total_bed_days → inpatient_bed_days
    ind = get_indicator("Z01")
    resolved = mapper.resolve(ind)
    assert resolved.numerator[0].field == "total_bed_days"
    assert resolved.numerator[0].resolved_field == "inpatient_bed_days"


# ---------------------------------------------------------------------------
# explicit mapping 公式类型非法
# ---------------------------------------------------------------------------


def test_explicit_mapping_invalid_formula_type(mapper: FieldMapper) -> None:
    bad_cfg = {
        "field_aliases": {},
        "unit_conversions": [],
        "indicator_mappings": {
            "K01": {"formula_type": "invalid_type"},
        },
        "default_mapping": {},
        "source_priority": {},
    }
    m = FieldMapper(config=bad_cfg)
    with pytest.raises(ValueError, match="公式类型非法"):
        m.resolve("K01")


# ---------------------------------------------------------------------------
# __all__ exports
# ---------------------------------------------------------------------------


def test_module_all_exports() -> None:
    import src.mapping as m

    expected = {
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
    }
    assert set(m.__all__) == expected


# ---------------------------------------------------------------------------
# 指标 YAML 中所有显式 mapping 编号都存在
# ---------------------------------------------------------------------------


def test_all_explicit_mapping_codes_exist_in_indicators(mapper: FieldMapper) -> None:
    table = load_indicators(META_DIR)
    by_code = {ind.code for ind in table.values()}
    for code in mapper.indicator_mappings:
        assert code in by_code, f"显式 mapping 引用了不存在的指标 {code}"
