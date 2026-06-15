"""tests/test_indicators_meta.py — 国考 55 项指标元数据加载与查询测试。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# 确保 src/ 可导入
ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import indicators_meta as im  # noqa: E402


META_DIR = ROOT / "meta"


# ---------- 加载 ----------

def test_meta_dir_exists():
    assert (META_DIR / "kpi_indicators.yaml").exists()
    assert (META_DIR / "indicator_schema.json").exists()


def test_load_indicators_returns_dict():
    table = im.load_indicators(META_DIR)
    assert isinstance(table, dict)
    assert len(table) > 0


def test_total_count_is_55():
    """55 项指标去重后总数应为 55。"""
    assert im.indicator_count(META_DIR) == 55


def test_all_codes_match_pattern():
    table = im.load_indicators(META_DIR)
    import re
    seen_codes = set()
    for ind in table.values():
        if ind.code in seen_codes:
            continue
        seen_codes.add(ind.code)
        assert re.match(r"^[A-Z]\d{2}$", ind.code), f"非法编号：{ind.code}"


def test_codes_unique():
    """load_indicators 返回的 dict 同时按 code 与 name 索引，需要确保每个 code 唯一。"""
    table = im.load_indicators(META_DIR)
    # dict 中同一 Indicator 对象可能按 code 与 name 双键索引，
    # 先按 id 去重，再检查 code 唯一性
    unique_inds = list({id(ind): ind for ind in table.values()}.values())
    codes = [ind.code for ind in unique_inds]
    assert len(codes) == 55, f"指标去重后总数不对：{len(codes)}"
    assert len(set(codes)) == 55, f"编号重复：{[c for c in codes if codes.count(c) > 1]}"


# ---------- 查询 ----------

def test_get_indicator_by_code():
    ind = im.get_indicator("K01", META_DIR)
    assert ind.code == "K01"
    assert ind.name == "出院患者手术占比"
    assert ind.dimension == "medical_quality"
    assert ind.unit == "%"


def test_get_indicator_by_name():
    ind = im.get_indicator("出院患者手术占比", META_DIR)
    assert ind.code == "K01"


def test_get_indicator_not_found_raises():
    with pytest.raises(KeyError):
        im.get_indicator("NOT_EXIST", META_DIR)


def test_list_by_dimension_medical_quality():
    items = im.list_by_dimension("medical_quality", META_DIR)
    assert len(items) == 28
    assert all(i.dimension == "medical_quality" for i in items)
    codes = [i.code for i in items]
    assert "K01" in codes
    assert "K28" in codes


def test_list_by_dimension_operational_efficiency():
    items = im.list_by_dimension("operational_efficiency", META_DIR)
    assert len(items) == 19


def test_list_by_dimension_sustainable_development():
    items = im.list_by_dimension("sustainable_development", META_DIR)
    assert len(items) == 4
    assert items[0].code == "C01"


def test_list_by_dimension_satisfaction():
    items = im.list_by_dimension("satisfaction", META_DIR)
    assert len(items) == 4
    assert items[0].code == "M01"


def test_list_dimensions_order():
    dims = im.list_dimensions(META_DIR)
    assert dims == [
        "medical_quality",
        "operational_efficiency",
        "sustainable_development",
        "satisfaction",
    ]


def test_total_distribution_sums_to_55():
    dims = im.list_dimensions(META_DIR)
    total = sum(len(im.list_by_dimension(d, META_DIR)) for d in dims)
    assert total == 55


# ---------- 搜索 ----------

def test_search_by_keyword_in_name():
    items = im.search("手术", META_DIR)
    assert len(items) > 0
    assert any("手术" in i.name for i in items)


def test_search_by_code_prefix():
    items = im.search("Z01", META_DIR)
    assert any(i.code == "Z01" for i in items)


def test_search_empty_returns_empty():
    assert im.search("", META_DIR) == []


def test_search_no_match_returns_empty():
    assert im.search("ZZZZ_NOTHING", META_DIR) == []


# ---------- 阈值与方向 ----------

def test_indicator_out_of_range_lower_better():
    ind = im.get_indicator("K04", META_DIR)  # 手术患者并发症发生率，方向 lower_better
    assert ind.direction == "lower_better"
    assert ind.upper_threshold is not None
    # 9% 超出上限 8
    assert ind.is_out_of_range(9.0) is True
    # 5% 在范围内
    assert ind.is_out_of_range(5.0) is False


def test_indicator_out_of_range_higher_better():
    ind = im.get_indicator("K01", META_DIR)  # 出院患者手术占比，higher_better
    assert ind.direction == "higher_better"
    assert ind.is_out_of_range(10.0) is True  # 低于下限 20
    assert ind.is_out_of_range(30.0) is False
    assert ind.is_out_of_range(90.0) is False  # 上限不约束 higher_better


def test_indicator_target_direction():
    ind = im.get_indicator("Z08", META_DIR)  # 医护比，target
    assert ind.direction == "target"
    target = ind.target_threshold
    assert target is not None
    # 严重偏离应越界
    assert ind.is_out_of_range(target * 5) is True
    # 接近目标不越界
    assert ind.is_out_of_range(target) is False


def test_deviation_from_target():
    ind = im.get_indicator("Z08", META_DIR)
    dev = ind.deviation_from_target(2.0)
    assert dev is not None


def test_dimension_cn():
    ind = im.get_indicator("K01", META_DIR)
    assert ind.dimension_cn == "医疗质量"


def test_primary_source_field():
    ind = im.get_indicator("K01", META_DIR)
    assert ind.primary_source == "emr"


# ---------- Schema ----------

def test_schema_loadable():
    schema = im.load_schema(META_DIR)
    assert schema.get("title")
    assert "properties" in schema


def test_validate_all_indicators_against_schema():
    table = im.load_indicators(META_DIR)
    seen = set()
    for ind in table.values():
        if ind.code in seen:
            continue
        seen.add(ind.code)
        assert im.validate_against_schema(ind, META_DIR) is True, (
            f"指标 {ind.code} 校验失败"
        )


def test_indicator_to_dict_roundtrip():
    ind = im.get_indicator("K01", META_DIR)
    d = ind.to_dict()
    assert d["code"] == "K01"
    assert d["name"] == "出院患者手术占比"


# ---------- 数据完整性 ----------

def test_all_indicators_have_responsible_dept():
    table = im.load_indicators(META_DIR)
    seen = set()
    for ind in table.values():
        if ind.code in seen:
            continue
        seen.add(ind.code)
        assert ind.responsible_dept, f"指标 {ind.code} 缺责任科室"


def test_all_indicators_have_formula():
    table = im.load_indicators(META_DIR)
    seen = set()
    for ind in table.values():
        if ind.code in seen:
            continue
        seen.add(ind.code)
        assert ind.formula, f"指标 {ind.code} 缺计算公式"


def test_all_indicators_have_thresholds():
    table = im.load_indicators(META_DIR)
    seen = set()
    for ind in table.values():
        if ind.code in seen:
            continue
        seen.add(ind.code)
        assert ind.thresholds, f"指标 {ind.code} 缺阈值"
        # 至少有 min 或 max 或 target 之一
        assert any(k in ind.thresholds for k in ("min", "max", "target"))


def test_k01_has_critical_tag():
    """重点指标 K01 出院患者手术占比 应带 [重点, 排名] 标签。"""
    ind = im.get_indicator("K01", META_DIR)
    assert "重点" in ind.tags