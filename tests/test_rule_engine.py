"""tests/test_rule_engine.py — 通用规则引擎测试。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# 确保 src/ 可导入
ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import rule_engine as re  # noqa: E402


META_DIR = ROOT / "meta"
RULES_PATH = META_DIR / "rules.yaml"


# =============================================================================
# 常量与数据类
# =============================================================================


def test_constants_present():
    assert re.RULE_INTRA_TABLE == "intra_table"
    assert re.RULE_CROSS_TABLE == "cross_table"
    assert re.RULE_THRESHOLD == "threshold"
    assert re.RULE_INTRA_TABLE in re.VALID_RULE_TYPES
    assert re.RULE_CROSS_TABLE in re.VALID_RULE_TYPES
    assert re.RULE_THRESHOLD in re.VALID_RULE_TYPES
    assert len(re.VALID_RULE_TYPES) == 3


def test_severity_constants():
    for s in (
        re.SEVERITY_INFO,
        re.SEVERITY_WARN,
        re.SEVERITY_ERROR,
        re.SEVERITY_CRITICAL,
    ):
        assert s in re.VALID_SEVERITIES
    assert re.SEVERITY_ORDER[re.SEVERITY_INFO] < re.SEVERITY_ORDER[re.SEVERITY_WARN]
    assert re.SEVERITY_ORDER[re.SEVERITY_WARN] < re.SEVERITY_ORDER[re.SEVERITY_ERROR]
    assert re.SEVERITY_ORDER[re.SEVERITY_ERROR] < re.SEVERITY_ORDER[re.SEVERITY_CRITICAL]


def test_operator_constants():
    for op in (
        re.OPERATOR_EQ,
        re.OPERATOR_NE,
        re.OPERATOR_LT,
        re.OPERATOR_LE,
        re.OPERATOR_GT,
        re.OPERATOR_GE,
    ):
        assert op in re.VALID_OPERATORS


def test_threshold_direction_constants():
    for d in (
        re.THRESHOLD_IN_RANGE,
        re.THRESHOLD_OUT_OF_RANGE,
        re.THRESHOLD_HIT_TARGET,
        re.THRESHOLD_HIGHER_BETTER,
        re.THRESHOLD_LOWER_BETTER,
    ):
        assert d in re.VALID_THRESHOLD_DIRECTIONS


def test_rule_dataclass():
    r = re.Rule(id="R1", name="测试", rule_type=re.RULE_INTRA_TABLE)
    assert r.id == "R1"
    assert r.severity == re.SEVERITY_WARN
    assert r.enabled is True
    assert r.tags == ()
    assert r.tolerance == 0.0
    d = r.to_dict()
    assert d["id"] == "R1"
    assert d["name"] == "测试"
    assert d["rule_type"] == "intra_table"
    # 不可变
    with pytest.raises(Exception):
        r.id = "R2"  # frozen dataclass


def test_violation_dataclass():
    v = re.Violation(
        rule_id="R1",
        rule_name="测试",
        rule_type=re.RULE_INTRA_TABLE,
        severity=re.SEVERITY_WARN,
        target_indicator="K01",
        year=2024,
        left_value=10.0,
        right_value=8.0,
        diff=2.0,
        abs_diff=2.0,
        message="违规",
        description="",
        timestamp="2024-01-01T00:00:00Z",
    )
    d = v.to_dict()
    assert d["rule_id"] == "R1"
    assert d["year"] == 2024
    assert d["diff"] == 2.0
    assert d["abs_diff"] == 2.0


def test_violation_with_evidence():
    v = re.Violation(
        rule_id="R1",
        rule_name="x",
        rule_type="threshold",
        severity="warn",
        target_indicator="",
        year=None,
        left_value=1.0,
        right_value=None,
        diff=None,
        abs_diff=None,
        message="m",
        description="",
        timestamp="t",
        evidence=(("source", "emr"), ("value", 1.0)),
    )
    d = v.to_dict()
    assert d["evidence"] == {"source": "emr", "value": 1.0}


# =============================================================================
# YAML 加载
# =============================================================================


def test_rules_yaml_exists():
    assert RULES_PATH.exists()


def test_load_rules_returns_list():
    rules = re.load_rules(RULES_PATH)
    assert isinstance(rules, list)
    assert len(rules) > 0


def test_load_rules_unique_ids():
    rules = re.load_rules(RULES_PATH)
    ids = [r.id for r in rules]
    assert len(ids) == len(set(ids)), f"重复 id：{ids}"


def test_load_rules_contain_three_types():
    rules = re.load_rules(RULES_PATH)
    types = {r.rule_type for r in rules}
    assert re.RULE_INTRA_TABLE in types
    assert re.RULE_CROSS_TABLE in types
    assert re.RULE_THRESHOLD in types


def test_load_rules_default_path():
    rules = re.load_rules()
    assert isinstance(rules, list)
    assert len(rules) > 0


def test_load_rules_file_not_found():
    with pytest.raises(FileNotFoundError):
        re.load_rules("/nonexistent/path/rules.yaml")


def test_load_rules_cached():
    a = re.load_rules(RULES_PATH)
    b = re.load_rules(RULES_PATH)
    # lru_cache 应返回同一组对象
    assert a[0] is b[0]


def test_get_engine_from_yaml():
    eng = re.get_engine_from_yaml(RULES_PATH)
    assert isinstance(eng, re.RuleEngine)
    assert len(eng) > 0


def test_get_engine_from_yaml_default_path():
    eng = re.get_engine_from_yaml()
    assert len(eng) > 0


# =============================================================================
# 规则管理
# =============================================================================


def _sample_intra_rule(**overrides) -> re.Rule:
    defaults = dict(
        id="TMP-001",
        name="临时同表规则",
        rule_type=re.RULE_INTRA_TABLE,
        severity=re.SEVERITY_WARN,
        left_source="emr",
        left_field="a",
        right_source="emr",
        right_field="b",
        operator=re.OPERATOR_GE,
        tolerance=0.0,
    )
    defaults.update(overrides)
    return re.Rule(**defaults)


def _sample_cross_rule(**overrides) -> re.Rule:
    defaults = dict(
        id="TMP-002",
        name="临时跨表规则",
        rule_type=re.RULE_CROSS_TABLE,
        severity=re.SEVERITY_ERROR,
        left_source="national_kpi",
        left_field="K01",
        right_source="weitong",
        right_field="WT1-01",
        operator=re.OPERATOR_EQ,
        tolerance=0.0,
    )
    defaults.update(overrides)
    return re.Rule(**defaults)


def _sample_threshold_rule(**overrides) -> re.Rule:
    defaults = dict(
        id="TMP-003",
        name="临时阈值规则",
        rule_type=re.RULE_THRESHOLD,
        severity=re.SEVERITY_WARN,
        source="national_kpi",
        field="Z16",
        threshold_min=0.0,
        threshold_max=70.0,
        direction=re.THRESHOLD_IN_RANGE,
    )
    defaults.update(overrides)
    return re.Rule(**defaults)


def test_engine_init_empty():
    eng = re.RuleEngine()
    assert len(eng) == 0


def test_engine_init_with_rules():
    eng = re.RuleEngine([_sample_intra_rule(), _sample_cross_rule()])
    assert len(eng) == 2


def test_add_rule_ok():
    eng = re.RuleEngine()
    eng.add_rule(_sample_intra_rule())
    assert len(eng) == 1
    assert eng.get_rule("TMP-001") is not None


def test_add_rule_duplicate_id_raises():
    eng = re.RuleEngine()
    eng.add_rule(_sample_intra_rule())
    with pytest.raises(ValueError, match="重复"):
        eng.add_rule(_sample_intra_rule())


def test_add_rule_empty_id_raises():
    eng = re.RuleEngine()
    bad = re.Rule(id="", name="x", rule_type=re.RULE_INTRA_TABLE)
    with pytest.raises(ValueError, match="id"):
        eng.add_rule(bad)


def test_add_rule_invalid_type_raises():
    eng = re.RuleEngine()
    bad = re.Rule(id="X1", name="x", rule_type="unknown_type")
    with pytest.raises(ValueError, match="rule_type"):
        eng.add_rule(bad)


def test_add_rule_invalid_severity_raises():
    eng = re.RuleEngine()
    bad = re.Rule(id="X1", name="x", rule_type=re.RULE_INTRA_TABLE, severity="fatal")
    with pytest.raises(ValueError, match="severity"):
        eng.add_rule(bad)


def test_add_rule_wrong_type_raises():
    eng = re.RuleEngine()
    with pytest.raises(TypeError):
        eng.add_rule({"id": "X", "name": "y", "rule_type": "intra_table"})  # type: ignore[arg-type]


def test_get_rule_not_found():
    eng = re.RuleEngine()
    assert eng.get_rule("NOPE") is None


def test_remove_rule():
    eng = re.RuleEngine()
    eng.add_rule(_sample_intra_rule())
    assert eng.remove_rule("TMP-001") is True
    assert len(eng) == 0
    assert eng.remove_rule("TMP-001") is False


def test_clear():
    eng = re.RuleEngine()
    eng.add_rule(_sample_intra_rule())
    eng.clear()
    assert len(eng) == 0


def test_iter_and_rules_property():
    eng = re.RuleEngine()
    eng.add_rule(_sample_intra_rule())
    eng.add_rule(_sample_cross_rule())
    rules = eng.rules
    assert isinstance(rules, list)
    assert len(rules) == 2
    # rules 应返回拷贝
    rules.clear()
    assert len(eng) == 2
    # __iter__
    assert sum(1 for _ in eng) == 2


def test_filter_rules_by_type():
    eng = re.RuleEngine(
        [
            _sample_intra_rule(),
            _sample_cross_rule(),
            _sample_threshold_rule(),
        ]
    )
    assert len(eng.filter_rules(rule_type=re.RULE_INTRA_TABLE)) == 1
    assert len(eng.filter_rules(rule_type=re.RULE_CROSS_TABLE)) == 1
    assert len(eng.filter_rules(rule_type=re.RULE_THRESHOLD)) == 1


def test_filter_rules_by_target_indicator():
    eng = re.RuleEngine(
        [
            _sample_intra_rule(target_indicator="K01"),
            _sample_cross_rule(target_indicator="K01"),
            _sample_threshold_rule(target_indicator="Z16"),
        ]
    )
    assert len(eng.filter_rules(target_indicator="K01")) == 2
    assert len(eng.filter_rules(target_indicator="Z16")) == 1
    assert len(eng.filter_rules(target_indicator="M01")) == 0


def test_filter_rules_disabled_excluded():
    eng = re.RuleEngine()
    eng.add_rule(_sample_intra_rule())
    eng.add_rule(_sample_intra_rule(id="TMP-002", enabled=False))
    assert len(eng.filter_rules(enabled_only=True)) == 1
    assert len(eng.filter_rules(enabled_only=False)) == 2


def test_filter_rules_by_tag():
    eng = re.RuleEngine(
        [
            _sample_intra_rule(tags=("医疗质量", "病案首页")),
            _sample_cross_rule(tags=("跨表", "卫统")),
        ]
    )
    assert len(eng.filter_rules(tag="医疗质量")) == 1
    assert len(eng.filter_rules(tag="跨表")) == 1
    assert len(eng.filter_rules(tag="不存在")) == 0


def test_load_from_yaml():
    eng = re.RuleEngine()
    n = eng.load_from_yaml(RULES_PATH)
    assert n > 0
    assert len(eng) == n


def test_load_from_dicts():
    eng = re.RuleEngine()
    dicts = [
        _sample_intra_rule().to_dict(),
        _sample_cross_rule().to_dict(),
        _sample_threshold_rule().to_dict(),
    ]
    n = eng.load_from_dicts(dicts)
    assert n == 3


# =============================================================================
# 同表规则评估
# =============================================================================


def test_intra_table_satisfied():
    eng = re.RuleEngine()
    eng.add_rule(_sample_intra_rule(operator=re.OPERATOR_GE))
    data = {"emr": {"a": 10, "b": 5}}
    assert eng.run(data, year=2024) == []


def test_intra_table_violated():
    eng = re.RuleEngine()
    eng.add_rule(_sample_intra_rule(operator=re.OPERATOR_GE))
    data = {"emr": {"a": 3, "b": 5}}
    v = eng.run(data, year=2024)
    assert len(v) == 1
    assert v[0].rule_id == "TMP-001"
    assert v[0].left_value == 3
    assert v[0].right_value == 5
    assert v[0].diff == -2
    assert v[0].abs_diff == 2
    assert v[0].year == 2024
    assert v[0].severity == re.SEVERITY_WARN
    assert "违规" in v[0].message


def test_intra_table_with_tolerance_eq():
    """tolerance 用于 ==/!=/<=/>= 的容差放宽。"""
    eng = re.RuleEngine()
    eng.add_rule(_sample_intra_rule(operator=re.OPERATOR_EQ, tolerance=0.5))
    # 差 0.3 < tol=0.5 → 满足，无违规
    assert eng.run({"emr": {"a": 10.3, "b": 10.0}}, year=2024) == []
    # 差 0.8 > tol=0.5 → 违规
    v = eng.run({"emr": {"a": 10.8, "b": 10.0}}, year=2024)
    assert len(v) == 1


def test_intra_table_with_tolerance_le():
    eng = re.RuleEngine()
    eng.add_rule(_sample_intra_rule(operator=re.OPERATOR_LE, tolerance=0.5))
    # a=10.0, b=10.0, 差=0 ≤ tol=0.5 → 满足
    assert eng.run({"emr": {"a": 10.0, "b": 10.0}}, year=2024) == []
    # a=10.6, b=10.0, 差=0.6 > tol → 违规
    assert len(eng.run({"emr": {"a": 10.6, "b": 10.0}}, year=2024)) == 1


def test_intra_table_missing_data_no_violation():
    """缺数时同表规则不报违规。"""
    eng = re.RuleEngine()
    eng.add_rule(_sample_intra_rule(operator=re.OPERATOR_GE))
    # 完全缺数
    assert eng.run({}, year=2024) == []
    # source 存在但 field 不存在
    assert eng.run({"emr": {}}, year=2024) == []
    # value 为 None
    assert eng.run({"emr": {"a": None, "b": 5}}, year=2024) == []
    # 只有左侧
    assert eng.run({"emr": {"a": 10}}, year=2024) == []


def test_intra_table_non_numeric_treated_as_missing():
    eng = re.RuleEngine()
    eng.add_rule(_sample_intra_rule(operator=re.OPERATOR_GE))
    # 字符串值视为缺数
    assert eng.run({"emr": {"a": "abc", "b": 5}}, year=2024) == []


def test_intra_table_numeric_string():
    eng = re.RuleEngine()
    eng.add_rule(_sample_intra_rule(operator=re.OPERATOR_GE))
    # 数字字符串可被 float() 解析
    assert eng.run({"emr": {"a": "10", "b": 5}}, year=2024) == []


def test_intra_table_all_operators():
    eng = re.RuleEngine()
    eng.add_rule(_sample_intra_rule(operator=re.OPERATOR_EQ))
    assert eng.run({"emr": {"a": 5, "b": 5}}, year=2024) == []
    assert len(eng.run({"emr": {"a": 5, "b": 6}}, year=2024)) == 1

    eng = re.RuleEngine()
    eng.add_rule(_sample_intra_rule(operator=re.OPERATOR_NE))
    # 5 != 5 → False → 违规（要求不等但相等）
    assert len(eng.run({"emr": {"a": 5, "b": 5}}, year=2024)) == 1
    # 5 != 6 → True → 合规
    assert eng.run({"emr": {"a": 5, "b": 6}}, year=2024) == []

    eng = re.RuleEngine()
    eng.add_rule(_sample_intra_rule(operator=re.OPERATOR_LT))
    assert eng.run({"emr": {"a": 3, "b": 5}}, year=2024) == []
    assert len(eng.run({"emr": {"a": 6, "b": 5}}, year=2024)) == 1

    eng = re.RuleEngine()
    eng.add_rule(_sample_intra_rule(operator=re.OPERATOR_LE))
    assert eng.run({"emr": {"a": 5, "b": 5}}, year=2024) == []
    assert len(eng.run({"emr": {"a": 6, "b": 5}}, year=2024)) == 1

    eng = re.RuleEngine()
    eng.add_rule(_sample_intra_rule(operator=re.OPERATOR_GT))
    assert eng.run({"emr": {"a": 6, "b": 5}}, year=2024) == []
    assert len(eng.run({"emr": {"a": 4, "b": 5}}, year=2024)) == 1


# =============================================================================
# 跨表规则评估
# =============================================================================


def test_cross_table_satisfied():
    eng = re.RuleEngine()
    eng.add_rule(_sample_cross_rule(operator=re.OPERATOR_EQ, tolerance=0.0))
    data = {"national_kpi": {"K01": 100}, "weitong": {"WT1-01": 100}}
    assert eng.run(data, year=2024) == []


def test_cross_table_violated():
    eng = re.RuleEngine()
    eng.add_rule(_sample_cross_rule(operator=re.OPERATOR_EQ, tolerance=0.0))
    data = {"national_kpi": {"K01": 100}, "weitong": {"WT1-01": 95}}
    v = eng.run(data, year=2024)
    assert len(v) == 1
    assert v[0].rule_id == "TMP-002"
    assert v[0].severity == re.SEVERITY_ERROR
    assert v[0].left_value == 100
    assert v[0].right_value == 95
    assert v[0].diff == 5
    assert "跨表" in v[0].message


def test_cross_table_with_tolerance():
    eng = re.RuleEngine()
    eng.add_rule(_sample_cross_rule(operator=re.OPERATOR_EQ, tolerance=10.0))
    # 差 5 < tol=10 → 满足
    assert eng.run({"national_kpi": {"K01": 100}, "weitong": {"WT1-01": 95}}, year=2024) == []
    # 差 15 > tol=10 → 违规
    assert len(eng.run({"national_kpi": {"K01": 100}, "weitong": {"WT1-01": 85}}, year=2024)) == 1


def test_cross_table_missing_data():
    eng = re.RuleEngine()
    eng.add_rule(_sample_cross_rule(operator=re.OPERATOR_EQ))
    # 缺左侧
    assert eng.run({"weitong": {"WT1-01": 100}}, year=2024) == []
    # 缺右侧
    assert eng.run({"national_kpi": {"K01": 100}}, year=2024) == []
    # 一侧 None
    assert eng.run({"national_kpi": {"K01": None}, "weitong": {"WT1-01": 100}}, year=2024) == []


# =============================================================================
# 阈值规则评估
# =============================================================================


def test_threshold_in_range_ok():
    eng = re.RuleEngine()
    eng.add_rule(
        _sample_threshold_rule(
            threshold_min=0.0, threshold_max=70.0, direction=re.THRESHOLD_IN_RANGE
        )
    )
    assert eng.run({"national_kpi": {"Z16": 50.0}}, year=2024) == []


def test_threshold_in_range_below_min():
    eng = re.RuleEngine()
    eng.add_rule(
        _sample_threshold_rule(
            threshold_min=10.0, threshold_max=70.0, direction=re.THRESHOLD_IN_RANGE
        )
    )
    v = eng.run({"national_kpi": {"Z16": 5.0}}, year=2024)
    assert len(v) == 1
    assert "下限" in v[0].message


def test_threshold_in_range_above_max():
    eng = re.RuleEngine()
    eng.add_rule(
        _sample_threshold_rule(
            threshold_min=0.0, threshold_max=70.0, direction=re.THRESHOLD_IN_RANGE
        )
    )
    v = eng.run({"national_kpi": {"Z16": 80.0}}, year=2024)
    assert len(v) == 1
    assert "上限" in v[0].message


def test_threshold_hit_target_ok():
    eng = re.RuleEngine()
    eng.add_rule(
        _sample_threshold_rule(
            threshold_target=30.0,
            direction=re.THRESHOLD_HIT_TARGET,
            tolerance=5.0,
        )
    )
    assert eng.run({"national_kpi": {"Z16": 32.0}}, year=2024) == []


def test_threshold_hit_target_violated():
    eng = re.RuleEngine()
    eng.add_rule(
        _sample_threshold_rule(
            threshold_target=30.0,
            direction=re.THRESHOLD_HIT_TARGET,
            tolerance=5.0,
        )
    )
    v = eng.run({"national_kpi": {"Z16": 50.0}}, year=2024)
    assert len(v) == 1
    assert "目标" in v[0].message


def test_threshold_higher_better_ok():
    eng = re.RuleEngine()
    eng.add_rule(
        _sample_threshold_rule(
            threshold_min=30.0, direction=re.THRESHOLD_HIGHER_BETTER
        )
    )
    assert eng.run({"national_kpi": {"Z16": 50.0}}, year=2024) == []


def test_threshold_higher_better_violated():
    eng = re.RuleEngine()
    eng.add_rule(
        _sample_threshold_rule(
            threshold_min=30.0, direction=re.THRESHOLD_HIGHER_BETTER
        )
    )
    v = eng.run({"national_kpi": {"Z16": 20.0}}, year=2024)
    assert len(v) == 1


def test_threshold_lower_better_ok():
    eng = re.RuleEngine()
    eng.add_rule(
        _sample_threshold_rule(
            threshold_max=10.0, direction=re.THRESHOLD_LOWER_BETTER
        )
    )
    assert eng.run({"national_kpi": {"Z16": 8.0}}, year=2024) == []


def test_threshold_lower_better_violated():
    eng = re.RuleEngine()
    eng.add_rule(
        _sample_threshold_rule(
            threshold_max=10.0, direction=re.THRESHOLD_LOWER_BETTER
        )
    )
    v = eng.run({"national_kpi": {"Z16": 15.0}}, year=2024)
    assert len(v) == 1


def test_threshold_out_of_range_ok():
    eng = re.RuleEngine()
    eng.add_rule(
        _sample_threshold_rule(
            threshold_min=10.0,
            threshold_max=20.0,
            direction=re.THRESHOLD_OUT_OF_RANGE,
        )
    )
    # 5 < 10 → 在区间外 → 合规
    assert eng.run({"national_kpi": {"Z16": 5.0}}, year=2024) == []
    # 25 > 20 → 在区间外 → 合规
    assert eng.run({"national_kpi": {"Z16": 25.0}}, year=2024) == []


def test_threshold_out_of_range_violated():
    eng = re.RuleEngine()
    eng.add_rule(
        _sample_threshold_rule(
            threshold_min=10.0,
            threshold_max=20.0,
            direction=re.THRESHOLD_OUT_OF_RANGE,
        )
    )
    # 15 落在 [10,20] → 违规
    v = eng.run({"national_kpi": {"Z16": 15.0}}, year=2024)
    assert len(v) == 1


def test_threshold_missing_data_no_violation():
    eng = re.RuleEngine()
    eng.add_rule(_sample_threshold_rule())
    assert eng.run({}, year=2024) == []
    assert eng.run({"national_kpi": {}}, year=2024) == []
    assert eng.run({"national_kpi": {"Z16": None}}, year=2024) == []


def test_threshold_target_without_tolerance_violated():
    """tolerance=0 时任何偏差都违规。"""
    eng = re.RuleEngine()
    eng.add_rule(
        _sample_threshold_rule(
            threshold_target=30.0,
            direction=re.THRESHOLD_HIT_TARGET,
            tolerance=0.0,
        )
    )
    # 30 命中目标
    assert eng.run({"national_kpi": {"Z16": 30.0}}, year=2024) == []
    # 30.0001 偏差
    v = eng.run({"national_kpi": {"Z16": 30.0001}}, year=2024)
    assert len(v) == 1


# =============================================================================
# 工具函数
# =============================================================================


def test_violations_to_dicts():
    v1 = re.Violation(
        rule_id="R1", rule_name="n", rule_type="intra_table", severity="warn",
        target_indicator="", year=None, left_value=1.0, right_value=2.0,
        diff=-1.0, abs_diff=1.0, message="m", description="d", timestamp="t",
    )
    out = re.violations_to_dicts([v1])
    assert isinstance(out, list)
    assert out[0]["rule_id"] == "R1"
    assert out[0]["diff"] == -1.0


def test_violations_by_severity():
    items = [
        re.Violation(
            rule_id=f"R{i}", rule_name="n", rule_type="intra_table",
            severity=sev, target_indicator="", year=None,
            left_value=None, right_value=None, diff=None, abs_diff=None,
            message="m", description="d", timestamp="t",
        )
        for i, sev in enumerate(["warn", "error", "warn", "info"])
    ]
    grouped = re.violations_by_severity(items)
    assert len(grouped["warn"]) == 2
    assert len(grouped["error"]) == 1
    assert len(grouped["info"]) == 1
    assert len(grouped["critical"]) == 0


def test_severity_rank():
    assert re.severity_rank("info") < re.severity_rank("warn")
    assert re.severity_rank("warn") < re.severity_rank("error")
    assert re.severity_rank("error") < re.severity_rank("critical")
    assert re.severity_rank("unknown") == 0


# =============================================================================
# 端到端：加载 YAML + 评估
# =============================================================================


def test_yaml_rules_in_range_evaluation():
    """直接验证 rules.yaml 中实际规则的评估。"""
    rules = re.load_rules(RULES_PATH)
    rule_map = {r.id: r for r in rules}

    # 找一条 in_range 阈值规则
    th_in_range = next(
        (r for r in rules
         if r.rule_type == re.RULE_THRESHOLD and r.direction == re.THRESHOLD_IN_RANGE),
        None,
    )
    assert th_in_range is not None
    data = {th_in_range.source: {th_in_range.field: 50.0}}
    # 50 在 [min, max] 内 → 无违规
    eng = re.RuleEngine([th_in_range])
    assert eng.run(data, year=2024) == []

    # 改成越界值 → 违规
    out_val = (th_in_range.threshold_max or 1e9) + 1
    v = eng.run({th_in_range.source: {th_in_range.field: out_val}}, year=2024)
    assert len(v) == 1


def test_yaml_rules_intra_table_evaluation():
    rules = re.load_rules(RULES_PATH)
    intra = next(
        (r for r in rules
         if r.rule_type == re.RULE_INTRA_TABLE
         and r.target_indicator == "K01"),
        None,
    )
    if intra is None:
        pytest.skip("RULE-IT-001 不存在")
    eng = re.RuleEngine([intra])
    # 制造违规
    data = {
        intra.left_source: {
            intra.left_field: 1.0,
            intra.right_field: 999.0,  # 让 surgery_count > discharge_count
        }
    }
    v = eng.run(data, year=2024)
    assert len(v) == 1
    assert v[0].target_indicator == "K01"


def test_yaml_rules_cross_table_evaluation():
    rules = re.load_rules(RULES_PATH)
    cross = next(
        (r for r in rules if r.rule_type == re.RULE_CROSS_TABLE),
        None,
    )
    if cross is None:
        pytest.skip("无 cross_table 规则")
    eng = re.RuleEngine([cross])
    # 一致数据
    data = {
        cross.left_source: {cross.left_field: 100.0},
        cross.right_source: {cross.right_field: 100.0 + cross.tolerance - 0.1},
    }
    assert eng.run(data, year=2024) == []
    # 不一致
    data2 = {
        cross.left_source: {cross.left_field: 100.0},
        cross.right_source: {cross.right_field: 100.0 + cross.tolerance + 100.0},
    }
    assert len(eng.run(data2, year=2024)) == 1


def test_run_with_summary():
    eng = re.get_engine_from_yaml(RULES_PATH)
    # 制造一些违规
    data = {
        "emr": {"discharge_count": 10, "surgery_count": 20},  # 触发 RULE-IT-001
        "national_kpi": {"Z16": 100.0},  # 触发 RULE-TH-001
    }
    summary = eng.run_with_summary(data, year=2024)
    assert summary["year"] == 2024
    assert summary["total_rules"] > 0
    assert summary["violation_count"] >= 2
    assert "violations" in summary
    assert isinstance(summary["by_severity"], dict)


def test_run_with_filters():
    eng = re.get_engine_from_yaml(RULES_PATH)
    data = {"emr": {"discharge_count": 10, "surgery_count": 20}}
    # 只看 intra_table
    v = eng.run(data, year=2024, rule_type=re.RULE_INTRA_TABLE)
    assert all(x.rule_type == re.RULE_INTRA_TABLE for x in v)
    # 只看 K01
    v = eng.run(data, year=2024, target_indicator="K01")
    assert all(x.target_indicator == "K01" for x in v)


def test_evaluate_single_rule():
    eng = re.RuleEngine()
    r = _sample_intra_rule(operator=re.OPERATOR_GE)
    eng.add_rule(r)
    v = eng.evaluate(r, {"emr": {"a": 1, "b": 5}}, year=2024)
    assert len(v) == 1
    # 用未注册的 rule 评估也可
    r2 = _sample_intra_rule(id="OTHER", operator=re.OPERATOR_GE)
    v2 = eng.evaluate(r2, {"emr": {"a": 1, "b": 5}}, year=2024)
    assert len(v2) == 1


def test_evaluate_unknown_rule_type():
    eng = re.RuleEngine()
    r = re.Rule(id="X", name="x", rule_type="unknown")
    assert eng.evaluate(r, {}, year=2024) == []


def test_violation_to_dict_full():
    v = re.Violation(
        rule_id="R1", rule_name="n", rule_type="intra_table", severity="warn",
        target_indicator="K01", year=2024, left_value=10.0, right_value=5.0,
        diff=5.0, abs_diff=5.0, message="m", description="d", timestamp="t",
        evidence=(("a", 1), ("b", 2)),
    )
    d = v.to_dict()
    assert d["evidence"] == {"a": 1, "b": 2}
    assert d["target_indicator"] == "K01"
    assert d["left_value"] == 10.0


def test_violation_to_dict_no_evidence():
    v = re.Violation(
        rule_id="R1", rule_name="n", rule_type="intra_table", severity="warn",
        target_indicator="", year=None, left_value=None, right_value=None,
        diff=None, abs_diff=None, message="m", description="d", timestamp="t",
    )
    d = v.to_dict()
    assert "evidence" not in d


# =============================================================================
# 边界与杂项
# =============================================================================


def test_zero_tolerance_strict():
    eng = re.RuleEngine()
    eng.add_rule(_sample_cross_rule(operator=re.OPERATOR_EQ, tolerance=0.0))
    # 完全相等
    assert eng.run({"national_kpi": {"K01": 100.0}, "weitong": {"WT1-01": 100.0}}, year=2024) == []
    # 浮点 0.1 差
    v = eng.run({"national_kpi": {"K01": 100.1}, "weitong": {"WT1-01": 100.0}}, year=2024)
    assert len(v) == 1


def test_int_year_in_message():
    eng = re.RuleEngine()
    eng.add_rule(_sample_intra_rule(operator=re.OPERATOR_GE))
    v = eng.run({"emr": {"a": 1, "b": 5}}, year=2023)
    assert v[0].year == 2023


def test_no_year_in_run():
    eng = re.RuleEngine()
    eng.add_rule(_sample_intra_rule(operator=re.OPERATOR_GE))
    v = eng.run({"emr": {"a": 1, "b": 5}})
    assert v[0].year is None


def test_disabled_rule_excluded():
    eng = re.RuleEngine()
    eng.add_rule(_sample_intra_rule(operator=re.OPERATOR_GE, enabled=False))
    v = eng.run({"emr": {"a": 1, "b": 5}}, year=2024)
    assert v == []


def test_multiple_violations_in_one_run():
    eng = re.RuleEngine(
        [
            _sample_intra_rule(id="IT1", operator=re.OPERATOR_GE),
            _sample_intra_rule(id="IT2", operator=re.OPERATOR_LE, left_field="c", right_field="d"),
        ]
    )
    data = {"emr": {"a": 1, "b": 5, "c": 10, "d": 1}}  # 两条都违规
    v = eng.run(data, year=2024)
    assert len(v) == 2
    rule_ids = {x.rule_id for x in v}
    assert rule_ids == {"IT1", "IT2"}


def test_target_indicator_in_violation():
    eng = re.RuleEngine()
    eng.add_rule(_sample_intra_rule(target_indicator="K05", operator=re.OPERATOR_LE))
    data = {"emr": {"a": 100, "b": 5}}  # a=100 > b=5, 违反 <=
    v = eng.run(data, year=2024)
    assert len(v) == 1
    assert v[0].target_indicator == "K05"


def test_rule_engine_full_yaml_load_then_evaluate():
    """完整流程：YAML 加载 → 评估 → 违规分类。"""
    eng = re.get_engine_from_yaml(RULES_PATH)
    # 制造各种违规
    data = {
        "emr": {
            "discharge_count": 100,
            "surgery_count": 200,  # RULE-IT-001 违规
            "surgery_grade4_count": 300,  # RULE-IT-002 违规
        },
        "national_kpi": {"Z16": 100.0},  # RULE-TH-001 违规
        "weitong": {"WT1-01": 100.0},  # 配合 national_kpi 时不违规
    }
    v = eng.run(data, year=2024)
    assert len(v) >= 2  # 至少 IT-001 + TH-001
    # 按严重度分组
    grouped = re.violations_by_severity(v)
    assert "error" in grouped
    assert len(grouped["error"]) >= 1
