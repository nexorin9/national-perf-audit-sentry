"""异常归因器（任务 17）单元测试。"""
from __future__ import annotations

import dataclasses
import json
import unittest
from dataclasses import replace
from typing import Any

import yaml

from src.attribution import (
    ANOMALY_TYPE_TO_ATTRIBUTION_KEY,
    ATTRIBUTION_DATA_PIPELINE,
    ATTRIBUTION_MANUAL_REVIEW,
    ATTRIBUTION_MISSING,
    ATTRIBUTION_RULE_CHANGE,
    ATTRIBUTION_SUDDEN_JUMP,
    ATTRIBUTION_SOURCE_INCONSISTENCY,
    ATTRIBUTION_THRESHOLD_BREACH,
    ATTRIBUTION_TIMESERIES_DRIFT,
    ATTRIBUTION_UNIT_ANOMALY,
    ATTRIBUTION_VARIANCE_CHANGE,
    DEFAULT_ATTRIBUTION_FILENAME,
    LARGE_ABS_DIFF_THRESHOLD,
    RELATIVE_DIFF_THRESHOLD_PCT,
    VALID_ATTRIBUTION_TYPES,
    AttributionResult,
    _build_attribution,
    _condition_holds,
    _cusum_to_ctx,
    _ewma_to_ctx,
    _fmt_num,
    _fmt_pct,
    _jump_to_ctx,
    _render_reason,
    _resolve_kpi_direction,
    _safe_float,
    _variance_to_ctx,
    _violation_to_ctx,
    annotate_anomaly,
    attribute,
    attribute_batch,
    attribute_cusum,
    attribute_ewma,
    attribute_jump,
    attribute_missing,
    attribute_variance,
    attribute_violation,
    attribution_rules_path,
    clear_cache,
    load_attribution_rules,
)
from src.rule_engine import (
    SEVERITY_CRITICAL,
    SEVERITY_ERROR,
    SEVERITY_INFO,
    SEVERITY_WARN,
    Violation,
)
from src.timeseries_anomaly import (
    ANOMALY_CUSUM,
    ANOMALY_EWMA,
    ANOMALY_JUMP,
    ANOMALY_MISSING,
    ANOMALY_MOM_JUMP,
    ANOMALY_RECONCILIATION,
    ANOMALY_VARIANCE_CHANGE,
    ANOMALY_YOY_JUMP,
    VALID_ANOMALY_TYPES as VALID_ANOMALY_TYPES_TA,
    Anomaly,
)


# ---------------------------------------------------------------------------
# 工具：构造测试数据
# ---------------------------------------------------------------------------


def _make_violation(**over: Any) -> Violation:
    base = dict(
        rule_id="RULE-IT-001",
        rule_name="出院人次 ≥ 死亡人次",
        rule_type="intra_table",
        severity=SEVERITY_ERROR,
        target_indicator="K02",
        year=2024,
        left_value=100.0,
        right_value=50.0,
        diff=50.0,
        abs_diff=50.0,
        message="left(100) < right(50) violated",
        description="测试违规",
        timestamp="2026-06-15T00:00:00+00:00",
        evidence=(
            ("left", {"source": "emr", "field": "discharge_count", "value": 50.0}),
            ("right", {"source": "weitong", "field": "WT1-01", "value": 100.0}),
        ),
    )
    base.update(over)
    return Violation(**base)


def _make_cusum_drift(**over: Any) -> Any:
    """构造一个简易 CusumDrift-like 对象（duck typing）。"""

    @dataclasses.dataclass(frozen=True)
    class _CusumConfig:
        k: float = 0.5
        h: float = 4.0
        side: str = "upper"

    @dataclasses.dataclass(frozen=True)
    class _CusumDrift:
        detected: bool = True
        trigger_index: int = 4
        trigger_year: int = 2024
        side: str = "upper"
        magnitude: float = 5.2
        cumulative: float = 5.2
        upper_cumulative: float = 5.2
        lower_cumulative: float = 0.0
        baseline_mean: float = 0.05
        baseline_sigma: float = 0.01
        baseline_indices: tuple[int, ...] = (0, 1)
        threshold_h: float = 4.0
        config: _CusumConfig = _CusumConfig()
        severity: str = "error"
        indicator_code: str = "K05"

    base = _CusumDrift()
    if over:
        base = replace(base, **over)
    return base


def _make_ewma_shift(**over: Any) -> Any:
    @dataclasses.dataclass(frozen=True)
    class _EwmaConfig:
        lam: float = 0.25
        l: float = 2.7
        side: str = "upper"

    @dataclasses.dataclass(frozen=True)
    class _EwmaShift:
        detected: bool = True
        trigger_index: int = 4
        trigger_year: int = 2024
        side: str = "upper"
        magnitude: float = 0.6
        ewma: tuple[float, ...] = (0.04, 0.05, 0.06, 0.08, 0.12, 0.15)
        upper_limit: tuple[float, ...] = (0.1,) * 6
        lower_limit: tuple[float, ...] = (-0.1,) * 6
        baseline_mean: float = 0.05
        baseline_sigma: float = 0.01
        baseline_indices: tuple[int, ...] = (0, 1)
        limit_coefficient_l: float = 2.7
        config: _EwmaConfig = _EwmaConfig()
        severity: str = "warn"
        indicator_code: str = "Z13"

    base = _EwmaShift()
    if over:
        base = replace(base, **over)
    return base


def _make_variance_change(**over: Any) -> Any:
    @dataclasses.dataclass(frozen=True)
    class _FTestConfig:
        alpha: float = 0.05
        min_segment_size: int = 2
        side: str = "two"
        min_points: int = 4

    @dataclasses.dataclass(frozen=True)
    class _VarianceChange:
        detected: bool = True
        split_index: int = 3
        split_year: int = 2024
        side: str = "increase"
        f_statistic: float = 8.5
        p_value: float = 0.01
        prior_var: float = 0.0001
        post_var: float = 0.0009
        prior_count: int = 3
        post_count: int = 3
        prior_mean: float = 0.05
        post_mean: float = 0.05
        ratio: float = 9.0
        config: _FTestConfig = _FTestConfig()
        severity: str = "error"
        indicator_code: str = "K01"

    base = _VarianceChange()
    if over:
        base = replace(base, **over)
    return base


def _make_jump(**over: Any) -> Any:
    from src.timeseries_anomaly import (
        ANOMALY_JUMP as _JUMP_KIND,
        ANOMALY_MOM_JUMP as _MOM_KIND,
        ANOMALY_YOY_JUMP as _YOY_KIND,
    )

    @dataclasses.dataclass(frozen=True)
    class _JumpConfig:
        threshold: float = 3.0
        yoy_threshold: float = 2.5
        mom_threshold: float = 2.5
        jump_threshold: float = 3.0
        baseline_min: int = 3
        baseline_min_jump: int = 3

    @dataclasses.dataclass(frozen=True)
    class _JumpPoint:
        index: int = 5
        year: int = 2024
        value: float = 0.1
        z: float = 4.2
        reference_mean: float = 0.05
        reference_std: float = 0.01
        detected: bool = True
        severity: str = "error"

    @dataclasses.dataclass(frozen=True)
    class _JumpDetection:
        kind: str = _YOY_KIND
        detected: bool = True
        n_points: int = 6
        n_detected: int = 1
        points: tuple[_JumpPoint, ...] = (_JumpPoint(),)
        max_abs_z: float = 4.2
        trigger_index: int = 5
        trigger_year: int = 2024
        direction: str = "up"
        config: _JumpConfig = _JumpConfig()
        severity: str = "error"
        indicator_code: str = "K05"

    base = _JumpDetection()
    if over:
        base = replace(base, **over)
    return base


def _make_anomaly(anomaly_type: str = ANOMALY_RECONCILIATION, **over: Any) -> Anomaly:
    base = dict(
        year=2024,
        indicator_code="K02",
        anomaly_type=anomaly_type,
        severity=7.0,
        score_breakdown={"base": 7.0},
        evidence={
            "left": {"source": "emr", "field": "discharge_count", "value": 100.0},
            "right": {"source": "weitong", "field": "WT1-01", "value": 50.0},
            "left_value": 100.0,
            "right_value": 50.0,
            "side": "upper",
        },
        attribution=(),
        attribution_text="",
        rule_id="RULE-IT-001",
        detected_at="2026-06-15T00:00:00+00:00",
    )
    base.update(over)
    return Anomaly(**base)


# ---------------------------------------------------------------------------
# 测试 1：常量与数据类
# ---------------------------------------------------------------------------


class TestConstants(unittest.TestCase):
    def test_attribution_type_constants(self):
        for c in (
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
        ):
            self.assertIn(c, VALID_ATTRIBUTION_TYPES)

    def test_valid_attribution_types_size(self):
        self.assertEqual(len(VALID_ATTRIBUTION_TYPES), 10)

    def test_anomaly_type_mapping_keys(self):
        # 8 种 anomaly_type（除 fallback）必须都被映射
        self.assertEqual(
            set(ANOMALY_TYPE_TO_ATTRIBUTION_KEY.keys()),
            set(VALID_ANOMALY_TYPES_TA),
        )

    def test_anomaly_type_mapping_values(self):
        self.assertEqual(ANOMALY_TYPE_TO_ATTRIBUTION_KEY[ANOMALY_RECONCILIATION], "reconciliation")
        self.assertEqual(ANOMALY_TYPE_TO_ATTRIBUTION_KEY[ANOMALY_CUSUM], "cusum")
        self.assertEqual(ANOMALY_TYPE_TO_ATTRIBUTION_KEY[ANOMALY_EWMA], "ewma")
        self.assertEqual(ANOMALY_TYPE_TO_ATTRIBUTION_KEY[ANOMALY_VARIANCE_CHANGE], "variance_change")
        self.assertEqual(ANOMALY_TYPE_TO_ATTRIBUTION_KEY[ANOMALY_YOY_JUMP], "yoy_jump")
        self.assertEqual(ANOMALY_TYPE_TO_ATTRIBUTION_KEY[ANOMALY_MOM_JUMP], "mom_jump")
        self.assertEqual(ANOMALY_TYPE_TO_ATTRIBUTION_KEY[ANOMALY_JUMP], "jump")
        self.assertEqual(ANOMALY_TYPE_TO_ATTRIBUTION_KEY[ANOMALY_MISSING], "missing")

    def test_thresholds(self):
        self.assertEqual(RELATIVE_DIFF_THRESHOLD_PCT, 0.05)
        self.assertEqual(LARGE_ABS_DIFF_THRESHOLD, 10000.0)

    def test_default_filename(self):
        self.assertEqual(DEFAULT_ATTRIBUTION_FILENAME, "attribution_rules.yaml")


class TestAttributionResult(unittest.TestCase):
    def test_immutable(self):
        r = AttributionResult(
            anomaly_type=ANOMALY_RECONCILIATION,
            attribution_types=("source_inconsistency",),
            reasons=("reason 1",),
            title="跨源口径不一致",
        )
        with self.assertRaises(Exception):
            r.title = "x"  # type: ignore[misc]

    def test_to_dict(self):
        r = AttributionResult(
            anomaly_type=ANOMALY_CUSUM,
            attribution_types=("timeseries_drift",),
            reasons=("r1", "r2"),
            title="时序均值漂移",
            rule_matched=("timeseries_drift",),
            tags=("spc",),
        )
        d = r.to_dict()
        self.assertEqual(d["anomaly_type"], ANOMALY_CUSUM)
        self.assertEqual(d["attribution_types"], ["timeseries_drift"])
        self.assertEqual(d["reasons"], ["r1", "r2"])
        self.assertEqual(d["title"], "时序均值漂移")
        self.assertEqual(d["rule_matched"], ["timeseries_drift"])
        self.assertEqual(d["tags"], ["spc"])


# ---------------------------------------------------------------------------
# 测试 2：路径与加载
# ---------------------------------------------------------------------------


class TestPathAndLoad(unittest.TestCase):
    def setUp(self):
        clear_cache()

    def test_path_default(self):
        p = attribution_rules_path()
        self.assertTrue(str(p).endswith(DEFAULT_ATTRIBUTION_FILENAME))

    def test_path_meta_dir(self):
        p = attribution_rules_path("meta")
        self.assertTrue(str(p).endswith(DEFAULT_ATTRIBUTION_FILENAME))

    def test_path_explicit_file(self):
        p = attribution_rules_path("meta/attribution_rules.yaml")
        self.assertTrue(str(p).endswith(DEFAULT_ATTRIBUTION_FILENAME))

    def test_load_default(self):
        rules = load_attribution_rules()
        self.assertIsInstance(rules, dict)
        self.assertIn("reconciliation", rules)
        self.assertIn("cusum", rules)
        self.assertIn("attribution_titles", rules)

    def test_load_cached(self):
        r1 = load_attribution_rules()
        r2 = load_attribution_rules()
        self.assertIs(r1, r2)

    def test_load_missing_file(self):
        clear_cache()
        rules = load_attribution_rules("/nonexistent/path/attribution.yaml")
        self.assertEqual(rules, {})

    def test_clear_cache(self):
        load_attribution_rules()
        clear_cache()
        rules2 = load_attribution_rules()
        self.assertIsInstance(rules2, dict)


# ---------------------------------------------------------------------------
# 测试 3：工具函数
# ---------------------------------------------------------------------------


class TestUtilFunctions(unittest.TestCase):
    def test_safe_float(self):
        self.assertIsNone(_safe_float(None))
        self.assertIsNone(_safe_float("abc"))
        self.assertIsNone(_safe_float(float("nan")))
        self.assertIsNone(_safe_float(float("inf")))
        self.assertEqual(_safe_float(1.5), 1.5)
        self.assertEqual(_safe_float("2.0"), 2.0)
        self.assertEqual(_safe_float(0), 0.0)

    def test_fmt_pct(self):
        self.assertEqual(_fmt_pct(None), "N/A")
        self.assertEqual(_fmt_pct(0.5), "50.0%")
        self.assertEqual(_fmt_pct(0.123), "12.3%")

    def test_fmt_num(self):
        self.assertEqual(_fmt_num(None), "N/A")
        self.assertEqual(_fmt_num(1.23456), "1.23")
        self.assertEqual(_fmt_num(1.23456, 4), "1.2346")


# ---------------------------------------------------------------------------
# 测试 4：condition 评估
# ---------------------------------------------------------------------------


class TestConditionHolds(unittest.TestCase):
    def test_empty_condition(self):
        self.assertTrue(_condition_holds("", {}))

    def test_cross_source_true(self):
        self.assertTrue(_condition_holds("cross_source", {"left_source": "a", "right_source": "b"}))

    def test_cross_source_same(self):
        self.assertFalse(_condition_holds("cross_source", {"left_source": "a", "right_source": "a"}))

    def test_cross_source_missing(self):
        self.assertFalse(_condition_holds("cross_source", {"left_source": "a"}))
        self.assertFalse(_condition_holds("cross_source", {}))

    def test_relative_diff_gt_5pct(self):
        self.assertTrue(_condition_holds("relative_diff_gt_5pct", {"relative_diff": 0.1}))
        self.assertFalse(_condition_holds("relative_diff_gt_5pct", {"relative_diff": 0.01}))
        self.assertFalse(_condition_holds("relative_diff_gt_5pct", {"relative_diff": None}))

    def test_relative_diff_large_and_amount(self):
        self.assertTrue(
            _condition_holds(
                "relative_diff_large_and_amount",
                {"relative_diff": 0.5, "abs_diff": 20000},
            )
        )
        self.assertFalse(
            _condition_holds(
                "relative_diff_large_and_amount",
                {"relative_diff": 0.1, "abs_diff": 20000},
            )
        )
        self.assertFalse(
            _condition_holds(
                "relative_diff_large_and_amount",
                {"relative_diff": 0.5, "abs_diff": 5000},
            )
        )
        self.assertFalse(
            _condition_holds("relative_diff_large_and_amount", {"relative_diff": 0.5})
        )

    def test_severity_high(self):
        self.assertTrue(_condition_holds("severity_high", {"severity": SEVERITY_ERROR}))
        self.assertTrue(_condition_holds("severity_high", {"severity": SEVERITY_CRITICAL}))
        self.assertFalse(_condition_holds("severity_high", {"severity": SEVERITY_WARN}))
        self.assertFalse(_condition_holds("severity_high", {"severity": SEVERITY_INFO}))
        self.assertFalse(_condition_holds("severity_high", {"severity": ""}))

    def test_magnitude_present(self):
        self.assertTrue(_condition_holds("magnitude_present", {"magnitude": 0.5}))
        self.assertFalse(_condition_holds("magnitude_present", {"magnitude": None}))
        self.assertFalse(_condition_holds("magnitude_present", {}))

    def test_z_present(self):
        self.assertTrue(_condition_holds("z_present", {"z": 3.0}))
        self.assertTrue(_condition_holds("z_present", {"max_abs_z": 3.0}))
        self.assertFalse(_condition_holds("z_present", {"z": None}))
        self.assertFalse(_condition_holds("z_present", {}))

    def test_side_conditions(self):
        self.assertTrue(_condition_holds("side_upper", {"side": "upper"}))
        self.assertTrue(_condition_holds("side_lower", {"side": "lower"}))
        self.assertFalse(_condition_holds("side_upper", {"side": "lower"}))
        self.assertTrue(_condition_holds("side_increase", {"side": "increase"}))
        self.assertTrue(_condition_holds("side_decrease", {"side": "decrease"}))
        self.assertFalse(_condition_holds("side_increase", {"side": "decrease"}))

    def test_direction_aware_conditions(self):
        self.assertTrue(
            _condition_holds(
                "side_upper_higher_better",
                {"side": "upper", "direction": "higher_better"},
            )
        )
        self.assertFalse(
            _condition_holds(
                "side_upper_higher_better",
                {"side": "upper", "direction": "lower_better"},
            )
        )
        self.assertTrue(
            _condition_holds(
                "side_lower_lower_better",
                {"side": "lower", "direction": "lower_better"},
            )
        )
        self.assertFalse(
            _condition_holds(
                "side_lower_lower_better",
                {"side": "lower", "direction": "higher_better"},
            )
        )

    def test_unknown_condition(self):
        # 未知 condition → False（兜底规则承接）
        self.assertFalse(_condition_holds("__unknown__", {}))


# ---------------------------------------------------------------------------
# 测试 5：render_reason
# ---------------------------------------------------------------------------


class TestRenderReason(unittest.TestCase):
    def test_basic(self):
        out = _render_reason("hello {name}", {"name": "world"})
        self.assertEqual(out, "hello world")

    def test_none(self):
        out = _render_reason("value={v}", {"v": None})
        self.assertEqual(out, "value=N/A")

    def test_float(self):
        out = _render_reason("z={z}", {"z": 3.14159})
        self.assertEqual(out, "z=3.14")

    def test_int(self):
        out = _render_reason("n={n}", {"n": 5})
        self.assertEqual(out, "n=5")

    def test_multiple_placeholders(self):
        out = _render_reason(
            "{a}.{b} vs {c}.{d}",
            {"a": "emr", "b": "x", "c": "weitong", "d": "y"},
        )
        self.assertEqual(out, "emr.x vs weitong.y")

    def test_missing_key_kept(self):
        # 缺失 key → 占位符保留
        out = _render_reason("x={a} y={b}", {"a": "1"})
        self.assertEqual(out, "x=1 y={b}")

    def test_no_placeholder(self):
        out = _render_reason("plain text", {"a": 1})
        self.assertEqual(out, "plain text")


# ---------------------------------------------------------------------------
# 测试 6：violation / cusum / ewma / variance / jump → ctx
# ---------------------------------------------------------------------------


class TestToCtx(unittest.TestCase):
    def test_violation_ctx_cross_source(self):
        v = _make_violation()
        ctx = _violation_to_ctx(v)
        self.assertEqual(ctx["anomaly_type"], ANOMALY_RECONCILIATION)
        self.assertEqual(ctx["indicator_code"], "K02")
        self.assertEqual(ctx["severity"], SEVERITY_ERROR)
        self.assertEqual(ctx["left_source"], "emr")
        self.assertEqual(ctx["right_source"], "weitong")
        self.assertEqual(ctx["left_value"], 100.0)
        self.assertEqual(ctx["right_value"], 50.0)
        self.assertAlmostEqual(ctx["abs_diff"], 50.0)
        self.assertGreater(ctx["relative_diff"], 0.05)

    def test_violation_ctx_no_evidence(self):
        v = Violation(
            rule_id="R",
            rule_name="n",
            rule_type="intra_table",
            severity=SEVERITY_WARN,
            target_indicator="",
            year=2024,
            left_value=None,
            right_value=None,
            diff=None,
            abs_diff=None,
            message="m",
            description="d",
            timestamp="t",
            evidence=(),
        )
        ctx = _violation_to_ctx(v)
        self.assertEqual(ctx["left_source"], "")
        self.assertEqual(ctx["right_source"], "")
        self.assertIsNone(ctx["left_value"])
        self.assertIsNone(ctx["relative_diff"])

    def test_cusum_ctx(self):
        d = _make_cusum_drift()
        ctx = _cusum_to_ctx(d)
        self.assertEqual(ctx["anomaly_type"], ANOMALY_CUSUM)
        self.assertEqual(ctx["side"], "upper")
        self.assertEqual(ctx["magnitude"], 5.2)
        self.assertEqual(ctx["h"], 4.0)
        self.assertEqual(ctx["indicator_code"], "K05")

    def test_ewma_ctx(self):
        d = _make_ewma_shift()
        ctx = _ewma_to_ctx(d)
        self.assertEqual(ctx["anomaly_type"], ANOMALY_EWMA)
        self.assertEqual(ctx["magnitude"], 0.6)
        self.assertEqual(ctx["l"], 2.7)

    def test_variance_ctx(self):
        d = _make_variance_change()
        ctx = _variance_to_ctx(d)
        self.assertEqual(ctx["anomaly_type"], ANOMALY_VARIANCE_CHANGE)
        self.assertEqual(ctx["side"], "increase")
        self.assertEqual(ctx["ratio"], 9.0)

    def test_jump_ctx(self):
        from src.timeseries_anomaly import ANOMALY_YOY_JUMP
        d = _make_jump()
        ctx = _jump_to_ctx(d)
        self.assertEqual(ctx["anomaly_type"], ANOMALY_YOY_JUMP)
        self.assertEqual(ctx["z"], 4.2)
        self.assertEqual(ctx["max_abs_z"], 4.2)
        self.assertEqual(ctx["direction"], "up")
        self.assertEqual(ctx["threshold"], 2.5)

    def test_jump_ctx_mom(self):
        from src.timeseries_anomaly import ANOMALY_MOM_JUMP, ANOMALY_YOY_JUMP
        d = _make_jump(kind=ANOMALY_MOM_JUMP)
        ctx = _jump_to_ctx(d)
        self.assertEqual(ctx["anomaly_type"], ANOMALY_MOM_JUMP)
        self.assertEqual(ctx["threshold"], 2.5)
        d2 = _make_jump(kind=ANOMALY_YOY_JUMP)
        ctx2 = _jump_to_ctx(d2)
        self.assertEqual(ctx2["threshold"], 2.5)

    def test_resolve_kpi_direction(self):
        meta = {"K05": {"direction": "higher_better"}, "K01": {"direction": "lower_better"}}
        self.assertEqual(_resolve_kpi_direction(meta, "K05"), "higher_better")
        self.assertEqual(_resolve_kpi_direction(meta, "K01"), "lower_better")
        self.assertIsNone(_resolve_kpi_direction(meta, "K99"))
        self.assertIsNone(_resolve_kpi_direction(None, "K01"))
        self.assertIsNone(_resolve_kpi_direction(meta, ""))


# ---------------------------------------------------------------------------
# 测试 7：_build_attribution（核心）
# ---------------------------------------------------------------------------


class TestBuildAttribution(unittest.TestCase):
    def setUp(self):
        self.rules = load_attribution_rules()

    def test_reconciliation_cross_source(self):
        v = _make_violation()
        ctx = _violation_to_ctx(v)
        result = _build_attribution(ANOMALY_RECONCILIATION, ctx, self.rules)
        self.assertIn(ATTRIBUTION_SOURCE_INCONSISTENCY, result.attribution_types)
        self.assertGreater(len(result.reasons), 0)
        self.assertEqual(result.title, "跨源口径不一致")

    def test_reconciliation_unit_anomaly_large_amount(self):
        v = _make_violation(left_value=120000.0, right_value=12.0, severity=SEVERITY_ERROR)
        ctx = _violation_to_ctx(v)
        result = _build_attribution(ANOMALY_RECONCILIATION, ctx, self.rules)
        # 相对差 = 120000-12 / 120000 ≈ 0.9999 → relative_diff_large_and_amount 触发
        self.assertIn(ATTRIBUTION_UNIT_ANOMALY, result.attribution_types)

    def test_reconciliation_severity_high(self):
        v = _make_violation(
            left_value=10.0,
            right_value=10.0,  # 无相对差
            severity=SEVERITY_CRITICAL,
            evidence=(),
        )
        ctx = _violation_to_ctx(v)
        result = _build_attribution(ANOMALY_RECONCILIATION, ctx, self.rules)
        self.assertIn(ATTRIBUTION_THRESHOLD_BREACH, result.attribution_types)

    def test_reconciliation_no_evidence_fallback(self):
        v = _make_violation(left_value=None, right_value=None, evidence=())
        ctx = _violation_to_ctx(v)
        result = _build_attribution(ANOMALY_RECONCILIATION, ctx, self.rules)
        # 无证据 → 兜底走 fallback
        self.assertIn(ATTRIBUTION_MANUAL_REVIEW, result.attribution_types)

    def test_cusum_with_magnitude(self):
        d = _make_cusum_drift()
        ctx = _cusum_to_ctx(d)
        result = _build_attribution(ANOMALY_CUSUM, ctx, self.rules)
        self.assertIn(ATTRIBUTION_TIMESERIES_DRIFT, result.attribution_types)
        # magnitude_present 条件触发 → 第一条 reason 应有 magnitude
        self.assertTrue(any("{magnitude}" in tmpl or "5.20" in r for tmpl, r in
                            [(result.reasons, r) for r in result.reasons]))

    def test_cusum_upper_higher_better(self):
        d = _make_cusum_drift(indicator_code="K05", side="upper")
        meta = {"K05": {"direction": "higher_better"}}
        ctx = _cusum_to_ctx(d)
        result = _build_attribution(ANOMALY_CUSUM, ctx, self.rules, indicators_meta=meta)
        self.assertIn(ATTRIBUTION_RULE_CHANGE, result.attribution_types)

    def test_cusum_no_magnitude_fallback(self):
        d = _make_cusum_drift(magnitude=None)
        ctx = _cusum_to_ctx(d)
        result = _build_attribution(ANOMALY_CUSUM, ctx, self.rules)
        # magnitude_present 条件不触发
        # 但仍有「时序均值出现持续偏移」类 reason
        self.assertGreater(len(result.reasons), 0)

    def test_ewma(self):
        d = _make_ewma_shift()
        ctx = _ewma_to_ctx(d)
        result = _build_attribution(ANOMALY_EWMA, ctx, self.rules)
        self.assertIn(ATTRIBUTION_TIMESERIES_DRIFT, result.attribution_types)

    def test_variance_increase(self):
        d = _make_variance_change()
        ctx = _variance_to_ctx(d)
        result = _build_attribution(ANOMALY_VARIANCE_CHANGE, ctx, self.rules)
        self.assertIn(ATTRIBUTION_VARIANCE_CHANGE, result.attribution_types)

    def test_variance_decrease(self):
        d = _make_variance_change(side="decrease", ratio=8.0)
        ctx = _variance_to_ctx(d)
        result = _build_attribution(ANOMALY_VARIANCE_CHANGE, ctx, self.rules)
        self.assertIn(ATTRIBUTION_VARIANCE_CHANGE, result.attribution_types)

    def test_jump_yoy(self):
        d = _make_jump()
        ctx = _jump_to_ctx(d)
        result = _build_attribution(ANOMALY_YOY_JUMP, ctx, self.rules)
        self.assertIn(ATTRIBUTION_SUDDEN_JUMP, result.attribution_types)

    def test_jump_mom(self):
        d = _make_jump(kind="mom")
        ctx = _jump_to_ctx(d)
        result = _build_attribution(ANOMALY_MOM_JUMP, ctx, self.rules)
        self.assertIn(ATTRIBUTION_SUDDEN_JUMP, result.attribution_types)

    def test_jump_robust(self):
        d = _make_jump(kind="jump")
        ctx = _jump_to_ctx(d)
        result = _build_attribution(ANOMALY_JUMP, ctx, self.rules)
        self.assertIn(ATTRIBUTION_SUDDEN_JUMP, result.attribution_types)

    def test_jump_no_z(self):
        d = _make_jump(max_abs_z=None)
        # 改 points 为空
        d = replace(d, points=())
        ctx = _jump_to_ctx(d)
        result = _build_attribution(ANOMALY_YOY_JUMP, ctx, self.rules)
        self.assertGreater(len(result.reasons), 0)

    def test_missing(self):
        result = _build_attribution(
            ANOMALY_MISSING,
            {"anomaly_type": ANOMALY_MISSING, "indicator_code": "K01", "severity": SEVERITY_WARN},
            self.rules,
        )
        self.assertIn(ATTRIBUTION_MISSING, result.attribution_types)
        self.assertEqual(result.title, "数据缺失")

    def test_unknown_anomaly_type_fallback(self):
        result = _build_attribution(
            "totally_unknown",
            {"anomaly_type": "totally_unknown", "severity": SEVERITY_WARN},
            self.rules,
        )
        self.assertIn(ATTRIBUTION_MANUAL_REVIEW, result.attribution_types)

    def test_priority_order(self):
        # 验证 matched 规则按 priority 升序拼接
        v = _make_violation(severity=SEVERITY_ERROR)
        ctx = _violation_to_ctx(v)
        result = _build_attribution(ANOMALY_RECONCILIATION, ctx, self.rules)
        # reasons 顺序应与 rule_matched 一致
        self.assertEqual(len(result.reasons), len(result.attribution_types))

    def test_no_rules_dict(self):
        # 空规则 → 走 severity → defaults → manual_review
        result = _build_attribution(
            ANOMALY_RECONCILIATION,
            {"anomaly_type": ANOMALY_RECONCILIATION, "severity": SEVERITY_WARN, "indicator_code": "K01"},
            {},
        )
        self.assertIn(ATTRIBUTION_MANUAL_REVIEW, result.attribution_types)

    def test_no_rules_dict_critical(self):
        # 只传 defaults（不传 per-anomaly 规则）→ critical 走 defaults
        custom_rules = {
            "defaults": {
                "severity_to_attribution": {
                    "critical": ["data_pipeline", "rule_change", "manual_review"],
                }
            }
        }
        result = _build_attribution(
            ANOMALY_RECONCILIATION,
            {"anomaly_type": ANOMALY_RECONCILIATION, "severity": SEVERITY_CRITICAL, "indicator_code": "K01"},
            custom_rules,
        )
        # critical → defaults 给出 data_pipeline + rule_change + manual_review
        self.assertIn(ATTRIBUTION_DATA_PIPELINE, result.attribution_types)
        self.assertIn(ATTRIBUTION_RULE_CHANGE, result.attribution_types)
        self.assertIn(ATTRIBUTION_MANUAL_REVIEW, result.attribution_types)

    def test_direction_from_meta_injected(self):
        d = _make_cusum_drift(side="upper", indicator_code="K05")
        meta = {"K05": {"direction": "higher_better"}}
        ctx = _cusum_to_ctx(d)
        result = _build_attribution(ANOMALY_CUSUM, ctx, self.rules, indicators_meta=meta)
        # direction 注入到 ctx，触发 side_upper_higher_better 规则
        self.assertIn(ATTRIBUTION_RULE_CHANGE, result.attribution_types)


# ---------------------------------------------------------------------------
# 测试 8：各 attribute_* 入口
# ---------------------------------------------------------------------------


class TestAttributeEntries(unittest.TestCase):
    def setUp(self):
        clear_cache()

    def test_attribute_violation(self):
        v = _make_violation()
        result = attribute_violation(v)
        self.assertEqual(result.anomaly_type, ANOMALY_RECONCILIATION)
        self.assertIn(ATTRIBUTION_SOURCE_INCONSISTENCY, result.attribution_types)

    def test_attribute_cusum(self):
        d = _make_cusum_drift()
        result = attribute_cusum(d)
        self.assertEqual(result.anomaly_type, ANOMALY_CUSUM)
        self.assertIn(ATTRIBUTION_TIMESERIES_DRIFT, result.attribution_types)

    def test_attribute_cusum_with_indicator_code(self):
        # 验证 indicator_code + direction 通过 indicators_meta 注入 → 触发 side_upper_higher_better
        d = _make_cusum_drift(indicator_code="")
        meta = {"K05": {"direction": "higher_better"}}
        result = attribute_cusum(d, indicator_code="K05", indicators_meta=meta)
        # 验证 indicator_code 被注入，且 direction 触发 rule_change
        self.assertIn(ATTRIBUTION_RULE_CHANGE, result.attribution_types)

    def test_attribute_ewma(self):
        d = _make_ewma_shift()
        result = attribute_ewma(d)
        self.assertEqual(result.anomaly_type, ANOMALY_EWMA)

    def test_attribute_variance(self):
        d = _make_variance_change()
        result = attribute_variance(d)
        self.assertEqual(result.anomaly_type, ANOMALY_VARIANCE_CHANGE)

    def test_attribute_jump(self):
        d = _make_jump()
        result = attribute_jump(d)
        self.assertEqual(result.anomaly_type, ANOMALY_YOY_JUMP)

    def test_attribute_missing(self):
        result = attribute_missing(year=2024, indicator_code="K01", severity=SEVERITY_WARN)
        self.assertEqual(result.anomaly_type, ANOMALY_MISSING)
        self.assertIn(ATTRIBUTION_MISSING, result.attribution_types)

    def test_attribute_anomaly_reconciliation(self):
        a = _make_anomaly(ANOMALY_RECONCILIATION)
        result = attribute(a)
        self.assertEqual(result.anomaly_type, ANOMALY_RECONCILIATION)
        self.assertIn(ATTRIBUTION_SOURCE_INCONSISTENCY, result.attribution_types)

    def test_attribute_anomaly_missing(self):
        a = _make_anomaly(ANOMALY_MISSING, evidence={})
        result = attribute(a)
        self.assertEqual(result.anomaly_type, ANOMALY_MISSING)
        self.assertIn(ATTRIBUTION_MISSING, result.attribution_types)

    def test_attribute_with_custom_rules_path(self):
        # 自定义路径不存在 → 空 dict → 走 defaults
        result = attribute(_make_anomaly(), rules_path="/nonexistent.yaml")
        self.assertIn(ATTRIBUTION_MANUAL_REVIEW, result.attribution_types)

    def test_attribute_with_custom_rules_dict(self):
        custom = {
            "reconciliation": [
                {
                    "attribution_type": "manual_review",
                    "reason": "custom rule",
                    "priority": 1,
                    "tags": ["test"],
                }
            ],
            "attribution_titles": {"manual_review": "需人工复核"},
        }
        a = _make_anomaly(ANOMALY_RECONCILIATION)
        result = attribute(a, rules=custom)
        self.assertEqual(result.attribution_types, ("manual_review",))
        self.assertEqual(result.reasons, ("custom rule",))
        self.assertEqual(result.title, "需人工复核")
        self.assertIn("test", result.tags)


# ---------------------------------------------------------------------------
# 测试 9：批量 + annotate_anomaly
# ---------------------------------------------------------------------------


class TestBatchAndAnnotate(unittest.TestCase):
    def test_attribute_batch_empty(self):
        self.assertEqual(attribute_batch([]), [])

    def test_attribute_batch_mixed(self):
        anomalies = [
            _make_anomaly(ANOMALY_RECONCILIATION),
            _make_anomaly(ANOMALY_CUSUM, evidence={"magnitude": 5.0, "side": "upper"}),
            _make_anomaly(ANOMALY_MISSING, evidence={}),
        ]
        results = attribute_batch(anomalies)
        self.assertEqual(len(results), 3)
        self.assertEqual(results[0].anomaly_type, ANOMALY_RECONCILIATION)
        self.assertEqual(results[1].anomaly_type, ANOMALY_CUSUM)
        self.assertEqual(results[2].anomaly_type, ANOMALY_MISSING)

    def test_annotate_anomaly(self):
        a = _make_anomaly(ANOMALY_RECONCILIATION)
        new = annotate_anomaly(a)
        # 不可变 → 必须返回新实例
        self.assertIsNot(new, a)
        self.assertEqual(new.year, a.year)
        self.assertEqual(new.indicator_code, a.indicator_code)
        # attribution / attribution_text 被填上
        self.assertGreater(len(new.attribution), 0)
        self.assertIn("跨源口径不一致", new.attribution_text)
        # score_breakdown 增加 attribution_types
        self.assertIn("attribution_types", new.score_breakdown)
        self.assertEqual(
            new.score_breakdown["attribution_types"],
            list(new.attribution),
        )

    def test_annotate_anomaly_no_evidence(self):
        a = _make_anomaly(ANOMALY_MISSING, evidence={})
        new = annotate_anomaly(a)
        self.assertIn(ATTRIBUTION_MISSING, new.attribution)


# ---------------------------------------------------------------------------
# 测试 10：YAML 结构完整性
# ---------------------------------------------------------------------------


class TestYamlStructure(unittest.TestCase):
    def setUp(self):
        self.path = attribution_rules_path()
        with self.path.open("r", encoding="utf-8") as f:
            self.data = yaml.safe_load(f) or {}

    def test_required_keys(self):
        for k in (
            "reconciliation",
            "cusum",
            "ewma",
            "variance_change",
            "yoy_jump",
            "mom_jump",
            "jump",
            "missing",
            "attribution_titles",
            "defaults",
        ):
            self.assertIn(k, self.data, f"missing key: {k}")

    def test_rule_dicts(self):
        for k in (
            "reconciliation",
            "cusum",
            "ewma",
            "variance_change",
            "yoy_jump",
            "mom_jump",
            "jump",
            "missing",
        ):
            self.assertIsInstance(self.data[k], list)
            for r in self.data[k]:
                self.assertIn("attribution_type", r)
                self.assertIn("reason", r)
                self.assertIn("priority", r)
                self.assertIn(r["attribution_type"], VALID_ATTRIBUTION_TYPES)

    def test_attribution_titles(self):
        titles = self.data["attribution_titles"]
        for t in VALID_ATTRIBUTION_TYPES:
            self.assertIn(t, titles)
            self.assertIsInstance(titles[t], str)

    def test_priority_unique_within_key(self):
        for k in (
            "reconciliation",
            "cusum",
            "ewma",
            "variance_change",
            "yoy_jump",
            "mom_jump",
            "jump",
            "missing",
        ):
            priorities = [r["priority"] for r in self.data[k]]
            self.assertEqual(
                len(priorities),
                len(set(priorities)),
                f"duplicate priority in {k}: {priorities}",
            )


# ---------------------------------------------------------------------------
# 测试 11：端到端（与 Anomaly 互转）
# ---------------------------------------------------------------------------


class TestEndToEnd(unittest.TestCase):
    def test_full_pipeline(self):
        """构造 Anomaly 列表 → attribute_batch → annotate_anomaly → 重新 attribute。"""
        anomalies = [
            _make_anomaly(ANOMALY_RECONCILIATION, evidence={
                "left": {"source": "emr", "field": "x", "value": 100.0},
                "right": {"source": "weitong", "field": "y", "value": 50.0},
                "left_value": 100.0,
                "right_value": 50.0,
            }),
            _make_anomaly(ANOMALY_CUSUM, evidence={
                "magnitude": 4.5,
                "side": "upper",
                "h": 4.0,
            }, indicator_code="K05"),
            _make_anomaly(ANOMALY_MISSING, evidence={}),
        ]
        results = attribute_batch(anomalies)
        self.assertEqual(len(results), 3)

        # 重新 annotate → 验证 JSON 序列化往返
        annotated = [annotate_anomaly(a) for a in anomalies]
        for a in annotated:
            d = a.to_dict()
            json.dumps(d)  # 不可序列化即 fail
            self.assertIn("attribution", d)
            self.assertIn("attribution_text", d)
            self.assertIn("attribution_types", d["score_breakdown"])

    def test_title_present(self):
        a = _make_anomaly(ANOMALY_RECONCILIATION)
        result = attribute(a)
        self.assertTrue(result.title)
        self.assertNotEqual(result.title, "")


if __name__ == "__main__":
    unittest.main()
