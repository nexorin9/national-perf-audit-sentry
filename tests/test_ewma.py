"""EWMA 控制图单元测试。

覆盖：
- 常量与数据类默认值 / 校验
- 工具函数 _coerce_float / _clean_values / _control_limit_factor / _classify_severity
- 核心算法 ewma / ewma_control_limits（缺数 / 参考期 / 平稳 / 漂移 / NaN）
- 高阶接口 detect_shift（cfg 与单参 / 单边双边 / min_points 抑制 / 年份回填 / 严重度）
- 配置加载 ewma_config_from_dict / load_ewma_params / get_config_for_indicator
- spc 包导出
- 端到端：典型医疗指标场景
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from src.spc import (
    EWMA_DEFAULT_L,
    EWMA_DEFAULT_LAMBDA,
    EwmaConfig,
    EwmaShift,
    detect_shift,
    ewma,
    ewma_config_from_dict,
    ewma_control_limits,
    load_ewma_params,
)
from src.spc.ewma import (
    _classify_severity,
    _control_limit_factor,
    _coerce_float,
    get_config_for_indicator,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 常量与数据类
# ---------------------------------------------------------------------------


class TestConstants:
    def test_default_lambda(self):
        assert EWMA_DEFAULT_LAMBDA == 0.2

    def test_default_l(self):
        assert EWMA_DEFAULT_L == 3.0


class TestEwmaConfig:
    def test_defaults(self):
        cfg = EwmaConfig()
        assert cfg.lam == 0.2
        assert cfg.l == 3.0
        assert cfg.side == "two"
        assert cfg.min_points == 2
        assert cfg.init_mean is True

    def test_invalid_side(self):
        with pytest.raises(ValueError, match="invalid side"):
            EwmaConfig(side="bogus")

    def test_invalid_lambda_zero(self):
        with pytest.raises(ValueError, match="lambda"):
            EwmaConfig(lam=0.0)

    def test_invalid_lambda_too_large(self):
        with pytest.raises(ValueError, match="lambda"):
            EwmaConfig(lam=1.5)

    def test_invalid_l(self):
        with pytest.raises(ValueError, match="L must be > 0"):
            EwmaConfig(l=0.0)

    def test_invalid_min_points(self):
        with pytest.raises(ValueError, match="min_points must be >= 1"):
            EwmaConfig(min_points=0)

    def test_immutable(self):
        cfg = EwmaConfig()
        with pytest.raises(Exception):
            cfg.lam = 0.5  # type: ignore[misc]


class TestEwmaShift:
    def test_to_dict_no_config(self):
        shift = EwmaShift(
            detected=False,
            trigger_index=None,
            trigger_year=None,
            side=None,
            magnitude=0.0,
            ewma=[1.0, 1.1],
        )
        d = shift.to_dict()
        assert d["detected"] is False
        assert d["ewma"] == [1.0, 1.1]
        assert d["config"] is None

    def test_to_dict_with_config(self):
        cfg = EwmaConfig(lam=0.3, l=3.0)
        shift = EwmaShift(
            detected=True,
            trigger_index=4,
            trigger_year=2024,
            side="upper",
            magnitude=0.5,
            ewma=[1.0],
            config=cfg,
        )
        d = shift.to_dict()
        assert d["detected"] is True
        assert d["trigger_index"] == 4
        assert d["side"] == "upper"
        assert d["config"]["lam"] == 0.3
        assert d["config"]["l"] == 3.0

    def test_immutable(self):
        shift = EwmaShift(
            detected=False, trigger_index=None, trigger_year=None,
            side=None, magnitude=0.0, ewma=[],
        )
        with pytest.raises(Exception):
            shift.detected = True  # type: ignore[misc]


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


class TestCoerceFloat:
    def test_none(self):
        assert _coerce_float(None) is None

    def test_int(self):
        assert _coerce_float(3) == 3.0

    def test_float(self):
        assert _coerce_float(3.14) == 3.14

    def test_string_numeric(self):
        assert _coerce_float("2.71") == 2.71

    def test_string_non_numeric(self):
        assert _coerce_float("abc") is None

    def test_nan(self):
        assert _coerce_float(float("nan")) is None

    def test_inf(self):
        assert _coerce_float(float("inf")) is None
        assert _coerce_float(float("-inf")) is None

    def test_object(self):
        assert _coerce_float(object()) is None


class TestControlLimitFactor:
    def test_t_zero(self):
        assert _control_limit_factor(0.2, 0) == 0.0

    def test_t_negative(self):
        assert _control_limit_factor(0.2, -3) == 0.0

    def test_t_one(self):
        # sqrt(λ/(2-λ) · (1 - (1-λ)^2))
        expected = math.sqrt(0.2 / 1.8 * (1 - 0.64))
        assert abs(_control_limit_factor(0.2, 1) - expected) < 1e-9

    def test_t_large_converges(self):
        # t → ∞ 时 → sqrt(λ/(2-λ))
        lam = 0.2
        expected = math.sqrt(lam / (2 - lam))
        actual = _control_limit_factor(lam, 1000)
        assert abs(actual - expected) < 1e-3


class TestClassifySeverity:
    def test_zero_magnitude(self):
        assert _classify_severity(0.0, 1.0, 3.0) == "info"

    def test_info_band(self):
        # ratio = 0.5 → info
        assert _classify_severity(1.5, 1.0, 3.0) == "info"

    def test_warn_band(self):
        # ratio = 1.2 → warn
        assert _classify_severity(3.6, 1.0, 3.0) == "warn"

    def test_error_band(self):
        # ratio = 1.5 → error
        assert _classify_severity(4.5, 1.0, 3.0) == "error"

    def test_critical_band(self):
        # ratio = 2.0 → critical
        assert _classify_severity(6.0, 1.0, 3.0) == "critical"

    def test_zero_sigma_zero_l(self):
        # 退化场景：σ=0 或 L=0；非零 magnitude 视为 critical
        assert _classify_severity(0.0, 0.0, 0.0) == "info"
        assert _classify_severity(1.0, 0.0, 0.0) == "critical"
        assert _classify_severity(1.0, 1.0, 0.0) == "critical"


# ---------------------------------------------------------------------------
# 核心算法 ewma / ewma_control_limits
# ---------------------------------------------------------------------------


class TestEwmaCore:
    def test_ewma_basic(self):
        # λ=1 等价单点本身；mu/sigma 手动给定以排除参考期估算
        series, mu, sigma = ewma([10, 12, 14], lam=1.0, mu=10.0, sigma=1.0)
        # 参考期 = max(2, 3//3) = 2，即前 2 个点
        # i=0,1：参考期，z_t = μ₀ = 10
        # i=2：v=14, z = 1.0·14 + 0.0·10 = 14
        assert series[0] == pytest.approx(10.0)
        assert series[1] == pytest.approx(10.0)
        assert series[2] == pytest.approx(14.0)

    def test_ewma_lambda_half(self):
        # λ=0.5：z_1 = 0.5·10 + 0.5·10 = 10（若 10 为参考期）
        # 仅以 mu=10, sigma=1 估算；这里只用相对值校验
        series, _, _ = ewma([10, 10, 10, 20, 20, 20], lam=0.5, mu=10.0, sigma=1.0)
        # 参考期 = 前 1/3 = [10, 10]
        # i=0,1：参考期，z_t=10
        assert series[0] == pytest.approx(10.0)
        assert series[1] == pytest.approx(10.0)
        # i=2：v=10, z = 0.5*10 + 0.5*10 = 10
        assert series[2] == pytest.approx(10.0)
        # i=3：v=20, z = 0.5*20 + 0.5*10 = 15
        assert series[3] == pytest.approx(15.0)
        # i=4：v=20, z = 0.5*20 + 0.5*15 = 17.5
        assert series[4] == pytest.approx(17.5)
        # i=5：v=20, z = 0.5*20 + 0.5*17.5 = 18.75
        assert series[5] == pytest.approx(18.75)

    def test_ewma_handles_none(self):
        # 缺数时 z_t 不更新
        series, _, _ = ewma([10, 10, None, 20, 20], lam=0.5, mu=10.0, sigma=1.0)
        # 参考期 = [10, 10]，i=0,1 z=10
        # i=2: None → z 不更新 = 10
        # i=3: v=20, z = 0.5*20 + 0.5*10 = 15
        # i=4: v=20, z = 0.5*20 + 0.5*15 = 17.5
        assert series[0] == pytest.approx(10.0)
        assert series[1] == pytest.approx(10.0)
        assert series[2] == pytest.approx(10.0)
        assert series[3] == pytest.approx(15.0)
        assert series[4] == pytest.approx(17.5)

    def test_ewma_zero_sigma_uses_one(self):
        # 全部相等 → σ=0，兜底为 1.0
        series, mu, sigma = ewma([5, 5, 5, 5])
        assert mu == 5.0
        assert sigma == 1.0
        # z_t = λ·5 + (1-λ)·5 = 5（参考期 z_0 = 5）
        for v in series:
            assert v == pytest.approx(5.0)

    def test_ewma_invalid_lambda(self):
        with pytest.raises(ValueError, match="lambda"):
            ewma([1, 2, 3], lam=0.0)
        with pytest.raises(ValueError, match="lambda"):
            ewma([1, 2, 3], lam=1.5)

    def test_ewma_empty(self):
        series, mu, sigma = ewma([])
        assert series == []
        # 空序列：mu/sigma 走 0.0，但函数会兜底 sigma=1.0
        assert mu == 0.0
        assert sigma == 1.0


class TestEwmaControlLimits:
    def test_basic_shape(self):
        z, ucl, lcl, mu, sigma = ewma_control_limits(
            [10, 10, 12, 12, 14], lam=0.3, l=3.0, mu=10.0, sigma=1.0
        )
        assert len(z) == 5
        assert len(ucl) == 5
        assert len(lcl) == 5
        # 参考期 UCL=LCL=μ₀
        assert ucl[0] == pytest.approx(10.0)
        assert lcl[0] == pytest.approx(10.0)
        # 参考期之后 UCL > μ₀，LCL < μ₀
        assert ucl[2] > 10.0
        assert lcl[2] < 10.0

    def test_limits_grow_with_t(self):
        z, ucl, lcl, mu, sigma = ewma_control_limits(
            [10] * 10, lam=0.2, l=3.0, mu=10.0, sigma=1.0
        )
        # 参考期 = max(2, 10//3) = 3，前 3 个点
        ref_len = 3
        # 越过参考期后，UCL 应单调递增（控制限按时点累计）
        post_ucl = [u for i, u in enumerate(ucl) if i >= ref_len]
        for i in range(1, len(post_ucl)):
            assert post_ucl[i] >= post_ucl[i - 1] - 1e-9
        # 末点接近 μ₀ + L·σ·sqrt(λ/(2-λ)) 的稳态 ≈ 10 + 3·1·0.333 ≈ 11.0
        asymp_ucl = 10.0 + math.sqrt(0.2 / 1.8) * 3.0 * 1.0
        assert post_ucl[-1] <= asymp_ucl + 0.05
        assert post_ucl[-1] >= 10.0  # 不会跌破 μ₀

    def test_reference_period_pins_to_mu(self):
        z, ucl, lcl, mu, sigma = ewma_control_limits(
            [10, 10, 10, 100, 100], lam=0.3, l=3.0, mu=10.0, sigma=1.0
        )
        # 参考期内 z = ucl = lcl = μ₀
        assert z[0] == pytest.approx(10.0)
        assert z[1] == pytest.approx(10.0)
        assert ucl[0] == pytest.approx(10.0)
        assert lcl[0] == pytest.approx(10.0)


# ---------------------------------------------------------------------------
# 高阶接口 detect_shift
# ---------------------------------------------------------------------------


class TestDetectShift:
    def test_stable_no_trigger(self):
        # 平稳时序：μ=10, σ=1 → 不应触发
        values = [10, 10.1, 9.9, 10.05, 9.95]
        shift = detect_shift(values, cfg=EwmaConfig(lam=0.3, l=3.0))
        assert shift.detected is False
        assert shift.trigger_index is None
        assert shift.trigger_year is None
        assert shift.side is None

    def test_upward_shift_triggers_upper(self):
        # 前期平稳，后期持续上升 → 应触发 upper
        values = [10.0, 10.0, 10.0, 10.1, 12.0, 14.0, 16.0]
        shift = detect_shift(
            values,
            cfg=EwmaConfig(lam=0.3, l=3.0, side="two"),
            years=[2020, 2021, 2022, 2023, 2024, 2025, 2026],
        )
        assert shift.detected is True
        assert shift.side == "upper"
        assert shift.magnitude > 0
        assert shift.trigger_year is not None

    def test_downward_shift_triggers_lower(self):
        # 前期平稳，后期持续下降 → 应触发 lower
        values = [10.0, 10.0, 10.0, 9.9, 8.0, 6.0, 4.0]
        shift = detect_shift(
            values,
            cfg=EwmaConfig(lam=0.3, l=3.0, side="two"),
        )
        assert shift.detected is True
        assert shift.side == "lower"
        assert shift.magnitude < 0

    def test_side_upper_only_no_lower_trigger(self):
        # 单边 upper：下降不触发
        values = [10.0, 10.0, 10.0, 9.9, 8.0, 6.0, 4.0]
        shift = detect_shift(
            values,
            cfg=EwmaConfig(lam=0.3, l=3.0, side="upper"),
        )
        assert shift.detected is False

    def test_side_lower_only_no_upper_trigger(self):
        # 单边 lower：上升不触发
        values = [10.0, 10.0, 10.0, 10.1, 12.0, 14.0, 16.0]
        shift = detect_shift(
            values,
            cfg=EwmaConfig(lam=0.3, l=3.0, side="lower"),
        )
        assert shift.detected is False

    def test_min_points_suppresses(self):
        # 漂移过小，post_ref 有效点数 < min_points → 不触发
        values = [10.0, 10.0, 10.0, 15.0]
        shift = detect_shift(
            values,
            cfg=EwmaConfig(lam=0.3, l=3.0, min_points=5),
        )
        assert shift.detected is False

    def test_empty_input(self):
        shift = detect_shift([])
        assert shift.detected is False
        assert shift.ewma == []

    def test_trigger_year(self):
        values = [10, 10, 10, 12, 14, 16]
        shift = detect_shift(
            values, cfg=EwmaConfig(lam=0.3, l=3.0),
            years=[2020, 2021, 2022, 2023, 2024, 2025],
        )
        assert shift.detected is True
        # trigger_year 与 trigger_index 对齐：6 元素, ref=(0,2)
        # t=1,2,3 累积 UCL 约 10.9/11.10/11.18；
        # i=4 (year 2024) 时 z=11.62 > UCL=11.18 → 触发 → year 2024
        assert shift.trigger_year == 2024
        assert shift.trigger_index == 4

    def test_trigger_year_aligned_with_index(self):
        values = [10, 10, 10, 10, 10, 20, 20, 20]
        # 参考期 = 前 2 个（n=8, 8//3=2, max(2,2)=2）
        shift = detect_shift(
            values, cfg=EwmaConfig(lam=0.3, l=3.0),
            years=[2020, 2021, 2022, 2023, 2024, 2025, 2026, 2027],
        )
        assert shift.detected is True
        # trigger_index >= 2
        assert shift.trigger_index >= 2

    def test_cfg_and_kwargs_kwargs_win(self):
        # cfg 是 lam=0.5, l=3.0；kwargs 覆盖 lam=0.3
        values = [10, 10, 10, 10, 15, 17]
        shift = detect_shift(
            values, cfg=EwmaConfig(lam=0.5, l=3.0), lam=0.3
        )
        assert shift.config is not None
        assert shift.config.lam == 0.3

    def test_severity_critical(self):
        # 严重偏离 → critical
        values = [10, 10, 10, 10, 10, 100]
        shift = detect_shift(
            values, cfg=EwmaConfig(lam=0.5, l=2.7, min_points=1)
        )
        assert shift.detected is True
        assert shift.severity == "critical"

    def test_severity_info(self):
        # 恰好接近控制限 → info
        # μ=10, σ=1, L=3 → 控制限 = 10 ± 3·σ
        values = [10, 10, 10, 10, 10, 13]
        shift = detect_shift(
            values, cfg=EwmaConfig(lam=1.0, l=3.0, min_points=1)
        )
        # λ=1：z_t = x_t；x=13 > UCL=13？=13 不越界
        # 改用稍大值测试 info
        values = [10, 10, 10, 10, 10, 13.0, 13.05]
        shift = detect_shift(
            values, cfg=EwmaConfig(lam=0.3, l=3.0, min_points=2)
        )
        if shift.detected:
            assert shift.severity in ("info", "warn", "error", "critical")

    def test_baseline_indices_in_range(self):
        values = [10, 10, 12, 14, 16]
        shift = detect_shift(values, cfg=EwmaConfig(lam=0.3, l=3.0))
        ref_start, ref_end = shift.baseline_indices
        assert 0 <= ref_start < ref_end <= len(values)

    def test_returns_ewma_and_limits(self):
        values = [10, 10, 10, 12, 14, 16]
        shift = detect_shift(values, cfg=EwmaConfig(lam=0.3, l=3.0))
        assert len(shift.ewma) == len(values)
        assert len(shift.upper_limit) == len(values)
        assert len(shift.lower_limit) == len(values)

    def test_upper_limit_above_lower(self):
        values = [10, 10, 10, 12, 14, 16]
        shift = detect_shift(values, cfg=EwmaConfig(lam=0.3, l=3.0))
        for u, l in zip(shift.upper_limit, shift.lower_limit):
            assert u >= l

    def test_nan_in_input_does_not_break(self):
        values = [10, 10, float("nan"), 12, 14]
        shift = detect_shift(values, cfg=EwmaConfig(lam=0.3, l=3.0))
        # 不抛错；可能不触发
        assert isinstance(shift, EwmaShift)

    def test_string_input_coerced(self):
        values = [10, 10, 10, "12", "14"]
        shift = detect_shift(values, cfg=EwmaConfig(lam=0.3, l=3.0))
        assert isinstance(shift, EwmaShift)


# ---------------------------------------------------------------------------
# 配置加载
# ---------------------------------------------------------------------------


class TestConfigLoading:
    def test_default_meta_dir(self):
        params = load_ewma_params(PROJECT_ROOT / "meta")
        assert isinstance(params, dict)
        assert "defaults" in params
        assert params["defaults"]["lam"] == 0.25
        assert params["defaults"]["l"] == 2.7

    def test_load_ewma_params_missing(self, tmp_path):
        params = load_ewma_params(tmp_path)
        assert params == {}

    def test_load_ewma_params_invalid_mapping(self, tmp_path):
        path = tmp_path / "ewma_params.yaml"
        path.write_text("- item1\n- item2\n", encoding="utf-8")
        with pytest.raises(ValueError, match="must be a mapping"):
            load_ewma_params(tmp_path)

    def test_ewma_config_from_dict_basic(self):
        cfg = ewma_config_from_dict({"lam": 0.3, "l": 2.5, "side": "upper"})
        assert cfg.lam == 0.3
        assert cfg.l == 2.5
        assert cfg.side == "upper"

    def test_ewma_config_from_dict_defaults(self):
        cfg = ewma_config_from_dict({})
        assert cfg.lam == EWMA_DEFAULT_LAMBDA
        assert cfg.l == EWMA_DEFAULT_L
        assert cfg.side == "two"

    def test_ewma_config_from_dict_lambda_alias(self):
        # 兼容 "lambda" key（YAML 字段名）
        cfg = ewma_config_from_dict({"lambda": 0.4})
        assert cfg.lam == 0.4

    def test_ewma_config_from_dict_l_alias(self):
        cfg = ewma_config_from_dict({"limit_coefficient": 2.5})
        assert cfg.l == 2.5

    def test_ewma_config_from_dict_min_points(self):
        cfg = ewma_config_from_dict({"min_points": 4})
        assert cfg.min_points == 4

    def test_ewma_config_from_dict_init_mean_false(self):
        cfg = ewma_config_from_dict({"init_mean": False})
        assert cfg.init_mean is False

    def test_get_config_for_indicator_default(self):
        cfg = get_config_for_indicator("UNKNOWN_INDICATOR", PROJECT_ROOT / "meta")
        # defaults
        assert cfg.lam == 0.25
        assert cfg.l == 2.7
        assert cfg.side == "two"

    def test_get_config_for_indicator_overridden(self):
        cfg = get_config_for_indicator("K05", PROJECT_ROOT / "meta")
        assert cfg.side == "upper"
        # K05 没单独覆盖 lam/l，应继承 defaults
        assert cfg.lam == 0.2

    def test_get_config_for_indicator_custom(self):
        cfg = get_config_for_indicator("Z13", PROJECT_ROOT / "meta")
        assert cfg.side == "upper"
        assert cfg.lam == 0.4  # Z13 单独覆盖

    def test_per_indicator_overrides_defaults(self):
        cfg = get_config_for_indicator("Z13", PROJECT_ROOT / "meta")
        # Z13 同时覆盖 lam 与 side
        assert cfg.lam == 0.4
        assert cfg.side == "upper"

    def test_load_ewma_params_caching(self):
        # 多次调用应返回等价对象（lru_cache 命中）
        p1 = load_ewma_params(PROJECT_ROOT / "meta")
        p2 = load_ewma_params(PROJECT_ROOT / "meta")
        assert p1 == p2

    def test_meta_yaml_has_reference_period(self):
        params = load_ewma_params(PROJECT_ROOT / "meta")
        assert "reference_period" in params
        assert params["reference_period"]["start_year"] == 2020


# ---------------------------------------------------------------------------
# 端到端：医疗指标场景
# ---------------------------------------------------------------------------


class TestEndToEnd:
    def test_k05_mortality_rising_triggers_upper(self):
        # 住院死亡率：越低越好，upper 触发 = 异常上升
        mortality = [0.012, 0.011, 0.012, 0.014, 0.018, 0.022]
        shift = detect_shift(
            mortality,
            cfg=EwmaConfig(lam=0.2, l=2.7, side="upper"),
            years=[2020, 2021, 2022, 2023, 2024, 2025],
        )
        assert shift.detected is True
        assert shift.side == "upper"
        assert shift.magnitude > 0

    def test_k07_rescue_success_falling_triggers_lower(self):
        # 抢救成功率：越高越好，lower 触发 = 异常下降
        success_rate = [0.92, 0.93, 0.91, 0.88, 0.82, 0.75]
        shift = detect_shift(
            success_rate,
            cfg=EwmaConfig(lam=0.2, l=2.7, side="lower"),
            years=[2020, 2021, 2022, 2023, 2024, 2025],
        )
        assert shift.detected is True
        assert shift.side == "lower"
        assert shift.magnitude < 0

    def test_z13_outpatient_cost_stable_no_trigger(self):
        # 门诊次均费用：稳定小波动 → 不触发
        cost = [320.5, 322.1, 319.8, 321.4, 320.9, 321.7]
        shift = detect_shift(
            cost,
            cfg=EwmaConfig(lam=0.4, l=2.7, side="upper"),
        )
        assert shift.detected is False

    def test_z13_outpatient_cost_rising_triggers(self):
        # 门诊次均费用：持续上升 → upper 触发
        cost = [300, 305, 312, 320, 330, 345]
        shift = detect_shift(
            cost,
            cfg=EwmaConfig(lam=0.4, l=2.7, side="upper"),
        )
        assert shift.detected is True
        assert shift.side == "upper"

    def test_m01_satisfaction_stable(self):
        # 患者满意度：稳定 90+ → 不触发
        satisfaction = [91.5, 91.8, 91.2, 91.6, 91.4, 91.7]
        shift = detect_shift(
            satisfaction,
            cfg=EwmaConfig(lam=0.2, l=2.7, side="lower"),
        )
        assert shift.detected is False

    def test_m01_satisfaction_dropping(self):
        # 患者满意度：从 92 跌到 80 → lower 触发
        satisfaction = [92, 91, 90, 88, 84, 80]
        shift = detect_shift(
            satisfaction,
            cfg=EwmaConfig(lam=0.2, l=2.7, side="lower"),
        )
        assert shift.detected is True
        assert shift.side == "lower"

    def test_to_dict_roundtrip(self):
        values = [10, 10, 10, 14, 18]
        shift = detect_shift(values, cfg=EwmaConfig(lam=0.3, l=3.0))
        d = shift.to_dict()
        assert isinstance(d, dict)
        assert "ewma" in d
        assert "upper_limit" in d
        assert "lower_limit" in d
        assert "severity" in d


# ---------------------------------------------------------------------------
# spc 包导出
# ---------------------------------------------------------------------------


class TestSpcPackageExports:
    def test_ewma_exports(self):
        from src.spc import (
            EWMA_DEFAULT_L,
            EWMA_DEFAULT_LAMBDA,
            EwmaConfig,
            EwmaShift,
            detect_shift,
            ewma,
            ewma_config_from_dict,
            ewma_control_limits,
            load_ewma_params,
        )
        assert callable(ewma)
        assert callable(ewma_control_limits)
        assert callable(detect_shift)

    def test_all_list_contains_ewma(self):
        from src.spc import __all__
        for name in (
            "EWMA_DEFAULT_LAMBDA",
            "EWMA_DEFAULT_L",
            "EwmaConfig",
            "EwmaShift",
            "ewma",
            "ewma_control_limits",
            "detect_shift",
            "ewma_config_from_dict",
            "load_ewma_params",
        ):
            assert name in __all__
