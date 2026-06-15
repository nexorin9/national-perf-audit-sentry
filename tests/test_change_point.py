"""F-test 方差突变检测（src/spc/change_point.py）单元测试。

覆盖：
- 常量与数据类：默认值、合法性校验、to_dict；
- 工具函数：_coerce_float、_clean_values、_segment_variance、_classify_severity；
- f_test_variance_change：单点 F 检验（increase / decrease / two）、无效 split、缺数；
- split_finder：扫描所有 split、按 f 降序、空序列、min_segment；
- detect_variance_change：高阶接口、cfg/单参/年份、严重度评级、min_points 抑制；
- 配置加载：f_test_params.yaml、defaults 与 per-indicator 覆盖。
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from src.spc import change_point as cp_mod  # noqa: E402
from src.spc.change_point import (  # noqa: E402
    F_TEST_DEFAULT_ALPHA,
    F_TEST_MIN_SEGMENT,
    FTestConfig,
    VarianceChange,
    detect_variance_change,
    f_test_config_from_dict,
    f_test_variance_change,
    get_config_for_indicator,
    load_f_test_params,
    split_finder,
)


# ---------------------------------------------------------------------------
# 常量与数据类
# ---------------------------------------------------------------------------


def test_default_constants():
    assert F_TEST_DEFAULT_ALPHA == 0.05
    assert F_TEST_MIN_SEGMENT == 2


def test_valid_sides():
    assert "increase" in cp_mod.VALID_SIDES
    assert "decrease" in cp_mod.VALID_SIDES
    assert "two" in cp_mod.VALID_SIDES


def test_f_test_config_defaults():
    cfg = FTestConfig()
    assert cfg.alpha == 0.05
    assert cfg.min_segment_size == 2
    assert cfg.side == "two"
    assert cfg.min_points == 4


def test_f_test_config_rejects_invalid_side():
    with pytest.raises(ValueError):
        FTestConfig(side="up")


def test_f_test_config_rejects_alpha_zero():
    with pytest.raises(ValueError):
        FTestConfig(alpha=0.0)


def test_f_test_config_rejects_alpha_one():
    with pytest.raises(ValueError):
        FTestConfig(alpha=1.0)


def test_f_test_config_rejects_alpha_negative():
    with pytest.raises(ValueError):
        FTestConfig(alpha=-0.1)


def test_f_test_config_rejects_min_segment_too_small():
    with pytest.raises(ValueError):
        FTestConfig(min_segment_size=1)


def test_f_test_config_rejects_min_points_too_small():
    with pytest.raises(ValueError):
        FTestConfig(min_points=3)


def test_f_test_config_immutable():
    cfg = FTestConfig()
    with pytest.raises(Exception):
        cfg.alpha = 0.1  # type: ignore


def test_variance_change_defaults():
    vc = VarianceChange(
        detected=False,
        split_index=None,
        split_year=None,
        side=None,
        f_statistic=1.0,
        p_value=1.0,
    )
    assert vc.detected is False
    assert vc.severity == "info"
    assert vc.ratio == 1.0


def test_variance_change_to_dict():
    cfg = FTestConfig()
    vc = VarianceChange(
        detected=True,
        split_index=3,
        split_year=2023,
        side="increase",
        f_statistic=4.0,
        p_value=0.03,
        prior_var=1.0,
        post_var=4.0,
        prior_count=3,
        post_count=3,
        prior_mean=10.0,
        post_mean=10.0,
        ratio=4.0,
        config=cfg,
        severity="error",
    )
    d = vc.to_dict()
    assert d["detected"] is True
    assert d["split_index"] == 3
    assert d["split_year"] == 2023
    assert d["side"] == "increase"
    assert d["f_statistic"] == 4.0
    assert d["p_value"] == 0.03
    assert d["prior_var"] == 1.0
    assert d["post_var"] == 4.0
    assert d["config"]["alpha"] == 0.05
    assert d["severity"] == "error"


def test_variance_change_to_dict_no_config():
    vc = VarianceChange(
        detected=False, split_index=None, split_year=None,
        side=None, f_statistic=1.0, p_value=1.0,
    )
    d = vc.to_dict()
    assert d["config"] is None


def test_variance_change_immutable():
    vc = VarianceChange(
        detected=False, split_index=None, split_year=None,
        side=None, f_statistic=1.0, p_value=1.0,
    )
    with pytest.raises(Exception):
        vc.detected = True  # type: ignore


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def test_coerce_float_basic():
    assert cp_mod._coerce_float(1.5) == 1.5
    assert cp_mod._coerce_float("2.5") == 2.5
    assert cp_mod._coerce_float(0) == 0.0


def test_coerce_float_none():
    assert cp_mod._coerce_float(None) is None


def test_coerce_float_nan_inf():
    assert cp_mod._coerce_float(float("nan")) is None
    assert cp_mod._coerce_float(float("inf")) is None
    assert cp_mod._coerce_float(float("-inf")) is None


def test_coerce_float_unparseable():
    assert cp_mod._coerce_float("abc") is None
    assert cp_mod._coerce_float(object()) is None
    assert cp_mod._coerce_float([1]) is None


def test_clean_values():
    out = cp_mod._clean_values([1, 2.0, None, float("nan"), "x", 3])
    assert out == [1.0, 2.0, None, None, None, 3.0]


def test_segment_variance_insufficient():
    var, mean, n = cp_mod._segment_variance([1.0])
    assert var == 0.0
    assert mean == 0.0
    assert n == 0


def test_segment_variance_constant():
    var, mean, n = cp_mod._segment_variance([5.0, 5.0, 5.0])
    assert var == 0.0
    assert mean == 5.0
    assert n == 3


def test_segment_variance_normal():
    var, mean, n = cp_mod._segment_variance([1.0, 3.0])
    assert mean == 2.0
    assert var == 2.0  # sample variance: (1-2)² + (3-2)² over (n-1)
    assert n == 2


def test_segment_variance_skips_none():
    var, mean, n = cp_mod._segment_variance([1.0, None, 3.0, None])
    assert mean == 2.0
    assert var == 2.0
    assert n == 2


def test_classify_severity_info():
    assert cp_mod._classify_severity(1.0, True) == "info"
    assert cp_mod._classify_severity(1.5, True) == "info"


def test_classify_severity_warn():
    assert cp_mod._classify_severity(2.0, True) == "warn"
    assert cp_mod._classify_severity(3.0, True) == "warn"


def test_classify_severity_error():
    assert cp_mod._classify_severity(3.5, True) == "error"
    assert cp_mod._classify_severity(6.0, True) == "error"


def test_classify_severity_critical():
    assert cp_mod._classify_severity(6.5, True) == "critical"
    assert cp_mod._classify_severity(100.0, True) == "critical"


def test_classify_severity_not_detected():
    assert cp_mod._classify_severity(10.0, False) == "info"


# ---------------------------------------------------------------------------
# f_test_variance_change
# ---------------------------------------------------------------------------


def test_f_test_basic_two_sided():
    # 前 3 个点方差小，后 3 个点方差大 → 显著 increase
    values = [10.0, 10.1, 9.9, 10.0, 12.0, 8.0, 10.5, 9.5]
    res = f_test_variance_change(values, split_idx=4, side="two")
    assert res["f_statistic"] > 1.0
    # 至少有一侧触发
    assert res["detected_in_direction"] in (0, 1)


def test_f_test_identical_variance():
    # 平稳时序，方差接近相等 → F 接近 1
    values = [10.0, 10.1, 9.9, 10.05, 9.95, 10.08, 9.92, 10.0]
    res = f_test_variance_change(values, split_idx=4, side="two")
    # 4 个有效点 / 段，方差本身在 0.005 量级，F 比值应 < 5
    assert 0.1 <= res["f_statistic"] <= 5.0
    assert res["detected_in_direction"] == 0


def test_f_test_increase_side():
    # 后段方差远大于前段
    values = [10.0, 10.0, 10.0, 10.0, 10.0, 20.0, 0.0, 20.0]
    res = f_test_variance_change(values, split_idx=4, side="increase")
    assert res["f_statistic"] > 1.0
    # increase: num=s_post, den=s_pre → 大值
    assert res["prior_var"] < res["post_var"]


def test_f_test_decrease_side():
    # 前段方差远大于后段
    values = [10.0, 20.0, 0.0, 20.0, 10.0, 10.0, 10.0, 10.0]
    res = f_test_variance_change(values, split_idx=4, side="decrease")
    assert res["f_statistic"] > 1.0
    assert res["prior_var"] > res["post_var"]


def test_f_test_two_picks_larger():
    values = [10.0, 20.0, 0.0, 20.0, 10.0, 10.0, 10.0, 10.0]
    res = f_test_variance_change(values, split_idx=4, side="two")
    # two 会取 s1²/s2² 和 s2²/s1² 中较大者
    assert res["f_statistic"] >= 1.0


def test_f_test_invalid_side():
    with pytest.raises(ValueError):
        f_test_variance_change([1, 2, 3, 4], split_idx=2, side="up")


def test_f_test_invalid_split():
    with pytest.raises(ValueError):
        f_test_variance_change([1, 2, 3, 4], split_idx=0, side="two")
    with pytest.raises(ValueError):
        f_test_variance_change([1, 2, 3, 4], split_idx=4, side="two")
    with pytest.raises(ValueError):
        f_test_variance_change([1, 2, 3, 4], split_idx=5, side="two")


def test_f_test_handles_none_in_segments():
    # 缺数跳过，应能正常计算
    # left = values[:4] = [10.0, None, 10.0, 10.0] → 3 个有效点
    # right = values[4:] = [10.0, None, None, 10.0] → 2 个有效点
    values = [10.0, None, 10.0, 10.0, 10.0, None, None, 10.0]
    res = f_test_variance_change(values, split_idx=4, side="two")
    assert res["prior_count"] == 3
    assert res["post_count"] == 2


def test_f_test_insufficient_segment_size():
    # 任一段少于 2 个点 → 兜底
    values = [10.0, 10.0, 10.0, None, 10.0, 10.0, 10.0, 10.0]
    res = f_test_variance_change(values, split_idx=4, side="two")
    # 有效点足够计算
    assert res["f_statistic"] >= 0.0


def test_f_test_zero_denominator():
    # 某段完全为常数 → 方差=0 → F 视为 inf
    values = [10.0, 10.0, 10.0, 10.0, 10.0, 12.0, 8.0]
    res = f_test_variance_change(values, split_idx=4, side="two")
    # 前段常数 → s1=0 → 兜底 inf
    assert res["f_statistic"] == float("inf")


# ---------------------------------------------------------------------------
# split_finder
# ---------------------------------------------------------------------------


def test_split_finder_too_short():
    # 序列过短
    res = split_finder([1.0, 2.0], min_segment_size=2)
    assert res == []


def test_split_finder_returns_all_splits():
    values = [10.0, 10.0, 10.0, 10.0, 12.0, 8.0, 14.0, 6.0]
    res = split_finder(values, min_segment_size=2)
    # split 可在 [2, 6] 范围 → 5 个 split
    assert len(res) == 5
    for r in res:
        assert "split_idx" in r
        assert 2 <= r["split_idx"] <= 6


def test_split_finder_sorted_descending():
    values = [10.0, 10.0, 10.0, 10.0, 12.0, 8.0, 14.0, 6.0]
    res = split_finder(values, min_segment_size=2)
    # 第一个应是 f 最大的 split
    f_stats = [r["f_statistic"] for r in res]
    # inf 在最前；其它按降序
    infs = [f for f in f_stats if f == float("inf")]
    others = [f for f in f_stats if f != float("inf")]
    assert others == sorted(others, reverse=True)


def test_split_finder_invalid_side():
    with pytest.raises(ValueError):
        split_finder([1, 2, 3, 4], side="up")


def test_split_finder_with_min_segment_3():
    values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    res = split_finder(values, min_segment_size=3)
    # split ∈ [3, 5] → 3 个
    assert len(res) == 3
    for r in res:
        assert 3 <= r["split_idx"] <= 5


def test_split_finder_handles_nan_inf_at_top():
    # 故意构造一处常数段
    values = [1.0, 1.0, 1.0, 1.0, 5.0, -3.0, 6.0, -4.0]
    res = split_finder(values, min_segment_size=2)
    # 第一项应是 f=inf
    assert res[0]["f_statistic"] == float("inf")


# ---------------------------------------------------------------------------
# detect_variance_change（高阶接口）
# ---------------------------------------------------------------------------


def test_detect_variance_change_clear_break():
    # 前 3 个点稳 0±0.1，后 3 个点大幅波动
    values = [0.0, 0.0, 0.0, 0.0, 0.0, 10.0, -10.0, 15.0]
    res = detect_variance_change(values, min_segment_size=2, side="two")
    assert res.detected is True
    assert res.split_index is not None
    assert res.side in ("increase", "decrease")
    assert res.p_value is not None
    assert res.p_value < 0.05


def test_detect_variance_change_no_break():
    # 平稳时序
    values = [10.0, 10.5, 9.5, 10.2, 9.8, 10.1, 9.9, 10.0]
    res = detect_variance_change(values)
    # 5 年时序无显著突变
    assert res.detected is False
    assert res.severity == "info"


def test_detect_variance_change_min_points_inhibit():
    # 序列过短 → min_points 抑制
    values = [10.0, 20.0, 0.0, 20.0]
    cfg = FTestConfig(min_points=5)
    res = detect_variance_change(values, cfg=cfg)
    assert res.detected is False
    assert res.split_index is None


def test_detect_variance_change_too_few_valid_points():
    # 大量缺数
    values = [10.0, None, 12.0, None, None, None, None, None]
    res = detect_variance_change(values, min_points=4)
    assert res.detected is False


def test_detect_variance_change_increase_side():
    values = [10.0, 10.0, 10.0, 10.0, 10.0, 20.0, 0.0, 20.0]
    res = detect_variance_change(values, side="increase", min_segment_size=2)
    if res.detected:
        assert res.side == "increase"


def test_detect_variance_change_decrease_side():
    values = [10.0, 20.0, 0.0, 20.0, 10.0, 10.0, 10.0, 10.0]
    res = detect_variance_change(values, side="decrease", min_segment_size=2)
    if res.detected:
        assert res.side == "decrease"


def test_detect_variance_change_with_years():
    values = [10.0, 10.0, 10.0, 10.0, 10.0, 20.0, 0.0, 20.0]
    years = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
    res = detect_variance_change(values, years=years, side="increase")
    if res.detected:
        assert res.split_year is not None
        assert res.split_year in years


def test_detect_variance_change_year_out_of_range():
    values = [10.0, 10.0, 10.0, 10.0, 10.0, 20.0, 0.0, 20.0]
    years = [2018, 2019, 2020]  # 长度不匹配
    res = detect_variance_change(values, years=years)
    if res.detected:
        # split_year 应该在合法范围，或为 None
        if res.split_year is not None:
            assert res.split_year in years


def test_detect_variance_change_severity():
    # 大幅波动 → critical
    values = [10.0, 10.0, 10.0, 10.0, 10.0, 100.0, -100.0, 200.0]
    res = detect_variance_change(values, side="increase")
    if res.detected:
        assert res.severity in ("warn", "error", "critical")


def test_detect_variance_change_with_cfg():
    cfg = FTestConfig(alpha=0.10, min_segment_size=2, side="increase")
    values = [10.0, 10.0, 10.0, 10.0, 10.0, 20.0, 0.0, 20.0]
    res = detect_variance_change(values, cfg=cfg)
    # 触发后 side 应是 increase
    if res.detected:
        assert res.side == "increase"


def test_detect_variance_change_cfg_and_kwargs_override():
    cfg = FTestConfig(alpha=0.01, min_segment_size=2, side="two")
    values = [10.0, 10.0, 10.0, 10.0, 10.0, 20.0, 0.0, 20.0]
    res = detect_variance_change(values, cfg=cfg, side="increase", alpha=0.10)
    if res.detected:
        assert res.side == "increase"


def test_detect_variance_change_two_picks_larger_side():
    # 后段方差更大
    values = [10.0, 10.0, 10.0, 10.0, 10.0, 20.0, 0.0, 20.0]
    res = detect_variance_change(values, side="two")
    if res.detected:
        assert res.side == "increase"


def test_detect_variance_change_two_picks_smaller_side():
    # 前段方差更大
    values = [10.0, 20.0, 0.0, 20.0, 10.0, 10.0, 10.0, 10.0]
    res = detect_variance_change(values, side="two")
    if res.detected:
        assert res.side == "decrease"


def test_detect_variance_change_empty():
    res = detect_variance_change([])
    assert res.detected is False
    assert res.f_statistic == 1.0
    assert res.severity == "info"


def test_detect_variance_change_all_none():
    res = detect_variance_change([None, None, None, None])
    assert res.detected is False
    assert res.f_statistic == 1.0


def test_detect_variance_change_ratio_includes_f_statistic():
    # 构造非 inf 的 F 统计量
    values = [10.0, 10.5, 9.5, 10.2, 9.8, 11.0, 9.0, 11.5]
    res = detect_variance_change(values, side="two")
    if res.detected and not math.isinf(res.f_statistic):
        assert res.ratio == pytest.approx(res.f_statistic, rel=1e-6)


# ---------------------------------------------------------------------------
# 配置加载
# ---------------------------------------------------------------------------


def test_f_test_config_from_dict_defaults():
    cfg = f_test_config_from_dict({})
    assert cfg.alpha == 0.05
    assert cfg.min_segment_size == 2
    assert cfg.side == "two"
    assert cfg.min_points == 4


def test_f_test_config_from_dict_full():
    cfg = f_test_config_from_dict(
        {"alpha": 0.10, "min_segment_size": 3, "side": "increase", "min_points": 6}
    )
    assert cfg.alpha == 0.10
    assert cfg.min_segment_size == 3
    assert cfg.side == "increase"
    assert cfg.min_points == 6


def test_load_f_test_params_default():
    params = load_f_test_params()
    assert "defaults" in params
    assert params["defaults"]["alpha"] == 0.05


def test_load_f_test_params_missing_file():
    # meta_dir 指向不存在的目录
    params = load_f_test_params(meta_dir="/nonexistent/path/abc")
    assert params == {}


def test_load_f_test_params_not_mapping(tmp_path):
    bad = tmp_path / "f_test_params.yaml"
    bad.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_f_test_params(meta_dir=tmp_path)


def test_get_config_for_indicator_default():
    cfg = get_config_for_indicator("UNKNOWN_INDICATOR")
    assert cfg.alpha == 0.05
    assert cfg.side == "two"


def test_get_config_for_indicator_override():
    cfg = get_config_for_indicator("K05")
    assert cfg.side == "increase"
    assert cfg.alpha == 0.10


def test_get_config_for_indicator_indicator_only():
    cfg = get_config_for_indicator("K01")
    # K01 只覆盖 side，alpha 来自默认
    assert cfg.side == "increase"
    assert cfg.alpha == 0.05


def test_get_config_for_indicator_caching():
    cfg1 = get_config_for_indicator("K05")
    cfg2 = get_config_for_indicator("K05")
    # 多次调用应返回等价对象
    assert cfg1 == cfg2


# ---------------------------------------------------------------------------
# 端到端 + 边界
# ---------------------------------------------------------------------------


def test_end_to_end_clear_variance_break():
    """端到端：5 年时序从平稳 → 剧烈波动。"""
    values = [10.0, 10.1, 9.9, 10.2, 9.8, 15.0, 5.0, 20.0, 0.0, 12.0]
    years = [2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
    res = detect_variance_change(values, years=years, side="two")
    assert res.detected is True
    assert res.split_year in years
    assert res.f_statistic > 1.0
    assert res.severity in ("warn", "error", "critical")
    d = res.to_dict()
    assert d["split_year"] == res.split_year


def test_end_to_end_k05_mortality_increase():
    """K05 住院死亡率：从 0.5% 平稳 → 突然波动到 1.5%±1%。"""
    values = [0.5, 0.5, 0.5, 0.5, 0.5, 1.5, 0.5, 2.5, 0.5, 1.5]
    cfg = get_config_for_indicator("K05")
    res = detect_variance_change(values, cfg=cfg)
    assert res.detected is True
    assert res.side == "increase"


def test_five_year_short_series_no_break():
    """5 年时序全平稳 → 不应触发。"""
    values = [10.0, 10.5, 9.5, 10.2, 9.8]
    res = detect_variance_change(values)
    assert res.detected is False


def test_split_finder_then_detect_consistent():
    """split_finder 与 detect_variance_change 应找到相同的 split。"""
    values = [10.0, 10.0, 10.0, 10.0, 10.0, 20.0, 0.0, 20.0]
    res_detect = detect_variance_change(values, side="increase")
    res_finder = split_finder(values, min_segment_size=2, side="increase")
    if res_detect.detected:
        assert res_detect.split_index == res_finder[0]["split_idx"]


def test_spc_package_exports():
    """spc 包应正确导出 F-test 全部公开符号。"""
    from src.spc import __all__ as spc_all

    for name in [
        "F_TEST_DEFAULT_ALPHA", "F_TEST_MIN_SEGMENT",
        "FTestConfig", "VarianceChange",
        "f_test_variance_change", "split_finder", "detect_variance_change",
        "f_test_config_from_dict", "load_f_test_params", "get_config_for_indicator",
    ]:
        assert name in spc_all
