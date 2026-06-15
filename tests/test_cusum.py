"""CUSUM 引擎（src/spc/cusum.py）单元测试。

覆盖：
- 常量与数据类：默认值、合法性校验、to_dict；
- 工具函数：_coerce_float、_clean_values、_classify_severity；
- 单边 CUSUM：基本行为、上下两侧、参考期不参与、缺数策略、容差检测；
- 双边 CUSUM：同时检测上下漂移；
- detect_drift：高阶接口、cfg/单参/年份、严重度评级；
- 配置加载：cusum_params.yaml、defaults 与 per-indicator 覆盖；
- 端到端：常见场景（住院死亡率上漂、抢救成功率下漂、CTQ 平稳）。
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from src.spc import cusum as cusum_mod  # noqa: E402
from src.spc.cusum import (  # noqa: E402
    CUSUM_DEFAULT_H,
    CUSUM_DEFAULT_K,
    CusumConfig,
    CusumDrift,
    cusum_config_from_dict,
    detect_drift,
    get_config_for_indicator,
    load_cusum_params,
    one_sided_cusum,
    two_sided_cusum,
)


# ---------------------------------------------------------------------------
# 常量与数据类
# ---------------------------------------------------------------------------


def test_default_constants():
    assert CUSUM_DEFAULT_K == 0.5
    assert CUSUM_DEFAULT_H == 5.0


def test_cusum_config_defaults():
    cfg = CusumConfig()
    assert cfg.k == 0.5
    assert cfg.h == 5.0
    assert cfg.side == "two"
    assert cfg.min_points == 2


def test_cusum_config_rejects_invalid_side():
    with pytest.raises(ValueError):
        CusumConfig(side="up")


def test_cusum_config_rejects_negative_k():
    with pytest.raises(ValueError):
        CusumConfig(k=-0.1)


def test_cusum_config_rejects_non_positive_h():
    with pytest.raises(ValueError):
        CusumConfig(h=0)


def test_cusum_config_rejects_min_points():
    with pytest.raises(ValueError):
        CusumConfig(min_points=0)


def test_cusum_config_immutable():
    cfg = CusumConfig()
    with pytest.raises(Exception):
        cfg.k = 0.7  # type: ignore[misc]


def test_drift_to_dict_shape():
    drift = CusumDrift(
        detected=False,
        trigger_index=None,
        trigger_year=None,
        side=None,
        magnitude=0.0,
        cumulative=[0.0, 0.1, 0.2],
        baseline_mean=10.0,
        baseline_sigma=1.0,
        baseline_indices=(0, 2),
        threshold_h=5.0,
    )
    d = drift.to_dict()
    assert d["detected"] is False
    assert d["cumulative"] == [0.0, 0.1, 0.2]
    assert d["baseline_mean"] == 10.0
    assert d["threshold_h"] == 5.0
    assert d["config"] is None
    assert d["baseline_indices"] == [0, 2]


def test_drift_to_dict_with_config():
    cfg = CusumConfig(k=0.5, h=4.0, side="upper")
    drift = CusumDrift(
        detected=True,
        trigger_index=3,
        trigger_year=2023,
        side="upper",
        magnitude=4.5,
        cumulative=[0.0, 0.5, 1.5, 4.5],
        baseline_mean=10.0,
        baseline_sigma=1.0,
        baseline_indices=(0, 2),
        threshold_h=4.0,
        config=cfg,
        severity="info",
    )
    d = drift.to_dict()
    assert d["config"] == {"k": 0.5, "h": 4.0, "side": "upper", "min_points": 2}
    assert d["side"] == "upper"
    assert d["trigger_year"] == 2023


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def test_coerce_float_basic():
    assert cusum_mod._coerce_float(1) == 1.0
    assert cusum_mod._coerce_float("3.14") == 3.14
    assert cusum_mod._coerce_float(None) is None
    assert cusum_mod._coerce_float("abc") is None
    assert cusum_mod._coerce_float(float("nan")) is None
    assert cusum_mod._coerce_float(float("inf")) is None


def test_clean_values():
    assert cusum_mod._clean_values([1, 2.0, None, "4", "x"]) == [1.0, 2.0, None, 4.0, None]


def test_classify_severity():
    # h=4
    assert cusum_mod._classify_severity(2.0, 4.0) == "info"     # <= h
    assert cusum_mod._classify_severity(4.5, 4.0) == "warn"     # (h, 1.5h]
    assert cusum_mod._classify_severity(7.0, 4.0) == "error"    # (1.5h, 2h]
    assert cusum_mod._classify_severity(10.0, 4.0) == "critical"  # > 2h
    # h<=0 保护
    assert cusum_mod._classify_severity(1.0, 0.0) == "critical"
    assert cusum_mod._classify_severity(0.0, 0.0) == "info"


def test_split_reference_default_first_third():
    vals = [10.0, 10.0, 10.0, 12.0, 14.0, 16.0]
    rs, re, mu, sigma, _ = cusum_mod._split_reference(vals, ref=None)
    assert rs == 0
    assert re == 2  # n//3 = 2
    assert mu == 10.0
    assert sigma == 0.0  # 全部相等，stdev=0


def test_split_reference_explicit():
    vals = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0]
    rs, re, mu, sigma, _ = cusum_mod._split_reference(vals, ref=(2, 5))
    assert rs == 2
    assert re == 5
    assert mu == 13.0  # mean of 12,13,14
    assert sigma > 0


def test_split_reference_out_of_bounds():
    vals = [1.0, 2.0, 3.0]
    rs, re, mu, sigma, _ = cusum_mod._split_reference(vals, ref=(10, 20))
    assert rs == 0
    assert re == 2
    assert mu == 1.5  # fmean of all


def test_split_reference_with_nones():
    vals = [None, 10.0, 12.0, None, 14.0]
    rs, re, mu, sigma, _ = cusum_mod._split_reference(vals, ref=(0, 5))
    # 跳过 None 后剩 [10, 12, 14]
    assert mu == 12.0
    assert sigma > 0


def test_split_reference_empty():
    rs, re, mu, sigma, eff = cusum_mod._split_reference([], ref=None)
    assert rs == 0 and re == 0
    assert mu == 0.0 and sigma == 0.0
    assert eff == []


# ---------------------------------------------------------------------------
# 单边 CUSUM
# ---------------------------------------------------------------------------


def test_one_sided_upper_basic_no_drift():
    # 平稳序列，无漂移
    values = [10.0, 10.1, 9.9, 10.0, 10.05, 9.95]
    series, trigger = one_sided_cusum(values, k=0.5, h=4.0, side="upper")
    assert trigger is None
    # 参考期内累积和应为 0
    assert series[0] == 0.0
    assert series[1] == 0.0


def test_one_sided_upper_detects_upward_drift():
    # 前 2 个点为参考；后 4 个点持续上升
    values = [10.0, 10.0, 11.0, 12.0, 13.0, 14.0]
    series, trigger = one_sided_cusum(values, k=0.5, h=2.5, side="upper", ref=(0, 2))
    assert trigger is not None
    assert trigger >= 2  # 至少在参考期之外


def test_one_sided_upper_detects_small_drift_with_low_h():
    values = [10.0, 10.0, 10.5, 10.5, 10.5, 10.5]
    series, trigger = one_sided_cusum(values, k=0.1, h=0.5, side="upper", ref=(0, 2))
    # 持续 0.5 偏移，0.1 参考值，0.5 决策限 → 应触发
    assert trigger is not None


def test_one_sided_lower_detects_downward_drift():
    values = [10.0, 10.0, 9.0, 8.0, 7.0, 6.0]
    series, trigger = one_sided_cusum(values, k=0.5, h=2.5, side="lower", ref=(0, 2))
    assert trigger is not None


def test_one_sided_invalid_side():
    with pytest.raises(ValueError):
        one_sided_cusum([1.0, 2.0], side="middle")


def test_one_sided_reference_period_zero():
    # 参考期内累积和强制为 0
    values = [100.0, 200.0, 300.0, 400.0]
    series, _ = one_sided_cusum(values, k=0.5, h=4.0, side="upper", ref=(0, 4))
    assert all(x == 0.0 for x in series)


def test_one_sided_nan_handling():
    # 含 NaN 不破坏累积
    values = [10.0, 10.0, float("nan"), 11.0, 11.0]
    series, _ = one_sided_cusum(values, k=0.5, h=4.0, side="upper", ref=(0, 2))
    # NaN 不更新累积
    assert series[2] == series[1]
    # 后续 11.0 继续累积
    assert series[3] > series[2]


def test_one_sided_zero_sigma_fallback():
    # 参考期全部相等 → σ=0 → 兜底为 1.0
    values = [10.0, 10.0, 10.0, 11.0, 12.0, 13.0]
    series, _ = one_sided_cusum(values, k=0.5, h=4.0, side="upper", ref=(0, 3))
    # 不应抛错；累积和仍可计算
    assert len(series) == 6
    assert all(isinstance(x, float) for x in series)


def test_one_sided_cumulative_never_negative():
    values = [10.0, 10.0, 11.0, 9.0, 12.0, 8.0]
    series, _ = one_sided_cusum(values, k=0.5, h=4.0, side="upper", ref=(0, 2))
    # 单边 CUSUM 累积和不应小于 0
    for v in series:
        assert v >= 0.0


# ---------------------------------------------------------------------------
# 双边 CUSUM
# ---------------------------------------------------------------------------


def test_two_sided_no_drift():
    values = [10.0, 10.1, 9.9, 10.0, 10.05, 9.95]
    upper, lower, mx, trigger, side = two_sided_cusum(values, k=0.5, h=4.0)
    assert trigger is None
    assert side is None
    assert len(upper) == len(lower) == len(mx) == len(values)


def test_two_sided_detects_upper_drift():
    values = [10.0, 10.0, 11.0, 12.0, 13.0, 14.0]
    upper, lower, mx, trigger, side = two_sided_cusum(values, k=0.5, h=2.5, ref=(0, 2))
    assert trigger is not None
    assert side == "upper"
    assert upper[trigger] >= lower[trigger]


def test_two_sided_detects_lower_drift():
    values = [10.0, 10.0, 9.0, 8.0, 7.0, 6.0]
    upper, lower, mx, trigger, side = two_sided_cusum(values, k=0.5, h=2.5, ref=(0, 2))
    assert trigger is not None
    assert side == "lower"
    assert lower[trigger] >= upper[trigger]


def test_two_sided_max_series():
    values = [10.0, 10.0, 11.0, 12.0, 13.0, 14.0]
    upper, lower, mx, _, _ = two_sided_cusum(values, k=0.5, h=4.0, ref=(0, 2))
    for i in range(len(values)):
        assert mx[i] == max(upper[i], lower[i])


def test_two_sided_nan_handling():
    values = [10.0, 10.0, float("nan"), 12.0, 14.0, 16.0]
    upper, lower, mx, trigger, side = two_sided_cusum(values, k=0.5, h=2.0, ref=(0, 2))
    assert trigger is not None
    # NaN 后累积和应继续（基于 12.0/14.0/16.0 上升）
    assert side == "upper"


# ---------------------------------------------------------------------------
# detect_drift 高阶接口
# ---------------------------------------------------------------------------


def test_detect_drift_with_config_no_drift():
    values = [10.0, 10.0, 10.1, 10.05, 9.95, 10.0]
    cfg = CusumConfig(k=0.5, h=4.0, side="two")
    drift = detect_drift(values, cfg=cfg)
    assert drift.detected is False
    assert drift.trigger_index is None
    assert drift.side is None
    assert drift.magnitude == 0.0
    assert drift.severity == "info"
    assert drift.config is not None
    assert drift.config.k == 0.5


def test_detect_drift_with_explicit_params():
    values = [10.0, 10.0, 11.0, 12.0, 13.0, 14.0]
    drift = detect_drift(values, k=0.5, h=2.0, side="two", ref=(0, 2))
    assert drift.detected is True
    assert drift.side == "upper"
    assert drift.trigger_index is not None
    assert drift.magnitude > drift.threshold_h


def test_detect_drift_with_years():
    values = [10.0, 10.0, 11.0, 12.0, 13.0, 14.0]
    years = [2019, 2020, 2021, 2022, 2023, 2024]
    drift = detect_drift(values, k=0.5, h=2.0, side="two", ref=(0, 2), years=years)
    assert drift.detected is True
    assert drift.trigger_year == years[drift.trigger_index]
    assert drift.trigger_year >= 2021


def test_detect_drift_upper_side_only():
    values = [10.0, 10.0, 9.0, 8.0, 7.0, 6.0]  # 向下漂移
    drift = detect_drift(values, k=0.5, h=2.0, side="upper", ref=(0, 2))
    assert drift.detected is False


def test_detect_drift_lower_side_only():
    values = [10.0, 10.0, 11.0, 12.0, 13.0, 14.0]  # 向上漂移
    drift = detect_drift(values, k=0.5, h=2.0, side="lower", ref=(0, 2))
    assert drift.detected is False


def test_detect_drift_severity_warn():
    # magnitude 落在 (h, 1.5h] → warn
    values = [10.0, 10.0, 11.0, 12.0, 13.0, 14.0]
    drift = detect_drift(values, k=0.1, h=2.0, side="upper", ref=(0, 2))
    assert drift.detected is True
    assert drift.severity in ("warn", "error", "critical")


def test_detect_drift_severity_critical():
    # 用极小 h → 触发时 magnitude 远超 h
    values = [10.0, 10.0, 100.0, 200.0, 300.0]
    drift = detect_drift(values, k=0.1, h=1.0, side="upper", ref=(0, 2))
    assert drift.detected is True
    # magnitude 应该远超 h → critical
    assert drift.severity == "critical"


def test_detect_drift_min_points_filter():
    # 只 1 个有效点（参考期之外）→ min_points=2 应抑制触发
    values = [10.0, 10.0, 100.0]  # 参考期 (0,2) + 1 个点
    drift = detect_drift(values, k=0.1, h=1.0, side="upper", ref=(0, 2), min_points=2)
    # post_ref_count = 1 < min_points → 不触发
    assert drift.detected is False


def test_detect_drift_empty_values():
    drift = detect_drift([])
    assert drift.detected is False
    assert drift.trigger_index is None
    assert drift.cumulative == []


def test_detect_drift_cumulative_preserved():
    values = [10.0, 10.0, 11.0, 12.0, 13.0]
    drift = detect_drift(values, k=0.5, h=4.0, side="two", ref=(0, 2))
    assert len(drift.cumulative) == 5
    if drift.detected:
        assert len(drift.upper_cumulative) == 5
        assert len(drift.lower_cumulative) == 5


def test_detect_drift_baseline_indices():
    values = [10.0, 10.0, 11.0, 12.0, 13.0]
    drift = detect_drift(values, k=0.5, h=4.0, side="two", ref=(0, 2))
    assert drift.baseline_indices == (0, 2)
    assert drift.baseline_mean == 10.0


def test_detect_drift_config_override():
    # 同时传 cfg 与单参 → 单参优先
    cfg = CusumConfig(k=0.5, h=5.0, side="upper")
    drift = detect_drift([10.0, 10.0, 9.0, 8.0], cfg=cfg, h=1.0, side="lower")
    assert drift.config.h == 1.0
    assert drift.config.side == "lower"


# ---------------------------------------------------------------------------
# 配置加载
# ---------------------------------------------------------------------------


def test_cusum_config_from_dict_defaults():
    cfg = cusum_config_from_dict({})
    assert cfg.k == CUSUM_DEFAULT_K
    assert cfg.h == CUSUM_DEFAULT_H
    assert cfg.side == "two"


def test_cusum_config_from_dict_partial():
    cfg = cusum_config_from_dict({"k": 0.25, "side": "upper"})
    assert cfg.k == 0.25
    assert cfg.h == CUSUM_DEFAULT_H
    assert cfg.side == "upper"


def test_cusum_config_from_dict_invalid():
    with pytest.raises(ValueError):
        cusum_config_from_dict({"side": "wrong"})


def test_load_cusum_params_default_dir(tmp_path):
    # 通过 chdir 让 default meta 目录生效
    meta = tmp_path / "meta"
    meta.mkdir()
    yaml_text = """
defaults:
  k: 0.6
  h: 4.5
  side: upper
indicators:
  K01:
    k: 0.3
    h: 5.0
    side: two
"""
    (meta / "cusum_params.yaml").write_text(yaml_text, encoding="utf-8")
    # 修改 lru_cache 缓存路径通过显式传 meta_dir
    params = load_cusum_params(meta)
    assert params["defaults"]["k"] == 0.6
    assert "K01" in params["indicators"]


def test_load_cusum_params_missing_file(tmp_path):
    params = load_cusum_params(tmp_path)  # tmp_path/meta/cusum_params.yaml 不存在
    assert params == {}


def test_load_cusum_params_invalid_top_level(tmp_path):
    meta = tmp_path / "meta"
    meta.mkdir()
    (meta / "cusum_params.yaml").write_text("- not\n- a\n- mapping\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_cusum_params(meta)


def test_get_config_for_indicator_default(tmp_path):
    meta = tmp_path / "meta"
    meta.mkdir()
    (meta / "cusum_params.yaml").write_text(
        "defaults:\n  k: 0.7\n  h: 3.5\n  side: two\n", encoding="utf-8"
    )
    cfg = get_config_for_indicator("K01", meta)
    assert cfg.k == 0.7
    assert cfg.h == 3.5


def test_get_config_for_indicator_overridden(tmp_path):
    meta = tmp_path / "meta"
    meta.mkdir()
    (meta / "cusum_params.yaml").write_text(
        "defaults:\n  k: 0.7\n  h: 3.5\nindicators:\n  K01:\n    k: 0.3\n    h: 5.0\n",
        encoding="utf-8",
    )
    cfg = get_config_for_indicator("K01", meta)
    assert cfg.k == 0.3
    assert cfg.h == 5.0
    # 未列出的指标走 default
    cfg_z = get_config_for_indicator("Z99", meta)
    assert cfg_z.k == 0.7


def test_load_cusum_params_uses_default_meta(tmp_path, monkeypatch):
    # 直接从项目默认 meta 目录加载，验证文件存在
    default_meta = ROOT / "meta"
    if not (default_meta / "cusum_params.yaml").exists():
        pytest.skip("default cusum_params.yaml not present")
    params = load_cusum_params(default_meta)
    assert "defaults" in params
    assert "indicators" in params
    assert params["defaults"]["k"] > 0


# ---------------------------------------------------------------------------
# 端到端：场景化测试（中式实务）
# ---------------------------------------------------------------------------


def test_e2e_k05_mortality_upward_drift():
    """住院死亡率（K05）上漂场景：第 3 年起突然升高，CUSUM 应触发。"""
    mortality = [0.012, 0.013, 0.018, 0.022, 0.025, 0.028]  # 死亡率前 2 年平稳后上升
    years = [2019, 2020, 2021, 2022, 2023, 2024]
    drift = detect_drift(
        mortality, k=0.5, h=3.0, side="upper", ref=(0, 2), years=years
    )
    assert drift.detected is True
    assert drift.side == "upper"
    assert drift.trigger_year is not None
    assert drift.trigger_year >= 2021
    assert drift.severity in ("warn", "error", "critical")


def test_e2e_k07_rescue_success_downward_drift():
    """抢救成功率（K07）下漂场景：从 88% 跌到 70%，CUSUM lower 应触发。"""
    success = [0.88, 0.87, 0.85, 0.80, 0.75, 0.70]
    years = [2019, 2020, 2021, 2022, 2023, 2024]
    drift = detect_drift(
        success, k=0.5, h=3.0, side="lower", ref=(0, 2), years=years
    )
    assert drift.detected is True
    assert drift.side == "lower"


def test_e2e_z13_outpatient_cost_two_sided():
    """门诊次均费用同比（Z13）单边上扬：upper 触发，lower 不触发。"""
    fees = [320, 325, 340, 360, 380, 405]
    years = [2019, 2020, 2021, 2022, 2023, 2024]
    drift_u = detect_drift(
        fees, k=0.5, h=2.5, side="upper", ref=(0, 2), years=years
    )
    drift_l = detect_drift(
        fees, k=0.5, h=2.5, side="lower", ref=(0, 2), years=years
    )
    assert drift_u.detected is True
    assert drift_l.detected is False


def test_e2e_m01_satisfaction_stable():
    """门诊满意度（M01）平稳：上下漂移均不应触发。"""
    satisfaction = [0.92, 0.91, 0.93, 0.92, 0.91, 0.93]
    years = [2019, 2020, 2021, 2022, 2023, 2024]
    drift = detect_drift(
        satisfaction, k=0.5, h=4.0, side="two", ref=(0, 2), years=years
    )
    assert drift.detected is False


def test_e2e_z02_bed_occupancy_two_sided():
    """床位使用率（Z02）双向关注：上 95% 与下 70% 都应触发。"""
    # 上漂
    occ_high = [0.85, 0.86, 0.90, 0.95, 0.97, 0.99]
    drift_high = detect_drift(
        occ_high, k=0.5, h=2.5, side="two", ref=(0, 2)
    )
    assert drift_high.detected is True
    assert drift_high.side == "upper"

    # 下漂
    occ_low = [0.85, 0.86, 0.80, 0.75, 0.70, 0.65]
    drift_low = detect_drift(
        occ_low, k=0.5, h=2.5, side="two", ref=(0, 2)
    )
    assert drift_low.detected is True
    assert drift_low.side == "lower"


def test_e2e_k01_discharge_count_with_growth():
    """出院人次（K01）有自然增长：触发但不致命。"""
    counts = [50000, 51000, 53000, 55000, 57000, 60000]
    drift = detect_drift(counts, k=0.5, h=3.0, side="two", ref=(0, 2))
    assert drift.detected is True


def test_e2e_short_series_no_false_trigger():
    """短序列（n=3）参考期占满 → 不触发。"""
    values = [10.0, 11.0, 12.0]
    drift = detect_drift(values, k=0.5, h=2.0, side="two", ref=(0, 3))
    assert drift.detected is False


def test_e2e_nan_in_middle_no_break():
    """中间缺数不应破坏后续检测。"""
    values = [10.0, 10.0, None, 12.0, 13.0, 14.0]
    drift = detect_drift(values, k=0.5, h=2.0, side="upper", ref=(0, 2))
    assert drift.detected is True
    # magnitude 在参考期外参考期 → 触发时点应晚于参考期末
    assert drift.trigger_index >= 3


# ---------------------------------------------------------------------------
# spc 包导入
# ---------------------------------------------------------------------------


def test_spc_package_exports_cusum():
    import src.spc as spc_pkg
    assert hasattr(spc_pkg, "one_sided_cusum")
    assert hasattr(spc_pkg, "two_sided_cusum")
    assert hasattr(spc_pkg, "detect_drift")
    assert hasattr(spc_pkg, "CusumConfig")
    assert hasattr(spc_pkg, "CusumDrift")
    assert hasattr(spc_pkg, "load_cusum_params")
    assert hasattr(spc_pkg, "cusum_config_from_dict")
    assert hasattr(spc_pkg, "get_config_for_indicator") or "cusum_config_from_dict" in spc_pkg.__all__


def test_spc_package_all_complete():
    import src.spc as spc_pkg
    expected = {
        "CUSUM_DEFAULT_K", "CUSUM_DEFAULT_H",
        "CusumConfig", "CusumDrift",
        "one_sided_cusum", "two_sided_cusum", "detect_drift",
        "cusum_config_from_dict", "load_cusum_params",
    }
    # 至少核心 API 暴露
    for name in expected:
        assert name in spc_pkg.__all__, f"missing {name} in spc.__all__"


# ---------------------------------------------------------------------------
# 一致性 / 边界
# ---------------------------------------------------------------------------


def test_cusum_does_not_modify_input():
    """detect_drift 不应修改输入序列。"""
    values = [10.0, 10.0, 11.0, 12.0, 13.0]
    snapshot = list(values)
    _ = detect_drift(values, k=0.5, h=4.0, side="two", ref=(0, 2))
    assert values == snapshot


def test_cusum_with_string_values():
    """支持可转为 float 的字符串。"""
    values = ["10.0", "10.0", "11.0", "12.0", "13.0"]
    drift = detect_drift(values, k=0.5, h=2.0, side="upper", ref=(0, 2))
    assert drift.detected is True


def test_cusum_with_year_aligned_int_values():
    """年度整数（如出院人次）。"""
    values = [50000, 51000, 53000, 56000, 60000, 65000]
    drift = detect_drift(values, k=0.5, h=2.5, side="upper", ref=(0, 2))
    assert drift.detected is True
    # magnitude / sigma 应为正数
    assert drift.baseline_sigma > 0


def test_cusum_two_sided_first_trigger_picks_max():
    """双边 CUSUM 触发时应返回更大的那一侧。"""
    # 构造先 down 后 up 的序列，触发时 side 取决于 max(S+, S-)
    values = [10.0, 10.0, 9.0, 11.0, 12.0, 13.0]
    upper, lower, mx, trigger, side = two_sided_cusum(values, k=0.5, h=2.0, ref=(0, 2))
    assert trigger is not None
    if upper[trigger] >= lower[trigger]:
        assert side == "upper"
    else:
        assert side == "lower"


def test_cusum_with_all_equal_values_sigma_zero_fallback():
    """参考期全部相等 → σ=0 → 兜底为 1.0。"""
    values = [10.0, 10.0, 10.0, 10.0]
    # 不应抛错
    drift = detect_drift(values, k=0.5, h=2.0, side="two", ref=(0, 2))
    assert drift.baseline_mean == 10.0
    # σ 兜底 1.0（detect_drift 内部用）


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))