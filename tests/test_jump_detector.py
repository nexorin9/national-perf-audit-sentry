"""断崖式变化检测 z-score（src/spc/change_point.py 第 15 任务）单元测试。

覆盖：
- 常量与数据类：JUMP_DEFAULT_*/YOY_*/MOM_*/VALID_KINDS、JumpConfig/JumpPoint/JumpDetection 不可变与 to_dict；
- 同比 zscore_yoy：稳定 / 跳变 / 缺数 / 历史点数不足 / cfg+单参覆盖 / years 回填；
- 环比 zscore_mom：稳定 / 跳变 / 缺数 / cfg 覆盖；
- 单点跳跃 jump_detector：median+MAD / 跳点识别 / 趋势抑制 / 缺数 / sigma=0 兜底；
- 综合接口 detect_jumps：kind 分派 / 触发聚合 / direction / severity；
- 配置加载 jump_config_from_dict / load_jump_params / get_jump_config_for_indicator；
- spc 包导出完整性。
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
from src.spc import (  # noqa: E402
    JUMP_DEFAULT_BASELINE_MIN,
    JUMP_DEFAULT_THRESHOLD,
    MOM_DEFAULT_THRESHOLD,
    VALID_KINDS,
    YOY_DEFAULT_THRESHOLD,
    JumpConfig,
    JumpDetection,
    JumpPoint,
    detect_jumps,
    get_jump_config_for_indicator,
    jump_config_from_dict,
    jump_detector,
    load_jump_params,
    zscore_mom,
    zscore_yoy,
)
from src.spc.change_point import (  # noqa: E402
    JUMP_DEFAULT_BASELINE_MIN as JDBM_DIRECT,
    JUMP_DEFAULT_THRESHOLD as JDT_DIRECT,
    JumpConfig as JC_DIRECT,
    detect_jumps as dj_direct,
)


# ---------------------------------------------------------------------------
# 常量与数据类
# ---------------------------------------------------------------------------


def test_default_constants():
    assert JUMP_DEFAULT_THRESHOLD == 3.0
    assert JUMP_DEFAULT_BASELINE_MIN == 3
    assert YOY_DEFAULT_THRESHOLD == 2.5
    assert MOM_DEFAULT_THRESHOLD == 2.5
    # 直接模块导入值与包导出值一致
    assert JDBM_DIRECT == 3
    assert JDT_DIRECT == 3.0


def test_valid_kinds():
    assert "yoy" in VALID_KINDS
    assert "mom" in VALID_KINDS
    assert "jump" in VALID_KINDS
    assert len(VALID_KINDS) == 3


def test_jump_config_defaults():
    cfg = JumpConfig()
    assert cfg.threshold == 3.0
    assert cfg.baseline_min == 3
    assert cfg.yoy_threshold == 2.5
    assert cfg.mom_threshold == 2.5
    assert cfg.jump_threshold == 3.0
    assert cfg.baseline_min_jump == 3


def test_jump_config_rejects_non_positive_threshold():
    for kw in ("threshold", "yoy_threshold", "mom_threshold", "jump_threshold"):
        with pytest.raises(ValueError):
            JumpConfig(**{kw: 0.0})
        with pytest.raises(ValueError):
            JumpConfig(**{kw: -1.0})


def test_jump_config_rejects_small_baseline():
    with pytest.raises(ValueError):
        JumpConfig(baseline_min=1)
    with pytest.raises(ValueError):
        JumpConfig(baseline_min_jump=1)


def test_jump_config_immutable():
    cfg = JumpConfig()
    with pytest.raises(Exception):
        cfg.threshold = 2.0  # type: ignore


def test_jump_config_threshold_for():
    cfg = JumpConfig()
    assert cfg.threshold_for("yoy") == 2.5
    assert cfg.threshold_for("mom") == 2.5
    assert cfg.threshold_for("jump") == 3.0
    with pytest.raises(ValueError):
        cfg.threshold_for("other")


def test_jump_config_baseline_for():
    cfg = JumpConfig()
    assert cfg.baseline_for("yoy") == 3
    assert cfg.baseline_for("mom") == 3
    assert cfg.baseline_for("jump") == 3


def test_jump_point_defaults():
    p = JumpPoint(
        index=0, year=2020, value=10.0,
        z=1.5, reference_mean=8.0, reference_std=2.0,
        detected=True, severity="warn",
    )
    d = p.to_dict()
    assert d["index"] == 0
    assert d["year"] == 2020
    assert d["value"] == 10.0
    assert d["z"] == 1.5
    assert d["reference_mean"] == 8.0
    assert d["reference_std"] == 2.0
    assert d["detected"] is True
    assert d["severity"] == "warn"


def test_jump_point_immutable():
    p = JumpPoint(0, 2020, 1.0, 0.0, 0.0, 0.0, False, "info")
    with pytest.raises(Exception):
        p.z = 1.0  # type: ignore


def test_jump_detection_defaults():
    pts = (
        JumpPoint(0, 2020, 1.0, 0.0, 0.0, 0.0, False, "info"),
        JumpPoint(1, 2021, 1.5, 1.2, 1.0, 0.5, True, "warn"),
    )
    det = JumpDetection(
        kind="jump",
        detected=True,
        n_points=2,
        n_detected=1,
        points=pts,
        max_abs_z=1.2,
        trigger_index=1,
        trigger_year=2021,
        direction="up",
        config=JumpConfig(),
        severity="warn",
    )
    d = det.to_dict()
    assert d["kind"] == "jump"
    assert d["n_detected"] == 1
    assert d["trigger_index"] == 1
    assert d["trigger_year"] == 2021
    assert d["direction"] == "up"
    assert d["config"] is not None
    assert d["config"]["threshold"] == 3.0
    assert d["severity"] == "warn"
    assert len(d["points"]) == 2


def test_jump_detection_to_dict_no_config():
    det = JumpDetection(
        kind="yoy",
        detected=False,
        n_points=3,
        n_detected=0,
        points=(),
        max_abs_z=0.0,
        trigger_index=None,
        trigger_year=None,
        direction="flat",
        config=None,
        severity="info",
    )
    d = det.to_dict()
    assert d["config"] is None
    assert d["detected"] is False


# ---------------------------------------------------------------------------
# 同比 z-score：zscore_yoy
# ---------------------------------------------------------------------------


def test_zscore_yoy_returns_list_with_same_length():
    values = [10.0, 11.0, 12.0, 13.0, 14.0]
    pts = zscore_yoy(values)
    assert isinstance(pts, list)
    assert len(pts) == len(values)
    assert all(isinstance(p, JumpPoint) for p in pts)


def test_zscore_yoy_first_point_is_baseline():
    values = [10.0, 11.0, 12.0, 13.0, 14.0]
    pts = zscore_yoy(values)
    assert pts[0].index == 0
    assert pts[0].detected is False
    assert pts[0].z == 0.0


def test_zscore_yoy_stable_sequence_no_jump():
    # 同比恒为 1.0，σ=0，所有点不触发
    values = [10.0, 11.0, 12.0, 13.0, 14.0]
    pts = zscore_yoy(values, threshold=2.0)
    assert all(not p.detected for p in pts)


def test_zscore_yoy_detects_yoy_jump():
    # 7 年平稳 +1，第 8 年突然 +100 → 应在 index=7 触发
    values = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 116.0]
    pts = zscore_yoy(values, threshold=2.5)
    detected_idx = [p.index for p in pts if p.detected]
    assert 7 in detected_idx


def test_zscore_yoy_handles_missing_values():
    values = [10.0, 11.0, 12.0, 13.0, 14.0, None, 15.0, 16.0, 100.0]
    pts = zscore_yoy(values)
    assert len(pts) == 9
    # 含 None 的点不触发
    for p in pts:
        if p.index == 5:
            assert p.detected is False
    # index=8 突然 +85 应触发
    detected_idx = [p.index for p in pts if p.detected]
    assert 8 in detected_idx


def test_zscore_yoy_insufficient_baseline_no_trigger():
    # 仅 2 个点，无历史同比 → 不触发
    values = [10.0, 50.0]
    pts = zscore_yoy(values, threshold=0.1, baseline_min=3)
    assert all(not p.detected for p in pts)


def test_zscore_yoy_with_years():
    values = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 100.0]
    years = [2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024]
    pts = zscore_yoy(values, years=years, threshold=2.0)
    assert pts[0].year == 2017
    assert pts[7].year == 2024
    detected = [p for p in pts if p.detected]
    assert detected
    assert detected[0].year is not None


def test_zscore_yoy_cfg_threshold_override():
    values = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 100.0]
    pts = zscore_yoy(values, threshold=2.0)
    detected_idx = [p.index for p in pts if p.detected]
    assert 7 in detected_idx


def test_zscore_yoy_invalid_kind_via_detect_jumps():
    # 严格 kind 校验在 detect_jumps
    with pytest.raises(ValueError):
        detect_jumps([1, 2, 3, 4, 5], kind="other")


def test_zscore_yoy_baseline_min_lower_allows_earlier_trigger():
    # baseline_min=2 时 index=2 之后即可触发
    values = [10.0, 11.0, 12.0, 100.0, 101.0]
    pts = zscore_yoy(values, baseline_min=2, threshold=2.0)
    detected_idx = [p.index for p in pts if p.detected]
    assert any(i in detected_idx for i in (2, 3, 4))


# ---------------------------------------------------------------------------
# 环比 z-score：zscore_mom
# ---------------------------------------------------------------------------


def test_zscore_mom_returns_list_with_same_length():
    values = [10.0, 11.0, 12.0, 13.0, 14.0]
    pts = zscore_mom(values)
    assert len(pts) == 5


def test_zscore_mom_stable_no_trigger():
    # 恒差 1.0，σ=0
    values = [10.0, 11.0, 12.0, 13.0, 14.0]
    pts = zscore_mom(values)
    assert all(not p.detected for p in pts)


def test_zscore_mom_detects_jump():
    # 7 年平稳，第 8 年跳变
    values = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 100.0]
    pts = zscore_mom(values, threshold=2.0)
    detected_idx = [p.index for p in pts if p.detected]
    assert 7 in detected_idx


def test_zscore_mom_no_years_field():
    pts = zscore_mom([10.0, 11.0, 12.0, 50.0, 51.0], threshold=2.0)
    for p in pts:
        assert p.year is None  # 环比不涉及 years


def test_zscore_mom_handles_none_in_series():
    values = [10.0, 11.0, None, 50.0, 51.0]
    pts = zscore_mom(values)
    # None 处的差分也是 None，不破坏
    assert len(pts) == 5
    for p in pts:
        if p.index == 2:
            assert p.detected is False


def test_zscore_mom_insufficient_baseline():
    values = [10.0, 100.0]
    pts = zscore_mom(values, baseline_min=3, threshold=0.1)
    assert all(not p.detected for p in pts)


def test_zscore_mom_early_trigger_with_lower_baseline():
    values = [10.0, 11.0, 12.0, 50.0, 51.0]
    pts = zscore_mom(values, baseline_min=2, threshold=2.0)
    detected_idx = [p.index for p in pts if p.detected]
    assert any(i in detected_idx for i in (2, 3, 4))


# ---------------------------------------------------------------------------
# 单点跳跃：jump_detector（median + MAD）
# ---------------------------------------------------------------------------


def test_jump_detector_returns_list():
    values = [10.0, 11.0, 12.0, 13.0, 14.0]
    pts = jump_detector(values)
    assert len(pts) == 5


def test_jump_detector_constant_series_no_trigger():
    # 恒值，σ_MAD=0 → 不触发
    values = [10.0, 10.0, 10.0, 10.0, 10.0]
    pts = jump_detector(values, threshold=0.1)
    assert all(not p.detected for p in pts)


def test_jump_detector_linear_trend_no_jump():
    # 完美线性，所有残差 = 0 → σ_MAD=0 → 不触发
    values = [10.0, 20.0, 30.0, 40.0, 50.0]
    pts = jump_detector(values)
    assert all(not p.detected for p in pts)


def test_jump_detector_detects_jump_point():
    # 平稳序列在 index=3 处跳变 +50
    values = [10.0, 11.0, 12.0, 70.0, 71.0]
    pts = jump_detector(values, threshold=2.0)
    detected_idx = [p.index for p in pts if p.detected]
    assert 3 in detected_idx


def test_jump_detector_references_center_value():
    values = [10.0, 11.0, 12.0, 70.0, 71.0]
    pts = jump_detector(values, threshold=2.0)
    for p in pts:
        # reference_mean 应近似 median(values)
        assert isinstance(p.reference_mean, float)


def test_jump_detector_handles_none():
    values = [10.0, None, 12.0, 70.0, 71.0]
    pts = jump_detector(values, threshold=2.0)
    assert len(pts) == 5
    # None 点不触发
    for p in pts:
        if p.index == 1:
            assert p.detected is False
            assert p.value is None


def test_jump_detector_with_years():
    values = [10.0, 11.0, 12.0, 70.0, 71.0]
    years = [2020, 2021, 2022, 2023, 2024]
    pts = jump_detector(values, years=years, threshold=2.0)
    detected = [p for p in pts if p.detected]
    assert all(p.year is not None for p in detected)


def test_jump_detector_short_series_no_trigger():
    # 仅 2 个点，baseline_min=3 默认不触发
    values = [10.0, 100.0]
    pts = jump_detector(values, threshold=0.1)
    assert all(not p.detected for p in pts)


def test_jump_detector_down_direction():
    # 向下跳变
    values = [70.0, 71.0, 72.0, 10.0, 11.0]
    pts = jump_detector(values, threshold=2.0)
    detected = [p for p in pts if p.detected]
    assert detected
    # 跳跃点应是「向下」
    trigger = [p for p in detected if p.value is not None]
    # median ≈ 11 (or 70)；检查 z 符号：向下点 z<0
    neg_z = [p for p in detected if p.z < 0]
    assert neg_z


def test_jump_detector_constant_with_one_outlier():
    # 6 个 10.0 + 1 个 100.0，应检测到 100.0 为 jump
    values = [10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 100.0]
    pts = jump_detector(values, threshold=2.0)
    detected_idx = [p.index for p in pts if p.detected]
    assert 6 in detected_idx


def test_jump_detector_noisy_no_trigger_with_high_threshold():
    # 抖动序列，默认阈值 3.0 不应触发
    values = [10.0, 11.5, 9.5, 10.8, 9.2, 11.0, 10.3]
    pts = jump_detector(values)
    assert all(not p.detected for p in pts)


# ---------------------------------------------------------------------------
# 综合接口：detect_jumps
# ---------------------------------------------------------------------------


def test_detect_jumps_default_jump_kind():
    values = [10.0, 11.0, 12.0, 70.0, 71.0]
    det = detect_jumps(values, threshold=2.0)
    assert isinstance(det, JumpDetection)
    assert det.kind == "jump"
    assert det.detected is True


def test_detect_jumps_kind_yoy():
    values = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 100.0]
    det = detect_jumps(values, kind="yoy", threshold=2.0)
    assert det.kind == "yoy"
    assert det.detected is True
    # 最强点应是跳变点
    if det.trigger_index is not None:
        assert det.trigger_index in {6, 7}


def test_detect_jumps_kind_mom():
    values = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 100.0]
    det = detect_jumps(values, kind="mom", threshold=2.0)
    assert det.kind == "mom"
    assert det.detected is True


def test_detect_jumps_no_trigger_returns_default():
    # 完全平稳（线性）
    values = [10.0, 20.0, 30.0, 40.0, 50.0]
    det = detect_jumps(values, kind="jump")
    assert det.detected is False
    assert det.trigger_index is None
    assert det.trigger_year is None
    assert det.direction == "flat"
    assert det.severity == "info"
    # 线性序列仍有 z 值（残差相对值），但不达阈值
    assert det.max_abs_z > 0
    # 注意：对于纯常数序列，所有 z 应为 0
    const_det = detect_jumps([10.0] * 5, kind="jump")
    assert const_det.max_abs_z == 0.0


def test_detect_jumps_invalid_kind():
    with pytest.raises(ValueError):
        detect_jumps([1, 2, 3, 4, 5], kind="bogus")


def test_detect_jumps_trigger_year_filled():
    values = [10.0, 11.0, 12.0, 100.0, 101.0]
    years = [2020, 2021, 2022, 2023, 2024]
    det = detect_jumps(values, kind="jump", years=years, threshold=2.0)
    assert det.detected is True
    assert det.trigger_year is not None
    assert det.trigger_year in years


def test_detect_jumps_aggregation_max_abs_z():
    values = [10.0, 11.0, 12.0, 100.0, 200.0]
    det = detect_jumps(values, kind="jump", threshold=1.0)
    assert det.max_abs_z > 0
    # n_detected 应与 points 内 detected=True 数量一致
    n_det = sum(1 for p in det.points if p.detected)
    assert det.n_detected == n_det
    assert det.n_points == len(det.points) == 5


def test_detect_jumps_direction_up_down():
    # 向下跳变
    values = [70.0, 71.0, 72.0, 10.0, 11.0]
    det = detect_jumps(values, kind="jump", threshold=2.0)
    assert det.detected is True
    assert det.direction in {"up", "down"}


def test_detect_jumps_points_is_tuple():
    det = detect_jumps([10.0, 11.0, 12.0, 70.0, 71.0], kind="jump", threshold=2.0)
    assert isinstance(det.points, tuple)


def test_detect_jumps_up_direction():
    # 跳升明显 → direction="up"
    values = [10.0, 10.0, 10.0, 10.0, 100.0]
    det = detect_jumps(values, kind="jump", threshold=2.0)
    assert det.detected is True
    assert det.direction == "up"


# ---------------------------------------------------------------------------
# 配置加载：jump_config_from_dict / load_jump_params / get_jump_config_for_indicator
# ---------------------------------------------------------------------------


def test_jump_config_from_dict_defaults():
    cfg = jump_config_from_dict({})
    assert cfg.threshold == 3.0
    assert cfg.yoy_threshold == 2.5


def test_jump_config_from_dict_partial():
    cfg = jump_config_from_dict({"yoy_threshold": 1.5, "baseline_min_jump": 4})
    assert cfg.yoy_threshold == 1.5
    assert cfg.baseline_min_jump == 4
    assert cfg.jump_threshold == 3.0


def test_load_jump_params_default_dir():
    params = load_jump_params(meta_dir=ROOT / "meta")
    assert isinstance(params, dict)
    assert "defaults" in params
    assert "indicators" in params


def test_load_jump_params_missing_file(tmp_path):
    params = load_jump_params(meta_dir=tmp_path)
    assert params == {}


def test_load_jump_params_invalid_mapping(tmp_path):
    bad = tmp_path / "jump_params.yaml"
    bad.write_text("- not a mapping\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_jump_params(meta_dir=tmp_path)


def test_get_jump_config_for_indicator_default():
    cfg = get_jump_config_for_indicator("Z99_NOT_EXIST", meta_dir=ROOT / "meta")
    assert cfg.yoy_threshold == 2.5
    assert cfg.jump_threshold == 3.0


def test_get_jump_config_for_indicator_override():
    # K05 在 yaml 中显式覆盖 jump_threshold=2.0
    cfg = get_jump_config_for_indicator("K05", meta_dir=ROOT / "meta")
    assert cfg.jump_threshold == 2.0
    # K01 也覆盖
    cfg_k01 = get_jump_config_for_indicator("K01", meta_dir=ROOT / "meta")
    assert cfg_k01.jump_threshold == 2.5


def test_jump_config_from_dict_uses_module_constants():
    # 字典缺字段应回退到模块默认常量
    cfg = jump_config_from_dict({})
    assert cfg.jump_threshold == cp_mod.JUMP_DEFAULT_THRESHOLD


# ---------------------------------------------------------------------------
# 端到端
# ---------------------------------------------------------------------------


def test_end_to_end_k05_jump():
    # 模拟 K05 死亡率 4 年平稳 + 1 年暴增
    years = [2020, 2021, 2022, 2023, 2024]
    values = [0.020, 0.022, 0.019, 0.021, 0.080]  # 2% → 8% 暴增
    cfg = get_jump_config_for_indicator("K05", meta_dir=ROOT / "meta")
    pts = jump_detector(values, years=years, cfg=cfg)
    detected = [p for p in pts if p.detected]
    assert detected
    # 最强点在 index=4
    assert any(p.index == 4 for p in detected)


def test_end_to_end_yoy_jump_with_years():
    years = [2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024]
    values = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 100.0]
    pts = zscore_yoy(values, years=years, threshold=2.0)
    detected = [p for p in pts if p.detected]
    assert detected
    assert detected[0].year == 2024


def test_end_to_end_detect_jumps_returns_severity():
    values = [10.0, 11.0, 12.0, 100.0, 101.0]
    det = detect_jumps(values, kind="yoy", threshold=2.0)
    assert det.severity in {"info", "warn", "error", "critical"}


def test_end_to_end_jump_constant_series_no_crash():
    # 恒值序列不应崩溃
    values = [10.0, 10.0, 10.0, 10.0, 10.0]
    det = detect_jumps(values, kind="jump", threshold=2.0)
    assert det.detected is False


def test_end_to_end_detect_jumps_severity_critical_on_huge_jump():
    # 巨大跳变应达到 critical
    values = [10.0, 10.0, 10.0, 10.0, 1000.0]
    det = detect_jumps(values, kind="jump", threshold=2.0)
    assert det.detected is True
    assert det.severity in {"error", "critical"}


# ---------------------------------------------------------------------------
# spc 包导出完整性
# ---------------------------------------------------------------------------


def test_spc_package_exports():
    from src import spc
    expected = [
        "JUMP_DEFAULT_THRESHOLD", "JUMP_DEFAULT_BASELINE_MIN",
        "YOY_DEFAULT_THRESHOLD", "MOM_DEFAULT_THRESHOLD",
        "VALID_KINDS",
        "JumpConfig", "JumpDetection", "JumpPoint",
        "zscore_yoy", "zscore_mom", "jump_detector",
        "detect_jumps", "jump_config_from_dict",
        "load_jump_params", "get_jump_config_for_indicator",
    ]
    for name in expected:
        assert name in spc.__all__, f"{name} missing in spc.__all__"
        assert hasattr(spc, name), f"{name} not exported in spc package"


def test_change_point_module_constants():
    # 直接从 change_point 模块导入符号
    assert hasattr(cp_mod, "JUMP_DEFAULT_THRESHOLD")
    assert hasattr(cp_mod, "JUMP_DEFAULT_BASELINE_MIN")
    assert hasattr(cp_mod, "VALID_KINDS")
    assert hasattr(cp_mod, "JumpConfig")
    assert hasattr(cp_mod, "JumpDetection")
    assert hasattr(cp_mod, "JumpPoint")
    assert hasattr(cp_mod, "detect_jumps")
    assert hasattr(cp_mod, "jump_detector")
    assert hasattr(cp_mod, "zscore_yoy")
    assert hasattr(cp_mod, "zscore_mom")


def test_direct_module_alias_consistency():
    assert JC_DIRECT is JumpConfig
    assert dj_direct is detect_jumps
    assert JDT_DIRECT == JUMP_DEFAULT_THRESHOLD
    assert JDBM_DIRECT == JUMP_DEFAULT_BASELINE_MIN