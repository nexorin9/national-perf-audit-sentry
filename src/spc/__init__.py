"""SPC（Statistical Process Control）引擎包。

按 ``run.py`` 任务拆分：
- cusum.py（第 12 任务）：单边 / 双边 CUSUM 均值漂移检测。
- ewma.py（第 13 任务）：指数加权移动平均控制图。
- change_point.py（第 14 任务）：方差突变 F-test 检测（同比/环比/断崖见第 15 任务）。

约定：
- 模块只负责"算法 + 漂移检测"，**不**负责从 DB 拉数；调用方需传入 ``values: Sequence[float]``。
- 漂移检测的目标是「**辅助**人复核」，结果落到排行榜 / 简报里供阅读，**不**做自动判定。
- 所有函数对 ``None`` / ``NaN`` 做缺数兜底。
"""

from __future__ import annotations

from .change_point import (
    F_TEST_DEFAULT_ALPHA,
    F_TEST_MIN_SEGMENT,
    FTestConfig,
    JUMP_DEFAULT_BASELINE_MIN,
    JUMP_DEFAULT_THRESHOLD,
    JumpConfig,
    JumpDetection,
    JumpPoint,
    MOM_DEFAULT_THRESHOLD,
    VALID_KINDS,
    VarianceChange,
    YOY_DEFAULT_THRESHOLD,
    detect_jumps,
    detect_variance_change,
    f_test_config_from_dict,
    f_test_variance_change,
    get_config_for_indicator,
    get_jump_config_for_indicator,
    jump_config_from_dict,
    jump_detector,
    load_f_test_params,
    load_jump_params,
    split_finder,
    zscore_mom,
    zscore_yoy,
)
from .cusum import (
    CUSUM_DEFAULT_K,
    CUSUM_DEFAULT_H,
    CusumConfig,
    CusumDrift,
    cusum_config_from_dict,
    detect_drift,
    load_cusum_params,
    one_sided_cusum,
    two_sided_cusum,
)
from .ewma import (
    EWMA_DEFAULT_L,
    EWMA_DEFAULT_LAMBDA,
    EwmaConfig,
    EwmaShift,
    detect_shift,
    ewma,
    ewma_control_limits,
    ewma_config_from_dict,
    load_ewma_params,
)

__all__ = [
    # CUSUM 常量
    "CUSUM_DEFAULT_K",
    "CUSUM_DEFAULT_H",
    # CUSUM 数据类
    "CusumConfig",
    "CusumDrift",
    # CUSUM 函数
    "one_sided_cusum",
    "two_sided_cusum",
    "detect_drift",
    "cusum_config_from_dict",
    "load_cusum_params",
    # EWMA 常量
    "EWMA_DEFAULT_LAMBDA",
    "EWMA_DEFAULT_L",
    # EWMA 数据类
    "EwmaConfig",
    "EwmaShift",
    # EWMA 函数
    "ewma",
    "ewma_control_limits",
    "detect_shift",
    "ewma_config_from_dict",
    "load_ewma_params",
    # F-test 常量
    "F_TEST_DEFAULT_ALPHA",
    "F_TEST_MIN_SEGMENT",
    # F-test 数据类
    "FTestConfig",
    "VarianceChange",
    # F-test 函数
    "f_test_variance_change",
    "split_finder",
    "detect_variance_change",
    "f_test_config_from_dict",
    "load_f_test_params",
    "get_config_for_indicator",
    # 断崖 / 同比 / 环比 常量
    "JUMP_DEFAULT_THRESHOLD",
    "JUMP_DEFAULT_BASELINE_MIN",
    "YOY_DEFAULT_THRESHOLD",
    "MOM_DEFAULT_THRESHOLD",
    "VALID_KINDS",
    # 断崖 / 同比 / 环比 数据类
    "JumpConfig",
    "JumpDetection",
    "JumpPoint",
    # 断崖 / 同比 / 环比 函数
    "zscore_yoy",
    "zscore_mom",
    "jump_detector",
    "detect_jumps",
    "jump_config_from_dict",
    "load_jump_params",
    "get_jump_config_for_indicator",
]
