"""方差突变检测（F-test）+ 同比/环比 / 断崖式跳跃检测。

本模块对应 ``run.py`` 任务拆分：

- 第 14 任务：F-test 方差突变检测。逐年时序按候选 split 点切成两段，对两段
  样本方差做 F 检验，扫描找最显著的 split 点，输出 :class:`VarianceChange`。
- 第 15 任务：同比 ``zscore_yoy`` / 环比 ``zscore_mom`` / 单点跳跃
  ``jump_detector``（去势后残差 z-score）。

F-test 学术背景
---------------
参考 Montgomery 《Introduction to Statistical Quality Control》第 8 章
（Process Capability and Statistical Process Control），方差突变等价于
"过程稳定性"突变：例如填报口径更换、统计口径变化、或者病案首页 / 财务
归类口径改动，都会让指标波动率突增或突降。

零假设：两段方差相等（``s1² == s2²``）。
F 统计量：

.. math::

    F = \\max(s_1^2, s_2^2) / \\min(s_1^2, s_2^2), \\quad
    df_1 = n_1 - 1, \\quad df_2 = n_2 - 1

p 值用 ``scipy.stats.f.sf(F, df1, df2)`` 给出（单尾），两侧 ``max`` 时
需要按对称性 ×2（在 ``side="two"`` 时执行）。

实务约定
--------
- 5 年时序只能用 1 个 split 点（前 1/3 与后 2/3 等），自由度较低；
  ``min_segment_size=2`` 是底线；样本太短时直接返 ``detected=False``。
- 触发后 ``split_year`` 落到 ``split_index`` 对应的 ``years`` 年度；
  ``prior_var`` / ``post_var`` 是样本方差（``statistics.variance``，
  ddof=1），便于在排行榜里展示。
- 严重度按 F 比值 / p 值综合评级：
  - ``p > alpha`` → 不触发（detected=False）；
  - ``p ≤ alpha`` 但 F 比值 ``≤ 1.5`` → info；
  - F 比值 ``(1.5, 3.0]`` → warn；
  - F 比值 ``(3.0, 6.0]`` → error；
  - F 比值 ``> 6.0`` → critical。
- 缺数策略：``None`` / ``NaN`` 在两段都跳过；若任一段有效点不足
  ``min_segment_size``，返 ``detected=False``。

输入 / 输出约定
--------------
- 输入 ``values``：逐年 / 期值序列；``None`` / ``NaN`` 视为缺数跳过。
- 输出：最显著 split 点的 F 统计量 / p 值 / 严重度。

与项目其它模块一致
------------------
- 纯算法 + 漂移检测，**不**负责从 DB 拉数。
- ``detect_variance_change`` 是高阶接口，返回 :class:`VarianceChange`。
- 单步算法可用 :func:`f_test_variance_change` / :func:`split_finder`
  直接调用，便于在 SPC 控制图绘制时复用。

Linter 提示：本模块刻意使用 ``try / except`` 包 ``scipy.stats``，便于
在没有 scipy 的环境（mock 测试）下退化为 ``None`` p 值；线上环境由
``requirements.txt`` 兜底。
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import yaml

try:  # scipy 可选；缺时仍可算 F 统计量，仅 p 值为 None
    from scipy import stats as _scipy_stats  # type: ignore
except Exception:  # pragma: no cover - 极端环境兜底
    _scipy_stats = None  # type: ignore


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

# 默认显著性水平 α（5% 是工业实践惯例）
F_TEST_DEFAULT_ALPHA: float = 0.05

# 任一段最少有效点数（5 年时序下至少留 2 个点）
F_TEST_MIN_SEGMENT: int = 2

VALID_SIDES: frozenset[str] = frozenset({"increase", "decrease", "two"})


# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FTestConfig:
    """F-test 方差突变检测配置。

    :param alpha: 显著性水平 α（默认 0.05）。
    :param min_segment_size: 任一段最少有效点数（默认 2）。
    :param side: ``increase``（检测方差增大）/ ``decrease``（检测方差缩小）
                 / ``two``（双边，取 max F 比值）。
    :param min_points: 触发所需的整体有效点总数（默认 4）。
    """

    alpha: float = F_TEST_DEFAULT_ALPHA
    min_segment_size: int = F_TEST_MIN_SEGMENT
    side: str = "two"
    min_points: int = 4

    def __post_init__(self) -> None:  # noqa: D401
        if self.side not in VALID_SIDES:
            raise ValueError(
                f"invalid side {self.side!r}; must be one of {sorted(VALID_SIDES)}"
            )
        if not (0.0 < self.alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha!r}")
        if self.min_segment_size < 2:
            raise ValueError(
                f"min_segment_size must be >= 2, got {self.min_segment_size!r}"
            )
        if self.min_points < 2 * self.min_segment_size:
            raise ValueError(
                f"min_points ({self.min_points}) must be >= "
                f"2 * min_segment_size ({2 * self.min_segment_size})"
            )


@dataclass(frozen=True)
class VarianceChange:
    """F-test 方差突变检测结果。

    :param detected: 是否检测到方差突变（p ≤ α 且有效点充足）。
    :param split_index: split 点的下标（左半段 [0, split) vs 右半段
                        [split, n)）；未触发为 ``None``。
    :param split_year: split 点对应的年度（若有）；未触发为 ``None``。
    :param side: 触发方向 ``increase``（方差增大）/ ``decrease``（方差缩小）
                 ；未触发为 ``None``。
    :param f_statistic: F 统计量（max(s1², s2²) / min(s1², s2²)）。
    :param p_value: 单尾 p 值（双边时为 ``p * 2``，``min(1.0)`` 截断）。
    :param prior_var: split 之前段的样本方差（ddof=1）。
    :param post_var: split 之后段的样本方差（ddof=1）。
    :param prior_count: 之前段有效点数。
    :param post_count: 之后段有效点数。
    :param prior_mean: 之前段均值。
    :param post_mean: 之后段均值。
    :param ratio: max(s1², s2²) / min(s1², s2²)（与 f_statistic 等价）。
    :param config: 使用的配置。
    :param severity: 严重度评级 ``info`` / ``warn`` / ``error`` / ``critical``。
    """

    detected: bool
    split_index: int | None
    split_year: int | None
    side: str | None
    f_statistic: float
    p_value: float | None
    prior_var: float = 0.0
    post_var: float = 0.0
    prior_count: int = 0
    post_count: int = 0
    prior_mean: float = 0.0
    post_mean: float = 0.0
    ratio: float = 1.0
    config: FTestConfig | None = None
    severity: str = "info"

    def to_dict(self) -> dict:
        """转换为可 JSON 序列化的字典。"""
        return {
            "detected": self.detected,
            "split_index": self.split_index,
            "split_year": self.split_year,
            "side": self.side,
            "f_statistic": self.f_statistic,
            "p_value": self.p_value,
            "prior_var": self.prior_var,
            "post_var": self.post_var,
            "prior_count": self.prior_count,
            "post_count": self.post_count,
            "prior_mean": self.prior_mean,
            "post_mean": self.post_mean,
            "ratio": self.ratio,
            "config": None if self.config is None else {
                "alpha": self.config.alpha,
                "min_segment_size": self.config.min_segment_size,
                "side": self.config.side,
                "min_points": self.config.min_points,
            },
            "severity": self.severity,
        }


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _coerce_float(value) -> float | None:
    """将值转为 ``float``；``None`` / ``NaN`` / 不可解析返回 ``None``。"""
    if value is None:
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(x) or math.isinf(x):
        return None
    return x


def _clean_values(values: Iterable) -> list[float | None]:
    """将任意可迭代序列转换为 ``[float | None, ...]``。"""
    return [_coerce_float(v) for v in values]


def _segment_variance(segment: Sequence[float | None]) -> tuple[float, float, int]:
    """返回 ``(variance, mean, count)``；不足 2 个点时 ``(0.0, 0.0, 0)``。"""
    clean = [v for v in segment if v is not None]
    n = len(clean)
    if n < 2:
        return 0.0, 0.0, 0
    mean = float(statistics.fmean(clean))
    try:
        var = float(statistics.variance(clean))
    except statistics.StatisticsError:
        var = 0.0
    return var, mean, n


def _f_pvalue(
    f_stat: float,
    df1: int,
    df2: int,
    side: str,
) -> float | None:
    """用 scipy 算 p 值；缺 scipy 时返回 ``None``。

    - ``increase`` / ``decrease``：单尾 ``scipy.stats.f.sf(F, df1, df2)``
    - ``two``：双尾 ``2 * sf``，``min(1.0)`` 截断
    """
    if _scipy_stats is None or f_stat <= 0 or df1 <= 0 or df2 <= 0:
        return None
    try:
        p_one = float(_scipy_stats.f.sf(f_stat, df1, df2))
    except Exception:  # pragma: no cover
        return None
    if side in ("increase", "decrease"):
        return p_one
    return min(1.0, 2.0 * p_one)


def _classify_severity(f_ratio: float, detected: bool) -> str:
    """按 F 比值分级严重度（仅在 detected=True 时使用）。"""
    if not detected:
        return "info"
    if f_ratio <= 1.5:
        return "info"
    if f_ratio <= 3.0:
        return "warn"
    if f_ratio <= 6.0:
        return "error"
    return "critical"


# ---------------------------------------------------------------------------
# 核心算法
# ---------------------------------------------------------------------------


def f_test_variance_change(
    values: Sequence[float | None],
    split_idx: int,
    side: str = "two",
) -> dict:
    """在给定 ``split_idx`` 处做 F-test 方差相等性检验。

    :param values: 输入序列。
    :param split_idx: split 下标；左半段 ``values[:split_idx]``，
                      右半段 ``values[split_idx:]``。
    :param side: ``increase``（检测方差增大）/ ``decrease``（检测方差缩小）
                 / ``two``（双边）。注意 ``decrease`` 时将
                 ``s1² / s2²`` 作为 F 统计量（post 段方差大在前）。
    :return: dict 包含 ``f_statistic``、``p_value``、``prior_var`` /
             ``post_var``、``prior_count`` / ``post_count``、
             ``prior_mean`` / ``post_mean``、``df1`` / ``df2``、
             ``detected_in_direction``（按 side 推断的 0/1）。
    """
    if side not in VALID_SIDES:
        raise ValueError(
            f"side must be one of {sorted(VALID_SIDES)}, got {side!r}"
        )
    n = len(values)
    if split_idx < 1 or split_idx >= n:
        raise ValueError(
            f"split_idx must be in [1, n), got {split_idx!r} with n={n}"
        )

    left = values[:split_idx]
    right = values[split_idx:]

    s1, m1, c1 = _segment_variance(left)
    s2, m2, c2 = _segment_variance(right)

    if c1 < 2 or c2 < 2:
        return {
            "f_statistic": 1.0,
            "p_value": None,
            "prior_var": s1,
            "post_var": s2,
            "prior_count": c1,
            "post_count": c2,
            "prior_mean": m1,
            "post_mean": m2,
            "df1": max(0, c1 - 1),
            "df2": max(0, c2 - 1),
            "detected_in_direction": 0,
        }

    # 方向：increase → s_post / s_pre；decrease → s_pre / s_post
    if side == "increase":
        num, den = s2, s1
        df1, df2 = c2 - 1, c1 - 1
    elif side == "decrease":
        num, den = s1, s2
        df1, df2 = c1 - 1, c2 - 1
    else:  # two
        if s1 >= s2:
            num, den = s1, s2
            df1, df2 = c1 - 1, c2 - 1
        else:
            num, den = s2, s1
            df1, df2 = c2 - 1, c1 - 1

    if den <= 0:
        # 后段方差为 0 → 视为无穷大比值
        f_stat = float("inf")
        p_value: float | None = 0.0
    else:
        f_stat = float(num / den)
        p_value = _f_pvalue(f_stat, df1, df2, side)

    detected_in_direction = 1 if p_value is not None and p_value < F_TEST_DEFAULT_ALPHA else 0

    return {
        "f_statistic": f_stat,
        "p_value": p_value,
        "prior_var": s1,
        "post_var": s2,
        "prior_count": c1,
        "post_count": c2,
        "prior_mean": m1,
        "post_mean": m2,
        "df1": df1,
        "df2": df2,
        "detected_in_direction": detected_in_direction,
    }


def split_finder(
    values: Sequence[float | None],
    *,
    min_segment_size: int = F_TEST_MIN_SEGMENT,
    side: str = "two",
) -> list[dict]:
    """扫描所有合法 split 点，返回按 F 统计量降序排列的结果列表。

    合法 split 定义：``min_segment_size <= split_idx <= n - min_segment_size``。
    同一序列可能有多个 split 点触发，按 ``f_statistic`` 降序排列便于在
    排行榜里挑选「最显著」的那一个。

    :return: list of dict（``f_test_variance_change`` 的结果 + ``split_idx``），
             按 ``f_statistic`` 降序；空序列返 ``[]``。
    """
    if side not in VALID_SIDES:
        raise ValueError(
            f"side must be one of {sorted(VALID_SIDES)}, got {side!r}"
        )
    cleaned = _clean_values(values)
    n = len(cleaned)
    if n < 2 * min_segment_size:
        return []

    results: list[dict] = []
    for split_idx in range(min_segment_size, n - min_segment_size + 1):
        res = f_test_variance_change(cleaned, split_idx, side=side)
        res["split_idx"] = split_idx
        results.append(res)

    # 按 f_statistic 降序；inf / NaN 排到最前
    def _sort_key(d: dict) -> tuple:
        f = d.get("f_statistic", 0.0)
        if f == float("inf"):
            return (0, 0.0)
        if math.isnan(f):
            return (2, 0.0)
        return (1, -f)

    results.sort(key=_sort_key)
    return results


# ---------------------------------------------------------------------------
# 高阶接口：detect_variance_change
# ---------------------------------------------------------------------------


def detect_variance_change(
    values: Sequence[float | None] | Iterable[float | None],
    *,
    cfg: FTestConfig | None = None,
    alpha: float | None = None,
    min_segment_size: int | None = None,
    side: str | None = None,
    min_points: int | None = None,
    years: Sequence[int] | None = None,
) -> VarianceChange:
    """检测时序数据的方差突变（最显著 split 点）。

    任一形式：
    - ``detect_variance_change(values, cfg=FTestConfig(0.05, 2, "two"))``
    - ``detect_variance_change(values, alpha=0.05, min_segment_size=2, side="two", years=[2020..2024])``

    :param values: 输入序列。
    :param cfg: :class:`FTestConfig`；若指定，则 ``alpha`` / ``min_segment_size``
                / ``side`` / ``min_points`` 取自 cfg。
    :param alpha / min_segment_size / side / min_points: 单参数覆盖；``cfg``
                缺省时生效。
    :param years: 与 ``values`` 对齐的年度；用于回填 ``split_year``。
    :return: :class:`VarianceChange`，总是非空（未触发时
             ``detected=False``、``f_statistic=1.0``、``p_value=1.0``）。
    """
    effective_cfg = cfg
    if effective_cfg is None:
        effective_cfg = FTestConfig(
            alpha=F_TEST_DEFAULT_ALPHA if alpha is None else float(alpha),
            min_segment_size=F_TEST_MIN_SEGMENT if min_segment_size is None else int(min_segment_size),
            side="two" if side is None else side,
            min_points=4 if min_points is None else int(min_points),
        )
    else:
        if (
            alpha is not None
            or min_segment_size is not None
            or side is not None
            or min_points is not None
        ):
            effective_cfg = FTestConfig(
                alpha=effective_cfg.alpha if alpha is None else float(alpha),
                min_segment_size=(
                    effective_cfg.min_segment_size
                    if min_segment_size is None
                    else int(min_segment_size)
                ),
                side=effective_cfg.side if side is None else side,
                min_points=(
                    effective_cfg.min_points if min_points is None else int(min_points)
                ),
            )

    cleaned = _clean_values(values)
    n = len(cleaned)
    effective_n = sum(1 for v in cleaned if v is not None)

    # 有效点不足 → 兜底
    if effective_n < effective_cfg.min_points:
        return VarianceChange(
            detected=False,
            split_index=None,
            split_year=None,
            side=None,
            f_statistic=1.0,
            p_value=1.0,
            prior_var=0.0,
            post_var=0.0,
            prior_count=0,
            post_count=0,
            prior_mean=0.0,
            post_mean=0.0,
            ratio=1.0,
            config=effective_cfg,
            severity="info",
        )

    candidates = split_finder(
        cleaned,
        min_segment_size=effective_cfg.min_segment_size,
        side=effective_cfg.side,
    )
    if not candidates:
        return VarianceChange(
            detected=False,
            split_index=None,
            split_year=None,
            side=None,
            f_statistic=1.0,
            p_value=1.0,
            prior_var=0.0,
            post_var=0.0,
            prior_count=0,
            post_count=0,
            prior_mean=0.0,
            post_mean=0.0,
            ratio=1.0,
            config=effective_cfg,
            severity="info",
        )

    best = candidates[0]
    f_stat = float(best.get("f_statistic", 1.0))
    p_value = best.get("p_value", None)
    detected = (
        p_value is not None
        and p_value < effective_cfg.alpha
        and not math.isnan(f_stat)
    )

    # 决定 side：与有效 side 一致；若 two 边则取方差更大那侧
    if detected:
        if effective_cfg.side == "two":
            side_decided = "increase" if best["post_var"] >= best["prior_var"] else "decrease"
        else:
            side_decided = effective_cfg.side
    else:
        side_decided = None

    # ratio：把 inf / NaN 转成有限大值，便于 JSON 序列化与严重度评级
    if math.isnan(f_stat) or math.isinf(f_stat):
        ratio = 1.0e6 if math.isinf(f_stat) and f_stat > 0 else 1.0
    else:
        ratio = f_stat
    severity = _classify_severity(ratio, detected)
    split_idx = best.get("split_idx")
    split_year: int | None = None
    if detected and years is not None and split_idx is not None and 0 <= split_idx < len(years):
        try:
            split_year = int(years[split_idx])
        except (TypeError, ValueError):
            split_year = None

    return VarianceChange(
        detected=detected,
        split_index=split_idx if detected else None,
        split_year=split_year,
        side=side_decided,
        f_statistic=f_stat,
        p_value=p_value if p_value is not None else 1.0,
        prior_var=float(best.get("prior_var", 0.0)),
        post_var=float(best.get("post_var", 0.0)),
        prior_count=int(best.get("prior_count", 0)),
        post_count=int(best.get("post_count", 0)),
        prior_mean=float(best.get("prior_mean", 0.0)),
        post_mean=float(best.get("post_mean", 0.0)),
        ratio=ratio,
        config=effective_cfg,
        severity=severity,
    )


# ---------------------------------------------------------------------------
# 配置加载
# ---------------------------------------------------------------------------


def f_test_config_from_dict(d: Mapping) -> FTestConfig:
    """从字典构造 :class:`FTestConfig`，缺字段走默认。"""
    return FTestConfig(
        alpha=float(d.get("alpha", F_TEST_DEFAULT_ALPHA)),
        min_segment_size=int(d.get("min_segment_size", F_TEST_MIN_SEGMENT)),
        side=str(d.get("side", "two")),
        min_points=int(d.get("min_points", 4)),
    )


def _default_f_test_params_path(meta_dir: str | Path | None) -> Path:
    """拼装 f_test_params.yaml 路径。"""
    base = Path(meta_dir) if meta_dir else Path("meta")
    return base / "f_test_params.yaml"


@lru_cache(maxsize=4)
def _load_f_test_params_cached(path_str: str) -> dict:
    path = Path(path_str)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, Mapping):
        raise ValueError(f"f_test_params.yaml must be a mapping, got {type(data).__name__}")
    return dict(data)


def load_f_test_params(meta_dir: str | Path | None = None) -> dict:
    """加载 ``meta/f_test_params.yaml``；缺文件返回 ``{}``。

    文件结构：

    .. code-block:: yaml

        defaults:
          alpha: 0.05
          min_segment_size: 2
          side: two
          min_points: 4
        indicators:
          K05:
            side: increase
            alpha: 0.10
          Z13:
            side: increase
    """
    path = _default_f_test_params_path(meta_dir)
    return _load_f_test_params_cached(str(path.resolve()))


def get_config_for_indicator(
    indicator_code: str,
    meta_dir: str | Path | None = None,
) -> FTestConfig:
    """根据指标编号返回 :class:`FTestConfig`，未配置返回全局默认。"""
    params = load_f_test_params(meta_dir)
    defaults = params.get("defaults") or {}
    per_indicator = (params.get("indicators") or {}).get(indicator_code) or {}
    merged = {**defaults, **per_indicator}
    return f_test_config_from_dict(merged)


# ===========================================================================
# 第 15 任务：断崖式变化检测（z-score）
# ===========================================================================
#
# 同比 / 环比 / 单点跳跃 三类检测的算法说明：
#
# 1. 同比 z-score (zscore_yoy)
#    - 同比变化 Δ_yoy[t] = values[t] - values[t-1]
#    - 用历史同比序列（Δ_yoy[t-k..t-1]）计算均值 / 标准差
#    - z[t] = (Δ_yoy[t] - mean(历史同比)) / std(历史同比)
#    - 触发条件：|z[t]| ≥ yoy_threshold
#    - 实务含义：相比过去历年同期变化的「正常范围」，今年/当期的同比
#      变化偏离多少个 σ。|z|≥2 视为偏离，|z|≥3 视为显著。
#
# 2. 环比 z-score (zscore_mom)
#    - 环比变化 Δ_mom[t] = values[t] - values[t-1]  （按时序相邻点）
#    - 与同比算法相同，但参考窗是「最近 k 个相邻变化」。
#    - 实务含义：相邻期之间的波动幅度，与最近历史波动相比偏离多少 σ。
#
# 3. 单点跳跃 (jump_detector)
#    - 先做线性去势：trend = a + b * t（最小二乘）；
#    - 残差 r[t] = values[t] - trend[t]；
#    - 残差 z[t] = r[t] / std(r)；
#    - 触发条件：|z[t]| ≥ jump_threshold。
#    - 实务含义：在剔除长期趋势后，「这一年」相比趋势线偏离多少 σ。
#      这是「断崖式变化」最常被关注的场景：连续多年稳定，突然某一年
#      跳得很高或掉得很低（口径变更 / 归类调整 / 填报错位等）。
#
# 三种算法的「严重度」按 |z| 评级：
#   - info     |z| ≤ 1.5  （轻微偏离，未必异常）
#   - warn     1.5 < |z| ≤ 2.5
#   - error    2.5 < |z| ≤ 3.5
#   - critical |z| > 3.5
# ---------------------------------------------------------------------------


# 断崖 / 同比 / 环比 默认阈值
JUMP_DEFAULT_THRESHOLD: float = 3.0
YOY_DEFAULT_THRESHOLD: float = 2.5
MOM_DEFAULT_THRESHOLD: float = 2.5
JUMP_DEFAULT_BASELINE_MIN: int = 3

VALID_KINDS: frozenset[str] = frozenset({"yoy", "mom", "jump"})


@dataclass(frozen=True)
class JumpConfig:
    """断崖 / 同比 / 环比检测配置。

    :param threshold: 触发阈值（z-score 绝对值）；不同 kind 共用。
    :param baseline_min: 计算参考窗（历史同比 / 环比 / 残差）至少
                        需要多少有效历史点；不足时不触发。
    :param yoy_threshold: 同比 z-score 触发阈值（覆盖 threshold）。
    :param mom_threshold: 环比 z-score 触发阈值（覆盖 threshold）。
    :param jump_threshold: 断崖 z-score 触发阈值（覆盖 threshold）。
    :param baseline_min_jump: 断崖参考窗最少点数（覆盖 baseline_min）。
    """

    threshold: float = JUMP_DEFAULT_THRESHOLD
    baseline_min: int = JUMP_DEFAULT_BASELINE_MIN
    yoy_threshold: float = YOY_DEFAULT_THRESHOLD
    mom_threshold: float = MOM_DEFAULT_THRESHOLD
    jump_threshold: float = JUMP_DEFAULT_THRESHOLD
    baseline_min_jump: int = JUMP_DEFAULT_BASELINE_MIN

    def __post_init__(self) -> None:
        for name, val in (
            ("threshold", self.threshold),
            ("yoy_threshold", self.yoy_threshold),
            ("mom_threshold", self.mom_threshold),
            ("jump_threshold", self.jump_threshold),
        ):
            if val <= 0:
                raise ValueError(f"{name} must be > 0, got {val!r}")
        for name, val in (
            ("baseline_min", self.baseline_min),
            ("baseline_min_jump", self.baseline_min_jump),
        ):
            if val < 2:
                raise ValueError(f"{name} must be >= 2, got {val!r}")

    def threshold_for(self, kind: str) -> float:
        """按 kind 取阈值。"""
        if kind == "yoy":
            return float(self.yoy_threshold)
        if kind == "mom":
            return float(self.mom_threshold)
        if kind == "jump":
            return float(self.jump_threshold)
        raise ValueError(f"invalid kind {kind!r}; must be one of {sorted(VALID_KINDS)}")

    def baseline_for(self, kind: str) -> int:
        """按 kind 取最少历史点数。"""
        if kind == "jump":
            return int(self.baseline_min_jump)
        return int(self.baseline_min)


@dataclass(frozen=True)
class JumpPoint:
    """单点检测结果（一个时点）。

    :param index: 下标。
    :param year: 年度（若有）。
    :param value: 原始值（None 表示缺数）。
    :param z: 残差 / 同比 / 环比 z-score。
    :param reference_mean: 参考窗均值。
    :param reference_std: 参考窗标准差。
    :param detected: 是否触发阈值。
    :param severity: 严重度评级。
    """

    index: int
    year: int | None
    value: float | None
    z: float
    reference_mean: float
    reference_std: float
    detected: bool
    severity: str

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "year": self.year,
            "value": self.value,
            "z": self.z,
            "reference_mean": self.reference_mean,
            "reference_std": self.reference_std,
            "detected": self.detected,
            "severity": self.severity,
        }


@dataclass(frozen=True)
class JumpDetection:
    """断崖 / 同比 / 环比 综合检测结果。

    :param kind: ``yoy`` / ``mom`` / ``jump``。
    :param detected: 是否有任一时点触发。
    :param n_points: 评估的总时点数（含首点，首点无差分）。
    :param n_detected: 触发的时点数。
    :param points: 所有时点的 :class:`JumpPoint` 列表（含未触发）。
    :param max_abs_z: 最大 |z|（触发的最强证据）。
    :param trigger_index: 最强触发点的下标（未触发为 ``None``）。
    :param trigger_year: 最强触发点的年度（未触发为 ``None``）。
    :param direction: ``up`` / ``down`` / ``flat``。
    :param config: 使用的配置。
    :param severity: 综合严重度评级（取最强点）。
    """

    kind: str
    detected: bool
    n_points: int
    n_detected: int
    points: tuple[JumpPoint, ...]
    max_abs_z: float
    trigger_index: int | None
    trigger_year: int | None
    direction: str
    config: JumpConfig | None = None
    severity: str = "info"

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "detected": self.detected,
            "n_points": self.n_points,
            "n_detected": self.n_detected,
            "points": [p.to_dict() for p in self.points],
            "max_abs_z": self.max_abs_z,
            "trigger_index": self.trigger_index,
            "trigger_year": self.trigger_year,
            "direction": self.direction,
            "config": None if self.config is None else {
                "threshold": self.config.threshold,
                "baseline_min": self.config.baseline_min,
                "yoy_threshold": self.config.yoy_threshold,
                "mom_threshold": self.config.mom_threshold,
                "jump_threshold": self.config.jump_threshold,
                "baseline_min_jump": self.config.baseline_min_jump,
            },
            "severity": self.severity,
        }


def _classify_z_severity(abs_z: float, detected: bool) -> str:
    """按 |z| 评级严重度。"""
    if not detected or math.isnan(abs_z) or math.isinf(abs_z):
        return "info"
    if abs_z <= 1.5:
        return "info"
    if abs_z <= 2.5:
        return "warn"
    if abs_z <= 3.5:
        return "error"
    return "critical"


def _finite_stdev(values: Sequence[float]) -> float:
    """样本标准差（ddof=1）；不足 2 点或恒为 0 时返 ``0.0``。"""
    clean = [v for v in values if v is not None]
    if len(clean) < 2:
        return 0.0
    try:
        return float(statistics.stdev(clean))
    except statistics.StatisticsError:
        return 0.0


def _mean_float(values: Sequence[float]) -> float:
    clean = [v for v in values if v is not None]
    if not clean:
        return 0.0
    return float(statistics.fmean(clean))


def _classify_direction(value: float | None, reference_mean: float) -> str:
    """根据点值与参考均值的关系给出方向：``up``/``down``/``flat``。"""
    if value is None:
        return "flat"
    eps = 1e-9
    if value > reference_mean + eps:
        return "up"
    if value < reference_mean - eps:
        return "down"
    return "flat"


# ---------------------------------------------------------------------------
# 同比 z-score
# ---------------------------------------------------------------------------


def zscore_yoy(
    values: Sequence[float | None] | Iterable[float | None],
    *,
    years: Sequence[int] | None = None,
    cfg: JumpConfig | None = None,
    threshold: float | None = None,
    baseline_min: int | None = None,
) -> list[JumpPoint]:
    """逐年同比 z-score：对每年 ``values[t] - values[t-1]`` 做 z 评分。

    :param values: 时序序列；``None`` / ``NaN`` 视为缺数。
    :param years: 与 ``values`` 对齐的年度；用于回填 ``year``。
    :param cfg: :class:`JumpConfig`；缺省用默认 + ``threshold`` /
                ``baseline_min`` 单参覆盖。
    :param threshold: 同比触发阈值（默认 2.5）。
    :param baseline_min: 触发所需历史同比点数（默认 3）。
    :return: :class:`JumpPoint` 列表，长度等于 ``len(values)``。首点无
             同比差分，返回 z=0 / reference_std=0 / detected=False。
    """
    if cfg is None:
        cfg = JumpConfig(
            threshold=YOY_DEFAULT_THRESHOLD if threshold is None else float(threshold),
            baseline_min=JUMP_DEFAULT_BASELINE_MIN if baseline_min is None else int(baseline_min),
            yoy_threshold=YOY_DEFAULT_THRESHOLD if threshold is None else float(threshold),
        )
    elif threshold is not None or baseline_min is not None:
        cfg = JumpConfig(
            threshold=cfg.yoy_threshold if threshold is None else float(threshold),
            baseline_min=cfg.baseline_min if baseline_min is None else int(baseline_min),
            yoy_threshold=cfg.yoy_threshold if threshold is None else float(threshold),
        )

    cleaned = _clean_values(values)
    n = len(cleaned)
    eff_threshold = cfg.threshold_for("yoy")
    eff_baseline = cfg.baseline_for("yoy")

    points: list[JumpPoint] = []
    # 同比差分序列（长度 n-1），None 表示至少一端缺数
    diffs: list[float | None] = []
    for i in range(1, n):
        cur = cleaned[i]
        prev = cleaned[i - 1]
        if cur is None or prev is None:
            diffs.append(None)
        else:
            diffs.append(cur - prev)

    for i in range(n):
        if i == 0:
            # 首点无同比
            yr = _safe_year_at(years, i)
            points.append(JumpPoint(
                index=i,
                year=yr,
                value=cleaned[i],
                z=0.0,
                reference_mean=0.0,
                reference_std=0.0,
                detected=False,
                severity="info",
            ))
            continue

        # 历史同比：diffs[0..i-2]（不含当前）
        hist = diffs[: i - 1]
        ref_mean = _mean_float(hist)
        ref_std = _finite_stdev(hist)
        cur_diff = diffs[i - 1]
        cur_value = cleaned[i]
        yr = _safe_year_at(years, i)

        if (
            cur_diff is None
            or sum(1 for h in hist if h is not None) < eff_baseline
        ):
            points.append(JumpPoint(
                index=i,
                year=yr,
                value=cur_value,
                z=0.0,
                reference_mean=ref_mean,
                reference_std=ref_std,
                detected=False,
                severity="info",
            ))
            continue

        # 当历史 std=0（同比长期恒定）时用 min 兜底，避免除零且仍能识别跳变
        eff_std = max(ref_std, abs(ref_mean) * 0.01, 1e-9)
        z = (cur_diff - ref_mean) / eff_std
        abs_z = abs(z)
        detected = abs_z >= eff_threshold
        severity = _classify_z_severity(abs_z, detected)
        points.append(JumpPoint(
            index=i,
            year=yr,
            value=cur_value,
            z=z,
            reference_mean=ref_mean,
            reference_std=eff_std,
            detected=detected,
            severity=severity,
        ))

    return points


# ---------------------------------------------------------------------------
# 环比 z-score
# ---------------------------------------------------------------------------


def zscore_mom(
    values: Sequence[float | None] | Iterable[float | None],
    *,
    cfg: JumpConfig | None = None,
    threshold: float | None = None,
    baseline_min: int | None = None,
) -> list[JumpPoint]:
    """相邻点环比 z-score：对 ``values[t] - values[t-1]`` 做 z 评分。

    同比 / 环比算法相似，但环比的「参考窗」是「最近 k 个相邻变化」，
    而同比按年度对齐。两者在 5 年时序下等价（每年只有一个相邻差分），
    在月度 / 周度时序下环比更灵敏。

    :param values: 时序序列；``None`` / ``NaN`` 视为缺数。
    :param cfg / threshold / baseline_min: 同 :func:`zscore_yoy`。
    :return: :class:`JumpPoint` 列表，长度等于 ``len(values)``。
    """
    if cfg is None:
        cfg = JumpConfig(
            threshold=MOM_DEFAULT_THRESHOLD if threshold is None else float(threshold),
            baseline_min=JUMP_DEFAULT_BASELINE_MIN if baseline_min is None else int(baseline_min),
            mom_threshold=MOM_DEFAULT_THRESHOLD if threshold is None else float(threshold),
        )
    elif threshold is not None or baseline_min is not None:
        cfg = JumpConfig(
            threshold=cfg.mom_threshold if threshold is None else float(threshold),
            baseline_min=cfg.baseline_min if baseline_min is None else int(baseline_min),
            mom_threshold=cfg.mom_threshold if threshold is None else float(threshold),
        )

    cleaned = _clean_values(values)
    n = len(cleaned)
    eff_threshold = cfg.threshold_for("mom")
    eff_baseline = cfg.baseline_for("mom")

    points: list[JumpPoint] = []
    diffs: list[float | None] = []
    for i in range(1, n):
        cur = cleaned[i]
        prev = cleaned[i - 1]
        if cur is None or prev is None:
            diffs.append(None)
        else:
            diffs.append(cur - prev)

    for i in range(n):
        if i == 0:
            points.append(JumpPoint(
                index=i,
                year=None,
                value=cleaned[i],
                z=0.0,
                reference_mean=0.0,
                reference_std=0.0,
                detected=False,
                severity="info",
            ))
            continue

        hist = diffs[: i - 1]
        ref_mean = _mean_float(hist)
        ref_std = _finite_stdev(hist)
        cur_diff = diffs[i - 1]
        cur_value = cleaned[i]

        if (
            cur_diff is None
            or sum(1 for h in hist if h is not None) < eff_baseline
        ):
            points.append(JumpPoint(
                index=i,
                year=None,
                value=cur_value,
                z=0.0,
                reference_mean=ref_mean,
                reference_std=ref_std,
                detected=False,
                severity="info",
            ))
            continue

        # 当历史 std=0（环比长期恒定）时用 min 兜底，避免除零且仍能识别跳变
        eff_std = max(ref_std, abs(ref_mean) * 0.01, 1e-9)
        z = (cur_diff - ref_mean) / eff_std
        abs_z = abs(z)
        detected = abs_z >= eff_threshold
        severity = _classify_z_severity(abs_z, detected)
        points.append(JumpPoint(
            index=i,
            year=None,
            value=cur_value,
            z=z,
            reference_mean=ref_mean,
            reference_std=ref_std,
            detected=detected,
            severity=severity,
        ))

    return points


# ---------------------------------------------------------------------------
# 单点跳跃（去势后残差 z-score）
# ---------------------------------------------------------------------------


def _linear_trend(values: Sequence[float | None]) -> tuple[list[float], float, float]:
    """对 ``values`` 做最小二乘线性拟合，返回 ``(trend, slope, intercept)``。

    趋势使用全部有效点的最小二乘；点过少（< 2）时返回常数 ``mean``。
    """
    xs: list[float] = []
    ys: list[float] = []
    for i, v in enumerate(values):
        if v is None:
            continue
        xs.append(float(i))
        ys.append(float(v))
    if len(xs) < 2:
        mean = float(statistics.fmean(ys)) if ys else 0.0
        trend = [mean] * len(values)
        return trend, 0.0, mean
    # numpy 不依赖：用纯 Python 算 a, b
    n_x = len(xs)
    mean_x = sum(xs) / n_x
    mean_y = sum(ys) / n_x
    num = sum((xs[i] - mean_x) * (ys[i] - mean_y) for i in range(n_x))
    den = sum((xs[i] - mean_x) ** 2 for i in range(n_x))
    slope = num / den if den > 0 else 0.0
    intercept = mean_y - slope * mean_x
    trend = [slope * i + intercept for i in range(len(values))]
    return trend, slope, intercept


def _residual_stdev(residuals: Sequence[float | None]) -> float:
    """残差标准差（ddof=1）。"""
    clean = [float(r) for r in residuals if r is not None]
    if len(clean) < 2:
        return 0.0
    try:
        return float(statistics.stdev(clean))
    except statistics.StatisticsError:
        return 0.0


def _robust_median(values: Sequence[float | None]) -> float:
    """中位数；空序列返 ``0.0``。"""
    clean = sorted(float(v) for v in values if v is not None)
    if not clean:
        return 0.0
    n = len(clean)
    mid = n // 2
    if n % 2 == 1:
        return clean[mid]
    return (clean[mid - 1] + clean[mid]) / 2.0


def _mad_scale(values: Sequence[float | None], center: float) -> float:
    """MAD（median absolute deviation）作为稳健尺度，乘 ``1.4826`` 近似 σ。

    用于单点跳跃检测：相比普通 stdev，MAD 不被单一离群点拉偏，能更
    好地识别「其它点的典型偏移」并把跳跃点识别出来。
    """
    abs_dev = sorted(abs(float(v) - center) for v in values if v is not None)
    if len(abs_dev) < 2:
        return 0.0
    n = len(abs_dev)
    mid = n // 2
    if n % 2 == 1:
        mad = abs_dev[mid]
    else:
        mad = (abs_dev[mid - 1] + abs_dev[mid]) / 2.0
    return mad * 1.4826


def jump_detector(
    values: Sequence[float | None] | Iterable[float | None],
    *,
    years: Sequence[int] | None = None,
    cfg: JumpConfig | None = None,
    threshold: float | None = None,
    baseline_min: int | None = None,
) -> list[JumpPoint]:
    """单点跳跃检测：去势后残差 z-score（稳健版 median + MAD）。

    算法：
      1. 计算 ``center = median(values)``（中位数，不被单一离群点拉偏）；
      2. 残差 r[i] = values[i] - center；
      3. 稳健尺度 σ_MAD = 1.4826 × median(|r[i]|)；
      4. z[i] = r[i] / σ_MAD；
      5. |z[i]| ≥ jump_threshold 视为触发。

    之所以选 median + MAD 而非线性最小二乘：
      - 线性最小二乘会被跳跃点「拉偏」，跳跃点的残差反而不显著；
      - MAD 不被跳跃点影响，能正确识别「这一点的偏移远超其它点的典型偏移」。

    :param values: 时序序列。
    :param years: 与 ``values`` 对齐的年度。
    :param cfg / threshold / baseline_min: 同 :func:`zscore_yoy`。
    :return: :class:`JumpPoint` 列表。
    """
    if cfg is None:
        cfg = JumpConfig(
            threshold=JUMP_DEFAULT_THRESHOLD if threshold is None else float(threshold),
            baseline_min_jump=JUMP_DEFAULT_BASELINE_MIN if baseline_min is None else int(baseline_min),
            jump_threshold=JUMP_DEFAULT_THRESHOLD if threshold is None else float(threshold),
        )
    elif threshold is not None or baseline_min is not None:
        cfg = JumpConfig(
            threshold=cfg.jump_threshold if threshold is None else float(threshold),
            baseline_min_jump=cfg.baseline_min_jump if baseline_min is None else int(baseline_min),
            jump_threshold=cfg.jump_threshold if threshold is None else float(threshold),
        )

    cleaned = _clean_values(values)
    n = len(cleaned)
    eff_threshold = cfg.threshold_for("jump")
    eff_baseline = cfg.baseline_for("jump")

    valid_n = sum(1 for v in cleaned if v is not None)
    center = _robust_median(cleaned)
    sigma = _mad_scale(cleaned, center)
    # 当 sigma=0 时也用 min 兜底，避免除零且仍能识别跳跃
    eff_sigma = max(sigma, abs(center) * 0.01, 1e-9)

    insufficient = valid_n < eff_baseline or eff_sigma <= 0

    points: list[JumpPoint] = []
    for i in range(n):
        yr = _safe_year_at(years, i)
        cur = cleaned[i]
        if cur is None:
            points.append(JumpPoint(
                index=i,
                year=yr,
                value=None,
                z=0.0,
                reference_mean=center,
                reference_std=float(eff_sigma),
                detected=False,
                severity="info",
            ))
            continue

        if insufficient:
            points.append(JumpPoint(
                index=i,
                year=yr,
                value=cur,
                z=0.0,
                reference_mean=center,
                reference_std=float(eff_sigma),
                detected=False,
                severity="info",
            ))
            continue

        residual = cur - center
        z = residual / eff_sigma
        abs_z = abs(z)
        detected = abs_z >= eff_threshold
        severity = _classify_z_severity(abs_z, detected)
        points.append(JumpPoint(
            index=i,
            year=yr,
            value=cur,
            z=z,
            reference_mean=float(center),
            reference_std=float(eff_sigma),
            detected=detected,
            severity=severity,
        ))

    return points


# ---------------------------------------------------------------------------
# 综合高阶接口：detect_jumps
# ---------------------------------------------------------------------------


def _safe_year_at(years: Sequence[int] | None, idx: int) -> int | None:
    if years is None:
        return None
    if idx < 0 or idx >= len(years):
        return None
    try:
        return int(years[idx])
    except (TypeError, ValueError):
        return None


def _aggregate_detection(
    kind: str,
    points: Sequence[JumpPoint],
    cfg: JumpConfig | None,
    years: Sequence[int] | None,
) -> JumpDetection:
    """把 :class:`JumpPoint` 列表聚合成 :class:`JumpDetection`。"""
    detected_points = [p for p in points if p.detected]
    n_detected = len(detected_points)
    max_abs_z = max((abs(p.z) for p in points), default=0.0)

    if detected_points:
        # 最强点：max_abs_z 最大
        best = max(detected_points, key=lambda p: abs(p.z))
        trigger_index = best.index
        trigger_year = _safe_year_at(years, trigger_index)
        direction = _classify_direction(best.value, best.reference_mean)
        severity = best.severity
        detected = True
    else:
        trigger_index = None
        trigger_year = None
        direction = "flat"
        severity = "info"
        detected = False

    return JumpDetection(
        kind=kind,
        detected=detected,
        n_points=len(points),
        n_detected=n_detected,
        points=tuple(points),
        max_abs_z=float(max_abs_z),
        trigger_index=trigger_index,
        trigger_year=trigger_year,
        direction=direction,
        config=cfg,
        severity=severity,
    )


def detect_jumps(
    values: Sequence[float | None] | Iterable[float | None],
    *,
    kind: str = "jump",
    years: Sequence[int] | None = None,
    cfg: JumpConfig | None = None,
    threshold: float | None = None,
    baseline_min: int | None = None,
) -> JumpDetection:
    """断崖 / 同比 / 环比综合检测高阶接口。

    :param values: 时序序列。
    :param kind: ``yoy`` / ``mom`` / ``jump``（默认 ``jump``）。
    :param years: 年度（仅 ``yoy`` / ``jump`` 适用）。
    :param cfg / threshold / baseline_min: 配置覆盖。
    :return: :class:`JumpDetection`，总是非空（未触发时
             ``detected=False``、``max_abs_z=0.0``、``severity="info"``）。
    """
    if kind not in VALID_KINDS:
        raise ValueError(
            f"kind must be one of {sorted(VALID_KINDS)}, got {kind!r}"
        )

    if kind == "yoy":
        pts = zscore_yoy(values, years=years, cfg=cfg,
                         threshold=threshold, baseline_min=baseline_min)
    elif kind == "mom":
        pts = zscore_mom(values, cfg=cfg,
                         threshold=threshold, baseline_min=baseline_min)
    else:  # jump
        pts = jump_detector(values, years=years, cfg=cfg,
                            threshold=threshold, baseline_min=baseline_min)

    return _aggregate_detection(kind, pts, cfg, years)


def jump_config_from_dict(d: Mapping) -> JumpConfig:
    """从字典构造 :class:`JumpConfig`，缺字段走默认。"""
    return JumpConfig(
        threshold=float(d.get("threshold", JUMP_DEFAULT_THRESHOLD)),
        baseline_min=int(d.get("baseline_min", JUMP_DEFAULT_BASELINE_MIN)),
        yoy_threshold=float(d.get("yoy_threshold", YOY_DEFAULT_THRESHOLD)),
        mom_threshold=float(d.get("mom_threshold", MOM_DEFAULT_THRESHOLD)),
        jump_threshold=float(d.get("jump_threshold", JUMP_DEFAULT_THRESHOLD)),
        baseline_min_jump=int(d.get("baseline_min_jump", JUMP_DEFAULT_BASELINE_MIN)),
    )


def _default_jump_params_path(meta_dir: str | Path | None) -> Path:
    base = Path(meta_dir) if meta_dir else Path("meta")
    return base / "jump_params.yaml"


@lru_cache(maxsize=4)
def _load_jump_params_cached(path_str: str) -> dict:
    path = Path(path_str)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, Mapping):
        raise ValueError(f"jump_params.yaml must be a mapping, got {type(data).__name__}")
    return dict(data)


def load_jump_params(meta_dir: str | Path | None = None) -> dict:
    """加载 ``meta/jump_params.yaml``；缺文件返回 ``{}``。

    文件结构：

    .. code-block:: yaml

        defaults:
          threshold: 3.0
          yoy_threshold: 2.5
          mom_threshold: 2.5
          jump_threshold: 3.0
          baseline_min: 3
          baseline_min_jump: 3
        indicators:
          K05:
            jump_threshold: 2.5
            baseline_min_jump: 2
    """
    path = _default_jump_params_path(meta_dir)
    return _load_jump_params_cached(str(path.resolve()))


def get_jump_config_for_indicator(
    indicator_code: str,
    meta_dir: str | Path | None = None,
) -> JumpConfig:
    """根据指标编号返回 :class:`JumpConfig`，未配置返回全局默认。"""
    params = load_jump_params(meta_dir)
    defaults = params.get("defaults") or {}
    per_indicator = (params.get("indicators") or {}).get(indicator_code) or {}
    merged = {**defaults, **per_indicator}
    return jump_config_from_dict(merged)
