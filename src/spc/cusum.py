"""CUSUM（累积和控制图）均值漂移检测。

学术背景：累积和控制图用于检测过程均值的小幅但持续偏移，相比常规 Shewhart
控制图（3σ）灵敏度更高。常用两种形式：

- 单边 CUSUM（upper / lower）：检测「均值向上 / 向下偏移 Δ」；
- 双边 CUSUM：同时检测向上、向下偏移；用 ``max(S+, S-)`` 判断。

参数约定（参考 Page 1954 / Montgomery 《Introduction to Statistical
Quality Control》第 6 章）：

- ``k = Δ / (2σ)``：参考值（allowance）；通常取 0.5 即检测 1σ 偏移。
- ``h``：决策限（decision interval）；通常 ARL₀ ≈ 1/α 取 ``h = 4σ`` 或 5σ。
  本模块里 ``h`` 与 ``k`` 同一量纲（同 σ 单位）。

输入 / 输出约定：

- 输入 ``values``：逐年 / 期值序列；``None`` / ``NaN`` 视为缺数跳过。
- 输出：累积和序列 + 首次越界时点 + 是否触发漂移。

典型用法：

    >>> cfg = CusumConfig(k=0.5, h=5.0, side="two")
    >>> drift = detect_drift(values, cfg=cfg, ref=(0, 4))
    >>> if drift.detected:
    ...     print(drift.trigger_index, drift.magnitude, drift.severity)

与项目其它模块一致：
- ``detect_drift`` 是高阶接口，返回 :class:`CusumDrift`。
- 单步算法可用 :func:`one_sided_cusum` / :func:`two_sided_cusum` 直接调用，
  便于在 SPC 控制图绘制时复用累积和序列。

参考期（reference period）：用前 N 个点估计 μ₀；后续点用于累计和计算。
若不指定 ``ref``，默认用前 1/3 段或全部点估计均值与标准差（min ≥ 2）。

数据缺数策略：
- 估计 μ₀、σ 时跳过 ``None`` / ``NaN``；
- 累积和计算时遇到 ``None`` / ``NaN`` 当作"未观测"，不更新累积和（不归零、不跳跃），
  后续点继续累积；这样缺数不会破坏时序趋势信号。
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import yaml


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

# 默认参数（典型工业实践：k=0.5σ 检测 1σ 偏移；h=5σ 误报 ARL ≈ 465）
CUSUM_DEFAULT_K: float = 0.5
CUSUM_DEFAULT_H: float = 5.0

VALID_SIDES: frozenset[str] = frozenset({"upper", "lower", "two"})


# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CusumConfig:
    """CUSUM 检测配置。

    :param k: 参考值（allowance），单位与 ``sigma`` 一致；典型 0.5。
    :param h: 决策限，单位与 ``sigma`` 一致；典型 4–5。
    :param side: ``upper`` / ``lower`` / ``two``。
    :param min_points: 触发漂移所需的最少累计点数（默认 2）。
    """

    k: float = CUSUM_DEFAULT_K
    h: float = CUSUM_DEFAULT_H
    side: str = "two"
    min_points: int = 2

    def __post_init__(self) -> None:  # noqa: D401
        if self.side not in VALID_SIDES:
            raise ValueError(
                f"invalid side {self.side!r}; must be one of {sorted(VALID_SIDES)}"
            )
        if self.k < 0:
            raise ValueError(f"k must be >= 0, got {self.k!r}")
        if self.h <= 0:
            raise ValueError(f"h must be > 0, got {self.h!r}")
        if self.min_points < 1:
            raise ValueError(f"min_points must be >= 1, got {self.min_points!r}")


@dataclass(frozen=True)
class CusumDrift:
    """CUSUM 漂移检测结果。

    :param detected: 是否检测到漂移（任一侧越限）。
    :param trigger_index: 触发点的下标（首越限）；未触发为 ``None``。
    :param trigger_year: 触发点对应的年度（若有）；未触发为 ``None``。
    :param side: 触发方向 ``upper`` / ``lower``；未触发为 ``None``。
    :param magnitude: 触发时累积和的绝对值（用于排行严重度）。
    :param cumulative: 完整累积和序列（双边时为 ``max(S+, S-)``）；
                       单边时为对应方向累积和。
    :param upper_cumulative: 上侧累积和序列（双边时使用）。
    :param lower_cumulative: 下侧累积和序列（双边时使用）。
    :param baseline_mean: 参考期均值。
    :param baseline_sigma: 参考期标准差（样本标准差，ddof=1）。
    :param baseline_indices: 参考期索引范围（左闭右开）。
    :param threshold_h: 决策限。
    :param config: 使用的配置。
    :param severity: 严重度评级 ``info`` / ``warn`` / ``error`` / ``critical``。
    """

    detected: bool
    trigger_index: int | None
    trigger_year: int | None
    side: str | None
    magnitude: float
    cumulative: list[float]
    upper_cumulative: list[float] = field(default_factory=list)
    lower_cumulative: list[float] = field(default_factory=list)
    baseline_mean: float = 0.0
    baseline_sigma: float = 0.0
    baseline_indices: tuple[int, int] = (0, 0)
    threshold_h: float = CUSUM_DEFAULT_H
    config: CusumConfig | None = None
    severity: str = "info"

    def to_dict(self) -> dict:
        """转换为可 JSON 序列化的字典。"""
        return {
            "detected": self.detected,
            "trigger_index": self.trigger_index,
            "trigger_year": self.trigger_year,
            "side": self.side,
            "magnitude": self.magnitude,
            "cumulative": list(self.cumulative),
            "upper_cumulative": list(self.upper_cumulative),
            "lower_cumulative": list(self.lower_cumulative),
            "baseline_mean": self.baseline_mean,
            "baseline_sigma": self.baseline_sigma,
            "baseline_indices": list(self.baseline_indices),
            "threshold_h": self.threshold_h,
            "config": None if self.config is None else {
                "k": self.config.k,
                "h": self.config.h,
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


def _split_reference(values: Sequence[float | None], ref: tuple[int, int] | None):
    """确定参考期并返回 ``(ref_start, ref_end, mu, sigma, effective_values)``。

    ``effective_values`` 中 ``None`` 表示缺数，但保留索引对齐后续累积和。
    """
    n = len(values)
    if n == 0:
        return 0, 0, 0.0, 0.0, list(values)

    if ref is None:
        # 默认用前 1/3 段，至少 2 个点
        ref_len = max(2, n // 3)
        ref_start, ref_end = 0, min(ref_len, n)
    else:
        ref_start, ref_end = int(ref[0]), int(ref[1])
        if ref_start < 0:
            ref_start = 0
        if ref_end > n:
            ref_end = n
        if ref_end <= ref_start:
            # 兜底：取前 2 个
            ref_start, ref_end = 0, min(2, n)

    ref_slice = values[ref_start:ref_end]
    ref_clean = [v for v in ref_slice if v is not None]
    if len(ref_clean) < 2:
        # 参考期数据不足，兜底使用全部非 None 值
        all_clean = [v for v in values if v is not None]
        if len(all_clean) < 2:
            mu = float(statistics.fmean(all_clean)) if all_clean else 0.0
            sigma = 0.0
        else:
            mu = float(statistics.fmean(all_clean))
            sigma = float(statistics.stdev(all_clean))
    else:
        mu = float(statistics.fmean(ref_clean))
        # 样本标准差（ddof=1）；若全部相等则 stdev=0，下面兜底成 1.0
        try:
            sigma = float(statistics.stdev(ref_clean))
        except statistics.StatisticsError:
            sigma = 0.0

    return ref_start, ref_end, mu, sigma, list(values)


def _classify_severity(magnitude: float, h: float) -> str:
    """按累积和 / 决策限的比例返回严重度。

    - magnitude <= h            → info（已触发但接近决策限）
    - magnitude in (h, 1.5h]    → warn
    - magnitude in (1.5h, 2h]   → error
    - magnitude > 2h            → critical
    """
    if h <= 0:
        return "critical" if magnitude > 0 else "info"
    ratio = magnitude / h
    if ratio <= 1.0:
        return "info"
    if ratio <= 1.5:
        return "warn"
    if ratio <= 2.0:
        return "error"
    return "critical"


# ---------------------------------------------------------------------------
# 核心算法
# ---------------------------------------------------------------------------


def one_sided_cusum(
    values: Sequence[float | None],
    *,
    k: float = CUSUM_DEFAULT_K,
    h: float = CUSUM_DEFAULT_H,
    side: str = "upper",
    mu: float | None = None,
    sigma: float | None = None,
    ref: tuple[int, int] | None = None,
) -> tuple[list[float], int | None]:
    """单边 CUSUM 计算。

    :param values: 输入序列；``None`` 表示缺数，不更新累积和。
    :param k: 参考值（已按 σ 归一化）。
    :param h: 决策限。
    :param side: ``upper``（检测向上漂移）或 ``lower``（检测向下漂移）。
    :param mu: 手动指定 μ₀；缺省则从 ``ref`` 段估计。
    :param sigma: 手动指定 σ；缺省则从 ``ref`` 段估计；若为 0 兜底为 1.0。
    :param ref: 参考期索引 ``(start, end)``；缺省用前 1/3 段。
    :return: ``(cumulative_series, trigger_index)``；未触发 trigger_index=None。
    """
    if side not in ("upper", "lower"):
        raise ValueError(f"side must be 'upper' or 'lower', got {side!r}")

    ref_start, ref_end, mu_est, sigma_est, effective = _split_reference(values, ref)
    if mu is None:
        mu = mu_est
    if sigma is None:
        sigma = sigma_est
    if sigma == 0:
        sigma = 1.0  # 全部相等时仍要计算，使用单位 σ

    cumulative: list[float] = []
    running = 0.0
    trigger_index: int | None = None

    for i, v in enumerate(effective):
        # 参考期内累积和设为 0（业内约定：基线期不参与）
        if ref_start <= i < ref_end:
            cumulative.append(0.0)
            continue
        if v is None:
            cumulative.append(running)
            continue

        if side == "upper":
            running = max(0.0, running + (v - mu) / sigma - k)
        else:  # lower
            running = max(0.0, running + (mu - v) / sigma - k)

        cumulative.append(running)

        if trigger_index is None and running > h:
            trigger_index = i

    return cumulative, trigger_index


def two_sided_cusum(
    values: Sequence[float | None],
    *,
    k: float = CUSUM_DEFAULT_K,
    h: float = CUSUM_DEFAULT_H,
    mu: float | None = None,
    sigma: float | None = None,
    ref: tuple[int, int] | None = None,
) -> tuple[list[float], list[float], list[float], int | None, str | None]:
    """双边 CUSUM 计算：同时维护 S+ / S-，返回 ``max`` 序列与触发信息。

    :return: ``(upper_series, lower_series, max_series, trigger_index, trigger_side)``
             ``max_series[i] = max(upper[i], lower[i])``；触发方向为
             ``upper`` 或 ``lower``；未触发后两项为 ``None``。
    """
    ref_start, ref_end, mu_est, sigma_est, effective = _split_reference(values, ref)
    if mu is None:
        mu = mu_est
    if sigma is None:
        sigma = sigma_est
    if sigma == 0:
        sigma = 1.0

    upper: list[float] = []
    lower: list[float] = []
    max_series: list[float] = []
    s_plus = 0.0
    s_minus = 0.0
    trigger_index: int | None = None
    trigger_side: str | None = None

    for i, v in enumerate(effective):
        if ref_start <= i < ref_end:
            upper.append(0.0)
            lower.append(0.0)
            max_series.append(0.0)
            continue
        if v is None:
            upper.append(s_plus)
            lower.append(s_minus)
            max_series.append(max(s_plus, s_minus))
            continue

        s_plus = max(0.0, s_plus + (v - mu) / sigma - k)
        s_minus = max(0.0, s_minus + (mu - v) / sigma - k)

        upper.append(s_plus)
        lower.append(s_minus)
        m = max(s_plus, s_minus)
        max_series.append(m)

        if trigger_index is None and m > h:
            trigger_index = i
            trigger_side = "upper" if s_plus >= s_minus else "lower"

    return upper, lower, max_series, trigger_index, trigger_side


# ---------------------------------------------------------------------------
# 高阶接口：detect_drift
# ---------------------------------------------------------------------------


def detect_drift(
    values: Sequence[float | None] | Iterable[float | None],
    *,
    cfg: CusumConfig | None = None,
    k: float | None = None,
    h: float | None = None,
    side: str | None = None,
    min_points: int | None = None,
    ref: tuple[int, int] | None = None,
    years: Sequence[int] | None = None,
) -> CusumDrift:
    """检测时序数据的均值漂移。

    任一形式：
    - ``detect_drift(values, cfg=CusumConfig(0.5, 5.0, "two"))``
    - ``detect_drift(values, k=0.5, h=5.0, side="two", years=[2020..2024])``

    :param values: 输入序列。
    :param cfg: :class:`CusumConfig`；若指定，则 ``k`` / ``h`` / ``side`` 取自 cfg。
    :param k / h / side / min_points: 单参数覆盖；``cfg`` 缺省时生效。
    :param ref: 参考期 ``(start, end)``，缺省前 1/3 段。
    :param years: 与 ``values`` 对齐的年度；用于回填 ``trigger_year``。
    :return: :class:`CusumDrift`。
    """
    effective_cfg = cfg
    if effective_cfg is None:
        effective_cfg = CusumConfig(
            k=CUSUM_DEFAULT_K if k is None else float(k),
            h=CUSUM_DEFAULT_H if h is None else float(h),
            side="two" if side is None else side,
            min_points=2 if min_points is None else int(min_points),
        )
    else:
        # 若同时传入 cfg 和单项覆盖，以单项覆盖为准
        if k is not None or h is not None or side is not None or min_points is not None:
            effective_cfg = CusumConfig(
                k=CUSUM_DEFAULT_K if k is None else float(k),
                h=CUSUM_DEFAULT_H if h is None else float(h),
                side=effective_cfg.side if side is None else side,
                min_points=effective_cfg.min_points if min_points is None else int(min_points),
            )

    cleaned = _clean_values(values)
    n = len(cleaned)
    ref_start, ref_end, mu, sigma, _ = _split_reference(cleaned, ref)

    if effective_cfg.side == "two":
        upper, lower, max_series, idx, tside = two_sided_cusum(
            cleaned,
            k=effective_cfg.k,
            h=effective_cfg.h,
            mu=mu,
            sigma=sigma,
            ref=(ref_start, ref_end),
        )
        # 至少累计 min_points 个有效点才算漂移（参考期之后）
        if idx is not None:
            post_ref_count = sum(
                1 for i, v in enumerate(cleaned)
                if v is not None and not (ref_start <= i < ref_end)
            )
            if post_ref_count < effective_cfg.min_points:
                idx = None
                tside = None
        detected = idx is not None
        magnitude = max_series[idx] if detected else 0.0
        trigger_year = (
            int(years[idx]) if detected and years is not None and idx < len(years) else None
        )
        return CusumDrift(
            detected=detected,
            trigger_index=idx,
            trigger_year=trigger_year,
            side=tside,
            magnitude=float(magnitude),
            cumulative=list(max_series),
            upper_cumulative=list(upper),
            lower_cumulative=list(lower),
            baseline_mean=mu,
            baseline_sigma=sigma,
            baseline_indices=(ref_start, ref_end),
            threshold_h=effective_cfg.h,
            config=effective_cfg,
            severity=_classify_severity(float(magnitude), effective_cfg.h),
        )

    # 单边
    series, idx = one_sided_cusum(
        cleaned,
        k=effective_cfg.k,
        h=effective_cfg.h,
        side=effective_cfg.side,
        mu=mu,
        sigma=sigma,
        ref=(ref_start, ref_end),
    )
    if idx is not None:
        post_ref_count = sum(
            1 for i, v in enumerate(cleaned)
            if v is not None and not (ref_start <= i < ref_end)
        )
        if post_ref_count < effective_cfg.min_points:
            idx = None
    detected = idx is not None
    magnitude = series[idx] if detected else 0.0
    trigger_year = (
        int(years[idx]) if detected and years is not None and idx < len(years) else None
    )
    return CusumDrift(
        detected=detected,
        trigger_index=idx,
        trigger_year=trigger_year,
        side=effective_cfg.side if detected else None,
        magnitude=float(magnitude),
        cumulative=list(series),
        upper_cumulative=list(series) if effective_cfg.side == "upper" else [0.0] * n,
        lower_cumulative=list(series) if effective_cfg.side == "lower" else [0.0] * n,
        baseline_mean=mu,
        baseline_sigma=sigma,
        baseline_indices=(ref_start, ref_end),
        threshold_h=effective_cfg.h,
        config=effective_cfg,
        severity=_classify_severity(float(magnitude), effective_cfg.h),
    )


# ---------------------------------------------------------------------------
# 配置加载
# ---------------------------------------------------------------------------


def cusum_config_from_dict(d: Mapping) -> CusumConfig:
    """从字典构造 :class:`CusumConfig`，缺字段走默认。"""
    return CusumConfig(
        k=float(d.get("k", CUSUM_DEFAULT_K)),
        h=float(d.get("h", CUSUM_DEFAULT_H)),
        side=str(d.get("side", "two")),
        min_points=int(d.get("min_points", 2)),
    )


def _default_cusum_params_path(meta_dir: str | Path | None) -> Path:
    """拼装 cusum_params.yaml 路径。"""
    base = Path(meta_dir) if meta_dir else Path("meta")
    return base / "cusum_params.yaml"


@lru_cache(maxsize=4)
def _load_cusum_params_cached(path_str: str) -> dict:
    path = Path(path_str)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, Mapping):
        raise ValueError(f"cusum_params.yaml must be a mapping, got {type(data).__name__}")
    return dict(data)


def load_cusum_params(meta_dir: str | Path | None = None) -> dict:
    """加载 ``meta/cusum_params.yaml``；缺文件返回 ``{}``。

    文件结构：

    .. code-block:: yaml

        defaults:
          k: 0.5
          h: 5.0
          side: two
          min_points: 2
        reference_period:
          start_year: 2020
          end_year: 2021
        indicators:
          K01:
            k: 0.25
            h: 4.0
          Z02:
            side: upper
    """
    path = _default_cusum_params_path(meta_dir)
    return _load_cusum_params_cached(str(path.resolve()))


def get_config_for_indicator(
    indicator_code: str,
    meta_dir: str | Path | None = None,
) -> CusumConfig:
    """根据指标编号返回 :class:`CusumConfig`，未配置返回全局默认。"""
    params = load_cusum_params(meta_dir)
    defaults = params.get("defaults") or {}
    per_indicator = (params.get("indicators") or {}).get(indicator_code) or {}
    merged = {**defaults, **per_indicator}
    return cusum_config_from_dict(merged)