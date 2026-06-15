"""EWMA（指数加权移动平均控制图）均值小幅漂移检测。

学术背景：EWMA 控制图（Roberts 1959 / Montgomery 第 7 章）用于检测过程均值
的小幅但持续偏移。权重按指数衰减，越近的样本权重越大，越远的越小。

统计量：

.. math::

    z_t = \\lambda \\cdot x_t + (1 - \\lambda) \\cdot z_{t-1}, \\quad z_0 = \\mu_0

控制限（方差来自参考期 σ）：

.. math::

    UCL/LCL = \\mu_0 \\pm L \\cdot \\sigma \\cdot \\sqrt{\\frac{\\lambda}{2-\\lambda}
        \\left(1 - (1-\\lambda)^{2t}\\right)}

- ``\\lambda \\in (0, 1]``：衰减系数；常用 ``0.2`` 或 ``0.3``。
- ``L``：控制限系数；常用 ``3``（3σ 等效）。
- 越近的点权重越大，对小幅但持续偏移比 Shewhart 控制图更灵敏。

参数约定：

- 输入 ``values``：逐年 / 期值序列；``None`` / ``NaN`` 视为缺数跳过。
- 输出：EWMA 序列 + 上下控制限 + 首次越界时点 + 是否触发漂移。

典型用法：

    >>> cfg = EwmaConfig(lam=0.3, l=3.0)
    >>> shift = detect_shift(values, cfg=cfg, ref=(0, 4))
    >>> if shift.detected:
    ...     print(shift.trigger_index, shift.magnitude, shift.severity)

与 CUSUM 的区别：
- CUSUM 检测「累积偏移」；适合偏移较缓慢、跨度大。
- EWMA 检测「加权平均偏移」；适合偏移小但持续，对近期变化更敏感。
- 实务上两者结合：先用 CUSUM/EWMA 触发可疑年度，再用断崖 / 同表勾稽定位原因。

参考期（reference period）：用前 N 个点估计 μ₀；后续点用于 EWMA 计算。
若不指定 ``ref``，默认用前 1/3 段或全部点估计均值与标准差（min ≥ 2）。

数据缺数策略：
- 估计 μ₀、σ 时跳过 ``None`` / ``NaN``；
- EWMA 计算时遇到 ``None`` / ``NaN`` 当作"未观测"，不更新 z_t；
  上一时刻的 z_t 继续向下传递，控制限仍按时点 ``t`` 计算。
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

# 默认参数（典型工业实践：λ=0.2 检测小偏移；L=3 等效 3σ）
EWMA_DEFAULT_LAMBDA: float = 0.2
EWMA_DEFAULT_L: float = 3.0

VALID_SIDES: frozenset[str] = frozenset({"upper", "lower", "two"})

# λ 合法范围 (0, 1]；极端 λ=1 等价 Shewhart 控制图
LAMBDA_MIN: float = 0.01
LAMBDA_MAX: float = 1.0


# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EwmaConfig:
    """EWMA 检测配置。

    :param lam: 衰减系数 λ ∈ (0, 1]；常用 0.2（小偏移）或 0.3（中等）。
    :param l: 控制限系数 L；常用 3.0（3σ）。
    :param side: ``upper`` / ``lower`` / ``two``。
    :param min_points: 触发漂移所需的最少有效点数（参考期之后；默认 2）。
    :param init_mean: 是否使用 ``ref`` 段均值作为 z_0（默认 True）；
                     若 False 则用全部非 None 值的均值。
    """

    lam: float = EWMA_DEFAULT_LAMBDA
    l: float = EWMA_DEFAULT_L
    side: str = "two"
    min_points: int = 2
    init_mean: bool = True

    def __post_init__(self) -> None:  # noqa: D401
        if self.side not in VALID_SIDES:
            raise ValueError(
                f"invalid side {self.side!r}; must be one of {sorted(VALID_SIDES)}"
            )
        if not (LAMBDA_MIN <= self.lam <= LAMBDA_MAX):
            raise ValueError(
                f"lambda must be in [{LAMBDA_MIN}, {LAMBDA_MAX}], got {self.lam!r}"
            )
        if self.l <= 0:
            raise ValueError(f"L must be > 0, got {self.l!r}")
        if self.min_points < 1:
            raise ValueError(f"min_points must be >= 1, got {self.min_points!r}")


@dataclass(frozen=True)
class EwmaShift:
    """EWMA 漂移检测结果。

    :param detected: 是否检测到漂移（任一侧越限）。
    :param trigger_index: 触发点的下标（首越限）；未触发为 ``None``。
    :param trigger_year: 触发点对应的年度（若有）；未触发为 ``None``。
    :param side: 触发方向 ``upper`` / ``lower``；未触发为 ``None``。
    :param magnitude: 触发时 z_t 与 μ₀ 的偏差（用于排行严重度）。
    :param ewma: 完整 EWMA 序列（双边时为单条 z_t 序列）。
    :param upper_limit: 上控制限序列（与 ``ewma`` 等长）。
    :param lower_limit: 下控制限序列（与 ``ewma`` 等长）。
    :param baseline_mean: 参考期均值 μ₀。
    :param baseline_sigma: 参考期标准差（样本标准差，ddof=1）。
    :param baseline_indices: 参考期索引范围（左闭右开）。
    :param limit_coefficient_l: 控制限系数 L。
    :param config: 使用的配置。
    :param severity: 严重度评级 ``info`` / ``warn`` / ``error`` / ``critical``。
    """

    detected: bool
    trigger_index: int | None
    trigger_year: int | None
    side: str | None
    magnitude: float
    ewma: list[float]
    upper_limit: list[float] = field(default_factory=list)
    lower_limit: list[float] = field(default_factory=list)
    baseline_mean: float = 0.0
    baseline_sigma: float = 0.0
    baseline_indices: tuple[int, int] = (0, 0)
    limit_coefficient_l: float = EWMA_DEFAULT_L
    config: EwmaConfig | None = None
    severity: str = "info"

    def to_dict(self) -> dict:
        """转换为可 JSON 序列化的字典。"""
        return {
            "detected": self.detected,
            "trigger_index": self.trigger_index,
            "trigger_year": self.trigger_year,
            "side": self.side,
            "magnitude": self.magnitude,
            "ewma": list(self.ewma),
            "upper_limit": list(self.upper_limit),
            "lower_limit": list(self.lower_limit),
            "baseline_mean": self.baseline_mean,
            "baseline_sigma": self.baseline_sigma,
            "baseline_indices": list(self.baseline_indices),
            "limit_coefficient_l": self.limit_coefficient_l,
            "config": None if self.config is None else {
                "lam": self.config.lam,
                "l": self.config.l,
                "side": self.config.side,
                "min_points": self.config.min_points,
                "init_mean": self.config.init_mean,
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
    """确定参考期并返回 ``(ref_start, ref_end, mu, sigma)``。

    与 cusum.py 同口径：默认前 1/3 段，min ≥ 2 个有效点；不足时兜底全部。
    """
    n = len(values)
    if n == 0:
        return 0, 0, 0.0, 0.0

    if ref is None:
        ref_len = max(2, n // 3)
        ref_start, ref_end = 0, min(ref_len, n)
    else:
        ref_start, ref_end = int(ref[0]), int(ref[1])
        if ref_start < 0:
            ref_start = 0
        if ref_end > n:
            ref_end = n
        if ref_end <= ref_start:
            ref_start, ref_end = 0, min(2, n)

    ref_slice = values[ref_start:ref_end]
    ref_clean = [v for v in ref_slice if v is not None]
    if len(ref_clean) < 2:
        all_clean = [v for v in values if v is not None]
        if len(all_clean) < 2:
            mu = float(statistics.fmean(all_clean)) if all_clean else 0.0
            sigma = 0.0
        else:
            mu = float(statistics.fmean(all_clean))
            sigma = float(statistics.stdev(all_clean))
    else:
        mu = float(statistics.fmean(ref_clean))
        try:
            sigma = float(statistics.stdev(ref_clean))
        except statistics.StatisticsError:
            sigma = 0.0

    return ref_start, ref_end, mu, sigma


def _control_limit_factor(lam: float, t: int) -> float:
    """计算 ``sqrt(λ/(2-λ) · (1 - (1-λ)^(2t)))``，用于时变控制限。

    :param lam: λ ∈ (0, 1]。
    :param t: 时点下标（从 1 开始累计；t=0 时返回 0）。
    :return: 控制限系数（0 ≤ x ≤ sqrt(λ/(2-λ))）。
    """
    if t <= 0:
        return 0.0
    base = lam / (2.0 - lam)
    decay = 1.0 - (1.0 - lam) ** (2 * t)
    return math.sqrt(max(0.0, base * decay))


def _classify_severity(z_value: float, baseline_sigma: float, l: float) -> str:
    """按 |z_t - μ₀| / (L·σ) 的比例返回严重度。

    - ratio <= 1.0           → info（已触发但接近控制限）
    - ratio in (1.0, 1.33]   → warn
    - ratio in (1.33, 1.67]  → error
    - ratio > 1.67           → critical
    """
    if baseline_sigma <= 0 or l <= 0:
        return "critical" if abs(z_value) > 0 else "info"
    sigma_limit = l * baseline_sigma
    ratio = abs(z_value) / sigma_limit if sigma_limit > 0 else 0.0
    if ratio <= 1.0:
        return "info"
    if ratio <= 4.0 / 3.0:
        return "warn"
    if ratio <= 5.0 / 3.0:
        return "error"
    return "critical"


# ---------------------------------------------------------------------------
# 核心算法
# ---------------------------------------------------------------------------


def ewma(
    values: Sequence[float | None],
    *,
    lam: float = EWMA_DEFAULT_LAMBDA,
    mu: float | None = None,
    sigma: float | None = None,
    ref: tuple[int, int] | None = None,
) -> tuple[list[float], float, float]:
    """计算 EWMA 序列。

    :param values: 输入序列；``None`` 表示缺数，不更新 z_t。
    :param lam: 衰减系数 λ ∈ (0, 1]。
    :param mu: 手动指定 μ₀；缺省则从 ``ref`` 段估计。
    :param sigma: 手动指定 σ；缺省则从 ``ref`` 段估计（σ=0 时使用 1.0 兜底）。
    :param ref: 参考期索引 ``(start, end)``；缺省用前 1/3 段。
    :return: ``(ewma_series, mu_used, sigma_used)``；z_0 = μ₀；越界判断由
             ``ewma_control_limits`` 与调用方完成。
    """
    if not (LAMBDA_MIN <= lam <= LAMBDA_MAX):
        raise ValueError(f"lambda must be in [{LAMBDA_MIN}, {LAMBDA_MAX}], got {lam!r}")

    ref_start, ref_end, mu_est, sigma_est = _split_reference(values, ref)
    if mu is None:
        mu = mu_est
    if sigma is None:
        sigma = sigma_est
    if sigma == 0:
        sigma = 1.0  # 全部相等时仍要计算，使用单位 σ

    series: list[float] = []
    z = float(mu)  # z_0 = μ₀
    for i, v in enumerate(values):
        if ref_start <= i < ref_end:
            # 参考期：z_t = μ₀（业内约定：基线期不参与漂移）
            series.append(z)
            continue
        if v is None:
            # 缺数：保持上一时刻的 z_t
            series.append(z)
            continue
        z = lam * v + (1.0 - lam) * z
        series.append(z)

    return series, float(mu), float(sigma)


def ewma_control_limits(
    values: Sequence[float | None],
    *,
    lam: float = EWMA_DEFAULT_LAMBDA,
    l: float = EWMA_DEFAULT_L,
    mu: float | None = None,
    sigma: float | None = None,
    ref: tuple[int, int] | None = None,
) -> tuple[list[float], list[float], list[float], float, float]:
    """计算 EWMA 控制限与 z_t 序列。

    控制限按时点 ``t`` 累计算：

    .. math::

        UCL_t = \\mu_0 + L \\cdot \\sigma \\cdot \\sqrt{\\frac{\\lambda}{2-\\lambda}
            \\left(1 - (1-\\lambda)^{2t}\\right)}

    :return: ``(z_series, ucl_series, lcl_series, mu_used, sigma_used)``。
    """
    z_series, mu_used, sigma_used = ewma(
        values, lam=lam, mu=mu, sigma=sigma, ref=ref
    )
    ucl: list[float] = []
    lcl: list[float] = []
    # 注意 t 从 1 开始累计；参考期内 UCL=LCL=μ₀
    for i in range(len(z_series)):
        # 在参考期内，控制限贴在 μ₀
        ref_start, ref_end, _, _ = _split_reference(values, ref)
        if ref_start <= i < ref_end:
            ucl.append(mu_used)
            lcl.append(mu_used)
            continue
        # t 是参考期之后累计的有效点数（含当前点）
        post_t = 0
        for j in range(i + 1):
            if ref_start <= j < ref_end:
                continue
            v = values[j]
            if v is not None:
                post_t += 1
        factor = _control_limit_factor(lam, post_t)
        half_width = l * sigma_used * factor
        ucl.append(mu_used + half_width)
        lcl.append(mu_used - half_width)

    return z_series, ucl, lcl, mu_used, sigma_used


# ---------------------------------------------------------------------------
# 高阶接口：detect_shift
# ---------------------------------------------------------------------------


def detect_shift(
    values: Sequence[float | None] | Iterable[float | None],
    *,
    cfg: EwmaConfig | None = None,
    lam: float | None = None,
    l: float | None = None,
    side: str | None = None,
    min_points: int | None = None,
    init_mean: bool | None = None,
    ref: tuple[int, int] | None = None,
    years: Sequence[int] | None = None,
) -> EwmaShift:
    """检测时序数据的均值小幅持续偏移（EWMA 控制图）。

    任一形式：

    - ``detect_shift(values, cfg=EwmaConfig(0.3, 3.0, "two"))``
    - ``detect_shift(values, lam=0.3, l=3.0, side="two", years=[2020..2024])``

    :param values: 输入序列。
    :param cfg: :class:`EwmaConfig`；若指定，则 ``lam`` / ``l`` / ``side`` 取自 cfg。
    :param lam / l / side / min_points / init_mean: 单参数覆盖；``cfg`` 缺省时生效。
    :param ref: 参考期 ``(start, end)``，缺省前 1/3 段。
    :param years: 与 ``values`` 对齐的年度；用于回填 ``trigger_year``。
    :return: :class:`EwmaShift`。
    """
    effective_cfg = cfg
    if effective_cfg is None:
        effective_cfg = EwmaConfig(
            lam=EWMA_DEFAULT_LAMBDA if lam is None else float(lam),
            l=EWMA_DEFAULT_L if l is None else float(l),
            side="two" if side is None else side,
            min_points=2 if min_points is None else int(min_points),
            init_mean=True if init_mean is None else bool(init_mean),
        )
    else:
        # 若同时传入 cfg 和单项覆盖，以单项覆盖为准
        if (
            lam is not None
            or l is not None
            or side is not None
            or min_points is not None
            or init_mean is not None
        ):
            effective_cfg = EwmaConfig(
                lam=EWMA_DEFAULT_LAMBDA if lam is None else float(lam),
                l=EWMA_DEFAULT_L if l is None else float(l),
                side=effective_cfg.side if side is None else side,
                min_points=effective_cfg.min_points if min_points is None else int(min_points),
                init_mean=effective_cfg.init_mean if init_mean is None else bool(init_mean),
            )

    cleaned = _clean_values(values)
    n = len(cleaned)
    if n == 0:
        return EwmaShift(
            detected=False,
            trigger_index=None,
            trigger_year=None,
            side=None,
            magnitude=0.0,
            ewma=[],
            upper_limit=[],
            lower_limit=[],
            baseline_mean=0.0,
            baseline_sigma=0.0,
            baseline_indices=(0, 0),
            limit_coefficient_l=effective_cfg.l,
            config=effective_cfg,
            severity="info",
        )

    ref_start, ref_end, mu, sigma = _split_reference(cleaned, ref)
    z_series, ucl, lcl, mu_used, sigma_used = ewma_control_limits(
        cleaned,
        lam=effective_cfg.lam,
        l=effective_cfg.l,
        mu=mu,
        sigma=sigma,
        ref=(ref_start, ref_end),
    )

    trigger_index: int | None = None
    trigger_side: str | None = None

    for i in range(n):
        if ref_start <= i < ref_end:
            continue
        z = z_series[i]
        u = ucl[i]
        l_lim = lcl[i]
        if effective_cfg.side in ("upper", "two") and z > u:
            trigger_index = i
            trigger_side = "upper"
            break
        if effective_cfg.side in ("lower", "two") and z < l_lim:
            trigger_index = i
            trigger_side = "lower"
            break

    # 至少累计 min_points 个有效点才算漂移（参考期之后）
    if trigger_index is not None:
        post_ref_count = sum(
            1 for j, v in enumerate(cleaned)
            if v is not None and not (ref_start <= j < ref_end)
        )
        if post_ref_count < effective_cfg.min_points:
            trigger_index = None
            trigger_side = None

    detected = trigger_index is not None
    if detected:
        magnitude = float(z_series[trigger_index]) - float(mu_used)
    else:
        magnitude = 0.0

    trigger_year = (
        int(years[trigger_index])
        if detected and years is not None and trigger_index < len(years)
        else None
    )

    return EwmaShift(
        detected=detected,
        trigger_index=trigger_index,
        trigger_year=trigger_year,
        side=trigger_side,
        magnitude=float(magnitude),
        ewma=list(z_series),
        upper_limit=list(ucl),
        lower_limit=list(lcl),
        baseline_mean=float(mu_used),
        baseline_sigma=float(sigma_used),
        baseline_indices=(ref_start, ref_end),
        limit_coefficient_l=effective_cfg.l,
        config=effective_cfg,
        severity=_classify_severity(float(magnitude), float(sigma_used), effective_cfg.l),
    )


# ---------------------------------------------------------------------------
# 配置加载
# ---------------------------------------------------------------------------


def ewma_config_from_dict(d: Mapping) -> EwmaConfig:
    """从字典构造 :class:`EwmaConfig`，缺字段走默认。"""
    return EwmaConfig(
        lam=float(d.get("lam", d.get("lambda", EWMA_DEFAULT_LAMBDA))),
        l=float(d.get("l", d.get("limit_coefficient", EWMA_DEFAULT_L))),
        side=str(d.get("side", "two")),
        min_points=int(d.get("min_points", 2)),
        init_mean=bool(d.get("init_mean", True)),
    )


def _default_ewma_params_path(meta_dir: str | Path | None) -> Path:
    """拼装 ewma_params.yaml 路径。"""
    base = Path(meta_dir) if meta_dir else Path("meta")
    return base / "ewma_params.yaml"


@lru_cache(maxsize=4)
def _load_ewma_params_cached(path_str: str) -> dict:
    path = Path(path_str)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, Mapping):
        raise ValueError(f"ewma_params.yaml must be a mapping, got {type(data).__name__}")
    return dict(data)


def load_ewma_params(meta_dir: str | Path | None = None) -> dict:
    """加载 ``meta/ewma_params.yaml``；缺文件返回 ``{}``。

    文件结构：

    .. code-block:: yaml

        defaults:
          lam: 0.2
          l: 3.0
          side: two
          min_points: 2
        reference_period:
          start_year: 2020
          end_year: 2021
        indicators:
          K01:
            lam: 0.3
            l: 3.0
          Z02:
            side: upper
    """
    path = _default_ewma_params_path(meta_dir)
    return _load_ewma_params_cached(str(path.resolve()))


def get_config_for_indicator(
    indicator_code: str,
    meta_dir: str | Path | None = None,
) -> EwmaConfig:
    """根据指标编号返回 :class:`EwmaConfig`，未配置返回全局默认。"""
    params = load_ewma_params(meta_dir)
    defaults = params.get("defaults") or {}
    per_indicator = (params.get("indicators") or {}).get(indicator_code) or {}
    merged = {**defaults, **per_indicator}
    return ewma_config_from_dict(merged)
