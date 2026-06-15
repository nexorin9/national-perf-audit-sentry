"""填报预测（forecast，任务 21 / 反向创意「输入输出互换」落地）。

历史 → 下一年的填报值预测。

设计要点
========

1. **多种预测方法**
   - ``holt_winters``：Holt 线性趋势（带可选阻尼）的指数平滑；适合单调缓变指标
     （如出院人次、CMI、收入等）。
   - ``linear_regression``：最小二乘线性回归；适合有明显线性趋势的指标。
   - ``moving_average``：末尾 N 年移动平均；适合平稳指标（NaN 友好）。
   - ``naive``：直接复用最后一年实测值；做 baseline。

2. **零外部 API 依赖**
   - Holt-Winters / 线性回归 / 移动平均全部纯 Python 实现，不依赖
     statsmodels / prophet / numpy 等重量级库（项目要求 ``requirements.txt``
     可最小依赖）。如未来引入 ``statsmodels`` 可平滑升级。

3. **反向创意的解读**
   - 常规审计是「历史 → 异常 → 报告」；
   - 预测是「历史 → 未来 → 预演报告」，等于把「异常」改成「预演」。
   - 输出可直接拼进 Markdown 简报，作为「下一年填报参考」。

4. **缺数 / 短序列兜底**
   - 数据点 < ``min_points``（默认 2）→ 返回 ``None`` 或抛 ``ValueError``
     （视 ``strict`` 开关）。
   - NaN / None 会被 ``_clean_values`` 静默剔除。
   - 序列全相等 → 退化到 ``naive``。

5. **持久化**
   - ``write_forecast_json`` 与 ``run_and_write`` 写
     ``reports/forecast.json``（默认路径，可自定义）。
   - JSON 含 ``generated_at`` + ``year`` + per-indicator 预测详情。
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from .indicators_meta import (
    DIMENSION_CN,
    load_indicators,
)
from .timeseries_anomaly import fetch_indicator_timeseries, list_indicators_with_facts


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

DEFAULT_REPORT_FILENAME = "forecast.json"
DEFAULT_REPORT_DIRNAME = "reports"

# 支持的方法
METHOD_HOLT_WINTERS = "holt_winters"
METHOD_LINEAR_REGRESSION = "linear_regression"
METHOD_MOVING_AVERAGE = "moving_average"
METHOD_NAIVE = "naive"
DEFAULT_METHOD = METHOD_HOLT_WINTERS
VALID_METHODS: frozenset[str] = frozenset(
    {
        METHOD_HOLT_WINTERS,
        METHOD_LINEAR_REGRESSION,
        METHOD_MOVING_AVERAGE,
        METHOD_NAIVE,
    }
)

# 移动平均窗口
DEFAULT_MA_WINDOW = 3
MIN_MA_WINDOW = 1

# Holt-Winters 默认参数（带阻尼的 Holt 线性趋势）
#   alpha (level)   - 0.5（中等响应）
#   beta  (trend)   - 0.2（保守趋势）
#   phi   (damping) - 0.95（轻度阻尼，防止长期外推爆炸）
DEFAULT_HW_ALPHA = 0.5
DEFAULT_HW_BETA = 0.2
DEFAULT_HW_PHI = 0.95
HW_ALPHA_MIN = 0.0
HW_ALPHA_MAX = 1.0
HW_BETA_MIN = 0.0
HW_BETA_MAX = 1.0
HW_PHI_MIN = 0.0
HW_PHI_MAX = 1.0

# 序列最短长度
MIN_POINTS_LINEAR = 2
MIN_POINTS_HOLT_WINTERS = 3
MIN_POINTS_MOVING_AVERAGE = 1
MIN_POINTS_NAIVE = 1
DEFAULT_MIN_POINTS = 2

# 预测区间（按 1-α 简单 z 表，5% 单侧 1.645；用 1.96 双侧）
DEFAULT_CONFIDENCE_Z = 1.96

# 缺口处理策略
DROP_MISSING = "drop"  # 直接丢弃 NaN/None


# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ForecastPoint:
    """单个年度的预测点。"""

    year: int
    value: float

    def to_dict(self) -> dict[str, Any]:
        return {"year": self.year, "value": self.value}


@dataclass(frozen=True)
class IndicatorForecast:
    """单个指标的预测结果。"""

    indicator_code: str
    indicator_name: str
    dimension: str
    dimension_cn: str
    responsible_dept: str
    unit: str
    method: str
    history_years: tuple[int, ...]
    history_values: tuple[float, ...]
    forecast_year: int
    forecast_value: float
    lower_bound: float
    upper_bound: float
    confidence: float
    method_params: dict[str, Any]
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "indicator_code": self.indicator_code,
            "indicator_name": self.indicator_name,
            "dimension": self.dimension,
            "dimension_cn": self.dimension_cn,
            "responsible_dept": self.responsible_dept,
            "unit": self.unit,
            "method": self.method,
            "history_years": list(self.history_years),
            "history_values": list(self.history_values),
            "forecast_year": self.forecast_year,
            "forecast_value": self.forecast_value,
            "lower_bound": self.lower_bound,
            "upper_bound": self.upper_bound,
            "confidence": self.confidence,
            "method_params": dict(self.method_params),
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class ForecastResult:
    """整体预测结果（多指标汇总）。"""

    target_year: int
    method: str
    confidence: float
    forecasts: tuple[IndicatorForecast, ...]
    n_indicators: int = 0
    n_with_history: int = 0
    n_skipped: int = 0
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        # 派生字段（frozen=True 须用 object.__setattr__ 绕过）
        object.__setattr__(self, "n_indicators", len(self.forecasts))
        object.__setattr__(
            self,
            "n_with_history",
            sum(1 for f in self.forecasts if f.history_years),
        )
        object.__setattr__(
            self,
            "n_skipped",
            sum(1 for f in self.forecasts if not f.history_years),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_year": self.target_year,
            "method": self.method,
            "confidence": self.confidence,
            "n_indicators": self.n_indicators,
            "n_with_history": self.n_with_history,
            "n_skipped": self.n_skipped,
            "forecasts": [f.to_dict() for f in self.forecasts],
            "notes": list(self.notes),
        }

    def to_dataframe_dict(self) -> dict[str, list[Any]]:
        """按列输出的 dict-of-lists（方便 pandas 化展示 / 排行榜）。"""
        cols: dict[str, list[Any]] = {
            "rank": [],
            "indicator_code": [],
            "indicator_name": [],
            "dimension_cn": [],
            "responsible_dept": [],
            "method": [],
            "history_years_count": [],
            "history_first_year": [],
            "history_last_year": [],
            "history_last_value": [],
            "forecast_year": [],
            "forecast_value": [],
            "lower_bound": [],
            "upper_bound": [],
            "confidence": [],
            "delta_pct_vs_last": [],
            "unit": [],
        }
        rank = 0
        for f in self.forecasts:
            rank += 1
            last_val = f.history_values[-1] if f.history_values else 0.0
            delta_pct = (
                (f.forecast_value - last_val) / last_val * 100.0
                if last_val not in (0.0, 0)
                else None
            )
            cols["rank"].append(rank)
            cols["indicator_code"].append(f.indicator_code)
            cols["indicator_name"].append(f.indicator_name)
            cols["dimension_cn"].append(f.dimension_cn)
            cols["responsible_dept"].append(f.responsible_dept)
            cols["method"].append(f.method)
            cols["history_years_count"].append(len(f.history_years))
            cols["history_first_year"].append(f.history_years[0] if f.history_years else None)
            cols["history_last_year"].append(f.history_years[-1] if f.history_years else None)
            cols["history_last_value"].append(last_val)
            cols["forecast_year"].append(f.forecast_year)
            cols["forecast_value"].append(f.forecast_value)
            cols["lower_bound"].append(f.lower_bound)
            cols["upper_bound"].append(f.upper_bound)
            cols["confidence"].append(f.confidence)
            cols["delta_pct_vs_last"].append(delta_pct)
            cols["unit"].append(f.unit)
        return cols


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _coerce_float(x: Any) -> float | None:
    """宽容转 float：None/NaN/inf/不可解析 → None。"""
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if v != v:  # NaN
        return None
    if v in (float("inf"), float("-inf")):
        return None
    return v


def _clean_values(values: Sequence[Any]) -> list[float]:
    """过滤 None / NaN / 不可解析值。返回纯 float 列表。"""
    out: list[float] = []
    for v in values:
        f = _coerce_float(v)
        if f is not None:
            out.append(f)
    return out


def _safe_stdev(values: Sequence[float]) -> float:
    """样本标准差（DDOF=1）；n<2 返回 0.0。"""
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    sse = sum((v - mean) ** 2 for v in values)
    return (sse / (n - 1)) ** 0.5


def _safe_indicator_info(code: str, meta_dir: str | Path | None = None) -> dict[str, str]:
    """从 indicators_meta 查 name / dimension / dept / unit；缺/异常兜底空串。"""
    try:
        from .indicators_meta import get_indicator

        ind = get_indicator(code, meta_dir=meta_dir)
        return {
            "name": ind.name,
            "dimension": ind.dimension,
            "dimension_cn": ind.dimension_cn,
            "responsible_dept": ind.responsible_dept,
            "unit": ind.unit,
        }
    except (KeyError, FileNotFoundError, ValueError):
        return {
            "name": "",
            "dimension": "",
            "dimension_cn": "",
            "responsible_dept": "",
            "unit": "",
        }


# ---------------------------------------------------------------------------
# 单序列预测算法
# ---------------------------------------------------------------------------


def _holt_winters_forecast(
    values: Sequence[float],
    *,
    horizon: int = 1,
    alpha: float = DEFAULT_HW_ALPHA,
    beta: float = DEFAULT_HW_BETA,
    phi: float = DEFAULT_HW_PHI,
) -> tuple[float, float, list[float]]:
    """Holt 线性趋势（带可选阻尼）单步预测。

    返回 ``(forecast, residual_std, fitted)``。

    算法
    ----
    - level  : ``l_t = α·y_t + (1-α)·(l_{t-1} + φ·b_{t-1})``
    - trend  : ``b_t = β·(l_t - l_{t-1}) + (1-β)·φ·b_{t-1}``
    - forecast: ``ŷ_{t+h} = l_t + (φ + φ² + ... + φ^h) · b_t``

    残差 std 用训练阶段 ``y_t - (l_{t-1} + φ·b_{t-1})`` 计算，
    用于构造预测区间。
    """
    n = len(values)
    if n < 2:
        raise ValueError("Holt-Winters 需要至少 2 个数据点")

    # 参数范围校验
    if not (HW_ALPHA_MIN <= alpha <= HW_ALPHA_MAX):
        raise ValueError(f"alpha 必须在 [{HW_ALPHA_MIN}, {HW_ALPHA_MAX}] 区间")
    if not (HW_BETA_MIN <= beta <= HW_BETA_MAX):
        raise ValueError(f"beta 必须在 [{HW_BETA_MIN}, {HW_BETA_MAX}] 区间")
    if not (HW_PHI_MIN <= phi <= HW_PHI_MAX):
        raise ValueError(f"phi 必须在 [{HW_PHI_MIN}, {HW_PHI_MAX}] 区间")

    # 初始化
    l_prev = values[0]
    b_prev = values[1] - values[0] if n > 1 else 0.0

    fitted: list[float] = []
    residuals: list[float] = []

    # 从第 2 个点开始递推（t=1 起，0 索引）
    for t in range(1, n):
        # 一步预测（用上一期的 level+trend）
        yhat_one = l_prev + phi * b_prev
        residuals.append(values[t] - yhat_one)
        fitted.append(yhat_one)

        # 更新
        l_new = alpha * values[t] + (1 - alpha) * (l_prev + phi * b_prev)
        b_new = beta * (l_new - l_prev) + (1 - beta) * phi * b_prev
        l_prev, b_prev = l_new, b_new

    # 终值预测：l_prev + (φ + φ² + ... + φ^h)·b_prev
    phi_sum = sum(phi**i for i in range(1, horizon + 1))
    forecast = l_prev + phi_sum * b_prev

    # 残差 std（DDOF=1）
    res_std = _safe_stdev(residuals)

    return forecast, res_std, fitted


def _linear_regression_forecast(
    values: Sequence[float],
    *,
    horizon: int = 1,
) -> tuple[float, float]:
    """最小二乘线性回归单步预测。

    返回 ``(forecast, residual_std)``。

    拟合 ``y = a + b·t``；对 ``t = n + horizon - 1`` 处预测。
    残差 std 用 ``y_t - (a + b·t)`` 计算。
    """
    n = len(values)
    if n < 2:
        raise ValueError("线性回归需要至少 2 个数据点")

    # x 用 0..n-1
    x_mean = (n - 1) / 2.0
    y_mean = sum(values) / n
    sxx = sum((i - x_mean) ** 2 for i in range(n))
    if sxx == 0:
        # 所有 x 一致（n=1） → 退化到 naive
        return values[-1], 0.0
    sxy = sum((i - x_mean) * (values[i] - y_mean) for i in range(n))
    b = sxy / sxx
    a = y_mean - b * x_mean

    # 预测位置
    x_pred = (n - 1) + horizon
    forecast = a + b * x_pred

    # 残差
    residuals = [values[i] - (a + b * i) for i in range(n)]
    res_std = _safe_stdev(residuals)

    return forecast, res_std


def _moving_average_forecast(
    values: Sequence[float],
    *,
    horizon: int = 1,
    window: int = DEFAULT_MA_WINDOW,
) -> tuple[float, float]:
    """末尾 N 年移动平均预测。

    返回 ``(forecast, residual_std)``。

    残差 std 用「每个点 vs 当前点之前的尾窗均值」。
    """
    n = len(values)
    if window < MIN_MA_WINDOW:
        raise ValueError(f"window 必须 ≥ {MIN_MA_WINDOW}")
    if n < window:
        # 数据不足 → 用全部均值
        forecast = sum(values) / n
        res_std = _safe_stdev(list(values))
        return forecast, res_std

    tail = values[-window:]
    forecast = sum(tail) / window

    # 残差：每个 t 看自己前 window 个点的均值差
    residuals: list[float] = []
    for t in range(window, n):
        prior = values[t - window : t]
        residuals.append(values[t] - sum(prior) / window)
    res_std = _safe_stdev(residuals)

    return forecast, res_std


def _naive_forecast(values: Sequence[float]) -> tuple[float, float]:
    """Naive 预测：直接复用最后一年实测值；残差 std 用相邻差。"""
    if not values:
        raise ValueError("naive 预测需要至少 1 个数据点")
    forecast = values[-1]
    if len(values) < 2:
        return forecast, 0.0
    diffs = [values[i] - values[i - 1] for i in range(1, len(values))]
    res_std = _safe_stdev(diffs)
    return forecast, res_std


# ---------------------------------------------------------------------------
# 公开 API
# ---------------------------------------------------------------------------


def forecast_next_year(
    history: Sequence[float],
    *,
    method: str = DEFAULT_METHOD,
    years: Sequence[int] | None = None,
    target_year: int | None = None,
    confidence: float = DEFAULT_CONFIDENCE_Z,
    ma_window: int = DEFAULT_MA_WINDOW,
    hw_alpha: float = DEFAULT_HW_ALPHA,
    hw_beta: float = DEFAULT_HW_BETA,
    hw_phi: float = DEFAULT_HW_PHI,
    strict: bool = False,
) -> ForecastPoint:
    """对单条历史时序做下一年预测，返回 ``ForecastPoint``。

    参数
    ----
    history:  历史数值序列（按 ``years`` 同序排列）。
    method:   ``holt_winters`` | ``linear_regression`` | ``moving_average`` |
              ``naive``。默认 Holt-Winters。
    years:    历史年份序列；为空时用 ``range(n)`` + ``target_year``。
    target_year: 预测年份；缺省时取 ``years[-1] + 1`` 或 ``len(history)``。
    confidence: 预测区间 z 值（默认 1.96 ≈ 95%）。
    ma_window: 移动平均窗口（仅 ``moving_average`` 使用）。
    hw_alpha/beta/phi: Holt-Winters 参数。
    strict:   若 True，长度不足时抛错；否则返回 ``ForecastPoint(year=None, value=None)``。
    """
    if method not in VALID_METHODS:
        raise ValueError(f"未知 method：{method!r}，可选 {sorted(VALID_METHODS)}")

    # 清洗
    pairs = _zip_clean_pairs(history, years)
    n = len(pairs)
    min_required = {
        METHOD_HOLT_WINTERS: MIN_POINTS_HOLT_WINTERS,
        METHOD_LINEAR_REGRESSION: MIN_POINTS_LINEAR,
        METHOD_MOVING_AVERAGE: MIN_POINTS_MOVING_AVERAGE,
        METHOD_NAIVE: MIN_POINTS_NAIVE,
    }[method]
    if n < min_required:
        if strict:
            raise ValueError(
                f"method={method} 需要至少 {min_required} 个数据点，得到 {n}"
            )
        return ForecastPoint(year=0, value=float("nan"))

    cleaned_years = [p[0] for p in pairs]
    cleaned_values = [p[1] for p in pairs]

    # 退化：全等 → naive
    if all(v == cleaned_values[0] for v in cleaned_values) and method != METHOD_NAIVE:
        method = METHOD_NAIVE

    if target_year is None:
        target_year = (cleaned_years[-1] + 1) if cleaned_years else n

    # 调度
    if method == METHOD_HOLT_WINTERS:
        forecast, res_std, _ = _holt_winters_forecast(
            cleaned_values, alpha=hw_alpha, beta=hw_beta, phi=hw_phi, horizon=1
        )
    elif method == METHOD_LINEAR_REGRESSION:
        forecast, res_std = _linear_regression_forecast(cleaned_values, horizon=1)
    elif method == METHOD_MOVING_AVERAGE:
        forecast, res_std = _moving_average_forecast(cleaned_values, window=ma_window)
    else:  # naive
        forecast, res_std = _naive_forecast(cleaned_values)

    # 预测区间：±z * σ（σ=0 时退化为点估计）
    lower = forecast - confidence * res_std
    upper = forecast + confidence * res_std

    # 我们返回 ForecastPoint（含点估计），但区间在 IndicatorForecast 中输出
    # 这里保留 interval 字段向后兼容时延后处理
    _ = (lower, upper)  # 标记使用，避免静态检查器告警
    return ForecastPoint(year=target_year, value=forecast)


def forecast_next_year_with_interval(
    history: Sequence[float],
    *,
    method: str = DEFAULT_METHOD,
    years: Sequence[int] | None = None,
    target_year: int | None = None,
    confidence: float = DEFAULT_CONFIDENCE_Z,
    ma_window: int = DEFAULT_MA_WINDOW,
    hw_alpha: float = DEFAULT_HW_ALPHA,
    hw_beta: float = DEFAULT_HW_BETA,
    hw_phi: float = DEFAULT_HW_PHI,
    strict: bool = False,
) -> tuple[ForecastPoint, float, float]:
    """同 :func:`forecast_next_year`，但额外返回 ``(lower, upper)`` 区间。"""
    if method not in VALID_METHODS:
        raise ValueError(f"未知 method：{method!r}")

    pairs = _zip_clean_pairs(history, years)
    n = len(pairs)
    min_required = {
        METHOD_HOLT_WINTERS: MIN_POINTS_HOLT_WINTERS,
        METHOD_LINEAR_REGRESSION: MIN_POINTS_LINEAR,
        METHOD_MOVING_AVERAGE: MIN_POINTS_MOVING_AVERAGE,
        METHOD_NAIVE: MIN_POINTS_NAIVE,
    }[method]
    if n < min_required:
        if strict:
            raise ValueError(
                f"method={method} 需要至少 {min_required} 个数据点，得到 {n}"
            )
        target = target_year or 0
        return ForecastPoint(year=target, value=float("nan")), float("nan"), float("nan")

    cleaned_years = [p[0] for p in pairs]
    cleaned_values = [p[1] for p in pairs]

    if all(v == cleaned_values[0] for v in cleaned_values) and method != METHOD_NAIVE:
        method = METHOD_NAIVE

    if target_year is None:
        target_year = (cleaned_years[-1] + 1) if cleaned_years else n

    if method == METHOD_HOLT_WINTERS:
        forecast, res_std, _ = _holt_winters_forecast(
            cleaned_values, alpha=hw_alpha, beta=hw_beta, phi=hw_phi, horizon=1
        )
    elif method == METHOD_LINEAR_REGRESSION:
        forecast, res_std = _linear_regression_forecast(cleaned_values, horizon=1)
    elif method == METHOD_MOVING_AVERAGE:
        forecast, res_std = _moving_average_forecast(cleaned_values, window=ma_window)
    else:
        forecast, res_std = _naive_forecast(cleaned_values)

    lower = forecast - confidence * res_std
    upper = forecast + confidence * res_std

    return ForecastPoint(year=target_year, value=forecast), lower, upper


def _zip_clean_pairs(
    history: Sequence[float], years: Sequence[int] | None
) -> list[tuple[int, float]]:
    """配对 (year, value)，过滤无效对。"""
    n = len(history)
    if years is None:
        years_iter: Sequence[int] = list(range(n))
    else:
        if len(years) != n:
            raise ValueError(
                f"history 与 years 长度不一致：{n} vs {len(years)}"
            )
        years_iter = years
    pairs: list[tuple[int, float]] = []
    for y, v in zip(years_iter, history):
        fy = _coerce_float(y)
        fv = _coerce_float(v)
        if fy is None or fv is None:
            continue
        try:
            yi = int(fy)
        except (TypeError, ValueError):
            continue
        pairs.append((yi, fv))
    pairs.sort(key=lambda p: p[0])
    return pairs


# ---------------------------------------------------------------------------
# DB → IndicatorForecast 列表
# ---------------------------------------------------------------------------


def forecast_indicator(
    conn: sqlite3.Connection | None,
    indicator_code: str,
    *,
    target_year: int | None = None,
    method: str = DEFAULT_METHOD,
    confidence: float = DEFAULT_CONFIDENCE_Z,
    ma_window: int = DEFAULT_MA_WINDOW,
    hw_alpha: float = DEFAULT_HW_ALPHA,
    hw_beta: float = DEFAULT_HW_BETA,
    hw_phi: float = DEFAULT_HW_PHI,
    meta_dir: str | Path | None = None,
) -> IndicatorForecast:
    """从 DB 拉取单指标历史时序并预测下一年。

    conn=None 或空表 → 返回历史为空的 ``IndicatorForecast``（notes 标注）。
    """
    info = _safe_indicator_info(indicator_code, meta_dir=meta_dir)

    if conn is None:
        return IndicatorForecast(
            indicator_code=indicator_code,
            indicator_name=info["name"],
            dimension=info["dimension"],
            dimension_cn=info["dimension_cn"],
            responsible_dept=info["responsible_dept"],
            unit=info["unit"],
            method=method,
            history_years=(),
            history_values=(),
            forecast_year=target_year or 0,
            forecast_value=float("nan"),
            lower_bound=float("nan"),
            upper_bound=float("nan"),
            confidence=confidence,
            method_params={
                "ma_window": ma_window,
                "hw_alpha": hw_alpha,
                "hw_beta": hw_beta,
                "hw_phi": hw_phi,
            },
            notes=("no_db_connection",),
        )

    try:
        series = fetch_indicator_timeseries(conn, indicator_code)
    except Exception as e:
        return IndicatorForecast(
            indicator_code=indicator_code,
            indicator_name=info["name"],
            dimension=info["dimension"],
            dimension_cn=info["dimension_cn"],
            responsible_dept=info["responsible_dept"],
            unit=info["unit"],
            method=method,
            history_years=(),
            history_values=(),
            forecast_year=target_year or 0,
            forecast_value=float("nan"),
            lower_bound=float("nan"),
            upper_bound=float("nan"),
            confidence=confidence,
            method_params={
                "ma_window": ma_window,
                "hw_alpha": hw_alpha,
                "hw_beta": hw_beta,
                "hw_phi": hw_phi,
            },
            notes=(f"fetch_failed:{e}",),
        )

    history_years = tuple(y for y, _ in series)
    history_values = tuple(v for _, v in series)

    if not history_values:
        return IndicatorForecast(
            indicator_code=indicator_code,
            indicator_name=info["name"],
            dimension=info["dimension"],
            dimension_cn=info["dimension_cn"],
            responsible_dept=info["responsible_dept"],
            unit=info["unit"],
            method=method,
            history_years=(),
            history_values=(),
            forecast_year=target_year or 0,
            forecast_value=float("nan"),
            lower_bound=float("nan"),
            upper_bound=float("nan"),
            confidence=confidence,
            method_params={
                "ma_window": ma_window,
                "hw_alpha": hw_alpha,
                "hw_beta": hw_beta,
                "hw_phi": hw_phi,
            },
            notes=("no_history",),
        )

    if target_year is None:
        target_year = history_years[-1] + 1

    try:
        point, lower, upper = forecast_next_year_with_interval(
            history_values,
            years=list(history_years),
            method=method,
            target_year=target_year,
            confidence=confidence,
            ma_window=ma_window,
            hw_alpha=hw_alpha,
            hw_beta=hw_beta,
            hw_phi=hw_phi,
        )
    except ValueError as e:
        return IndicatorForecast(
            indicator_code=indicator_code,
            indicator_name=info["name"],
            dimension=info["dimension"],
            dimension_cn=info["dimension_cn"],
            responsible_dept=info["responsible_dept"],
            unit=info["unit"],
            method=method,
            history_years=history_years,
            history_values=history_values,
            forecast_year=target_year,
            forecast_value=float("nan"),
            lower_bound=float("nan"),
            upper_bound=float("nan"),
            confidence=confidence,
            method_params={
                "ma_window": ma_window,
                "hw_alpha": hw_alpha,
                "hw_beta": hw_beta,
                "hw_phi": hw_phi,
            },
            notes=(f"forecast_failed:{e}",),
        )

    return IndicatorForecast(
        indicator_code=indicator_code,
        indicator_name=info["name"],
        dimension=info["dimension"],
        dimension_cn=info["dimension_cn"],
        responsible_dept=info["responsible_dept"],
        unit=info["unit"],
        method=method,
        history_years=history_years,
        history_values=history_values,
        forecast_year=point.year,
        forecast_value=point.value,
        lower_bound=lower,
        upper_bound=upper,
        confidence=confidence,
        method_params={
            "ma_window": ma_window,
            "hw_alpha": hw_alpha,
            "hw_beta": hw_beta,
            "hw_phi": hw_phi,
        },
        notes=(),
    )


def forecast_all_indicators(
    conn: sqlite3.Connection | None,
    *,
    target_year: int | None = None,
    method: str = DEFAULT_METHOD,
    confidence: float = DEFAULT_CONFIDENCE_Z,
    ma_window: int = DEFAULT_MA_WINDOW,
    hw_alpha: float = DEFAULT_HW_ALPHA,
    hw_beta: float = DEFAULT_HW_BETA,
    hw_phi: float = DEFAULT_HW_PHI,
    meta_dir: str | Path | None = None,
    indicator_codes: Sequence[str] | None = None,
    skip_empty: bool = True,
) -> ForecastResult:
    """对所有有历史数据的指标做预测。

    参数
    ----
    indicator_codes:  显式指定指标列表；缺省时取 ``list_indicators_with_facts``。
    skip_empty:       跳过无历史的指标（不计入 forecasts）。
    """
    if method not in VALID_METHODS:
        raise ValueError(f"未知 method：{method!r}")

    notes: list[str] = []

    if indicator_codes is None:
        if conn is None:
            notes.append("no_db_connection")
            return ForecastResult(
                target_year=target_year or 0,
                method=method,
                confidence=confidence,
                forecasts=(),
                notes=tuple(notes),
            )
        try:
            indicator_codes = list_indicators_with_facts(conn)
        except Exception as e:
            notes.append(f"list_indicators_failed:{e}")
            indicator_codes = []

    forecasts: list[IndicatorForecast] = []
    for code in indicator_codes:
        fc = forecast_indicator(
            conn,
            code,
            target_year=target_year,
            method=method,
            confidence=confidence,
            ma_window=ma_window,
            hw_alpha=hw_alpha,
            hw_beta=hw_beta,
            hw_phi=hw_phi,
            meta_dir=meta_dir,
        )
        if skip_empty and not fc.history_years:
            continue
        forecasts.append(fc)

    if target_year is None and forecasts:
        # 同步各 forecast 的 forecast_year（防止历史最新年不一致）
        # 仅用有历史的 forecast 计算 max_last
        last_years = [f.history_years[-1] for f in forecasts if f.history_years]
        if last_years:
            target_year = max(last_years) + 1

    return ForecastResult(
        target_year=target_year or 0,
        method=method,
        confidence=confidence,
        forecasts=tuple(forecasts),
        notes=tuple(notes),
    )


# ---------------------------------------------------------------------------
# 持久化
# ---------------------------------------------------------------------------


def _reports_dir_default(out_dir: str | Path | None = None) -> Path:
    if out_dir is None:
        return Path(__file__).resolve().parent.parent / DEFAULT_REPORT_DIRNAME
    return Path(out_dir)


def write_forecast_json(
    result: ForecastResult,
    out_dir: str | Path | None = None,
    filename: str = DEFAULT_REPORT_FILENAME,
) -> Path:
    """将 ``ForecastResult`` 写入 JSON 文件。

    返回写入的 ``Path``。自动创建父目录。
    """
    reports_dir = _reports_dir_default(out_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = reports_dir / filename

    payload = result.to_dict()
    payload["generated_at"] = _now_iso()
    payload["filename"] = filename

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return out_path


def run_and_write(
    conn: sqlite3.Connection | None,
    *,
    target_year: int | None = None,
    method: str = DEFAULT_METHOD,
    confidence: float = DEFAULT_CONFIDENCE_Z,
    ma_window: int = DEFAULT_MA_WINDOW,
    hw_alpha: float = DEFAULT_HW_ALPHA,
    hw_beta: float = DEFAULT_HW_BETA,
    hw_phi: float = DEFAULT_HW_PHI,
    meta_dir: str | Path | None = None,
    indicator_codes: Sequence[str] | None = None,
    out_dir: str | Path | None = None,
    filename: str = DEFAULT_REPORT_FILENAME,
) -> tuple[ForecastResult, Path]:
    """一步：跑 ``forecast_all_indicators`` + 写 JSON。返回 ``(result, path)``。"""
    result = forecast_all_indicators(
        conn,
        target_year=target_year,
        method=method,
        confidence=confidence,
        ma_window=ma_window,
        hw_alpha=hw_alpha,
        hw_beta=hw_beta,
        hw_phi=hw_phi,
        meta_dir=meta_dir,
        indicator_codes=indicator_codes,
    )
    out_path = write_forecast_json(result, out_dir=out_dir, filename=filename)
    return result, out_path


__all__ = [
    # 常量
    "DEFAULT_REPORT_FILENAME",
    "DEFAULT_REPORT_DIRNAME",
    "METHOD_HOLT_WINTERS",
    "METHOD_LINEAR_REGRESSION",
    "METHOD_MOVING_AVERAGE",
    "METHOD_NAIVE",
    "DEFAULT_METHOD",
    "VALID_METHODS",
    "DEFAULT_MA_WINDOW",
    "DEFAULT_HW_ALPHA",
    "DEFAULT_HW_BETA",
    "DEFAULT_HW_PHI",
    "DEFAULT_CONFIDENCE_Z",
    # 数据类
    "ForecastPoint",
    "IndicatorForecast",
    "ForecastResult",
    # 单序列 API
    "forecast_next_year",
    "forecast_next_year_with_interval",
    # 指标级 API
    "forecast_indicator",
    "forecast_all_indicators",
    # 持久化
    "write_forecast_json",
    "run_and_write",
]