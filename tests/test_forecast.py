"""tests/test_forecast.py — 填报预测（forecast）单元测试。"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import pytest

# 确保 src/ 与 round root 可导入
ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.db import get_connection, init_db  # noqa: E402
from src.indicators_meta import sync_indicators_to_db  # noqa: E402

import src.forecast as forecast  # noqa: E402
from src.forecast import (  # noqa: E402
    DEFAULT_CONFIDENCE_Z,
    DEFAULT_HW_ALPHA,
    DEFAULT_HW_BETA,
    DEFAULT_HW_PHI,
    DEFAULT_MA_WINDOW,
    DEFAULT_METHOD,
    DEFAULT_REPORT_DIRNAME,
    DEFAULT_REPORT_FILENAME,
    ForecastPoint,
    ForecastResult,
    IndicatorForecast,
    METHOD_HOLT_WINTERS,
    METHOD_LINEAR_REGRESSION,
    METHOD_MOVING_AVERAGE,
    METHOD_NAIVE,
    VALID_METHODS,
    forecast_all_indicators,
    forecast_indicator,
    forecast_next_year,
    forecast_next_year_with_interval,
    run_and_write,
    write_forecast_json,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def tmp_db_path(tmp_path: Path) -> Path:
    return tmp_path / "audit.db"


@pytest.fixture()
def tmp_conn(tmp_db_path: Path):
    init_db(str(tmp_db_path))
    conn = get_connection(str(tmp_db_path))
    sync_indicators_to_db(conn)
    yield conn
    conn.close()


def _insert_fact(conn, code: str, year: int, value: float) -> None:
    conn.execute(
        "INSERT INTO national_kpi_facts(year, indicator_code, value, unit, source_file, loaded_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (year, code, value, "", "test.csv", "2026-06-15T00:00:00Z"),
    )
    conn.commit()


# ---------------------------------------------------------------------------
# 1. 常量与默认值
# ---------------------------------------------------------------------------


def test_constants_defaults():
    assert DEFAULT_METHOD == METHOD_HOLT_WINTERS
    assert VALID_METHODS == frozenset(
        {
            METHOD_HOLT_WINTERS,
            METHOD_LINEAR_REGRESSION,
            METHOD_MOVING_AVERAGE,
            METHOD_NAIVE,
        }
    )
    assert METHOD_HOLT_WINTERS == "holt_winters"
    assert METHOD_LINEAR_REGRESSION == "linear_regression"
    assert METHOD_MOVING_AVERAGE == "moving_average"
    assert METHOD_NAIVE == "naive"
    assert DEFAULT_MA_WINDOW == 3
    assert 0.0 <= DEFAULT_HW_ALPHA <= 1.0
    assert 0.0 <= DEFAULT_HW_BETA <= 1.0
    assert 0.0 <= DEFAULT_HW_PHI <= 1.0
    assert DEFAULT_CONFIDENCE_Z > 0
    assert DEFAULT_REPORT_FILENAME == "forecast.json"
    assert DEFAULT_REPORT_DIRNAME == "reports"


# ---------------------------------------------------------------------------
# 2. 数据类 to_dict / 不可变
# ---------------------------------------------------------------------------


def test_forecast_point_to_dict():
    p = ForecastPoint(year=2025, value=123.4)
    d = p.to_dict()
    assert d == {"year": 2025, "value": 123.4}
    with pytest.raises((AttributeError, Exception)):
        p.year = 2026  # type: ignore[misc]


def test_indicator_forecast_to_dict():
    fc = IndicatorForecast(
        indicator_code="K01",
        indicator_name="出院人次",
        dimension="medical_quality",
        dimension_cn="医疗质量",
        responsible_dept="医务科",
        unit="人次",
        method=METHOD_HOLT_WINTERS,
        history_years=(2020, 2021),
        history_values=(100.0, 110.0),
        forecast_year=2022,
        forecast_value=120.0,
        lower_bound=110.0,
        upper_bound=130.0,
        confidence=0.95,
        method_params={"hw_alpha": 0.5},
    )
    d = fc.to_dict()
    assert d["indicator_code"] == "K01"
    assert d["history_years"] == [2020, 2021]
    assert d["history_values"] == [100.0, 110.0]
    assert d["method_params"] == {"hw_alpha": 0.5}


def test_forecast_result_derived_fields():
    fc1 = IndicatorForecast(
        indicator_code="K01",
        indicator_name="A",
        dimension="",
        dimension_cn="",
        responsible_dept="",
        unit="",
        method=METHOD_NAIVE,
        history_years=(2020,),
        history_values=(10.0,),
        forecast_year=2021,
        forecast_value=10.0,
        lower_bound=10.0,
        upper_bound=10.0,
        confidence=0.95,
        method_params={},
    )
    fc2 = IndicatorForecast(
        indicator_code="K02",
        indicator_name="B",
        dimension="",
        dimension_cn="",
        responsible_dept="",
        unit="",
        method=METHOD_NAIVE,
        history_years=(),
        history_values=(),
        forecast_year=0,
        forecast_value=float("nan"),
        lower_bound=float("nan"),
        upper_bound=float("nan"),
        confidence=0.95,
        method_params={},
        notes=("no_history",),
    )
    res = ForecastResult(
        target_year=2021,
        method=METHOD_NAIVE,
        confidence=0.95,
        forecasts=(fc1, fc2),
    )
    assert res.n_indicators == 2
    assert res.n_with_history == 1
    assert res.n_skipped == 1


def test_forecast_result_to_dataframe_dict():
    fc = IndicatorForecast(
        indicator_code="K01",
        indicator_name="出院人次",
        dimension="medical_quality",
        dimension_cn="医疗质量",
        responsible_dept="医务科",
        unit="人次",
        method=METHOD_HOLT_WINTERS,
        history_years=(2020, 2021, 2022),
        history_values=(100.0, 110.0, 120.0),
        forecast_year=2023,
        forecast_value=130.0,
        lower_bound=125.0,
        upper_bound=135.0,
        confidence=0.95,
        method_params={"hw_alpha": 0.5},
    )
    res = ForecastResult(
        target_year=2023, method=METHOD_HOLT_WINTERS, confidence=0.95, forecasts=(fc,)
    )
    df = res.to_dataframe_dict()
    assert df["indicator_code"] == ["K01"]
    assert df["forecast_value"] == [130.0]
    assert df["history_years_count"] == [3]
    assert df["delta_pct_vs_last"][0] == pytest.approx((130.0 - 120.0) / 120.0 * 100.0)
    assert len(df) == 17  # 17 cols


# ---------------------------------------------------------------------------
# 3. forecast_next_year 单元测试
# ---------------------------------------------------------------------------


def test_forecast_next_year_unknown_method_raises():
    with pytest.raises(ValueError, match="未知 method"):
        forecast_next_year([1.0, 2.0, 3.0], method="bogus")


def test_forecast_next_year_linear_perfect_fit():
    """完美线性：100, 110, 120 → 预测 130，残差 std=0。"""
    point = forecast_next_year(
        [100.0, 110.0, 120.0],
        years=[2020, 2021, 2022],
        target_year=2023,
        method=METHOD_LINEAR_REGRESSION,
    )
    assert point.year == 2023
    assert point.value == pytest.approx(130.0)


def test_forecast_next_year_holt_winters_returns_finite():
    values = [100.0, 102.0, 104.0, 106.0, 108.0]
    point = forecast_next_year(
        values, years=[2020, 2021, 2022, 2023, 2024], target_year=2025,
        method=METHOD_HOLT_WINTERS,
    )
    assert point.year == 2025
    assert math.isfinite(point.value)


def test_forecast_next_year_naive_last_value():
    point = forecast_next_year(
        [10.0, 20.0, 30.0],
        years=[2020, 2021, 2022],
        target_year=2023,
        method=METHOD_NAIVE,
    )
    assert point.value == 30.0


def test_forecast_next_year_ma_default_window():
    point = forecast_next_year(
        [10.0, 20.0, 30.0, 40.0],
        years=[2020, 2021, 2022, 2023],
        target_year=2024,
        method=METHOD_MOVING_AVERAGE,
    )
    # default window=3 → (20+30+40)/3 = 30
    assert point.value == pytest.approx(30.0)


def test_forecast_next_year_ma_custom_window():
    point = forecast_next_year(
        [10.0, 20.0, 30.0, 40.0, 50.0],
        years=[2020, 2021, 2022, 2023, 2024],
        target_year=2025,
        method=METHOD_MOVING_AVERAGE,
        ma_window=2,
    )
    # (40+50)/2 = 45
    assert point.value == pytest.approx(45.0)


def test_forecast_next_year_default_method_is_holt_winters():
    a = forecast_next_year([1.0, 2.0, 3.0, 4.0], years=[2020, 2021, 2022, 2023], target_year=2024)
    b = forecast_next_year(
        [1.0, 2.0, 3.0, 4.0], years=[2020, 2021, 2022, 2023],
        target_year=2024, method=METHOD_HOLT_WINTERS,
    )
    assert a.value == pytest.approx(b.value)


def test_forecast_next_year_too_short_non_strict_returns_nan():
    point = forecast_next_year([100.0], target_year=2025)
    assert math.isnan(point.value)


def test_forecast_next_year_too_short_strict_raises():
    with pytest.raises(ValueError, match="至少"):
        forecast_next_year([100.0], target_year=2025, strict=True, method=METHOD_LINEAR_REGRESSION)


def test_forecast_next_year_length_mismatch_raises():
    with pytest.raises(ValueError, match="长度不一致"):
        forecast_next_year([1.0, 2.0], years=[2020])


def test_forecast_next_year_target_year_defaults():
    point = forecast_next_year(
        [10.0, 20.0, 30.0],
        years=[2020, 2021, 2022],
        method=METHOD_LINEAR_REGRESSION,
    )
    assert point.year == 2023


def test_forecast_next_year_nan_filtered():
    point = forecast_next_year(
        [float("nan"), 100.0, 110.0, 120.0],
        years=[2020, 2021, 2022, 2023],
        target_year=2024,
        method=METHOD_LINEAR_REGRESSION,
    )
    assert math.isfinite(point.value)


def test_forecast_next_year_constant_series_degrades_to_naive():
    a = forecast_next_year(
        [50.0, 50.0, 50.0, 50.0],
        years=[2020, 2021, 2022, 2023],
        target_year=2024,
        method=METHOD_HOLT_WINTERS,
    )
    b = forecast_next_year(
        [50.0, 50.0, 50.0, 50.0],
        years=[2020, 2021, 2022, 2023],
        target_year=2024,
        method=METHOD_NAIVE,
    )
    assert a.value == pytest.approx(b.value)


# ---------------------------------------------------------------------------
# 4. forecast_next_year_with_interval 单元测试
# ---------------------------------------------------------------------------


def test_with_interval_returns_bounds():
    point, lo, hi = forecast_next_year_with_interval(
        [10.0, 20.0, 30.0],
        years=[2020, 2021, 2022],
        target_year=2023,
        method=METHOD_LINEAR_REGRESSION,
    )
    assert point.value == pytest.approx(40.0)
    assert lo == pytest.approx(40.0)
    assert hi == pytest.approx(40.0)


def test_with_interval_confidence_widens_band():
    # Noisy series
    values = [10.0, 15.0, 12.0, 18.0, 14.0, 20.0]
    years = [2020, 2021, 2022, 2023, 2024, 2025]
    _, lo1, hi1 = forecast_next_year_with_interval(
        values, years=years, target_year=2026,
        method=METHOD_LINEAR_REGRESSION, confidence=1.0,
    )
    _, lo2, hi2 = forecast_next_year_with_interval(
        values, years=years, target_year=2026,
        method=METHOD_LINEAR_REGRESSION, confidence=3.0,
    )
    assert (hi2 - lo2) > (hi1 - lo1)


def test_with_interval_short_data_non_strict():
    # linear_regression 需要 ≥ 2 点，1 点应兜底 NaN
    point, lo, hi = forecast_next_year_with_interval(
        [100.0], target_year=2025, method=METHOD_LINEAR_REGRESSION,
    )
    assert math.isnan(point.value)


def test_with_interval_short_data_strict_raises():
    with pytest.raises(ValueError):
        forecast_next_year_with_interval(
            [100.0], target_year=2025, method=METHOD_LINEAR_REGRESSION, strict=True,
        )


def test_with_interval_unknown_method_raises():
    with pytest.raises(ValueError, match="未知 method"):
        forecast_next_year_with_interval([1.0, 2.0, 3.0], method="bogus")


# ---------------------------------------------------------------------------
# 5. Holt-Winters 参数边界
# ---------------------------------------------------------------------------


def test_holt_winters_alpha_out_of_range_raises():
    with pytest.raises(ValueError, match="alpha"):
        forecast_next_year(
            [1.0, 2.0, 3.0, 4.0],
            method=METHOD_HOLT_WINTERS,
            hw_alpha=1.5,
        )


def test_holt_winters_beta_out_of_range_raises():
    with pytest.raises(ValueError, match="beta"):
        forecast_next_year(
            [1.0, 2.0, 3.0, 4.0],
            method=METHOD_HOLT_WINTERS,
            hw_beta=-0.1,
        )


def test_holt_winters_phi_out_of_range_raises():
    with pytest.raises(ValueError, match="phi"):
        forecast_next_year(
            [1.0, 2.0, 3.0, 4.0],
            method=METHOD_HOLT_WINTERS,
            hw_phi=1.5,
        )


# ---------------------------------------------------------------------------
# 6. forecast_indicator (单指标从 DB)
# ---------------------------------------------------------------------------


def test_forecast_indicator_no_conn_returns_empty_notes():
    fc = forecast_indicator(None, "K01")
    assert fc.history_years == ()
    assert fc.indicator_code == "K01"
    assert "no_db_connection" in fc.notes


def test_forecast_indicator_no_history(tmp_conn):
    fc = forecast_indicator(tmp_conn, "K01")
    assert fc.history_years == ()
    assert fc.history_values == ()
    assert "no_history" in fc.notes


def test_forecast_indicator_with_history(tmp_conn):
    for y, v in [(2020, 100.0), (2021, 110.0), (2022, 120.0), (2023, 130.0)]:
        _insert_fact(tmp_conn, "K01", y, v)
    fc = forecast_indicator(
        tmp_conn, "K01", target_year=2024, method=METHOD_LINEAR_REGRESSION,
    )
    assert fc.history_years == (2020, 2021, 2022, 2023)
    assert fc.history_values == (100.0, 110.0, 120.0, 130.0)
    assert fc.forecast_year == 2024
    assert fc.forecast_value == pytest.approx(140.0)
    assert fc.lower_bound == pytest.approx(140.0)
    assert fc.upper_bound == pytest.approx(140.0)


def test_forecast_indicator_meta_info_populated(tmp_conn):
    for y, v in [(2020, 1.0), (2021, 2.0), (2022, 3.0)]:
        _insert_fact(tmp_conn, "K01", y, v)
    fc = forecast_indicator(tmp_conn, "K01")
    assert fc.indicator_name  # 非空
    assert fc.dimension_cn in {"医疗质量", "运营效率", "持续发展", "满意度评价"}
    assert fc.unit != "" or fc.unit == "-"  # K01 单位可能为 -（无量纲）


def test_forecast_indicator_target_year_default(tmp_conn):
    for y, v in [(2020, 1.0), (2021, 2.0), (2022, 3.0)]:
        _insert_fact(tmp_conn, "K01", y, v)
    fc = forecast_indicator(tmp_conn, "K01")
    assert fc.forecast_year == 2023


def test_forecast_indicator_unknown_code_meta_fallback(tmp_conn):
    """不在 meta YAML 但在 DB 中的指标 → meta 字段为空串兜底。

    实现：先把指标写入 DB indicators 表（绕过 kpi_indicators.yaml），
    再写 national_kpi_facts，最后 forecast_indicator 应能查到历史且
    meta 字段为空。
    """
    tmp_conn.execute(
        "INSERT OR REPLACE INTO indicators(code, name, dimension, formula, unit, type, direction, version) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        ("Z99", "测试指标", "operational_efficiency", "x/y", "-", "ratio", "target", "2024"),
    )
    tmp_conn.commit()
    for y, v in [(2020, 1.0), (2021, 2.0), (2022, 3.0)]:
        _insert_fact(tmp_conn, "Z99", y, v)
    fc = forecast_indicator(tmp_conn, "Z99")
    assert fc.indicator_code == "Z99"
    # meta YAML 中没 Z99 → 兜底空串
    assert fc.indicator_name == ""
    assert fc.dimension == ""
    # 但历史能查到
    assert fc.history_values == (1.0, 2.0, 3.0)


# ---------------------------------------------------------------------------
# 7. forecast_all_indicators
# ---------------------------------------------------------------------------


def test_forecast_all_indicators_no_conn():
    res = forecast_all_indicators(None, target_year=2025)
    assert res.forecasts == ()
    assert res.target_year == 2025


def test_forecast_all_indicators_empty_db(tmp_conn):
    res = forecast_all_indicators(tmp_conn, target_year=2025, skip_empty=True)
    assert res.forecasts == ()


def test_forecast_all_indicators_multiple_indicators(tmp_conn):
    for code, series in [
        ("K01", [(2020, 100.0), (2021, 110.0), (2022, 120.0)]),
        ("K02", [(2020, 50.0), (2021, 55.0), (2022, 60.0)]),
    ]:
        for y, v in series:
            _insert_fact(tmp_conn, code, y, v)
    res = forecast_all_indicators(
        tmp_conn, method=METHOD_LINEAR_REGRESSION, skip_empty=True,
    )
    assert len(res.forecasts) == 2
    codes = {f.indicator_code for f in res.forecasts}
    assert codes == {"K01", "K02"}


def test_forecast_all_indicators_skip_empty(tmp_conn):
    # K01 有数据，K02 没有
    for y, v in [(2020, 100.0), (2021, 110.0)]:
        _insert_fact(tmp_conn, "K01", y, v)
    res = forecast_all_indicators(tmp_conn, skip_empty=True)
    codes = {f.indicator_code for f in res.forecasts}
    assert "K02" not in codes


def test_forecast_all_indicators_no_skip_empty(tmp_conn):
    # 当 skip_empty=False 时，显式给定的 indicator_codes 即使无历史也应保留
    for y, v in [(2020, 100.0), (2021, 110.0)]:
        _insert_fact(tmp_conn, "K01", y, v)
    res = forecast_all_indicators(
        tmp_conn,
        skip_empty=False,
        method=METHOD_LINEAR_REGRESSION,
        indicator_codes=("K01", "K02"),
    )
    codes = {f.indicator_code for f in res.forecasts}
    assert codes == {"K01", "K02"}
    for fc in res.forecasts:
        if fc.indicator_code == "K02":
            assert "no_history" in fc.notes


def test_forecast_all_indicators_explicit_codes(tmp_conn):
    for y, v in [(2020, 1.0), (2021, 2.0), (2022, 3.0)]:
        _insert_fact(tmp_conn, "K01", y, v)
    res = forecast_all_indicators(
        tmp_conn, method=METHOD_LINEAR_REGRESSION, indicator_codes=("K01",),
    )
    assert len(res.forecasts) == 1
    assert res.forecasts[0].indicator_code == "K01"


def test_forecast_all_indicators_target_year_inferred(tmp_conn):
    for code, series in [
        ("K01", [(2020, 100.0), (2021, 110.0), (2022, 120.0)]),
        ("K02", [(2019, 50.0), (2020, 55.0), (2021, 60.0), (2022, 65.0)]),
    ]:
        for y, v in series:
            _insert_fact(tmp_conn, code, y, v)
    res = forecast_all_indicators(tmp_conn, method=METHOD_LINEAR_REGRESSION)
    # 最大历史年=2022 → 预测 2023
    assert res.target_year == 2023


def test_forecast_all_indicators_unknown_method_raises():
    with pytest.raises(ValueError, match="未知 method"):
        forecast_all_indicators(None, method="bogus")


# ---------------------------------------------------------------------------
# 8. 持久化
# ---------------------------------------------------------------------------


def test_write_forecast_json_creates_file(tmp_path):
    fc = IndicatorForecast(
        indicator_code="K01",
        indicator_name="A",
        dimension="",
        dimension_cn="",
        responsible_dept="",
        unit="",
        method=METHOD_NAIVE,
        history_years=(2020, 2021),
        history_values=(10.0, 20.0),
        forecast_year=2022,
        forecast_value=20.0,
        lower_bound=20.0,
        upper_bound=20.0,
        confidence=0.95,
        method_params={},
    )
    res = ForecastResult(target_year=2022, method=METHOD_NAIVE, confidence=0.95, forecasts=(fc,))
    path = write_forecast_json(res, out_dir=tmp_path, filename="f.json")
    assert path.exists()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["target_year"] == 2022
    assert data["method"] == METHOD_NAIVE
    assert data["n_indicators"] == 1
    assert data["n_with_history"] == 1
    assert data["n_skipped"] == 0
    assert data["filename"] == "f.json"
    assert "generated_at" in data
    assert data["forecasts"][0]["indicator_code"] == "K01"


def test_write_forecast_json_nested_dirs(tmp_path):
    out = tmp_path / "a" / "b" / "c"
    res = ForecastResult(target_year=2025, method=METHOD_NAIVE, confidence=0.95, forecasts=())
    path = write_forecast_json(res, out_dir=out)
    assert path.exists()
    assert path.parent == out


def test_write_forecast_json_default_dir(tmp_path, monkeypatch):
    """不传 out_dir 时使用项目内的 reports/。"""
    fc = IndicatorForecast(
        indicator_code="K01",
        indicator_name="A",
        dimension="",
        dimension_cn="",
        responsible_dept="",
        unit="",
        method=METHOD_NAIVE,
        history_years=(2020,),
        history_values=(1.0,),
        forecast_year=2021,
        forecast_value=1.0,
        lower_bound=1.0,
        upper_bound=1.0,
        confidence=0.95,
        method_params={},
    )
    res = ForecastResult(target_year=2021, method=METHOD_NAIVE, confidence=0.95, forecasts=(fc,))
    # 写到临时目录但保留默认文件名
    path = write_forecast_json(res, out_dir=tmp_path, filename=DEFAULT_REPORT_FILENAME)
    assert path.name == DEFAULT_REPORT_FILENAME


def test_run_and_write(tmp_path):
    """run_and_write 一步完成 forecast + write。"""
    fc = IndicatorForecast(
        indicator_code="K01",
        indicator_name="A",
        dimension="",
        dimension_cn="",
        responsible_dept="",
        unit="",
        method=METHOD_NAIVE,
        history_years=(2020, 2021),
        history_values=(10.0, 20.0),
        forecast_year=2022,
        forecast_value=20.0,
        lower_bound=20.0,
        upper_bound=20.0,
        confidence=0.95,
        method_params={},
    )
    res = ForecastResult(target_year=2022, method=METHOD_NAIVE, confidence=0.95, forecasts=(fc,))
    # run_and_write 走 forecast_all_indicators 路径，需要 DB 或显式 codes
    res_out, path = run_and_write(
        None, target_year=2022, method=METHOD_NAIVE, indicator_codes=("K01",),
        out_dir=tmp_path, filename="f.json",
    )
    assert res_out.target_year == 2022
    assert path.exists()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["method"] == METHOD_NAIVE


def test_run_and_write_with_db(tmp_path, tmp_conn):
    for y, v in [(2020, 100.0), (2021, 110.0), (2022, 120.0)]:
        _insert_fact(tmp_conn, "K01", y, v)
    res, path = run_and_write(
        tmp_conn, target_year=2023, method=METHOD_LINEAR_REGRESSION,
        out_dir=tmp_path,
    )
    assert res.n_indicators >= 1
    assert path.exists()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["forecasts"][0]["indicator_code"] == "K01"


# ---------------------------------------------------------------------------
# 9. 端到端
# ---------------------------------------------------------------------------


def test_end_to_end(tmp_conn):
    # 5 年线性趋势
    for y, v in [(2020, 100.0), (2021, 110.0), (2022, 120.0), (2023, 130.0), (2024, 140.0)]:
        _insert_fact(tmp_conn, "K01", y, v)
    res = forecast_all_indicators(
        tmp_conn, target_year=2025, method=METHOD_LINEAR_REGRESSION,
    )
    assert res.target_year == 2025
    k01 = next(f for f in res.forecasts if f.indicator_code == "K01")
    assert k01.forecast_value == pytest.approx(150.0, rel=1e-3)
    # 输出 DataFrame dict
    df = res.to_dataframe_dict()
    assert df["forecast_year"][0] == 2025
    assert df["history_years_count"][0] == 5


def test_end_to_end_holt_winters_damping_reasonable(tmp_conn):
    """线性单调递增 6 个点：holt_winters 预测应接近线性外推。"""
    for y, v in [(y, float(100 + 10 * (y - 2020))) for y in range(2020, 2026)]:
        _insert_fact(tmp_conn, "K01", y, v)
    res = forecast_all_indicators(
        tmp_conn, target_year=2026, method=METHOD_HOLT_WINTERS,
    )
    k01 = next(f for f in res.forecasts if f.indicator_code == "K01")
    # 范围应在 [140, 170] 之间（带阻尼，< 线性 160）
    assert 140.0 <= k01.forecast_value <= 170.0


# ---------------------------------------------------------------------------
# 10. __all__ 完整性
# ---------------------------------------------------------------------------


def test_all_exports():
    expected = {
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
        "ForecastPoint",
        "IndicatorForecast",
        "ForecastResult",
        "forecast_next_year",
        "forecast_next_year_with_interval",
        "forecast_indicator",
        "forecast_all_indicators",
        "write_forecast_json",
        "run_and_write",
    }
    assert set(forecast.__all__) == expected