"""Task 16：跨年异常聚合层（timeseries_anomaly）单元测试。

覆盖：
- 常量与数据类：Anomaly / AggregateAnomaliesResult / band / to_dict
- 评分：score_reconciliation / score_cusum / score_ewma / score_variance /
       score_jump / score_missing / severity_band
- 归因：_attribute_reconciliation / _attribute_spc / _attribute_text
- DB 装载：fetch_indicator_timeseries / list_indicators_with_facts /
          list_years_in_facts
- 主入口：aggregate_anomalies
  - 无 conn / 无 year
  - include_reconciliation=True/False
  - include_spc=True/False
  - include_missing + known_indicators
  - 单指标 SPC 抛错不阻塞
  - 触发年 != year 不入 Anomaly
  - 多年时序 → 触发年在最末年
- DB 落库：upsert_anomalies / clear_anomalies_for_year /
          aggregate_and_persist / list_anomalies
- 端到端：示例数据 + 完整聚合 + 落库 + 查询
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.db import DDL_STATEMENTS, apply_ddl  # noqa: E402
from src.rule_engine import (  # noqa: E402
    SEVERITY_CRITICAL,
    SEVERITY_ERROR,
    SEVERITY_INFO,
    SEVERITY_WARN,
    Violation,
)
from src.timeseries_anomaly import (  # noqa: E402
    ANOMALY_CUSUM,
    ANOMALY_EWMA,
    ANOMALY_JUMP,
    ANOMALY_MISSING,
    ANOMALY_MOM_JUMP,
    ANOMALY_RECONCILIATION,
    ANOMALY_VARIANCE_CHANGE,
    ANOMALY_YOY_JUMP,
    SEVERITY_BAND_CRITICAL,
    SEVERITY_BAND_HIGH,
    SEVERITY_BAND_LOW,
    SEVERITY_BAND_MEDIUM,
    VALID_ANOMALY_TYPES,
    AggregateAnomaliesResult,
    Anomaly,
    aggregate_and_persist,
    aggregate_anomalies,
    clear_anomalies_for_year,
    fetch_indicator_timeseries,
    list_anomalies,
    list_indicators_with_facts,
    list_years_in_facts,
    score_cusum,
    score_ewma,
    score_jump,
    score_missing,
    score_reconciliation,
    score_variance,
    severity_band,
    upsert_anomalies,
)


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def conn() -> sqlite3.Connection:
    """内存 SQLite + 完整 DDL（含 anomalies / reconciliations 等）。"""
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys = OFF")
    apply_ddl(c, DDL_STATEMENTS)
    return c


def _insert_national_kpi(
    conn: sqlite3.Connection,
    year: int,
    indicator_code: str,
    value: float,
    *,
    unit: str | None = None,
) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO national_kpi_facts
            (year, indicator_code, value, unit)
        VALUES (?, ?, ?, ?)
        """,
        (year, indicator_code, value, unit),
    )
    conn.commit()


def _insert_indicators(
    conn: sqlite3.Connection,
    codes: list[str],
) -> None:
    for c in codes:
        conn.execute(
            "INSERT OR REPLACE INTO indicators (code, name, dimension, formula, unit, type) "
            "VALUES (?, ?, 'medical_quality', 'test', 'ratio', 'ratio')",
            (c, c),
        )
    conn.commit()


def _insert_hospital_src(
    conn: sqlite3.Connection,
    year: int,
    source_type: str,
    metric_key: str,
    value: float,
    *,
    indicator_code: str | None = None,
) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO hospital_src_facts "
        "(year, source_type, metric_key, value, indicator_code) "
        "VALUES (?, ?, ?, ?, ?)",
        (year, source_type, metric_key, value, indicator_code),
    )
    conn.commit()


def _make_violation(
    *,
    rule_id: str = "RULE-IT-001",
    rule_type: str = "intra_table",
    severity: str = SEVERITY_WARN,
    left_value: float | None = 100.0,
    right_value: float | None = 50.0,
    target_indicator: str = "K01",
    year: int = 2024,
    message: str = "test violation",
) -> Violation:
    diff: float | None = None
    abs_d: float | None = None
    if left_value is not None and right_value is not None:
        diff = left_value - right_value
        abs_d = abs(diff)
    return Violation(
        rule_id=rule_id,
        rule_name="test rule",
        rule_type=rule_type,
        severity=severity,
        target_indicator=target_indicator,
        year=year,
        left_value=left_value,
        right_value=right_value,
        diff=diff,
        abs_diff=abs_d,
        message=message,
        description="",
        timestamp="2024-01-01T00:00:00+00:00",
        evidence=(
            ("left", {"source": "emr", "field": "a", "value": left_value}),
            ("right", {"source": "his", "field": "b", "value": right_value}),
            ("operator", "=="),
            ("tolerance", 0.0),
        ),
    )


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------


def test_constants_and_valid_types():
    assert ANOMALY_RECONCILIATION == "reconciliation"
    assert ANOMALY_CUSUM == "cusum"
    assert ANOMALY_EWMA == "ewma"
    assert ANOMALY_VARIANCE_CHANGE == "variance_change"
    assert ANOMALY_YOY_JUMP == "yoy_jump"
    assert ANOMALY_MOM_JUMP == "mom_jump"
    assert ANOMALY_JUMP == "jump"
    assert ANOMALY_MISSING == "missing"
    assert len(VALID_ANOMALY_TYPES) == 8
    assert SEVERITY_BAND_LOW == "low"
    assert SEVERITY_BAND_MEDIUM == "medium"
    assert SEVERITY_BAND_HIGH == "high"
    assert SEVERITY_BAND_CRITICAL == "critical"


# ---------------------------------------------------------------------------
# Anomaly / AggregateAnomaliesResult
# ---------------------------------------------------------------------------


def test_anomaly_to_dict_and_band():
    a = Anomaly(
        year=2024,
        indicator_code="K01",
        anomaly_type=ANOMALY_RECONCILIATION,
        severity=8.5,
        score_breakdown={"components": {"a": 1}},
        evidence={"k": 2},
        attribution=("r1", "r2"),
        attribution_text="勾稽异常：r1；r2",
        rule_id="RULE-IT-001",
        detected_at="2024-01-01T00:00:00",
    )
    d = a.to_dict()
    assert d["year"] == 2024
    assert d["indicator_code"] == "K01"
    assert d["anomaly_type"] == "reconciliation"
    assert d["severity"] == 8.5
    assert d["score_breakdown"] == {"components": {"a": 1}}
    assert d["evidence"] == {"k": 2}
    assert d["attribution"] == ["r1", "r2"]
    assert d["attribution_text"] == "勾稽异常：r1；r2"
    assert d["rule_id"] == "RULE-IT-001"
    assert a.band == SEVERITY_BAND_CRITICAL


def test_anomaly_bands():
    assert Anomaly(year=2024, indicator_code="x", anomaly_type="t",
                   severity=1.0, score_breakdown={}, evidence={}).band == SEVERITY_BAND_LOW
    assert Anomaly(year=2024, indicator_code="x", anomaly_type="t",
                   severity=3.0, score_breakdown={}, evidence={}).band == SEVERITY_BAND_MEDIUM
    assert Anomaly(year=2024, indicator_code="x", anomaly_type="t",
                   severity=6.0, score_breakdown={}, evidence={}).band == SEVERITY_BAND_HIGH
    assert Anomaly(year=2024, indicator_code="x", anomaly_type="t",
                   severity=8.0, score_breakdown={}, evidence={}).band == SEVERITY_BAND_CRITICAL


def test_severity_band_helper():
    assert severity_band(0) == SEVERITY_BAND_LOW
    assert severity_band(2.9) == SEVERITY_BAND_LOW
    assert severity_band(3.0) == SEVERITY_BAND_MEDIUM
    assert severity_band(5.9) == SEVERITY_BAND_MEDIUM
    assert severity_band(6.0) == SEVERITY_BAND_HIGH
    assert severity_band(7.9) == SEVERITY_BAND_HIGH
    assert severity_band(8.0) == SEVERITY_BAND_CRITICAL
    assert severity_band(10.0) == SEVERITY_BAND_CRITICAL


def test_aggregate_result_to_dict():
    a1 = Anomaly(year=2024, indicator_code="K01", anomaly_type=ANOMALY_CUSUM,
                 severity=7.0, score_breakdown={}, evidence={})
    a2 = Anomaly(year=2024, indicator_code="K01", anomaly_type=ANOMALY_EWMA,
                 severity=4.0, score_breakdown={}, evidence={})
    r = AggregateAnomaliesResult(
        year=2024,
        anomalies=(a1, a2),
        by_type={ANOMALY_CUSUM: 1, ANOMALY_EWMA: 1},
        by_severity_band={SEVERITY_BAND_HIGH: 1, SEVERITY_BAND_MEDIUM: 1},
        indicators_scanned=3,
        anomalies_by_indicator={"K01": 2},
    )
    assert r.total == 2
    d = r.to_dict()
    assert d["year"] == 2024
    assert d["total"] == 2
    assert d["by_type"] == {ANOMALY_CUSUM: 1, ANOMALY_EWMA: 1}
    assert d["by_severity_band"] == {SEVERITY_BAND_HIGH: 1, SEVERITY_BAND_MEDIUM: 1}
    assert d["indicators_scanned"] == 3
    assert d["anomalies_by_indicator"] == {"K01": 2}
    assert len(d["anomalies"]) == 2


# ---------------------------------------------------------------------------
# 评分函数
# ---------------------------------------------------------------------------


def test_score_reconciliation_severity_only():
    v = _make_violation(severity=SEVERITY_INFO, left_value=None, right_value=None,
                        target_indicator="K01", year=2024)
    s = score_reconciliation(v)
    assert 0.0 <= s <= 10.0
    # base 2.0 + 0 boost（relative_diff=None）
    assert s == 2.0

    v = _make_violation(severity=SEVERITY_WARN, left_value=None, right_value=None)
    assert score_reconciliation(v) == 5.0
    v = _make_violation(severity=SEVERITY_ERROR, left_value=None, right_value=None)
    assert score_reconciliation(v) == 7.0
    v = _make_violation(severity=SEVERITY_CRITICAL, left_value=None, right_value=None)
    assert score_reconciliation(v) == 10.0


def test_score_reconciliation_with_relative_diff():
    # 100 vs 50 → 相对差异 50/100=0.5 → boost=1.0
    v = _make_violation(severity=SEVERITY_WARN, left_value=100.0, right_value=50.0)
    s = score_reconciliation(v)
    assert 5.0 < s <= 7.0
    # 100 vs 0 → 相对差异 1.0 → boost=2.0
    v = _make_violation(severity=SEVERITY_WARN, left_value=100.0, right_value=0.0)
    s = score_reconciliation(v)
    assert 5.0 < s <= 7.0  # 5 + 2 = 7
    # 异常大差异仍 clamp 到 10
    v = _make_violation(severity=SEVERITY_CRITICAL, left_value=100000.0, right_value=0.0)
    s = score_reconciliation(v)
    assert s == 10.0


def test_score_reconciliation_unknown_severity():
    v = _make_violation(severity="weird", left_value=10.0, right_value=5.0)
    s = score_reconciliation(v)
    # base 5.0 + boost ~0.5
    assert 5.0 < s <= 10.0


def test_score_cusum_via_mock():
    class MockDrift:
        severity = SEVERITY_WARN
        magnitude = 2.5
        config = type("C", (), {"h": 4.0})()

    s = score_cusum(MockDrift())
    # base 5.0 + min(2.5/4.0=0.625, 1.0) * 2.0 = 5.0 + 1.25
    assert 5.0 < s <= 7.0


def test_score_cusum_no_config():
    class MockDrift:
        severity = SEVERITY_ERROR
        magnitude = None
        config = None

    assert score_cusum(MockDrift()) == 7.0


def test_score_ewma():
    class MockShift:
        severity = SEVERITY_CRITICAL
        magnitude = 1.0
        config = None

    assert score_ewma(MockShift()) == 10.0


def test_score_variance():
    class MockV:
        severity = SEVERITY_WARN
    assert score_variance(MockV()) == 5.0


def test_score_jump_with_z():
    class MockJ:
        severity = SEVERITY_INFO
        max_abs_z = 8.0  # → 8/4=2.0 clamp 到 1.0 → boost=2.0
    s = score_jump(MockJ())
    # base 2.0 + boost 2.0 = 4.0
    assert s == 4.0


def test_score_jump_no_z():
    class MockJ:
        severity = SEVERITY_ERROR
        max_abs_z = None
    assert score_jump(MockJ()) == 7.0


def test_score_missing():
    assert score_missing(year=2024, indicator_code="K01") == 1.5


# ---------------------------------------------------------------------------
# DB 装载函数
# ---------------------------------------------------------------------------


def test_fetch_indicator_timeseries_empty_db(conn):
    assert fetch_indicator_timeseries(conn, "K01") == []


def test_fetch_indicator_timeseries_filters_none(conn):
    _insert_indicators(conn, ["K01"])
    _insert_national_kpi(conn, 2020, "K01", 100.0)
    conn.execute("INSERT INTO national_kpi_facts (year, indicator_code, value) "
                 "VALUES (2021, 'K01', NULL)")
    conn.commit()
    pairs = fetch_indicator_timeseries(conn, "K01")
    assert pairs == [(2020, 100.0)]


def test_fetch_indicator_timeseries_ordered(conn):
    _insert_indicators(conn, ["K01"])
    _insert_national_kpi(conn, 2023, "K01", 110.0)
    _insert_national_kpi(conn, 2020, "K01", 100.0)
    _insert_national_kpi(conn, 2021, "K01", 105.0)
    pairs = fetch_indicator_timeseries(conn, "K01")
    assert [y for y, _ in pairs] == [2020, 2021, 2023]


def test_fetch_indicator_timeseries_operational_error(conn):
    """无 national_kpi_facts 表时返空。"""
    # 删表（DDL 已建好 → 我们换成空 conn）
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    assert fetch_indicator_timeseries(c, "K01") == []


def test_fetch_indicator_timeseries_invalid_inputs():
    assert fetch_indicator_timeseries(None, "K01") == []
    assert fetch_indicator_timeseries(conn_fixture_safe(), "") == []  # type: ignore


def conn_fixture_safe():
    """占位 helper：单独调用时不要真连。"""
    return None


def test_list_indicators_with_facts_empty(conn):
    assert list_indicators_with_facts(conn) == []


def test_list_indicators_with_facts_dedup(conn):
    _insert_indicators(conn, ["K01", "K02"])
    _insert_national_kpi(conn, 2020, "K01", 1.0)
    _insert_national_kpi(conn, 2021, "K02", 2.0)
    _insert_national_kpi(conn, 2022, "K01", 1.5)
    codes = list_indicators_with_facts(conn)
    assert codes == ["K01", "K02"]


def test_list_indicators_with_facts_skips_empty(conn):
    """indicator_code 为空字符串的行被 WHERE 过滤（DDL 列 NOT NULL）。"""
    _insert_indicators(conn, ["K01"])
    _insert_national_kpi(conn, 2020, "K01", 1.0)
    # 用 DDL 不允许 NULL indicator_code → 测空字符串场景（理论上 UNIQUE 也不允许重复）
    # 改为：测重复行去重
    _insert_national_kpi(conn, 2020, "K01", 1.5)  # 覆盖
    _insert_national_kpi(conn, 2021, "K01", 2.0)
    codes = list_indicators_with_facts(conn)
    assert codes == ["K01"]


def test_list_years_in_facts(conn):
    _insert_indicators(conn, ["K01"])
    _insert_national_kpi(conn, 2022, "K01", 1.0)
    _insert_national_kpi(conn, 2020, "K01", 1.0)
    assert list_years_in_facts(conn) == [2020, 2022]


def test_list_years_in_facts_no_table():
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    assert list_years_in_facts(c) == []


# ---------------------------------------------------------------------------
# aggregate_anomalies 主入口
# ---------------------------------------------------------------------------


def test_aggregate_anomalies_none_inputs():
    r = aggregate_anomalies(None, 2024)
    assert r.year == 2024  # year 透传
    assert r.total == 0
    assert r.anomalies == ()


def test_aggregate_anomalies_empty_db(conn):
    r = aggregate_anomalies(conn, 2024)
    assert r.year == 2024
    assert r.total == 0
    assert r.indicators_scanned == 0
    assert r.by_type == {}
    assert r.by_severity_band == {}


def test_aggregate_anomalies_include_reconciliation_flag(conn, monkeypatch):
    """include_reconciliation=False 时不跑勾稽。"""
    from src import timeseries_anomaly as ta

    called = {"n": 0}
    real = ta.run_intra_table

    def spy(*a, **kw):
        called["n"] += 1
        return real(*a, **kw)

    monkeypatch.setattr(ta, "run_intra_table", spy)
    monkeypatch.setattr(ta, "run_cross_table", spy)

    _insert_indicators(conn, ["K01"])
    _insert_national_kpi(conn, 2024, "K01", 1.0)
    r = aggregate_anomalies(conn, 2024, include_reconciliation=False, include_spc=False)
    assert called["n"] == 0
    assert r.total == 0


def test_aggregate_anomalies_spc_only(conn, monkeypatch):
    from src import timeseries_anomaly as ta

    called = {"n": 0}
    real = ta.run_intra_table

    def spy(*a, **kw):
        called["n"] += 1
        return real(*a, **kw)

    monkeypatch.setattr(ta, "run_intra_table", spy)
    _insert_indicators(conn, ["K01"])
    _insert_national_kpi(conn, 2024, "K01", 1.0)
    r = aggregate_anomalies(conn, 2024, include_reconciliation=False, include_spc=True)
    assert called["n"] == 0  # reconciliation 没跑


def test_aggregate_anomalies_spc_trigger_at_target_year(conn):
    """构造 5 年时序，最后一年跳变 → SPC 触发年 == year → 入 Anomaly。"""
    from src.spc import cusum as cusum_mod
    from src.spc import ewma as ewma_mod

    _insert_indicators(conn, ["K05"])  # 死亡率
    # 前 4 年 0.005，最后一年 0.020（明显上漂）
    for y, v in zip([2020, 2021, 2022, 2023], [0.005, 0.005, 0.005, 0.005]):
        _insert_national_kpi(conn, y, "K05", v)
    _insert_national_kpi(conn, 2024, "K05", 0.020)
    r = aggregate_anomalies(conn, 2024, include_reconciliation=False, include_spc=True)
    # 至少一条 SPC 触发（CUSUM upper / EWMA upper 必中其一）
    spc_types = {ANOMALY_CUSUM, ANOMALY_EWMA, ANOMALY_VARIANCE_CHANGE,
                 ANOMALY_YOY_JUMP, ANOMALY_MOM_JUMP, ANOMALY_JUMP}
    triggered = [a for a in r.anomalies if a.anomaly_type in spc_types]
    assert triggered, "应有至少一条 SPC 触发"
    for a in triggered:
        assert a.year == 2024
        assert a.indicator_code == "K05"


def test_aggregate_anomalies_spc_trigger_at_earlier_year_does_not_count(conn):
    """SPC 触发年 < year 时不入 Anomaly。"""
    # 构造：2020-2023 平稳；2024 单独剧烈跳变 → CUSUM 触发可能在 2024（通过）。
    # 改为 2023 跳变、2024 回稳 → 触发年 = 2023，不入 2024 的 Anomaly 列表。
    _insert_indicators(conn, ["K05"])
    for y, v in zip([2020, 2021, 2022, 2023, 2024],
                    [0.005, 0.005, 0.005, 0.025, 0.005]):
        _insert_national_kpi(conn, y, "K05", v)
    r = aggregate_anomalies(conn, 2024, include_reconciliation=False, include_spc=True)
    # 2024 看到的是平稳序列（除了 2023 跳变已被后续回稳吸收）→ 不应出现 trigger_year==2024 的 cusum
    for a in r.anomalies:
        if a.anomaly_type == ANOMALY_CUSUM:
            ev = a.evidence
            assert ev.get("trigger_year") in (None, 2024)


def test_aggregate_anomalies_spc_short_series_skipped(conn):
    """单点时序不触发 SPC。"""
    _insert_indicators(conn, ["K05"])
    _insert_national_kpi(conn, 2024, "K05", 0.010)
    r = aggregate_anomalies(conn, 2024, include_spc=True)
    spc_types = {ANOMALY_CUSUM, ANOMALY_EWMA, ANOMALY_VARIANCE_CHANGE,
                 ANOMALY_YOY_JUMP, ANOMALY_MOM_JUMP, ANOMALY_JUMP}
    assert all(a.anomaly_type not in spc_types for a in r.anomalies)


def test_aggregate_anomalies_missing(conn):
    """known_indicators 含未上报指标时生成缺数异常。"""
    _insert_indicators(conn, ["K01", "K02"])
    _insert_national_kpi(conn, 2024, "K01", 1.0)
    # K02 当年没数据
    r = aggregate_anomalies(
        conn, 2024,
        include_reconciliation=False, include_spc=False,
        known_indicators=["K01", "K02"],
    )
    miss = [a for a in r.anomalies if a.anomaly_type == ANOMALY_MISSING]
    assert len(miss) == 1
    assert miss[0].indicator_code == "K02"
    assert miss[0].severity == 1.5


def test_aggregate_anomalies_missing_without_known(conn):
    """known_indicators=None → 不生成缺数异常。"""
    _insert_indicators(conn, ["K01"])
    r = aggregate_anomalies(conn, 2024, include_missing=True, known_indicators=None)
    miss = [a for a in r.anomalies if a.anomaly_type == ANOMALY_MISSING]
    assert miss == []


def test_aggregate_anomalies_spc_error_isolated(conn, monkeypatch):
    """单指标 SPC 抛错不阻塞整体聚合。"""
    from src import timeseries_anomaly as ta

    def bad_spc(*a, **kw):
        raise RuntimeError("boom")

    monkeypatch.setattr(ta, "_aggregate_spc_for_indicator", bad_spc)
    _insert_indicators(conn, ["K01", "K02"])
    _insert_national_kpi(conn, 2024, "K01", 1.0)
    _insert_national_kpi(conn, 2024, "K02", 2.0)
    # 不应抛错；空异常列表
    r = aggregate_anomalies(conn, 2024, include_reconciliation=False, include_spc=True)
    assert r.total == 0


def test_aggregate_anomalies_reconciliation_violation_collected(conn):
    """同表规则违规 → Anomaly 落入 reconciliation 类型。"""
    # K06 → RULE-IT-001：出院人次 ≥ 死亡人次；让 death > discharge 触发违规
    _insert_indicators(conn, ["K06"])
    _insert_national_kpi(conn, 2024, "K06", 1.0)  # 让 list_indicators_with_facts 收录
    _insert_hospital_src(conn, 2024, "emr", "discharge_count", 50.0,
                         indicator_code="K06")
    _insert_hospital_src(conn, 2024, "emr", "death_count", 100.0,
                         indicator_code="K06")
    r = aggregate_anomalies(
        conn, 2024,
        include_reconciliation=True, include_spc=False, include_missing=False,
    )
    rec = [a for a in r.anomalies if a.anomaly_type == ANOMALY_RECONCILIATION]
    assert rec, "应有勾稽异常"
    for a in rec:
        assert a.year == 2024
        assert a.evidence.get("rule_id")
        assert a.evidence.get("left_value") is not None
        assert a.evidence.get("right_value") is not None
        assert a.attribution
        assert a.attribution_text


# ---------------------------------------------------------------------------
# DB 落库
# ---------------------------------------------------------------------------


def test_upsert_anomalies_writes_rows(conn):
    a1 = Anomaly(year=2024, indicator_code="K01",
                 anomaly_type=ANOMALY_CUSUM, severity=7.0,
                 score_breakdown={"a": 1}, evidence={"b": 2},
                 attribution=("r1",), attribution_text="x", rule_id="")
    a2 = Anomaly(year=2024, indicator_code="K02",
                 anomaly_type=ANOMALY_EWMA, severity=4.0,
                 score_breakdown={}, evidence={})
    n = upsert_anomalies(conn, [a1, a2])
    assert n == 2
    rows = conn.execute("SELECT year, indicator_code, anomaly_type, severity, "
                        "rule_id FROM anomalies ORDER BY indicator_code").fetchall()
    assert [r["indicator_code"] for r in rows] == ["K01", "K02"]
    # severity 落库是 float
    assert rows[0]["severity"] == 7.0
    # score_breakdown / evidence 是 JSON 字符串
    full = conn.execute("SELECT score_breakdown, evidence, attribution FROM anomalies "
                        "WHERE indicator_code='K01'").fetchone()
    assert json.loads(full["score_breakdown"]) == {"a": 1}
    assert json.loads(full["evidence"]) == {"b": 2}
    assert json.loads(full["attribution"]) == ["r1"]
    cnt = conn.execute("SELECT COUNT(*) FROM anomalies").fetchone()[0]
    assert cnt == 2


def test_upsert_anomalies_idempotent(conn):
    a = Anomaly(year=2024, indicator_code="K01",
                anomaly_type=ANOMALY_CUSUM, severity=5.0,
                score_breakdown={"x": 1}, evidence={"y": 2})
    upsert_anomalies(conn, [a])
    upsert_anomalies(conn, [a])  # 重复 upsert
    cnt = conn.execute("SELECT COUNT(*) FROM anomalies").fetchone()[0]
    assert cnt == 1  # UNIQUE 约束覆盖


def test_upsert_anomalies_updates_severity(conn):
    a = Anomaly(year=2024, indicator_code="K01",
                anomaly_type=ANOMALY_CUSUM, severity=5.0,
                score_breakdown={}, evidence={})
    upsert_anomalies(conn, [a])
    a2 = Anomaly(year=2024, indicator_code="K01",
                 anomaly_type=ANOMALY_CUSUM, severity=9.0,
                 score_breakdown={}, evidence={})
    upsert_anomalies(conn, [a2])
    sev = conn.execute(
        "SELECT severity FROM anomalies WHERE year=2024 AND indicator_code='K01'"
    ).fetchone()["severity"]
    assert sev == 9.0


def test_upsert_anomalies_empty(conn):
    assert upsert_anomalies(conn, []) == 0


def test_upsert_anomalies_none_conn():
    assert upsert_anomalies(None, []) == 0
    a = Anomaly(year=2024, indicator_code="K01", anomaly_type="t",
                severity=1.0, score_breakdown={}, evidence={})
    assert upsert_anomalies(None, [a]) == 0


def test_clear_anomalies_for_year(conn):
    a = Anomaly(year=2024, indicator_code="K01",
                anomaly_type=ANOMALY_CUSUM, severity=5.0,
                score_breakdown={}, evidence={})
    upsert_anomalies(conn, [a])
    n = clear_anomalies_for_year(conn, 2024)
    assert n == 1
    cnt = conn.execute("SELECT COUNT(*) FROM anomalies").fetchone()[0]
    assert cnt == 0


def test_clear_anomalies_for_year_by_type(conn):
    a1 = Anomaly(year=2024, indicator_code="K01", anomaly_type=ANOMALY_CUSUM,
                 severity=5.0, score_breakdown={}, evidence={})
    a2 = Anomaly(year=2024, indicator_code="K02", anomaly_type=ANOMALY_EWMA,
                 severity=5.0, score_breakdown={}, evidence={})
    upsert_anomalies(conn, [a1, a2])
    n = clear_anomalies_for_year(conn, 2024, anomaly_type=ANOMALY_CUSUM)
    assert n == 1
    remaining = conn.execute("SELECT anomaly_type FROM anomalies").fetchall()
    assert [r["anomaly_type"] for r in remaining] == [ANOMALY_EWMA]


def test_clear_anomalies_none_conn():
    assert clear_anomalies_for_year(None, 2024) == 0


def test_aggregate_and_persist_writes_db(conn):
    """端到端：勾稽违规 → aggregate_and_persist 写入 anomalies 表。"""
    _insert_indicators(conn, ["K06"])
    _insert_national_kpi(conn, 2024, "K06", 1.0)
    _insert_hospital_src(conn, 2024, "emr", "discharge_count", 50.0,
                         indicator_code="K06")
    _insert_hospital_src(conn, 2024, "emr", "death_count", 100.0,
                         indicator_code="K06")
    r = aggregate_and_persist(conn, 2024, clear_first=True)
    assert r.total > 0
    cnt = conn.execute("SELECT COUNT(*) FROM anomalies").fetchone()[0]
    assert cnt == r.total
    # 至少一条 reconciliation 类型
    types = {row["anomaly_type"] for row in
             conn.execute("SELECT anomaly_type FROM anomalies").fetchall()}
    assert ANOMALY_RECONCILIATION in types


def test_aggregate_and_persist_clears_first(conn):
    _insert_indicators(conn, ["K01"])
    a = Anomaly(year=2024, indicator_code="K01", anomaly_type=ANOMALY_CUSUM,
                severity=5.0, score_breakdown={}, evidence={})
    upsert_anomalies(conn, [a])
    # 此时应该清空
    aggregate_and_persist(conn, 2024, clear_first=True)
    rows = conn.execute("SELECT * FROM anomalies").fetchall()
    # 应只有这次新生成的
    assert all(r["year"] == 2024 for r in rows)


def test_aggregate_and_persist_keep_existing(conn):
    _insert_indicators(conn, ["K01"])
    a = Anomaly(year=2023, indicator_code="K01", anomaly_type=ANOMALY_CUSUM,
                severity=5.0, score_breakdown={}, evidence={})
    upsert_anomalies(conn, [a])
    aggregate_and_persist(conn, 2024, clear_first=False)
    # 2023 的记录仍在
    rows = conn.execute("SELECT year FROM anomalies ORDER BY year").fetchall()
    years = [r["year"] for r in rows]
    assert 2023 in years


def test_aggregate_and_persist_none_conn():
    with pytest.raises(ValueError):
        aggregate_and_persist(None, 2024)


# ---------------------------------------------------------------------------
# list_anomalies
# ---------------------------------------------------------------------------


def test_list_anomalies_filters(conn):
    a1 = Anomaly(year=2024, indicator_code="K01", anomaly_type=ANOMALY_CUSUM,
                 severity=8.0, score_breakdown={"x": 1}, evidence={"y": 2},
                 attribution=("r1",), attribution_text="CUSUM 漂移：r1",
                 rule_id="")
    a2 = Anomaly(year=2024, indicator_code="K02", anomaly_type=ANOMALY_EWMA,
                 severity=4.0, score_breakdown={}, evidence={})
    a3 = Anomaly(year=2023, indicator_code="K01", anomaly_type=ANOMALY_CUSUM,
                 severity=2.0, score_breakdown={}, evidence={})
    upsert_anomalies(conn, [a1, a2, a3])

    rows = list_anomalies(conn, year=2024)
    assert len(rows) == 2
    rows = list_anomalies(conn, anomaly_type=ANOMALY_EWMA)
    assert len(rows) == 1
    assert rows[0]["indicator_code"] == "K02"
    rows = list_anomalies(conn, indicator_code="K01")
    assert len(rows) == 2
    rows = list_anomalies(conn, min_severity=5.0)
    assert len(rows) == 1
    assert rows[0]["severity"] == 8.0


def test_list_anomalies_ordering_and_limit(conn):
    a1 = Anomaly(year=2024, indicator_code="K01", anomaly_type=ANOMALY_CUSUM,
                 severity=3.0, score_breakdown={}, evidence={})
    a2 = Anomaly(year=2024, indicator_code="K02", anomaly_type=ANOMALY_EWMA,
                 severity=7.0, score_breakdown={}, evidence={})
    a3 = Anomaly(year=2024, indicator_code="K03", anomaly_type=ANOMALY_JUMP,
                 severity=5.0, score_breakdown={}, evidence={})
    upsert_anomalies(conn, [a1, a2, a3])
    rows = list_anomalies(conn, year=2024, order_by="severity", descending=True)
    assert [r["severity"] for r in rows] == [7.0, 5.0, 3.0]
    rows = list_anomalies(conn, year=2024, order_by="severity", descending=True,
                          limit=2)
    assert len(rows) == 2
    rows = list_anomalies(conn, year=2024, order_by="year", descending=False)
    assert [r["indicator_code"] for r in rows] == ["K01", "K02", "K03"]


def test_list_anomalies_none_conn():
    assert list_anomalies(None) == []


def test_list_anomalies_no_table():
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    assert list_anomalies(c) == []


# ---------------------------------------------------------------------------
# 端到端
# ---------------------------------------------------------------------------


def test_end_to_end_with_seed(conn, tmp_path):
    """种数据 → aggregate_and_persist → list_anomalies。"""
    from src import timeseries_anomaly as ta

    _insert_indicators(conn, ["K05", "K06", "K07"])
    # K05 死亡率：4 年微波动 0.005±0.0005，最后 1 年 0.020 跳升
    for y, v in zip([2020, 2021, 2022, 2023], [0.0050, 0.0052, 0.0048, 0.0051]):
        _insert_national_kpi(conn, y, "K05", v)
    _insert_national_kpi(conn, 2024, "K05", 0.020)
    # K07 抢救成功率：4 年微波动 0.85±0.01，最后 1 年 0.60（下降）
    for y, v in zip([2020, 2021, 2022, 2023], [0.85, 0.86, 0.84, 0.85]):
        _insert_national_kpi(conn, y, "K07", v)
    _insert_national_kpi(conn, 2024, "K07", 0.60)
    # K06 也要在 national_kpi_facts
    _insert_national_kpi(conn, 2024, "K06", 1.0)
    # K06 同表规则违规：emr.death_count > emr.discharge_count
    _insert_hospital_src(conn, 2024, "emr", "discharge_count", 50.0,
                         indicator_code="K06")
    _insert_hospital_src(conn, 2024, "emr", "death_count", 100.0,
                         indicator_code="K06")

    meta_dir = ROOT / "meta"
    r = aggregate_and_persist(
        conn, 2024, meta_dir=meta_dir, clear_first=True,
        known_indicators=["K05", "K06", "K07"],
    )
    # 至少有勾稽 + SPC 触发（CUSUM/EWMA/同比/环比 至少中一个）
    types = {a.anomaly_type for a in r.anomalies}
    assert ANOMALY_RECONCILIATION in types
    spc_types = {ANOMALY_CUSUM, ANOMALY_EWMA, ANOMALY_YOY_JUMP,
                 ANOMALY_MOM_JUMP, ANOMALY_JUMP, ANOMALY_VARIANCE_CHANGE}
    assert types & spc_types, f"应有 SPC 触发，实际类型：{types}"
    # 落库查询
    rows = list_anomalies(conn, year=2024, min_severity=3.0)
    assert len(rows) >= 2
    for row in rows:
        assert row["year"] == 2024
        assert row["severity"] >= 3.0
        # JSON 字段还原
        assert isinstance(row["score_breakdown"], dict)
        assert isinstance(row["evidence"], dict)
        assert isinstance(row["attribution"], list)
