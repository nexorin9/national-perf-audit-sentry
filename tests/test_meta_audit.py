"""tests/test_meta_audit.py — 工具自检（meta-audit）单元测试。"""

from __future__ import annotations

import json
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

import src.meta_audit as meta_audit  # noqa: E402
from src.meta_audit import (  # noqa: E402
    CONSISTENCY_JACCARD_ERROR,
    CONSISTENCY_JACCARD_WARN,
    DEFAULT_RECENT_YEARS,
    DEFAULT_REPORT_DIRNAME,
    DEFAULT_REPORT_FILENAME,
    DEFAULT_TOTAL_INDICATORS,
    STATUS_DEGRADED,
    STATUS_ERROR,
    STATUS_OK,
    VALID_STATUSES,
    ConsistencyPair,
    IndicatorCoverageRow,
    MetaAuditResult,
    RuleTriggerRow,
    compute_indicator_coverage,
    compute_report_consistency,
    compute_rule_trigger_stats,
    run_and_write,
    self_check,
    write_meta_audit_json,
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
    # 同步 indicators_meta 到 DB，避免 national_kpi_facts FK 失败
    sync_indicators_to_db(conn)
    yield conn
    conn.close()


def _insert_indicator_fact(
    conn, code: str, year: int, value: float, unit: str = ""
) -> None:
    conn.execute(
        "INSERT INTO national_kpi_facts(year, indicator_code, value, unit, source_file, loaded_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (year, code, value, unit, "test.csv", "2026-06-15T00:00:00Z"),
    )
    conn.commit()


def _insert_anomaly(
    conn,
    year: int,
    indicator_code: str,
    anomaly_type: str,
    severity: float,
    rule_id: str = "RULE-XX-001",
) -> None:
    score_breakdown = json.dumps({"base": float(severity)}, ensure_ascii=False)
    evidence = json.dumps({"note": "test"}, ensure_ascii=False)
    attribution = json.dumps(["test"], ensure_ascii=False)
    conn.execute(
        "INSERT INTO anomalies(year, anomaly_type, indicator_code, rule_id, severity, "
        "score_breakdown, evidence, attribution, attribution_text, detected_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            year,
            anomaly_type,
            indicator_code,
            rule_id,
            float(severity),
            score_breakdown,
            evidence,
            attribution,
            "test attribution",
            "2026-06-15T00:00:00Z",
        ),
    )
    conn.commit()


def _anomaly_dict(
    year: int,
    indicator_code: str,
    anomaly_type: str,
    severity: float = 5.0,
    rule_id: str = "RULE-XX-001",
    attribution: tuple[str, ...] = (),
    attribution_text: str = "",
    score_breakdown: dict[str, Any] | None = None,
    evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "year": year,
        "indicator_code": indicator_code,
        "anomaly_type": anomaly_type,
        "severity": float(severity),
        "rule_id": rule_id,
        "score_breakdown": score_breakdown or {},
        "evidence": evidence or {},
        "attribution": list(attribution),
        "attribution_text": attribution_text,
        "detected_at": "2026-06-15T00:00:00Z",
    }


# ---------------------------------------------------------------------------
# 常量 / 数据类
# ---------------------------------------------------------------------------


def test_constants_defaults() -> None:
    assert DEFAULT_TOTAL_INDICATORS == 55
    assert DEFAULT_RECENT_YEARS == 3
    assert DEFAULT_REPORT_FILENAME == "meta_audit.json"
    assert DEFAULT_REPORT_DIRNAME == "reports"
    assert CONSISTENCY_JACCARD_WARN > CONSISTENCY_JACCARD_ERROR
    assert 0.0 < CONSISTENCY_JACCARD_ERROR < 1.0
    assert 0.0 < CONSISTENCY_JACCARD_WARN < 1.0
    assert VALID_STATUSES == frozenset({"ok", "degraded", "error"})


def test_indicator_coverage_row_to_dict() -> None:
    row = IndicatorCoverageRow(
        code="K01",
        name="出院人次",
        dimension="medical_quality",
        dimension_cn="医疗质量",
        in_meta=True,
        in_facts=True,
        fact_years=(2020, 2021, 2022),
    )
    d = row.to_dict()
    assert d["code"] == "K01"
    assert d["in_meta"] is True
    assert d["in_facts"] is True
    assert d["fact_years"] == [2020, 2021, 2022]
    # frozen
    with pytest.raises((AttributeError, Exception)):
        row.code = "K02"  # type: ignore[misc]


def test_rule_trigger_row_to_dict() -> None:
    row = RuleTriggerRow(
        rule_id="RULE-IT-001",
        rule_name="死亡<=出院",
        rule_type="intra_table",
        severity="error",
        triggered_count=3,
        triggered_recently=True,
        last_triggered_year=2024,
        triggered_anomaly_types=("reconciliation",),
        source_yaml="rules_intra_table.yaml",
    )
    d = row.to_dict()
    assert d["rule_id"] == "RULE-IT-001"
    assert d["triggered_count"] == 3
    assert d["triggered_anomaly_types"] == ["reconciliation"]
    assert d["source_yaml"] == "rules_intra_table.yaml"


def test_consistency_pair_to_dict() -> None:
    p = ConsistencyPair(
        key="K01|cusum|RULE-IT-001",
        indicator_code="K01",
        anomaly_type="cusum",
        rule_id="RULE-IT-001",
        in_first=True,
        in_second=False,
    )
    d = p.to_dict()
    assert d["in_first"] is True
    assert d["in_second"] is False
    assert d["key"] == "K01|cusum|RULE-IT-001"


def test_meta_audit_result_to_dict_roundtrip() -> None:
    res = MetaAuditResult(
        generated_at="2026-06-15T00:00:00+00:00",
        meta_dir="/tmp/meta",
        total_indicators_expected=55,
        total_indicators_in_meta=10,
        total_indicators_in_facts=8,
        indicator_coverage_pct=8 / 55,
        missing_from_facts=("K09", "K10"),
        extra_in_facts=("X99",),
        indicator_rows=(
            IndicatorCoverageRow(
                code="K01",
                name="出院人次",
                dimension="medical_quality",
                dimension_cn="医疗质量",
                in_meta=True,
                in_facts=True,
                fact_years=(2020, 2021),
            ),
        ),
        total_rules_defined=3,
        rules_triggered_recently=2,
        rule_trigger_rate_pct=2 / 3,
        triggered_rule_ids=("R1", "R2"),
        rule_rows=(),
        consistency_total_keys=5,
        consistency_matched_keys=4,
        consistency_jaccard=4 / 5,
        consistency_status=STATUS_OK,
        inconsistent_pairs=(),
        status=STATUS_OK,
        notes=("ok",),
    )
    d = res.to_dict()
    assert d["total_indicators_expected"] == 55
    assert d["missing_from_facts"] == ["K09", "K10"]
    assert d["indicator_coverage_pct"] == round(8 / 55, 4)
    assert d["consistency_jaccard"] == round(4 / 5, 4)
    assert d["notes"] == ["ok"]


def test_meta_audit_all_exports() -> None:
    expected = {
        "DEFAULT_TOTAL_INDICATORS",
        "DEFAULT_RECENT_YEARS",
        "DEFAULT_REPORT_FILENAME",
        "DEFAULT_REPORT_DIRNAME",
        "CONSISTENCY_JACCARD_WARN",
        "CONSISTENCY_JACCARD_ERROR",
        "STATUS_OK",
        "STATUS_DEGRADED",
        "STATUS_ERROR",
        "VALID_STATUSES",
        "IndicatorCoverageRow",
        "RuleTriggerRow",
        "ConsistencyPair",
        "MetaAuditResult",
        "compute_indicator_coverage",
        "compute_rule_trigger_stats",
        "compute_report_consistency",
        "self_check",
        "write_meta_audit_json",
        "run_and_write",
    }
    assert expected.issubset(set(meta_audit.__all__))


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def test_jaccard_empty_sets_returns_one() -> None:
    assert meta_audit._jaccard(set(), set()) == 1.0


def test_jaccard_full_overlap() -> None:
    s = {"a", "b"}
    assert meta_audit._jaccard(s, s) == 1.0


def test_jaccard_partial_overlap() -> None:
    a = {"a", "b", "c"}
    b = {"b", "c", "d"}
    # inter = {b, c}, union = {a, b, c, d} → 2/4 = 0.5
    assert meta_audit._jaccard(a, b) == 0.5


def test_jaccard_disjoint() -> None:
    assert meta_audit._jaccard({"a"}, {"b"}) == 0.0


def test_pair_key_format() -> None:
    assert meta_audit._pair_key("K01", "cusum", "R1") == "K01|cusum|R1"
    assert meta_audit._pair_key("K01", "cusum", "") == "K01|cusum|__none__"
    assert meta_audit._pair_key("", "", "") == "|amount|__none__".replace("amount", "")


def test_safe_str_handles_none_and_strips() -> None:
    assert meta_audit._safe_str(None) == ""
    assert meta_audit._safe_str("  ab  ") == "ab"
    assert meta_audit._safe_str(123) == "123"


def test_recent_years_window() -> None:
    anomalies = [
        _anomaly_dict(2020, "K01", "cusum"),
        _anomaly_dict(2021, "K01", "cusum"),
        _anomaly_dict(2022, "K01", "cusum"),
        _anomaly_dict(2023, "K01", "cusum"),
        _anomaly_dict(2024, "K01", "cusum"),
    ]
    window = meta_audit._recent_years_from_anomalies(anomalies, 3)
    assert window == {2024, 2023, 2022}


def test_recent_years_window_empty_falls_back_to_now_year() -> None:
    window = meta_audit._recent_years_from_anomalies([], 3, now_year=2024)
    assert window == {2024}


def test_recent_years_window_ignores_invalid_year() -> None:
    anomalies = [
        _anomaly_dict(2020, "K01", "cusum"),
        {"year": "invalid", "indicator_code": "K01", "anomaly_type": "cusum", "rule_id": "R1", "severity": 1.0},
    ]
    window = meta_audit._recent_years_from_anomalies(anomalies, 3)
    assert window == {2020}


# ---------------------------------------------------------------------------
# compute_indicator_coverage
# ---------------------------------------------------------------------------


def test_coverage_empty_db_returns_zero(tmp_conn) -> None:
    out = compute_indicator_coverage(tmp_conn)
    assert out["total_in_facts"] == 0
    assert out["coverage_pct"] == 0.0
    # meta 中 55 项都没有 facts → missing 至少含 K01
    assert "K01" in out["missing_from_facts"]
    assert out["extra_in_facts"] == ()


def test_coverage_with_facts_and_meta(tmp_conn) -> None:
    _insert_indicator_fact(tmp_conn, "K01", 2022, 10000.0)
    _insert_indicator_fact(tmp_conn, "K02", 2023, 0.35)
    _insert_indicator_fact(tmp_conn, "K03", 2024, 100.0)
    out = compute_indicator_coverage(tmp_conn)
    # meta 应包含 K01-K55；facts 只有 3 个
    assert out["total_in_meta"] >= 50
    assert out["total_in_facts"] == 3
    assert out["coverage_pct"] == 3 / 55
    # missing 应包含大部分 K04-K55
    assert "K01" not in out["missing_from_facts"]
    assert "K02" not in out["missing_from_facts"]
    assert "K03" not in out["missing_from_facts"]
    assert "K04" in out["missing_from_facts"]
    assert out["extra_in_facts"] == ()


def test_coverage_with_extra_facts(tmp_conn) -> None:
    _insert_indicator_fact(tmp_conn, "K01", 2024, 100.0)
    # 把 Z99 手动插入 indicators 表，避免 FK 失败
    tmp_conn.execute(
        "INSERT INTO indicators(code, name, dimension, formula, unit, type, direction, version, tags) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("Z99", "测试指标", "operational_efficiency", "", "", "ratio", "target", "2024", "[]"),
    )
    tmp_conn.commit()
    _insert_indicator_fact(tmp_conn, "Z99", 2024, 50.0)
    out = compute_indicator_coverage(tmp_conn)
    # Z99 不在 meta YAML（meta 是从 YAML 加载，不依赖 indicators 表）
    assert "Z99" in out["extra_in_facts"]


def test_coverage_rows_include_fact_years(tmp_conn) -> None:
    _insert_indicator_fact(tmp_conn, "K01", 2022, 100.0)
    _insert_indicator_fact(tmp_conn, "K01", 2024, 110.0)
    out = compute_indicator_coverage(tmp_conn)
    k01_row = next(r for r in out["rows"] if r.code == "K01")
    assert k01_row.in_meta is True
    assert k01_row.in_facts is True
    assert k01_row.fact_years == (2022, 2024)


def test_coverage_with_invalid_meta_dir(tmp_path: Path) -> None:
    """meta_dir 不存在时按空计算，不抛错。"""
    db_path = tmp_path / "audit.db"
    init_db(str(db_path))
    conn = get_connection(str(db_path))
    sync_indicators_to_db(conn)
    try:
        _insert_indicator_fact(conn, "K01", 2024, 100.0)
        out = compute_indicator_coverage(conn, meta_dir=tmp_path / "no_meta")
        assert out["total_in_meta"] == 0
        assert out["total_in_facts"] == 1
        assert "K01" in out["extra_in_facts"]
    finally:
        conn.close()


def test_coverage_none_conn_does_not_raise() -> None:
    out = compute_indicator_coverage(None)
    assert out["total_in_facts"] == 0
    assert out["coverage_pct"] == 0.0


def test_coverage_with_custom_total(tmp_conn) -> None:
    _insert_indicator_fact(tmp_conn, "K01", 2024, 100.0)
    _insert_indicator_fact(tmp_conn, "K02", 2024, 100.0)
    out = compute_indicator_coverage(tmp_conn, total_indicators=100)
    assert out["total_expected"] == 100
    assert out["coverage_pct"] == 2 / 100


# ---------------------------------------------------------------------------
# compute_rule_trigger_stats
# ---------------------------------------------------------------------------


def test_rule_trigger_no_anomalies_zero_rate() -> None:
    out = compute_rule_trigger_stats(anomalies=[])
    assert out["trigger_rate_pct"] == 0.0
    assert out["triggered_recently"] == 0
    assert out["triggered_rule_ids"] == ()


def test_rule_trigger_with_matching_anomalies() -> None:
    anomalies = [
        _anomaly_dict(2022, "K01", "reconciliation", rule_id="RULE-IT-001"),
        _anomaly_dict(2023, "K01", "reconciliation", rule_id="RULE-IT-001"),
        _anomaly_dict(2024, "K02", "cusum", rule_id="RULE-IT-002"),
    ]
    out = compute_rule_trigger_stats(anomalies=anomalies, recent_years=3)
    # rules.yaml 中存在 RULE-IT-001 / RULE-IT-002 等
    assert out["triggered_recently"] >= 2
    assert "RULE-IT-001" in out["triggered_rule_ids"]
    rid_set = {r.rule_id for r in out["rule_rows"]}
    assert "RULE-IT-001" in rid_set
    r1 = next(r for r in out["rule_rows"] if r.rule_id == "RULE-IT-001")
    assert r1.triggered_count == 2
    assert r1.last_triggered_year == 2023
    assert "reconciliation" in r1.triggered_anomaly_types
    assert r1.source_yaml  # 必填


def test_rule_trigger_filters_old_years() -> None:
    # 用 2 个不同年份，recent_years=2 时窗口 = {2024, 2022}
    anomalies = [
        _anomaly_dict(2022, "K01", "reconciliation", rule_id="RULE-IT-001"),
        _anomaly_dict(2024, "K02", "cusum", rule_id="RULE-IT-002"),
    ]
    out = compute_rule_trigger_stats(anomalies=anomalies, recent_years=2)
    # window = {2024, 2022}，两条都进窗口；RULE-IT-001 + RULE-IT-002 都触发
    assert out["triggered_recently"] == 2
    assert set(out["triggered_rule_ids"]) == {"RULE-IT-001", "RULE-IT-002"}
    assert out["recent_window"] == (2024, 2022)


def test_rule_trigger_filters_old_years_strict_window() -> None:
    # 用 3 个不同年份，recent_years=2 时窗口 = {2024, 2023}
    anomalies = [
        _anomaly_dict(2022, "K01", "reconciliation", rule_id="RULE-IT-001"),
        _anomaly_dict(2023, "K01", "reconciliation", rule_id="RULE-IT-001"),
        _anomaly_dict(2024, "K02", "cusum", rule_id="RULE-IT-002"),
    ]
    out = compute_rule_trigger_stats(anomalies=anomalies, recent_years=2)
    # window = {2024, 2023}，RULE-IT-001 在 2023 触发，RULE-IT-002 在 2024 触发
    assert out["triggered_recently"] == 2
    assert out["recent_window"] == (2024, 2023)


def test_rule_trigger_excludes_none_rule_id_from_rate() -> None:
    # 只放 1 条空 rule_id → bucket count = 1；不计入分母
    anomalies = [
        _anomaly_dict(2024, "K01", "cusum", rule_id=""),
    ]
    out = compute_rule_trigger_stats(anomalies=anomalies, recent_years=3)
    # '__none__' 不计入 trigger_rate 分母；但 row 仍展示
    assert out["triggered_recently"] == 0
    none_rows = [r for r in out["rule_rows"] if r.rule_id == "__none__"]
    assert len(none_rows) == 1
    assert none_rows[0].triggered_count == 1
    assert none_rows[0].triggered_recently is True


def test_rule_trigger_unknown_rule_id_recorded() -> None:
    anomalies = [
        _anomaly_dict(2024, "K01", "cusum", rule_id="RULE-FAKE-999"),
    ]
    out = compute_rule_trigger_stats(anomalies=anomalies, recent_years=3)
    fake = next(r for r in out["rule_rows"] if r.rule_id == "RULE-FAKE-999")
    assert fake.rule_name == "(未在 YAML 中定义)"
    assert fake.triggered_count == 1
    assert "RULE-FAKE-999" not in out["triggered_rule_ids"]  # 不计入正常触发


def test_rule_trigger_db_path(tmp_conn) -> None:
    _insert_anomaly(tmp_conn, 2024, "K01", "reconciliation", 5.0, "RULE-IT-001")
    _insert_anomaly(tmp_conn, 2023, "K02", "cusum", 7.0, "RULE-IT-002")
    out = compute_rule_trigger_stats(anomalies=None, conn=tmp_conn, recent_years=3)
    assert "RULE-IT-001" in out["triggered_rule_ids"]
    assert "RULE-IT-002" in out["triggered_rule_ids"]


def test_rule_trigger_recent_window_in_output() -> None:
    # 1 条异常 → window 仅含 1 年
    anomalies = [
        _anomaly_dict(2024, "K01", "cusum", rule_id="RULE-IT-001"),
    ]
    out = compute_rule_trigger_stats(anomalies=anomalies, recent_years=3)
    assert out["recent_window"] == (2024,)


def test_rule_trigger_total_rules_defined_positive() -> None:
    out = compute_rule_trigger_stats(anomalies=[])
    assert out["total_rules_defined"] > 0  # 项目 YAML 含 ≥13 条


def test_rule_trigger_sort_order() -> None:
    anomalies = [
        _anomaly_dict(2024, "K01", "reconciliation", rule_id="RULE-IT-001"),
        _anomaly_dict(2024, "K01", "reconciliation", rule_id="RULE-IT-001"),
        _anomaly_dict(2024, "K02", "cusum", rule_id="RULE-IT-002"),
    ]
    out = compute_rule_trigger_stats(anomalies=anomalies, recent_years=3)
    counts = [r.triggered_count for r in out["rule_rows"] if r.triggered_count > 0]
    assert counts == sorted(counts, reverse=True)


# ---------------------------------------------------------------------------
# compute_report_consistency
# ---------------------------------------------------------------------------


def test_consistency_identical_returns_perfect() -> None:
    a1 = [_anomaly_dict(2024, "K01", "cusum", rule_id="R1")]
    a2 = [_anomaly_dict(2024, "K01", "cusum", rule_id="R1")]
    out = compute_report_consistency(a1, a2)
    assert out["total_keys"] == 1
    assert out["matched_keys"] == 1
    assert out["jaccard"] == 1.0
    assert out["status"] == STATUS_OK
    assert out["inconsistent_pairs"] == ()


def test_consistency_empty_both_returns_ok() -> None:
    out = compute_report_consistency([], [])
    assert out["total_keys"] == 0
    assert out["jaccard"] == 1.0
    assert out["status"] == STATUS_OK


def test_consistency_completely_different_returns_error() -> None:
    a1 = [_anomaly_dict(2024, "K01", "cusum", rule_id="R1")]
    a2 = [_anomaly_dict(2024, "K02", "ewma", rule_id="R2")]
    out = compute_report_consistency(a1, a2)
    assert out["total_keys"] == 2
    assert out["matched_keys"] == 0
    assert out["jaccard"] == 0.0
    assert out["status"] == STATUS_ERROR
    assert len(out["inconsistent_pairs"]) == 2


def test_consistency_partial_overlap_degraded() -> None:
    # 4 个 keys，1 个共同 → Jaccard = 1/7 = 0.14 → error
    a1 = [
        _anomaly_dict(2024, "K01", "cusum", rule_id="R1"),
        _anomaly_dict(2024, "K02", "cusum", rule_id="R1"),
        _anomaly_dict(2024, "K03", "cusum", rule_id="R1"),
        _anomaly_dict(2024, "K04", "cusum", rule_id="R1"),
    ]
    a2 = [
        _anomaly_dict(2024, "K01", "cusum", rule_id="R1"),
        _anomaly_dict(2024, "K05", "ewma", rule_id="R2"),
        _anomaly_dict(2024, "K06", "ewma", rule_id="R2"),
        _anomaly_dict(2024, "K07", "ewma", rule_id="R2"),
    ]
    out = compute_report_consistency(a1, a2)
    # matched = 1, union = 7 → 0.143 → error
    assert out["matched_keys"] == 1
    assert out["status"] == STATUS_ERROR
    # inconsistent_pairs 包含 6 条（除匹配的 K01|cusum|R1）
    assert len(out["inconsistent_pairs"]) == 6


def test_consistency_pair_in_first_not_second() -> None:
    a1 = [_anomaly_dict(2024, "K01", "cusum", rule_id="R1")]
    a2 = [_anomaly_dict(2024, "K02", "cusum", rule_id="R2")]
    out = compute_report_consistency(a1, a2)
    pairs = out["inconsistent_pairs"]
    assert len(pairs) == 2
    p_first = next(p for p in pairs if p.in_first and not p.in_second)
    assert p_first.indicator_code == "K01"
    p_second = next(p for p in pairs if p.in_second and not p.in_first)
    assert p_second.indicator_code == "K02"


def test_consistency_handles_missing_rule_id_as_none() -> None:
    a1 = [_anomaly_dict(2024, "K01", "cusum", rule_id="")]
    a2 = [_anomaly_dict(2024, "K01", "cusum", rule_id="")]
    out = compute_report_consistency(a1, a2)
    assert out["matched_keys"] == 1
    assert out["jaccard"] == 1.0


def test_consistency_with_three_tuple_difference() -> None:
    a1 = [_anomaly_dict(2024, "K01", "cusum", rule_id="R1")]
    a2 = [_anomaly_dict(2024, "K01", "ewma", rule_id="R1")]
    out = compute_report_consistency(a1, a2)
    # anomaly_type 不同 → 不同 key
    assert out["matched_keys"] == 0
    assert out["status"] == STATUS_ERROR


def test_consistency_status_threshold_warn() -> None:
    # 构造 5/9 ≈ 0.556 → degraded（>= 0.5 且 < 0.8）
    a1 = [_anomaly_dict(2024, f"K{i:02d}", "cusum", rule_id="R1") for i in range(5)]
    a2 = list(a1) + [
        _anomaly_dict(2024, "K05", "ewma", rule_id="R2"),
        _anomaly_dict(2024, "K06", "ewma", rule_id="R2"),
        _anomaly_dict(2024, "K07", "ewma", rule_id="R2"),
        _anomaly_dict(2024, "K08", "ewma", rule_id="R2"),
    ]
    out = compute_report_consistency(a1, a2)
    assert out["matched_keys"] == 5
    assert out["total_keys"] == 9
    assert abs(out["jaccard"] - 5 / 9) < 1e-6
    assert out["status"] == STATUS_DEGRADED
    # inconsistent_pairs 仅含真正不一致的 4 条
    assert len(out["inconsistent_pairs"]) == 4


# ---------------------------------------------------------------------------
# self_check
# ---------------------------------------------------------------------------


def test_self_check_no_conn_returns_degraded() -> None:
    res = self_check(conn=None)
    assert res.status == STATUS_DEGRADED
    assert res.notes  # 至少一条 note
    assert "未提供 conn" in " ".join(res.notes)


def test_self_check_empty_db(tmp_conn) -> None:
    res = self_check(conn=tmp_conn)
    assert res.total_indicators_expected == 55
    assert res.total_indicators_in_facts == 0
    assert res.indicator_coverage_pct == 0.0
    assert res.total_rules_defined > 0
    assert res.rules_triggered_recently == 0
    assert res.rule_trigger_rate_pct == 0.0
    assert res.consistency_status == STATUS_OK  # 未传两次列表
    assert "未提供两次 anomaly 列表" in " ".join(res.notes)


def test_self_check_with_data(tmp_conn) -> None:
    _insert_indicator_fact(tmp_conn, "K01", 2024, 100.0)
    _insert_anomaly(tmp_conn, 2024, "K01", "reconciliation", 5.0, "RULE-IT-001")
    res = self_check(conn=tmp_conn)
    assert res.total_indicators_in_facts == 1
    assert "K01" not in res.missing_from_facts
    assert "RULE-IT-001" in res.triggered_rule_ids
    assert res.consistency_status == STATUS_OK


def test_self_check_with_consistency_inputs(tmp_conn) -> None:
    a1 = [_anomaly_dict(2024, "K01", "cusum", rule_id="RULE-IT-001")]
    a2 = [_anomaly_dict(2024, "K01", "cusum", rule_id="RULE-IT-001")]
    res = self_check(conn=tmp_conn, anomalies_first=a1, anomalies_second=a2)
    assert res.consistency_jaccard == 1.0
    assert res.consistency_status == STATUS_OK
    assert res.consistency_matched_keys == 1


def test_self_check_consistency_error_overrides_status(tmp_conn) -> None:
    a1 = [_anomaly_dict(2024, "K01", "cusum", rule_id="RULE-IT-001")]
    a2 = [_anomaly_dict(2024, "K02", "ewma", rule_id="RULE-IT-002")]
    res = self_check(conn=tmp_conn, anomalies_first=a1, anomalies_second=a2)
    assert res.consistency_status == STATUS_ERROR
    assert res.status == STATUS_ERROR


def test_self_check_consistency_degraded_propagates(tmp_conn) -> None:
    # 构造 partial overlap → degraded
    a1 = [_anomaly_dict(2024, f"K{i:02d}", "cusum", rule_id="RULE-IT-001") for i in range(5)]
    a2 = list(a1) + [
        _anomaly_dict(2024, "K05", "ewma", rule_id="RULE-IT-002"),
        _anomaly_dict(2024, "K06", "ewma", rule_id="RULE-IT-002"),
        _anomaly_dict(2024, "K07", "ewma", rule_id="RULE-IT-002"),
        _anomaly_dict(2024, "K08", "ewma", rule_id="RULE-IT-002"),
    ]
    res = self_check(conn=tmp_conn, anomalies_first=a1, anomalies_second=a2)
    assert res.consistency_status == STATUS_DEGRADED
    assert res.status == STATUS_DEGRADED


def test_self_check_with_facts_below_meta(tmp_conn) -> None:
    # 只装 1 个 fact，整体仍 → degraded（因为 in_facts << in_meta）
    _insert_indicator_fact(tmp_conn, "K01", 2024, 100.0)
    res = self_check(conn=tmp_conn)
    assert res.status in (STATUS_DEGRADED, STATUS_OK)  # 不一定 error


def test_self_check_custom_recent_years_and_total(tmp_conn) -> None:
    _insert_indicator_fact(tmp_conn, "K01", 2024, 100.0)
    res = self_check(conn=tmp_conn, recent_years=1, total_indicators=10)
    assert res.total_indicators_expected == 10
    assert res.indicator_coverage_pct == 1 / 10


# ---------------------------------------------------------------------------
# 持久化
# ---------------------------------------------------------------------------


def test_write_meta_audit_json_creates_file(tmp_path: Path) -> None:
    res = self_check(conn=None)
    target = write_meta_audit_json(res, out_dir=tmp_path)
    assert target.exists()
    assert target.name == DEFAULT_REPORT_FILENAME
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["status"] in VALID_STATUSES
    assert payload["filename"] == DEFAULT_REPORT_FILENAME
    assert "indicator_rows" in payload
    assert "rule_rows" in payload


def test_write_meta_audit_json_default_dir(tmp_path: Path, monkeypatch) -> None:
    # 把 cwd 切到 tmp_path，再验证默认 reports/ 创建在 cwd
    monkeypatch.chdir(tmp_path)
    res = self_check(conn=None)
    target = write_meta_audit_json(res)
    assert target.exists()
    assert target.parent.name == DEFAULT_REPORT_DIRNAME


def test_write_meta_audit_json_custom_filename(tmp_path: Path) -> None:
    res = self_check(conn=None)
    target = write_meta_audit_json(res, out_dir=tmp_path, filename="custom.json")
    assert target.name == "custom.json"
    assert target.exists()


def test_run_and_write_returns_path(tmp_conn, tmp_path: Path) -> None:
    _insert_indicator_fact(tmp_conn, "K01", 2024, 100.0)
    target = run_and_write(conn=tmp_conn, out_dir=tmp_path)
    assert target.exists()
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["total_indicators_in_facts"] == 1


def test_run_and_write_creates_nested_dir(tmp_path: Path) -> None:
    nested = tmp_path / "deep" / "nested"
    res = self_check(conn=None)
    target = run_and_write(conn=None, out_dir=nested)
    assert target.exists()
    assert nested.exists()


def test_run_and_write_idempotent(tmp_path: Path) -> None:
    run_and_write(conn=None, out_dir=tmp_path)
    # 二次写不抛错
    target = run_and_write(conn=None, out_dir=tmp_path)
    assert target.exists()


# ---------------------------------------------------------------------------
# 端到端
# ---------------------------------------------------------------------------


def test_end_to_end_meta_audit_pipeline(tmp_conn, tmp_path: Path) -> None:
    """完整端到端：种数据 → 写 anomalies → run_and_write → 验证产物。"""
    # 种指标事实
    for code in ["K01", "K02", "K03"]:
        _insert_indicator_fact(tmp_conn, code, 2024, 100.0)
    # 种异常（SPC + 勾稽）
    _insert_anomaly(tmp_conn, 2024, "K01", "reconciliation", 7.0, "RULE-IT-001")
    _insert_anomaly(tmp_conn, 2024, "K02", "cusum", 8.0, "RULE-IT-002")
    _insert_anomaly(tmp_conn, 2023, "K03", "ewma", 5.0, "RULE-IT-003")

    # 拉 anomalies 当 first/second（保持一致）
    from src.timeseries_anomaly import list_anomalies  # noqa: E402

    first = list_anomalies(conn=tmp_conn, order_by="year", descending=True)
    second = list_anomalies(conn=tmp_conn, order_by="year", descending=True)

    target = run_and_write(
        conn=tmp_conn,
        anomalies_first=first,
        anomalies_second=second,
        out_dir=tmp_path,
    )
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["total_indicators_in_facts"] == 3
    assert "K01" not in payload["missing_from_facts"]
    assert "RULE-IT-001" in payload["triggered_rule_ids"]
    assert "RULE-IT-002" in payload["triggered_rule_ids"]
    assert "RULE-IT-003" in payload["triggered_rule_ids"]
    # 两次 anomalies 完全一致 → 一致性完美
    assert payload["consistency_jaccard"] == 1.0
    assert payload["consistency_status"] == STATUS_OK
    assert payload["status"] == STATUS_OK
    # indicator_rows 中至少含 3 条
    assert len(payload["indicator_rows"]) >= 3
    # rule_rows 中至少含 3 条触发
    triggered_rows = [r for r in payload["rule_rows"] if r["triggered_count"] > 0]
    assert len(triggered_rows) >= 3


def test_meta_audit_with_rule_rows_source_yaml_attribution() -> None:
    """rules 行应回填 source_yaml 字段，便于溯源。"""
    out = compute_rule_trigger_stats(
        anomalies=[
            _anomaly_dict(2024, "K01", "reconciliation", rule_id="RULE-IT-001"),
        ],
        recent_years=3,
    )
    r1 = next(r for r in out["rule_rows"] if r.rule_id == "RULE-IT-001")
    assert r1.source_yaml in {"rules.yaml", "rules_intra_table.yaml", "rules_cross_table.yaml"}
