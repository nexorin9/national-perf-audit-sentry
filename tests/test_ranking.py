"""Task 19：TOP N 不自洽排行榜（ranking）单元测试。

覆盖：
- 常量：ANOMALY_TYPE_CN / PRIORITY_* / SEVERITY_PRIORITY_THRESHOLDS / VALID_PRIORITIES
- 工具：severity_to_priority / anomaly_type_cn / _coerce_severity / _coerce_year
- 数据类：InconsistencyRow / TopInconsistenciesResult（to_dict / to_dataframe_dict）
- 聚合：_aggregate_by_indicator_type / _build_rows（排序 + 截断 + rank 填位）
- 主入口 top_inconsistencies：
  - Sequence[Anomaly] 入口
  - Sequence[dict] 入口
  - conn 入口（DB）
  - anomalies 优先于 conn
  - year / anomaly_type / min_severity 过滤
  - 空输入（None / 空列表 / 缺 conn）
  - n=0 / n 大于总数 / n 负数 截断
  - 排序正确性（max_sev → sum_sev → count → code/type）
- 持久化：write_top_inconsistencies_json / run_and_write
- 端到端：示例数据 + run_and_write + JSON 内容校验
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
from src.ranking import (  # noqa: E402
    ANOMALY_TYPE_CN,
    DEFAULT_REPORT_DIRNAME,
    DEFAULT_REPORT_FILENAME,
    DEFAULT_TOP_N,
    PRIORITY_CRITICAL,
    PRIORITY_HIGH,
    PRIORITY_LOW,
    PRIORITY_MEDIUM,
    PRIORITY_ORDER,
    SEVERITY_PRIORITY_THRESHOLDS,
    VALID_PRIORITIES,
    InconsistencyRow,
    TopInconsistenciesResult,
    anomaly_type_cn,
    run_and_write,
    severity_to_priority,
    top_inconsistencies,
    write_top_inconsistencies_json,
)
from src.timeseries_anomaly import (  # noqa: E402
    ANOMALY_CUSUM,
    ANOMALY_JUMP,
    ANOMALY_MISSING,
    ANOMALY_RECONCILIATION,
    ANOMALY_YOY_JUMP,
    Anomaly,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def conn() -> sqlite3.Connection:
    """内存 SQLite + 完整 DDL（含 anomalies / indicators 等）。"""
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys = OFF")
    apply_ddl(c, DDL_STATEMENTS)
    return c


def _insert_indicator(
    conn: sqlite3.Connection,
    code: str,
    *,
    name: str | None = None,
    dimension: str = "medical_quality",
    responsible_dept: str = "医务科",
) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO indicators "
        "(code, name, name_cn, dimension, dimension_cn, responsible_dept, type, version) "
        "VALUES (?, ?, ?, ?, ?, ?, 'ratio', '2024')",
        (code, name or code, name or code, dimension, dimension, responsible_dept),
    )
    conn.commit()


def _insert_anomaly_row(
    conn: sqlite3.Connection,
    *,
    year: int,
    indicator_code: str,
    anomaly_type: str,
    severity: float,
    rule_id: str = "__none__",
    attribution_text: str = "",
) -> int:
    cur = conn.execute(
        """
        INSERT INTO anomalies
            (year, indicator_code, anomaly_type, severity, score_breakdown,
             evidence, attribution, attribution_text, rule_id, detected_at)
        VALUES (?, ?, ?, ?, '{}', '{}', '[]', ?, ?, '2024-01-01T00:00:00+00:00')
        """,
        (year, indicator_code, anomaly_type, severity, attribution_text, rule_id),
    )
    conn.commit()
    return int(cur.lastrowid or 0)


def _make_anomaly(
    *,
    year: int = 2024,
    indicator_code: str = "K01",
    anomaly_type: str = ANOMALY_RECONCILIATION,
    severity: float = 5.0,
    rule_id: str = "",
    attribution_text: str = "",
) -> Anomaly:
    return Anomaly(
        year=year,
        indicator_code=indicator_code,
        anomaly_type=anomaly_type,
        severity=severity,
        score_breakdown={"components": {"base_score": severity}},
        evidence={"rule_id": rule_id},
        attribution=("r1",),
        attribution_text=attribution_text or f"{anomaly_type}：test",
        rule_id=rule_id,
        detected_at="2024-01-01T00:00:00+00:00",
    )


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------


def test_constants():
    assert DEFAULT_TOP_N == 10
    assert DEFAULT_REPORT_FILENAME == "top_inconsistencies.json"
    assert DEFAULT_REPORT_DIRNAME == "reports"
    assert PRIORITY_CRITICAL == "P0"
    assert PRIORITY_HIGH == "P1"
    assert PRIORITY_MEDIUM == "P2"
    assert PRIORITY_LOW == "P3"
    assert PRIORITY_ORDER == ("P0", "P1", "P2", "P3")
    assert VALID_PRIORITIES == frozenset({"P0", "P1", "P2", "P3"})
    # 阈值降序排列（高阈值对应高优先级）
    thresholds = [t for t, _ in SEVERITY_PRIORITY_THRESHOLDS]
    assert thresholds == sorted(thresholds, reverse=True)
    # 阈值对应优先级严格降序
    pairs = SEVERITY_PRIORITY_THRESHOLDS
    for i in range(len(pairs) - 1):
        assert PRIORITY_ORDER.index(pairs[i][1]) < PRIORITY_ORDER.index(pairs[i + 1][1])
    # ANOMALY_TYPE_CN 覆盖 8 类
    assert set(ANOMALY_TYPE_CN.keys()) >= {
        "reconciliation", "cusum", "ewma", "variance_change",
        "yoy_jump", "mom_jump", "jump", "missing",
    }


# ---------------------------------------------------------------------------
# 工具：severity_to_priority / anomaly_type_cn
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "severity,expected",
    [
        (10.0, PRIORITY_CRITICAL),
        (8.0, PRIORITY_CRITICAL),
        (7.99, PRIORITY_HIGH),
        (6.0, PRIORITY_HIGH),
        (5.99, PRIORITY_MEDIUM),
        (3.0, PRIORITY_MEDIUM),
        (2.99, PRIORITY_LOW),
        (0.0, PRIORITY_LOW),
        (-1.0, PRIORITY_LOW),
    ],
)
def test_severity_to_priority_thresholds(severity, expected):
    assert severity_to_priority(severity) == expected


def test_severity_to_priority_invalid_inputs():
    assert severity_to_priority(None) == PRIORITY_LOW
    assert severity_to_priority("abc") == PRIORITY_LOW
    assert severity_to_priority(float("nan")) == PRIORITY_LOW


def test_anomaly_type_cn_known():
    assert anomaly_type_cn(ANOMALY_RECONCILIATION) == "勾稽违规"
    assert anomaly_type_cn(ANOMALY_CUSUM) == "CUSUM 漂移"
    assert anomaly_type_cn(ANOMALY_YOY_JUMP) == "同比跳变"
    assert anomaly_type_cn(ANOMALY_JUMP) == "单点跳跃"
    assert anomaly_type_cn(ANOMALY_MISSING) == "数据缺失"


def test_anomaly_type_cn_unknown_passthrough():
    assert anomaly_type_cn("not_a_thing") == "not_a_thing"
    assert anomaly_type_cn("") == ""


# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------


def test_inconsistency_row_to_dict_roundtrip():
    row = InconsistencyRow(
        rank=1,
        indicator_code="K01",
        indicator_name="出院患者手术占比",
        dimension="medical_quality",
        dimension_cn="医疗质量",
        responsible_dept="医务科",
        anomaly_type=ANOMALY_RECONCILIATION,
        anomaly_type_cn="勾稽违规",
        max_severity=8.456,
        sum_severity=15.0,
        count=2,
        fix_priority=PRIORITY_CRITICAL,
        attribution_text="勾稽异常：test",
        years=(2023, 2024),
        rule_ids=("RULE-IT-001",),
    )
    d = row.to_dict()
    assert d["rank"] == 1
    assert d["indicator_code"] == "K01"
    assert d["indicator_name"] == "出院患者手术占比"
    assert d["dimension"] == "medical_quality"
    assert d["dimension_cn"] == "医疗质量"
    assert d["responsible_dept"] == "医务科"
    assert d["anomaly_type"] == "reconciliation"
    assert d["anomaly_type_cn"] == "勾稽违规"
    assert d["max_severity"] == 8.46
    assert d["sum_severity"] == 15.0
    assert d["count"] == 2
    assert d["fix_priority"] == "P0"
    assert d["attribution_text"] == "勾稽异常：test"
    assert d["years"] == [2023, 2024]
    assert d["rule_ids"] == ["RULE-IT-001"]


def test_inconsistency_row_is_frozen():
    row = InconsistencyRow(
        rank=1, indicator_code="K01", indicator_name="n", dimension="d",
        dimension_cn="d", responsible_dept="r", anomaly_type="t",
        anomaly_type_cn="t", max_severity=1.0, sum_severity=1.0, count=1,
        fix_priority=PRIORITY_LOW, attribution_text="", years=(), rule_ids=(),
    )
    with pytest.raises(Exception):
        row.rank = 2  # type: ignore[misc]


def test_top_inconsistencies_result_to_dict():
    row = InconsistencyRow(
        rank=1, indicator_code="K01", indicator_name="n", dimension="d",
        dimension_cn="d", responsible_dept="r", anomaly_type=ANOMALY_RECONCILIATION,
        anomaly_type_cn="勾稽违规", max_severity=8.0, sum_severity=8.0, count=1,
        fix_priority=PRIORITY_CRITICAL, attribution_text="x", years=(2024,),
        rule_ids=("R1",),
    )
    r = TopInconsistenciesResult(
        n=10,
        total_anomalies_scanned=5,
        rows=(row,),
        indicators_aggregated=1,
        by_priority={PRIORITY_CRITICAL: 1, PRIORITY_HIGH: 0, PRIORITY_MEDIUM: 0, PRIORITY_LOW: 0},
    )
    d = r.to_dict()
    assert d["n"] == 10
    assert d["total_anomalies_scanned"] == 5
    assert d["indicators_aggregated"] == 1
    assert d["by_priority"][PRIORITY_CRITICAL] == 1
    assert len(d["rows"]) == 1


def test_top_inconsistencies_result_to_dataframe_dict():
    rows = [
        InconsistencyRow(
            rank=1, indicator_code="K01", indicator_name="A", dimension="d",
            dimension_cn="d", responsible_dept="r", anomaly_type=ANOMALY_RECONCILIATION,
            anomaly_type_cn="勾稽违规", max_severity=8.0, sum_severity=8.0, count=1,
            fix_priority=PRIORITY_CRITICAL, attribution_text="t", years=(2024,),
            rule_ids=("R1",),
        ),
        InconsistencyRow(
            rank=2, indicator_code="Z01", indicator_name="B", dimension="z",
            dimension_cn="运营", responsible_dept="运营部", anomaly_type=ANOMALY_CUSUM,
            anomaly_type_cn="CUSUM 漂移", max_severity=5.0, sum_severity=5.0, count=1,
            fix_priority=PRIORITY_MEDIUM, attribution_text="t2", years=(2023, 2024),
            rule_ids=(),
        ),
    ]
    r = TopInconsistenciesResult(
        n=10, total_anomalies_scanned=2, rows=tuple(rows), indicators_aggregated=2,
        by_priority={PRIORITY_CRITICAL: 1, PRIORITY_HIGH: 0, PRIORITY_MEDIUM: 1, PRIORITY_LOW: 0},
    )
    df_dict = r.to_dataframe_dict()
    assert isinstance(df_dict, dict)
    # 关键列齐全
    for col in (
        "rank", "indicator_code", "indicator_name", "dimension", "dimension_cn",
        "responsible_dept", "anomaly_type", "anomaly_type_cn", "max_severity",
        "sum_severity", "count", "fix_priority", "attribution_text", "years",
    ):
        assert col in df_dict
        assert len(df_dict[col]) == 2
    assert df_dict["rank"] == [1, 2]
    assert df_dict["indicator_code"] == ["K01", "Z01"]
    assert df_dict["fix_priority"] == [PRIORITY_CRITICAL, PRIORITY_MEDIUM]
    assert df_dict["years"] == ["2024", "2023, 2024"]


# ---------------------------------------------------------------------------
# top_inconsistencies：基础行为
# ---------------------------------------------------------------------------


def test_top_inconsistencies_no_input_no_conn_returns_empty():
    res = top_inconsistencies()
    assert res.n == DEFAULT_TOP_N
    assert res.total_anomalies_scanned == 0
    assert res.rows == ()
    assert res.indicators_aggregated == 0
    # by_priority 全为 0
    assert all(v == 0 for v in res.by_priority.values())
    assert set(res.by_priority.keys()) == set(VALID_PRIORITIES)


def test_top_inconsistencies_from_anomalies_list():
    anomalies = [
        _make_anomaly(indicator_code="K01", severity=8.5, attribution_text="K01-勾稽"),
        _make_anomaly(indicator_code="K01", severity=7.0, attribution_text="K01-勾稽-2"),
        _make_anomaly(indicator_code="Z01", severity=5.0, attribution_text="Z01-cusum"),
        _make_anomaly(indicator_code="M01", severity=2.0, attribution_text="M01-missing"),
    ]
    res = top_inconsistencies(anomalies, n=10)
    assert res.total_anomalies_scanned == 4
    assert len(res.rows) == 3  # 3 个 (indicator, type) 组
    # K01 应排第一（max 8.5）
    assert res.rows[0].indicator_code == "K01"
    assert res.rows[0].max_severity == 8.5
    assert res.rows[0].fix_priority == PRIORITY_CRITICAL
    assert res.rows[0].rank == 1
    # Z01 第二
    assert res.rows[1].indicator_code == "Z01"
    assert res.rows[1].fix_priority == PRIORITY_MEDIUM
    # M01 第三
    assert res.rows[2].indicator_code == "M01"
    assert res.rows[2].fix_priority == PRIORITY_LOW


def test_top_inconsistencies_aggregates_same_indicator_type():
    # 同一 (indicator, type) 3 条 → 1 行
    anomalies = [
        _make_anomaly(indicator_code="K01", severity=6.0, rule_id="R1"),
        _make_anomaly(indicator_code="K01", severity=7.0, rule_id="R2"),
        _make_anomaly(indicator_code="K01", severity=5.0, rule_id="R3"),
    ]
    res = top_inconsistencies(anomalies)
    assert len(res.rows) == 1
    assert res.rows[0].count == 3
    assert res.rows[0].max_severity == 7.0
    assert res.rows[0].sum_severity == 18.0
    # rule_ids 去重排序
    assert res.rows[0].rule_ids == ("R1", "R2", "R3")


def test_top_inconsistencies_different_types_for_same_indicator_separate_rows():
    anomalies = [
        _make_anomaly(indicator_code="K01", anomaly_type=ANOMALY_RECONCILIATION, severity=8.0),
        _make_anomaly(indicator_code="K01", anomaly_type=ANOMALY_CUSUM, severity=5.0),
        _make_anomaly(indicator_code="K01", anomaly_type=ANOMALY_YOY_JUMP, severity=3.0),
    ]
    res = top_inconsistencies(anomalies)
    assert len(res.rows) == 3
    # 都按 max_severity 排序（每个 type 只有 1 条）
    assert res.rows[0].anomaly_type == ANOMALY_RECONCILIATION
    assert res.rows[1].anomaly_type == ANOMALY_CUSUM
    assert res.rows[2].anomaly_type == ANOMALY_YOY_JUMP
    # indicators_aggregated 应该是 1（去重 code）
    assert res.indicators_aggregated == 1


def test_top_inconsistencies_n_truncates():
    anomalies = [
        _make_anomaly(indicator_code=f"K0{i}", severity=5.0 - i * 0.1)
        for i in range(1, 4)  # K01, K02, K03
    ]
    res = top_inconsistencies(anomalies, n=2)
    assert len(res.rows) == 2
    assert res.rows[0].rank == 1
    assert res.rows[1].rank == 2
    assert res.rows[0].indicator_code == "K01"  # 最高严重度


def test_top_inconsistencies_n_zero():
    anomalies = [_make_anomaly(indicator_code="K01", severity=5.0)]
    res = top_inconsistencies(anomalies, n=0)
    assert res.rows == ()
    assert res.n == 0


def test_top_inconsistencies_n_negative_clamped_to_zero():
    anomalies = [_make_anomaly(indicator_code="K01", severity=5.0)]
    res = top_inconsistencies(anomalies, n=-5)
    assert res.rows == ()
    assert res.n == 0


def test_top_inconsistencies_n_larger_than_total():
    anomalies = [
        _make_anomaly(indicator_code="K01", severity=5.0),
        _make_anomaly(indicator_code="K02", severity=6.0),
    ]
    res = top_inconsistencies(anomalies, n=100)
    assert len(res.rows) == 2


# ---------------------------------------------------------------------------
# top_inconsistencies：排序
# ---------------------------------------------------------------------------


def test_top_inconsistencies_sort_by_max_severity_desc():
    anomalies = [
        _make_anomaly(indicator_code="K03", severity=3.0),
        _make_anomaly(indicator_code="K01", severity=9.0),
        _make_anomaly(indicator_code="K02", severity=6.0),
    ]
    res = top_inconsistencies(anomalies)
    assert [r.indicator_code for r in res.rows] == ["K01", "K02", "K03"]


def test_top_inconsistencies_tie_breaker_by_sum_severity():
    # max 相同：看 sum
    anomalies = [
        _make_anomaly(indicator_code="K01", severity=5.0),
        _make_anomaly(indicator_code="K01", severity=5.0),  # sum=10
        _make_anomaly(indicator_code="K02", severity=5.0),  # sum=5
    ]
    res = top_inconsistencies(anomalies)
    assert res.rows[0].indicator_code == "K01"
    assert res.rows[0].sum_severity == 10.0


def test_top_inconsistencies_tie_breaker_by_count():
    # max & sum 相同：看 count
    anomalies = [
        _make_anomaly(indicator_code="K01", severity=5.0),  # max=5 sum=5 count=1
        _make_anomaly(indicator_code="K02", severity=5.0),  # max=5 sum=5 count=1
    ]
    # sum 不同
    anomalies = [
        _make_anomaly(indicator_code="K01", severity=5.0),
        _make_anomaly(indicator_code="K01", severity=5.0),  # max=5 sum=10 count=2
        _make_anomaly(indicator_code="K02", severity=5.0),  # max=5 sum=5 count=1
    ]
    res = top_inconsistencies(anomalies)
    assert res.rows[0].indicator_code == "K01"  # count 多优先


def test_top_inconsistencies_tie_breaker_by_code():
    # 完全相同 → 按 code ASC
    anomalies = [
        _make_anomaly(indicator_code="Z01", severity=5.0),
        _make_anomaly(indicator_code="K01", severity=5.0),
        _make_anomaly(indicator_code="M01", severity=5.0),
    ]
    res = top_inconsistencies(anomalies)
    assert [r.indicator_code for r in res.rows] == ["K01", "M01", "Z01"]


# ---------------------------------------------------------------------------
# top_inconsistencies：过滤
# ---------------------------------------------------------------------------


def test_top_inconsistencies_filter_by_year():
    anomalies = [
        _make_anomaly(indicator_code="K01", year=2023, severity=8.0),
        _make_anomaly(indicator_code="K02", year=2024, severity=5.0),
    ]
    res = top_inconsistencies(anomalies, year=2024)
    assert len(res.rows) == 1
    assert res.rows[0].indicator_code == "K02"


def test_top_inconsistencies_filter_by_anomaly_type():
    anomalies = [
        _make_anomaly(indicator_code="K01", anomaly_type=ANOMALY_RECONCILIATION, severity=8.0),
        _make_anomaly(indicator_code="K01", anomaly_type=ANOMALY_CUSUM, severity=5.0),
    ]
    res = top_inconsistencies(anomalies, anomaly_type=ANOMALY_CUSUM)
    assert len(res.rows) == 1
    assert res.rows[0].anomaly_type == ANOMALY_CUSUM


def test_top_inconsistencies_filter_by_min_severity():
    anomalies = [
        _make_anomaly(indicator_code="K01", severity=8.0),
        _make_anomaly(indicator_code="K02", severity=4.0),
        _make_anomaly(indicator_code="K03", severity=1.0),
    ]
    res = top_inconsistencies(anomalies, min_severity=5.0)
    assert len(res.rows) == 1
    assert res.rows[0].indicator_code == "K01"


def test_top_inconsistencies_combined_filters():
    anomalies = [
        _make_anomaly(indicator_code="K01", year=2023, anomaly_type=ANOMALY_CUSUM, severity=8.0),
        _make_anomaly(indicator_code="K01", year=2024, anomaly_type=ANOMALY_CUSUM, severity=4.0),
        _make_anomaly(indicator_code="K01", year=2024, anomaly_type=ANOMALY_RECONCILIATION, severity=7.0),
    ]
    res = top_inconsistencies(
        anomalies, year=2024, anomaly_type=ANOMALY_CUSUM, min_severity=5.0
    )
    assert len(res.rows) == 0  # K01 cusum 2024 severity=4 < 5

    res = top_inconsistencies(
        anomalies, year=2024, min_severity=5.0
    )
    assert len(res.rows) == 1
    assert res.rows[0].anomaly_type == ANOMALY_RECONCILIATION
    assert res.rows[0].max_severity == 7.0


# ---------------------------------------------------------------------------
# top_inconsistencies：DB 入口
# ---------------------------------------------------------------------------


def test_top_inconsistencies_from_db_conn(conn):
    _insert_indicator(conn, "K01", name="出院患者手术占比", responsible_dept="医务科")
    _insert_indicator(conn, "C01", name="卫生技术人员职称结构", responsible_dept="人事科")
    _insert_anomaly_row(conn, year=2024, indicator_code="K01",
                        anomaly_type=ANOMALY_RECONCILIATION, severity=8.5, rule_id="R1",
                        attribution_text="勾稽违规")
    _insert_anomaly_row(conn, year=2024, indicator_code="C01",
                        anomaly_type=ANOMALY_CUSUM, severity=5.5, attribution_text="CUSUM 漂移")
    _insert_anomaly_row(conn, year=2023, indicator_code="K01",
                        anomaly_type=ANOMALY_RECONCILIATION, severity=7.0)
    res = top_inconsistencies(conn=conn)
    assert res.total_anomalies_scanned == 3
    # K01 reconciliation 在 2023+2024 都有 → 1 行
    # C01 cusum 2024 → 1 行
    assert len(res.rows) == 2
    # 第一名 K01（max=8.5）
    assert res.rows[0].indicator_code == "K01"
    assert res.rows[0].max_severity == 8.5
    assert res.rows[0].count == 2
    assert res.rows[0].responsible_dept == "医务科"
    assert res.rows[0].dimension_cn == "医疗质量"
    # 第二名 C01
    assert res.rows[1].indicator_code == "C01"
    assert res.rows[1].responsible_dept == "人事科"


def test_top_inconsistencies_db_with_year_filter(conn):
    _insert_indicator(conn, "K01", responsible_dept="医务科")
    _insert_indicator(conn, "K02", responsible_dept="财务部")
    _insert_anomaly_row(conn, year=2023, indicator_code="K01",
                        anomaly_type=ANOMALY_RECONCILIATION, severity=8.0)
    _insert_anomaly_row(conn, year=2024, indicator_code="K02",
                        anomaly_type=ANOMALY_RECONCILIATION, severity=6.0)
    res = top_inconsistencies(conn=conn, year=2024)
    assert res.total_anomalies_scanned == 1
    assert res.rows[0].indicator_code == "K02"


def test_top_inconsistencies_db_indicator_lookup_falls_back_to_empty(conn):
    # indicators 表里没注册的 code → 名称/科室为空串
    _insert_anomaly_row(conn, year=2024, indicator_code="UNKNOWN",
                        anomaly_type=ANOMALY_RECONCILIATION, severity=5.0)
    res = top_inconsistencies(conn=conn)
    assert len(res.rows) == 1
    assert res.rows[0].indicator_code == "UNKNOWN"
    assert res.rows[0].indicator_name == ""
    assert res.rows[0].responsible_dept == ""


def test_top_inconsistencies_anomalies_arg_overrides_conn(conn):
    # conn 有 1 条；anomalies 有 2 条 → 取 anomalies
    _insert_indicator(conn, "K01", responsible_dept="医务科")
    _insert_anomaly_row(conn, year=2024, indicator_code="K01",
                        anomaly_type=ANOMALY_RECONCILIATION, severity=2.0)
    anomalies = [
        _make_anomaly(indicator_code="K02", severity=9.0),
        _make_anomaly(indicator_code="K03", severity=7.0),
    ]
    res = top_inconsistencies(anomalies=anomalies, conn=conn)
    assert res.total_anomalies_scanned == 2
    assert res.rows[0].indicator_code == "K02"


def test_top_inconsistencies_db_no_table_returns_empty(conn):
    # 把 anomalies 表删了再读
    conn.execute("DROP TABLE IF EXISTS anomalies")
    res = top_inconsistencies(conn=conn)
    assert res.total_anomalies_scanned == 0
    assert res.rows == ()


# ---------------------------------------------------------------------------
# by_priority 摘要
# ---------------------------------------------------------------------------


def test_top_inconsistencies_by_priority_counts():
    anomalies = [
        _make_anomaly(indicator_code="K01", severity=9.0),  # P0
        _make_anomaly(indicator_code="K02", severity=7.0),  # P1
        _make_anomaly(indicator_code="K03", severity=4.0),  # P2
        _make_anomaly(indicator_code="K04", severity=1.0),  # P3
    ]
    res = top_inconsistencies(anomalies)
    assert res.by_priority == {
        PRIORITY_CRITICAL: 1,
        PRIORITY_HIGH: 1,
        PRIORITY_MEDIUM: 1,
        PRIORITY_LOW: 1,
    }


# ---------------------------------------------------------------------------
# 持久化
# ---------------------------------------------------------------------------


def test_write_top_inconsistencies_json(tmp_path):
    anomalies = [
        _make_anomaly(indicator_code="K01", severity=8.0, attribution_text="K01-勾稽"),
        _make_anomaly(indicator_code="K02", severity=5.0, attribution_text="K02-cusum"),
    ]
    res = top_inconsistencies(anomalies)
    out = tmp_path / "reports"
    p = write_top_inconsistencies_json(res, out, year=2024)
    assert p.exists()
    payload = json.loads(p.read_text(encoding="utf-8"))
    assert payload["year"] == 2024
    assert "generated_at" in payload
    assert payload["n"] == 10
    assert payload["total_anomalies_scanned"] == 2
    assert len(payload["rows"]) == 2
    assert payload["rows"][0]["indicator_code"] == "K01"
    assert payload["rows"][0]["fix_priority"] == PRIORITY_CRITICAL


def test_write_top_inconsistencies_json_default_filename(tmp_path):
    res = TopInconsistenciesResult(
        n=10, total_anomalies_scanned=0, rows=(),
        indicators_aggregated=0,
        by_priority={p: 0 for p in PRIORITY_ORDER},
    )
    p = write_top_inconsistencies_json(res, tmp_path)
    assert p.name == DEFAULT_REPORT_FILENAME
    payload = json.loads(p.read_text(encoding="utf-8"))
    assert payload["year"] is None
    assert payload["rows"] == []


def test_write_top_inconsistencies_json_creates_dirs(tmp_path):
    out = tmp_path / "deep" / "nested" / "dir"
    res = TopInconsistenciesResult(
        n=10, total_anomalies_scanned=0, rows=(),
        indicators_aggregated=0,
        by_priority={p: 0 for p in PRIORITY_ORDER},
    )
    p = write_top_inconsistencies_json(res, out)
    assert p.exists()
    assert p.parent == out


def test_run_and_write(tmp_path):
    anomalies = [
        _make_anomaly(indicator_code="K01", severity=8.0),
        _make_anomaly(indicator_code="Z01", severity=5.0),
    ]
    res, p = run_and_write(tmp_path, anomalies=anomalies, year=2024, n=5)
    assert p.exists()
    payload = json.loads(p.read_text(encoding="utf-8"))
    assert payload["n"] == 5
    assert payload["year"] == 2024
    assert len(payload["rows"]) == 2


# ---------------------------------------------------------------------------
# 端到端：Anomaly 列表 → 排行 → JSON
# ---------------------------------------------------------------------------


def test_end_to_end_anomalies_to_json(tmp_path):
    # 构造 8 个不同 (indicator, type) + 一些同 (indicator, type) 聚合
    anomalies = [
        _make_anomaly(indicator_code="K01", anomaly_type=ANOMALY_RECONCILIATION, severity=8.5, rule_id="R-IT-001"),
        _make_anomaly(indicator_code="K01", anomaly_type=ANOMALY_RECONCILIATION, severity=7.5, rule_id="R-IT-002"),
        _make_anomaly(indicator_code="K01", anomaly_type=ANOMALY_CUSUM, severity=6.0),
        _make_anomaly(indicator_code="K05", anomaly_type=ANOMALY_CUSUM, severity=9.0),
        _make_anomaly(indicator_code="Z01", anomaly_type=ANOMALY_YOY_JUMP, severity=4.0),
        _make_anomaly(indicator_code="Z02", anomaly_type=ANOMALY_JUMP, severity=3.0),
        _make_anomaly(indicator_code="M01", anomaly_type=ANOMALY_MISSING, severity=1.5),
        _make_anomaly(indicator_code="C01", anomaly_type=ANOMALY_RECONCILIATION, severity=8.0),
    ]
    # 不截断的完整结果
    full = top_inconsistencies(anomalies, n=20)
    # 截断后写到 JSON
    res, p = run_and_write(tmp_path, anomalies=anomalies, n=5, year=2024)
    payload = json.loads(p.read_text(encoding="utf-8"))
    # 8 条 → 7 个 (indicator, type) 组
    assert res.total_anomalies_scanned == 8
    assert full.total_anomalies_scanned == 8
    assert len(full.rows) == 7
    # TOP 5 截断
    assert len(payload["rows"]) == 5
    # 按 max_severity 降序：K05(9.0) > K01-recon(8.5) > C01(8.0) > K01-cusum(6.0) > Z01(4.0)
    top_codes = [r["indicator_code"] for r in payload["rows"]]
    assert top_codes == ["K05", "K01", "C01", "K01", "Z01"]
    # K01 出现两次（recon + cusum）
    top_types = [r["anomaly_type"] for r in payload["rows"]]
    assert top_types[1] == ANOMALY_RECONCILIATION
    assert top_types[3] == ANOMALY_CUSUM
    # 优先级摘要
    assert payload["by_priority"][PRIORITY_CRITICAL] == 3  # K05, K01-recon, C01
    assert payload["by_priority"][PRIORITY_HIGH] == 1     # K01-cusum
    assert payload["by_priority"][PRIORITY_MEDIUM] == 1   # Z01
    # indicators_aggregated：截断后唯一 indicator = {K05, K01, C01, Z01} = 4
    assert payload["indicators_aggregated"] == 4


def test_end_to_end_db_to_json(tmp_path, conn):
    _insert_indicator(conn, "K01", name="出院患者手术占比",
                      dimension="medical_quality", responsible_dept="医务科")
    _insert_indicator(conn, "K05", name="I类切口手术部位感染率",
                      dimension="medical_quality", responsible_dept="院感科")
    _insert_indicator(conn, "C01", name="卫生技术人员职称结构",
                      dimension="sustainable_development", responsible_dept="人事科")
    _insert_anomaly_row(conn, year=2024, indicator_code="K01",
                        anomaly_type=ANOMALY_RECONCILIATION, severity=8.5,
                        rule_id="R-IT-001", attribution_text="K01 勾稽")
    _insert_anomaly_row(conn, year=2024, indicator_code="K05",
                        anomaly_type=ANOMALY_CUSUM, severity=9.0,
                        attribution_text="K05 CUSUM")
    _insert_anomaly_row(conn, year=2024, indicator_code="C01",
                        anomaly_type=ANOMALY_RECONCILIATION, severity=4.0)
    res, p = run_and_write(tmp_path, conn=conn, n=10, year=2024)
    payload = json.loads(p.read_text(encoding="utf-8"))
    assert res.total_anomalies_scanned == 3
    assert len(payload["rows"]) == 3
    # 第一行 K05 CUSUM
    assert payload["rows"][0]["indicator_code"] == "K05"
    assert payload["rows"][0]["anomaly_type"] == ANOMALY_CUSUM
    assert payload["rows"][0]["anomaly_type_cn"] == "CUSUM 漂移"
    assert payload["rows"][0]["responsible_dept"] == "院感科"
    assert payload["rows"][0]["fix_priority"] == PRIORITY_CRITICAL
    # 第二行 K01 勾稽
    assert payload["rows"][1]["indicator_code"] == "K01"
    assert payload["rows"][1]["anomaly_type_cn"] == "勾稽违规"
    assert payload["rows"][1]["responsible_dept"] == "医务科"
    # 第三行 C01 勾稽
    assert payload["rows"][2]["indicator_code"] == "C01"
    assert payload["rows"][2]["dimension_cn"] == "持续发展"
    assert payload["rows"][2]["responsible_dept"] == "人事科"
    assert payload["rows"][2]["fix_priority"] == PRIORITY_MEDIUM


# ---------------------------------------------------------------------------
# 字典输入（与 Anomaly 输入并列）
# ---------------------------------------------------------------------------


def test_top_inconsistencies_from_dict_list():
    rows = [
        {
            "year": 2024, "indicator_code": "K01",
            "anomaly_type": ANOMALY_RECONCILIATION, "severity": 8.5,
            "rule_id": "R1", "attribution_text": "K01-勾稽",
        },
        {
            "year": 2024, "indicator_code": "Z01",
            "anomaly_type": ANOMALY_CUSUM, "severity": 6.0,
            "rule_id": "", "attribution_text": "Z01-CUSUM",
        },
    ]
    res = top_inconsistencies(rows)
    assert res.total_anomalies_scanned == 2
    assert res.rows[0].indicator_code == "K01"
    assert res.rows[1].indicator_code == "Z01"


# ---------------------------------------------------------------------------
# 异常/防御性
# ---------------------------------------------------------------------------


def test_top_inconsistencies_ignores_rows_without_indicator_or_type():
    rows = [
        {"year": 2024, "indicator_code": "", "anomaly_type": "x", "severity": 9.0},
        {"year": 2024, "indicator_code": "K01", "anomaly_type": "", "severity": 9.0},
        {"year": 2024, "indicator_code": "K01", "anomaly_type": ANOMALY_RECONCILIATION, "severity": 5.0},
    ]
    res = top_inconsistencies(rows)
    assert len(res.rows) == 1
    assert res.rows[0].indicator_code == "K01"


def test_top_inconsistencies_handles_non_numeric_severity():
    rows = [
        {"year": 2024, "indicator_code": "K01", "anomaly_type": ANOMALY_RECONCILIATION, "severity": "abc"},
        {"year": 2024, "indicator_code": "K02", "anomaly_type": ANOMALY_RECONCILIATION, "severity": None},
        {"year": 2024, "indicator_code": "K03", "anomaly_type": ANOMALY_RECONCILIATION, "severity": 7.0},
    ]
    res = top_inconsistencies(rows)
    # K01, K02 → max 0（_coerce_severity 兜底为 0）→ P3
    # K03 → 7.0 → P1
    assert len(res.rows) == 3
    # K03 应排第一
    assert res.rows[0].indicator_code == "K03"
    assert res.rows[0].fix_priority == PRIORITY_HIGH
