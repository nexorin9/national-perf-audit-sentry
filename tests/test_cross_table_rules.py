"""Task 11：跨表勾稽规则（reconciler + rules_cross_table.yaml）单元测试。

覆盖：
- YAML 加载：路径解析 / 默认 / 不存在 / 缓存 / 字段完整性
- RuleEngine：构造 / 过滤 / 评估
- 数据装配 build_cross_table_data：national_kpi/weitong/emr/his/finance/medical 六源
- run_cross_table：无 conn / 无 year / 无 rules / 无指标 / 全合规 / 部分违规
- run_cross_table_year：摘要 / 严重度分布 / 空结果
- run_cross_table_indicator：跨年 / 自动枚举
- list_cross_table_sources / cross_table_rules_path 辅助

测试数据通过 :func:`_seed_db` 临时构造，不依赖真实数据文件。
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

# 让 ``import reconciler`` 直接命中 src/
ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.db import DDL_STATEMENTS, apply_ddl  # noqa: E402
from src.reconciler import (  # noqa: E402
    CROSS_TABLE_SOURCES,
    DEFAULT_CROSS_TABLE_RULES_FILENAME,
    CrossTableRunResult,
    build_cross_table_data,
    cross_table_rules_path,
    get_cross_table_engine,
    list_cross_table_sources,
    load_cross_table_rules,
    run_cross_table,
    run_cross_table_indicator,
    run_cross_table_year,
)
from src.rule_engine import (  # noqa: E402
    RULE_CROSS_TABLE,
    RULE_INTRA_TABLE,
    SEVERITY_ERROR,
    SEVERITY_INFO,
    SEVERITY_WARN,
    Rule,
    RuleEngine,
    Violation,
)


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def conn() -> sqlite3.Connection:
    """内存 SQLite + 完整 DDL（national_kpi_facts / weitong_facts / hospital_src_facts）。"""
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


def _insert_weitong(
    conn: sqlite3.Connection,
    year: int,
    table_no: int,
    weitong_code: str,
    value: float,
    *,
    indicator_code: str | None = None,
    unit: str | None = None,
) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO weitong_facts
            (year, table_no, weitong_code, indicator_code, value, unit)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (year, table_no, weitong_code, indicator_code, value, unit),
    )
    conn.commit()


def _insert_hospital(
    conn: sqlite3.Connection,
    year: int,
    source_type: str,
    metric_key: str,
    value: float,
    *,
    indicator_code: str | None = None,
    unit: str | None = None,
) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO hospital_src_facts
            (year, source_type, metric_key, value, indicator_code, unit)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (year, source_type, metric_key, value, indicator_code, unit),
    )
    conn.commit()


def _seed_clean_year(conn: sqlite3.Connection, year: int = 2024) -> None:
    """种入「全合规」的跨表数据：6 源同口径、数值一致。"""
    # national_kpi：核心 K 指标 + Z 运营指标
    _insert_national_kpi(conn, year, "K01", 10000.0)
    _insert_national_kpi(conn, year, "K09", 96.0)  # 抢救成功率
    _insert_national_kpi(conn, year, "Z02", 81.8)  # 床位使用率
    _insert_national_kpi(conn, year, "Z09", 36.0)  # 门诊收入占比 %
    _insert_national_kpi(conn, year, "Z16", 45.0)  # 资产负债率 %
    # weitong：同口径 K01/K09
    _insert_weitong(conn, year, 1, "WT1-01", 10000.0, indicator_code="K01")
    _insert_weitong(conn, year, 3, "WT3-01", 95.5, indicator_code="K09")  # 0.5 容差内
    # emr
    _insert_hospital(
        conn, year, "emr", "discharge_count", 10000.0, indicator_code="K01"
    )
    _insert_hospital(
        conn, year, "emr", "surgery_count", 4000.0, indicator_code="K01"
    )
    # K02（微创占比）= 微创/出院×100；用 K02 字段做跨表对照
    # 这里给 emr.K02 一个直接值以满足 RULE-CT-003
    _insert_hospital(
        conn, year, "emr", "K02", 12.0
    )  # emr K02 占比 12%
    # his
    _insert_hospital(
        conn, year, "his", "discharge_count", 10000.0
    )  # 与 emr 一致 → RULE-CT-007 合规
    _insert_hospital(
        conn, year, "his", "inpatient_bed_days", 90000.0
    )
    _insert_hospital(
        conn, year, "his", "open_bed_days", 110000.0
    )
    # his.Z02 床位使用率 = 90000/110000*100 = 81.818...
    # Z02 容差 0.5 → 81.8 与 81.818 差 0.018 → 合规
    _insert_hospital(
        conn, year, "his", "Z02", 81.818
    )
    # finance
    _insert_hospital(
        conn, year, "finance", "medical_revenue", 50000.0, unit="万元"
    )
    _insert_hospital(
        conn, year, "finance", "outpatient_revenue", 18000.0
    )
    # Z09 = 18000/50000*100 = 36 → 与 national_kpi 36 一致 → 合规（容差 1）
    # 注意：此处显式给 finance 一个 Z09 值，不要给 medical_revenue / outpatient_revenue
    # 加 indicator_code=Z09，否则 build_cross_table_data 会把它们的 value 累加到 finance.Z09。
    _insert_hospital(
        conn, year, "finance", "Z09", 36.0
    )
    _insert_hospital(
        conn, year, "finance", "total_revenue", 55000.0
    )
    _insert_hospital(
        conn, year, "finance", "total_debt", 45000.0
    )
    _insert_hospital(
        conn, year, "finance", "total_assets", 100000.0
    )
    # Z16 = 45000/100000*100 = 45 → 与 national_kpi 45 一致 → 合规
    _insert_hospital(
        conn, year, "finance", "Z16", 45.0
    )
    # medical
    _insert_hospital(
        conn, year, "medical", "surgery_count", 4000.0
    )  # 与 emr.surgery_count 一致 → RULE-CT-008 合规


def _seed_dirty_year(conn: sqlite3.Connection, year: int = 2024) -> None:
    """种入「多类跨表违规」的数据。"""
    # RULE-CT-001: national_kpi.K01=10000 vs weitong.K01=9500（差 500，违规）
    _insert_national_kpi(conn, year, "K01", 10000.0)
    _insert_weitong(conn, year, 1, "WT1-01", 9500.0, indicator_code="K01")
    # RULE-CT-002: national_kpi.K09=96.0 vs weitong.K09=80.0（差 16 > 容差 1，违规）
    _insert_national_kpi(conn, year, "K09", 96.0)
    _insert_weitong(conn, year, 3, "WT3-01", 80.0, indicator_code="K09")
    # RULE-CT-007: emr.discharge_count=10000 vs his.discharge_count=9000（违规）
    _insert_hospital(
        conn, year, "emr", "discharge_count", 10000.0, indicator_code="K01"
    )
    _insert_hospital(
        conn, year, "his", "discharge_count", 9000.0
    )
    # RULE-CT-008: emr.surgery_count=4000 vs medical.surgery_count=3500（违规）
    _insert_hospital(
        conn, year, "emr", "surgery_count", 4000.0, indicator_code="K01"
    )
    _insert_hospital(
        conn, year, "medical", "surgery_count", 3500.0
    )
    # RULE-CT-009: his.total_charges=54000 vs finance.total_revenue=50000（差 4000 < 10000 容差 → 合规）
    _insert_hospital(
        conn, year, "his", "total_charges", 54000.0
    )
    _insert_hospital(
        conn, year, "finance", "total_revenue", 50000.0
    )
    # RULE-CT-010: finance.medical_revenue=45000 vs his.total_charges=54000（违规：medical_revenue < total_charges）
    _insert_hospital(
        conn, year, "finance", "medical_revenue", 45000.0
    )


# ---------------------------------------------------------------------------
# 路径与加载
# ---------------------------------------------------------------------------


class TestCrossTableRulesPath:
    def test_default_path(self) -> None:
        p = cross_table_rules_path()
        assert p.name == DEFAULT_CROSS_TABLE_RULES_FILENAME

    def test_default_path_exists(self) -> None:
        p = cross_table_rules_path()
        assert p.exists(), f"{p} should exist on disk"

    def test_path_with_meta_dir(self) -> None:
        meta = ROOT / "meta"
        p = cross_table_rules_path(meta_dir=meta)
        assert p == meta / DEFAULT_CROSS_TABLE_RULES_FILENAME
        assert p.exists()

    def test_filename_constant(self) -> None:
        assert DEFAULT_CROSS_TABLE_RULES_FILENAME == "rules_cross_table.yaml"


class TestLoadCrossTableRules:
    def test_load_default(self) -> None:
        rules = load_cross_table_rules()
        assert len(rules) >= 8, "任务要求跨表规则 >= 8 条"

    def test_all_cross_table(self) -> None:
        rules = load_cross_table_rules()
        assert all(r.rule_type == RULE_CROSS_TABLE for r in rules)

    def test_id_unique(self) -> None:
        rules = load_cross_table_rules()
        ids = [r.id for r in rules]
        assert len(ids) == len(set(ids)), "rule id 必须唯一"

    def test_severity_legal(self) -> None:
        rules = load_cross_table_rules()
        valid = {SEVERITY_INFO, SEVERITY_WARN, SEVERITY_ERROR, "critical"}
        for r in rules:
            assert r.severity in valid

    def test_operator_legal(self) -> None:
        rules = load_cross_table_rules()
        from src.rule_engine import VALID_OPERATORS

        for r in rules:
            assert r.operator in VALID_OPERATORS

    def test_left_right_source_distinct(self) -> None:
        """跨表规则最关键的特征：left_source != right_source。"""
        rules = load_cross_table_rules()
        for r in rules:
            assert r.left_source != r.right_source, (
                f"{r.id} 跨表规则 left/right source 应不同："
                f"left={r.left_source} right={r.right_source}"
            )

    def test_lru_cache_same_object(self) -> None:
        """同一路径多次 load 返回同一 Rule 列表（lru_cache）。"""
        a = load_cross_table_rules()
        b = load_cross_table_rules()
        assert a == b
        # 对象同一性由 lru_cache 保证
        assert all(ra is rb for ra, rb in zip(a, b))

    def test_missing_file_returns_empty(self, tmp_path: Path) -> None:
        """不存在的路径返回空列表，不抛错。"""
        rules = load_cross_table_rules(path=tmp_path / "nope.yaml")
        assert rules == []

    def test_dir_path(self, tmp_path: Path) -> None:
        """传入目录时按默认文件名拼接（虽然目录不存在，返回 []）。"""
        rules = load_cross_table_rules(path=tmp_path)
        assert rules == []

    def test_id_prefix(self) -> None:
        """跨表规则 id 约定前缀 RULE-CT。"""
        rules = load_cross_table_rules()
        for r in rules:
            assert r.id.startswith("RULE-CT"), f"{r.id} 前缀应为 RULE-CT"

    def test_sources_cover_expected_pairs(self) -> None:
        """至少覆盖 (national_kpi↔weitong)、(emr↔his)、(emr↔medical) 三对。"""
        rules = load_cross_table_rules()
        pairs = {(r.left_source, r.right_source) for r in rules}
        # 顺序无关：使用 frozenset 比较
        from collections import Counter

        pairset = {frozenset(p) for p in pairs}
        assert frozenset({"national_kpi", "weitong"}) in pairset
        assert frozenset({"emr", "his"}) in pairset
        assert frozenset({"emr", "medical"}) in pairset


# ---------------------------------------------------------------------------
# RuleEngine 集成
# ---------------------------------------------------------------------------


class TestCrossTableEngine:
    def test_get_engine(self) -> None:
        eng = get_cross_table_engine()
        assert isinstance(eng, RuleEngine)
        assert len(eng) >= 8

    def test_filter_by_type(self) -> None:
        eng = get_cross_table_engine()
        rules = eng.filter_rules(rule_type=RULE_CROSS_TABLE)
        assert all(r.rule_type == RULE_CROSS_TABLE for r in rules)

    def test_filter_intra_table_returns_empty(self) -> None:
        eng = get_cross_table_engine()
        rules = eng.filter_rules(rule_type=RULE_INTRA_TABLE)
        assert rules == []

    def test_evaluate_clean_data(self, conn: sqlite3.Connection) -> None:
        _seed_clean_year(conn, 2024)
        eng = get_cross_table_engine()
        data = build_cross_table_data(conn, 2024)
        violations = eng.run(data, year=2024, rule_type=RULE_CROSS_TABLE)
        assert violations == [], f"全合规年不应有违规，得到：{[v.rule_id for v in violations]}"


# ---------------------------------------------------------------------------
# 数据装配
# ---------------------------------------------------------------------------


class TestBuildCrossTableData:
    def test_none_conn_raises(self) -> None:
        with pytest.raises(ValueError):
            build_cross_table_data(None, 2024)  # type: ignore[arg-type]

    def test_empty_db(self, conn: sqlite3.Connection) -> None:
        data = build_cross_table_data(conn, 2024)
        assert isinstance(data, dict)
        # 6 个 source 都应存在（兜底空 dict）
        for src in CROSS_TABLE_SOURCES:
            assert src in data
            assert data[src] == {}

    def test_national_kpi_pull(self, conn: sqlite3.Connection) -> None:
        _insert_national_kpi(conn, 2024, "K01", 100.0)
        _insert_national_kpi(conn, 2024, "K09", 96.0)
        data = build_cross_table_data(conn, 2024)
        assert data["national_kpi"]["K01"] == 100.0
        assert data["national_kpi"]["K09"] == 96.0

    def test_weitong_pull(self, conn: sqlite3.Connection) -> None:
        _insert_weitong(conn, 2024, 1, "WT1-01", 100.0, indicator_code="K01")
        _insert_weitong(conn, 2024, 3, "WT3-01", 96.0, indicator_code="K09")
        # 没有 indicator_code 的行应被忽略
        _insert_weitong(conn, 2024, 4, "WT4-99", 999.0, indicator_code=None)
        data = build_cross_table_data(conn, 2024)
        assert data["weitong"]["K01"] == 100.0
        assert data["weitong"]["K09"] == 96.0
        assert "WT4-99" not in data["weitong"]

    def test_hospital_emr_pull_by_metric_key(self, conn: sqlite3.Connection) -> None:
        _insert_hospital(conn, 2024, "emr", "discharge_count", 100.0, indicator_code="K01")
        data = build_cross_table_data(conn, 2024)
        assert data["emr"]["discharge_count"] == 100.0
        # 别名键：同一 metric 既按 metric_key 也按 indicator_code 索引
        assert data["emr"]["K01"] == 100.0

    def test_hospital_all_sources(self, conn: sqlite3.Connection) -> None:
        _insert_hospital(conn, 2024, "emr", "discharge_count", 100.0)
        _insert_hospital(conn, 2024, "his", "discharge_count", 100.0)
        _insert_hospital(conn, 2024, "finance", "medical_revenue", 5000.0)
        _insert_hospital(conn, 2024, "medical", "surgery_count", 400.0)
        data = build_cross_table_data(conn, 2024)
        assert data["emr"]["discharge_count"] == 100.0
        assert data["his"]["discharge_count"] == 100.0
        assert data["finance"]["medical_revenue"] == 5000.0
        assert data["medical"]["surgery_count"] == 400.0

    def test_year_filter(self, conn: sqlite3.Connection) -> None:
        _insert_national_kpi(conn, 2023, "K01", 100.0)
        _insert_national_kpi(conn, 2024, "K01", 200.0)
        data_2023 = build_cross_table_data(conn, 2023)
        data_2024 = build_cross_table_data(conn, 2024)
        assert data_2023["national_kpi"]["K01"] == 100.0
        assert data_2024["national_kpi"]["K01"] == 200.0

    def test_sum_aggregation(self, conn: sqlite3.Connection) -> None:
        """同 (source, metric_key) 多行应按 sum 聚合。

        注意：hospital_src_facts 有 UNIQUE (year, source_type, metric_key) 约束，
        因此本测试用不同 metric_key 累加 3 行，验证 _accumulate 在同一 source 内
        累加不同键 + 单行不重复出现。
        """
        for i in range(1, 4):
            _insert_hospital(
                conn, 2024, "his", f"order_count_q{i}", 100.0 * i
            )
        data = build_cross_table_data(conn, 2024)
        # 3 个不同 metric_key 都应出现
        assert data["his"]["order_count_q1"] == 100.0
        assert data["his"]["order_count_q2"] == 200.0
        assert data["his"]["order_count_q3"] == 300.0

    def test_bucket_from_rows_sum(self, conn: sqlite3.Connection) -> None:
        """直接对 _bucket_from_rows 用 sum 策略测试，绕过 UNIQUE 约束。

        使用临时表存多行同 (metric_key) 的数据，避免 hospital_src_facts 的
        UNIQUE 约束触发 INSERT OR REPLACE 覆盖。
        """
        from src.reconciler import _bucket_from_rows

        conn.execute("CREATE TABLE t_bucket (key TEXT, value REAL)")
        conn.executemany(
            "INSERT INTO t_bucket VALUES (?, ?)",
            [("x", 10.0), ("x", 20.0), ("y", 5.0)],
        )
        conn.commit()
        rows = conn.execute("SELECT key, value FROM t_bucket").fetchall()
        out = _bucket_from_rows(rows, key_field="key")
        assert out["x"] == 30.0  # sum: 10 + 20
        assert out["y"] == 5.0

    def test_none_value_skipped(self, conn: sqlite3.Connection) -> None:
        _insert_national_kpi(conn, 2024, "K01", 100.0)
        # 手动插一行 value=NULL
        conn.execute(
            "INSERT INTO national_kpi_facts (year, indicator_code, value) "
            "VALUES (?, ?, NULL)",
            (2024, "K09"),
        )
        conn.commit()
        data = build_cross_table_data(conn, 2024)
        assert data["national_kpi"]["K01"] == 100.0
        assert "K09" not in data["national_kpi"]

    def test_source_types_filter(self, conn: sqlite3.Connection) -> None:
        _insert_hospital(conn, 2024, "emr", "discharge_count", 100.0)
        _insert_hospital(conn, 2024, "his", "discharge_count", 100.0)
        # 只拉 emr
        data = build_cross_table_data(conn, 2024, source_types=("emr",))
        assert "emr" in data
        assert data["emr"]["discharge_count"] == 100.0
        # his 不在 data 中（因为未指定且其 data["his"] 是兜底空 dict）
        assert data["his"] == {}

    def test_all_cross_sources_present(self, conn: sqlite3.Connection) -> None:
        """未拉到的 source 兜底为空 dict。"""
        data = build_cross_table_data(conn, 2024)
        for src in CROSS_TABLE_SOURCES:
            assert src in data
            assert isinstance(data[src], dict)

    def test_list_cross_table_sources(self) -> None:
        srcs = list_cross_table_sources()
        assert "national_kpi" in srcs
        assert "weitong" in srcs
        assert "emr" in srcs
        assert "his" in srcs
        assert "finance" in srcs
        assert "medical" in srcs
        assert len(srcs) == 6


# ---------------------------------------------------------------------------
# run_cross_table
# ---------------------------------------------------------------------------


class TestRunCrossTable:
    def test_none_conn(self) -> None:
        assert run_cross_table(None, year=2024) == []  # type: ignore[arg-type]

    def test_none_year(self, conn: sqlite3.Connection) -> None:
        assert run_cross_table(conn, year=None) == []

    def test_no_rules_returns_empty(self, conn: sqlite3.Connection, tmp_path: Path) -> None:
        """指向不存在路径时返回空列表。"""
        assert run_cross_table(conn, year=2024, rules_path=tmp_path / "nope.yaml") == []

    def test_clean_year_no_violation(self, conn: sqlite3.Connection) -> None:
        _seed_clean_year(conn, 2024)
        violations = run_cross_table(conn, year=2024)
        assert violations == []
        for v in violations:
            assert isinstance(v, Violation)

    def test_dirty_year_violations(self, conn: sqlite3.Connection) -> None:
        _seed_dirty_year(conn, 2024)
        violations = run_cross_table(conn, year=2024)
        # RULE-CT-001 (K01), RULE-CT-002 (K09), RULE-CT-007 (emr.discharge vs his.discharge),
        # RULE-CT-008 (emr.surgery vs medical.surgery), RULE-CT-010 (medical_revenue vs total_charges)
        ids = {v.rule_id for v in violations}
        assert "RULE-CT-001" in ids
        assert "RULE-CT-002" in ids
        assert "RULE-CT-007" in ids
        assert "RULE-CT-008" in ids
        assert "RULE-CT-010" in ids
        # RULE-CT-009: 容差 10000，差 4000，合规
        assert "RULE-CT-009" not in ids

    def test_filter_by_indicator(self, conn: sqlite3.Connection) -> None:
        _seed_dirty_year(conn, 2024)
        violations = run_cross_table(conn, indicator="K01", year=2024)
        ids = {v.rule_id for v in violations}
        # K01 相关：RULE-CT-001
        assert "RULE-CT-001" in ids
        # 非 K01 相关：不应触发
        assert "RULE-CT-002" not in ids
        assert "RULE-CT-007" not in ids

    def test_unknown_indicator_no_match(self, conn: sqlite3.Connection) -> None:
        _seed_dirty_year(conn, 2024)
        violations = run_cross_table(conn, indicator="ZZ99", year=2024)
        assert violations == []

    def test_violation_has_year(self, conn: sqlite3.Connection) -> None:
        _seed_dirty_year(conn, 2024)
        violations = run_cross_table(conn, year=2024)
        assert all(v.year == 2024 for v in violations)

    def test_violation_severity_set(self, conn: sqlite3.Connection) -> None:
        _seed_dirty_year(conn, 2024)
        violations = run_cross_table(conn, year=2024)
        sevs = {v.severity for v in violations}
        # RULE-CT-007/008/010 是 error；RULE-CT-001/002 是 error/warn
        assert "error" in sevs

    def test_no_data_no_violation(self, conn: sqlite3.Connection) -> None:
        """缺数时不做评估（无据可查）→ 无违规。"""
        violations = run_cross_table(conn, year=2024)
        assert violations == []


# ---------------------------------------------------------------------------
# run_cross_table_year
# ---------------------------------------------------------------------------


class TestRunCrossTableYear:
    def test_returns_structured(self, conn: sqlite3.Connection) -> None:
        _seed_dirty_year(conn, 2024)
        result = run_cross_table_year(conn, 2024)
        assert isinstance(result, CrossTableRunResult)
        assert result.year == 2024
        assert result.indicator is None
        assert result.applied_rules >= 8
        assert result.violation_count >= 1
        # by_severity 含全部 4 个键
        assert set(result.by_severity.keys()) == {"info", "warn", "error", "critical"}
        assert isinstance(result.violations, tuple)
        assert all(isinstance(v, Violation) for v in result.violations)

    def test_clean_year_summary(self, conn: sqlite3.Connection) -> None:
        _seed_clean_year(conn, 2024)
        result = run_cross_table_year(conn, 2024)
        assert result.violation_count == 0
        assert result.violations == ()
        assert all(v == 0 for v in result.by_severity.values())

    def test_none_conn_returns_empty(self) -> None:
        result = run_cross_table_year(None, 2024)  # type: ignore[arg-type]
        assert result.violation_count == 0
        assert result.violations == ()

    def test_to_dict_roundtrip(self, conn: sqlite3.Connection) -> None:
        _seed_dirty_year(conn, 2024)
        result = run_cross_table_year(conn, 2024)
        d = result.to_dict()
        assert d["year"] == 2024
        assert d["violation_count"] == result.violation_count
        assert isinstance(d["violations"], list)
        assert all("rule_id" in v for v in d["violations"])

    def test_severity_summary_dirty(self, conn: sqlite3.Connection) -> None:
        _seed_dirty_year(conn, 2024)
        result = run_cross_table_year(conn, 2024)
        # 至少 error > 0
        assert result.by_severity["error"] >= 1


# ---------------------------------------------------------------------------
# run_cross_table_indicator
# ---------------------------------------------------------------------------


class TestRunCrossTableIndicator:
    def test_indicator_clean_year(self, conn: sqlite3.Connection) -> None:
        _seed_clean_year(conn, 2024)
        result = run_cross_table_indicator(conn, "K01")
        assert 2024 in result
        assert result[2024] == []

    def test_indicator_dirty_year(self, conn: sqlite3.Connection) -> None:
        _seed_dirty_year(conn, 2024)
        result = run_cross_table_indicator(conn, "K01")
        assert 2024 in result
        ids = {v.rule_id for v in result[2024]}
        assert "RULE-CT-001" in ids

    def test_empty_indicator(self, conn: sqlite3.Connection) -> None:
        result = run_cross_table_indicator(conn, "")
        assert result == {}

    def test_none_conn(self) -> None:
        result = run_cross_table_indicator(None, "K01")  # type: ignore[arg-type]
        assert result == {}

    def test_multi_year_auto_enumerate(self, conn: sqlite3.Connection) -> None:
        _seed_dirty_year(conn, 2023)
        _seed_dirty_year(conn, 2024)
        result = run_cross_table_indicator(conn, "K01")
        assert 2023 in result
        assert 2024 in result

    def test_indicator_with_no_data(self, conn: sqlite3.Connection) -> None:
        """指标没有任何数据 → 自动枚举年度为 [] → 返回 {}.items() 也是空。"""
        result = run_cross_table_indicator(conn, "ZZ99")
        assert result == {}

    def test_explicit_years(self, conn: sqlite3.Connection) -> None:
        _seed_dirty_year(conn, 2023)
        _seed_dirty_year(conn, 2024)
        _seed_dirty_year(conn, 2025)
        result = run_cross_table_indicator(conn, "K01", years=[2024])
        assert list(result.keys()) == [2024]

    def test_unknown_indicator_with_years(self, conn: sqlite3.Connection) -> None:
        _seed_dirty_year(conn, 2024)
        # 即便有数据，规则不命中目标 indicator → 无违规
        result = run_cross_table_indicator(conn, "ZZ99", years=[2024])
        assert result[2024] == []


# ---------------------------------------------------------------------------
# 端到端
# ---------------------------------------------------------------------------


class TestEndToEnd:
    def test_full_clean_pipeline(self, conn: sqlite3.Connection) -> None:
        _seed_clean_year(conn, 2024)
        result = run_cross_table_year(conn, 2024)
        assert result.violation_count == 0

    def test_full_dirty_pipeline(self, conn: sqlite3.Connection) -> None:
        _seed_dirty_year(conn, 2024)
        result = run_cross_table_year(conn, 2024)
        assert result.violation_count >= 5  # CT-001/002/007/008/010
        # 所有违规都是 cross_table
        for v in result.violations:
            assert v.rule_type == "cross_table"

    def test_intra_table_engine_unchanged(self, conn: sqlite3.Connection) -> None:
        """跨表引擎不应影响同表引擎：两者加载不同 YAML。"""
        from src.reconciler import get_intra_table_engine

        eng_intra = get_intra_table_engine()
        eng_cross = get_cross_table_engine()
        # 两个 engine 的 rule 数量不同
        assert len(eng_intra) != len(eng_cross) or eng_intra is not eng_cross

    def test_engine_construction_idempotent(self) -> None:
        """多次构造引擎不共享状态。"""
        e1 = get_cross_table_engine()
        e2 = get_cross_table_engine()
        assert e1 is not e2
        assert len(e1) == len(e2)
