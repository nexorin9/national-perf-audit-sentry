"""Task 10：同表勾稽规则（reconciler + rules_intra_table.yaml）单元测试。

覆盖：
- YAML 加载：路径解析 / 默认 / 不存在 / 缓存 / 字段完整性
- RuleEngine：构造 / 过滤 / 评估
- 数据装配 build_data_for_year：四类 source_type / sum 合并 / 异常值兜底
- run_intra_table：无 conn / 无 year / 无 rules / 无指标 / 全合规 / 部分违规
- run_intra_table_year：摘要 / 严重度分布 / 空结果
- run_intra_table_indicator：跨年 / 自动枚举
- summarize_violations：按指标 / 严重度 / 源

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
    DEFAULT_INTRA_TABLE_RULES_FILENAME,
    HOSPITAL_SOURCE_TYPES,
    IntraTableRunResult,
    build_data_for_year,
    get_intra_table_engine,
    intra_table_rules_path,
    list_intra_table_source_types,
    load_intra_table_rules,
    run_intra_table,
    run_intra_table_indicator,
    run_intra_table_year,
    summarize_violations,
)
from src.rule_engine import (  # noqa: E402
    RULE_INTRA_TABLE,
    SEVERITY_ERROR,
    SEVERITY_INFO,
    SEVERITY_WARN,
    Rule,
    RuleEngine,
)


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def conn() -> sqlite3.Connection:
    """内存 SQLite + 完整 hospital_src_facts DDL。

    注：本测试不依赖 indicators 表的 FK（hospital_src_facts.indicator_code → indicators.code）。
    测试数据是自洽的，禁用 FK 可简化 seed；如需启用 FK，把 ``PRAGMA foreign_keys = OFF``
    删掉并相应调整 _insert 助手。
    """
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys = OFF")
    apply_ddl(c, DDL_STATEMENTS)
    return c


def _insert(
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
    """种入「全合规」的同表数据（出院人次大，手术死亡小，等等）。"""
    # emr：discharge > death, surgery > surgery_death, etc.
    _insert(conn, year, "emr", "discharge_count", 10000.0, indicator_code="K01")
    _insert(conn, year, "emr", "death_count", 100.0, indicator_code="K06")
    _insert(conn, year, "emr", "surgery_count", 4000.0, indicator_code="K01")
    _insert(conn, year, "emr", "surgery_death_count", 5.0, indicator_code="K04")
    _insert(conn, year, "emr", "surgery_grade3_count", 1500.0)
    _insert(conn, year, "emr", "surgery_grade4_count", 800.0)
    _insert(conn, year, "emr", "minimally_invasive_count", 1200.0, indicator_code="K02")
    _insert(conn, year, "emr", "type1_surgery_count", 2000.0, indicator_code="K05")
    _insert(conn, year, "emr", "type1_infection_count", 12.0, indicator_code="K05")
    _insert(conn, year, "emr", "critical_admission_count", 800.0)
    _insert(conn, year, "emr", "pathway_entry_count", 3000.0, indicator_code="K11")
    _insert(conn, year, "emr", "pathway_complete_count", 2700.0, indicator_code="K12")
    _insert(conn, year, "emr", "readmission_30d_count", 200.0, indicator_code="K13")
    # his：占用床日 < 开放床日
    _insert(conn, year, "his", "inpatient_bed_days", 90000.0, indicator_code="Z02")
    _insert(conn, year, "his", "open_bed_days", 110000.0)
    # finance：医疗收入 > 门诊+住院（分项）；人员 < 总成本
    _insert(conn, year, "finance", "medical_revenue", 50000.0, indicator_code="Z09", unit="万元")
    _insert(conn, year, "finance", "outpatient_revenue", 18000.0)
    _insert(conn, year, "finance", "inpatient_revenue", 32000.0)
    _insert(conn, year, "finance", "total_revenue", 55000.0)
    _insert(conn, year, "finance", "drug_revenue", 15000.0)
    _insert(conn, year, "finance", "service_revenue", 8000.0)
    _insert(conn, year, "finance", "personnel_cost", 12000.0, indicator_code="Z11")
    _insert(conn, year, "finance", "total_cost", 30000.0)
    # medical
    _insert(conn, year, "medical", "rescue_count", 1500.0, indicator_code="K09")
    _insert(conn, year, "medical", "rescue_success_count", 1450.0, indicator_code="K09")
    _insert(conn, year, "medical", "complaint_count", 5.0)
    _insert(conn, year, "medical", "antibiotic_ddds", 8000.0)
    _insert(conn, year, "medical", "antibiotic_user_count", 2500.0)
    _insert(conn, year, "medical", "essential_drug_user_count", 1500.0)


def _seed_dirty_year(conn: sqlite3.Connection, year: int = 2024) -> None:
    """种入「多类同表违规」的数据。"""
    # emr：死亡 > 出院（违规）；手术死亡 > 手术（违规）；I类感染 > I类手术（违规）；
    # 30天再入院 > 出院（违规）
    _insert(conn, year, "emr", "discharge_count", 100.0, indicator_code="K01")
    _insert(conn, year, "emr", "death_count", 200.0, indicator_code="K06")  # 违规：death > discharge
    _insert(conn, year, "emr", "surgery_count", 50.0, indicator_code="K01")
    _insert(conn, year, "emr", "surgery_death_count", 60.0, indicator_code="K04")  # 违规
    _insert(conn, year, "emr", "type1_surgery_count", 80.0, indicator_code="K05")
    _insert(conn, year, "emr", "type1_infection_count", 100.0, indicator_code="K05")  # 违规
    _insert(conn, year, "emr", "surgery_grade4_count", 60.0)  # 违规
    _insert(conn, year, "emr", "surgery_grade3_count", 40.0)
    _insert(conn, year, "emr", "minimally_invasive_count", 80.0, indicator_code="K02")  # 违规
    _insert(conn, year, "emr", "pathway_entry_count", 100.0, indicator_code="K11")
    _insert(conn, year, "emr", "pathway_complete_count", 120.0, indicator_code="K12")  # 违规
    _insert(conn, year, "emr", "critical_admission_count", 50.0)
    _insert(conn, year, "emr", "readmission_30d_count", 150.0, indicator_code="K13")  # 违规
    # his：占用床日 > 开放床日（违规）
    _insert(conn, year, "his", "inpatient_bed_days", 120000.0, indicator_code="Z02")
    _insert(conn, year, "his", "open_bed_days", 100000.0)  # 违规
    # finance：人员 > 总成本（违规）
    _insert(conn, year, "finance", "personnel_cost", 5000.0, indicator_code="Z11")
    _insert(conn, year, "finance", "total_cost", 3000.0)  # 违规
    _insert(conn, year, "finance", "medical_revenue", 1000.0, indicator_code="Z09")
    _insert(conn, year, "finance", "inpatient_revenue", 2000.0)  # 违规（> medical）
    _insert(conn, year, "finance", "total_revenue", 500.0)  # 违规（< medical）
    _insert(conn, year, "finance", "outpatient_revenue", 100.0)  # OK（< medical）
    _insert(conn, year, "finance", "drug_revenue", 2000.0)  # 违规（> medical）
    # medical
    _insert(conn, year, "medical", "rescue_count", 100.0, indicator_code="K09")
    _insert(conn, year, "medical", "rescue_success_count", 150.0, indicator_code="K09")  # 违规
    _insert(conn, year, "medical", "complaint_count", 50.0)  # 违规（> 100 * 10%）
    _insert(conn, year, "medical", "antibiotic_ddds", 5000.0)
    _insert(conn, year, "medical", "antibiotic_user_count", 100.0)
    _insert(conn, year, "medical", "essential_drug_user_count", 200.0)  # 违规（> antibiotic_user_count）


# ---------------------------------------------------------------------------
# 路径与加载
# ---------------------------------------------------------------------------


class TestIntraTableRulesPath:
    def test_default_path(self) -> None:
        p = intra_table_rules_path()
        assert p.name == DEFAULT_INTRA_TABLE_RULES_FILENAME
        assert p.parent.name == "meta"

    def test_default_path_is_absolute(self) -> None:
        p = intra_table_rules_path()
        assert p.is_absolute()

    def test_explicit_meta_dir(self, tmp_path) -> None:
        p = intra_table_rules_path(tmp_path)
        assert p == tmp_path / DEFAULT_INTRA_TABLE_RULES_FILENAME

    def test_filename_constant(self) -> None:
        assert DEFAULT_INTRA_TABLE_RULES_FILENAME == "rules_intra_table.yaml"


class TestLoadIntraTableRules:
    def test_default_path_loads_real_yaml(self) -> None:
        rules = load_intra_table_rules()
        assert isinstance(rules, list)
        assert all(isinstance(r, Rule) for r in rules)
        # 任务要求 ≥ 10 条
        assert len(rules) >= 10

    def test_all_rules_are_intra_table(self) -> None:
        rules = load_intra_table_rules()
        assert all(r.rule_type == RULE_INTRA_TABLE for r in rules)

    def test_rule_ids_unique(self) -> None:
        rules = load_intra_table_rules()
        ids = [r.id for r in rules]
        assert len(set(ids)) == len(ids)
        for r in rules:
            assert r.id.startswith("RULE-IT-")

    def test_severities_valid(self) -> None:
        rules = load_intra_table_rules()
        for r in rules:
            assert r.severity in {"info", "warn", "error", "critical"}

    def test_operators_valid(self) -> None:
        rules = load_intra_table_rules()
        valid_ops = {"==", "!=", "<", "<=", ">", ">="}
        for r in rules:
            assert r.operator in valid_ops

    def test_left_right_source_match(self) -> None:
        """同表规则 left_source == right_source。"""
        rules = load_intra_table_rules()
        for r in rules:
            assert r.left_source == r.right_source, r.id

    def test_each_rule_has_target_or_none(self) -> None:
        rules = load_intra_table_rules()
        # 部分规则 target_indicator 为空，部分有；只要不是空字符串或带奇怪字符即可
        for r in rules:
            assert isinstance(r.target_indicator, str)

    def test_lru_cache_returns_same_tuple(self) -> None:
        from src.reconciler import _load_intra_rules_cached  # type: ignore

        a = _load_intra_rules_cached(str(intra_table_rules_path()))
        b = _load_intra_rules_cached(str(intra_table_rules_path()))
        assert a == b

    def test_missing_file_returns_empty(self, tmp_path) -> None:
        rules = load_intra_table_rules(tmp_path)
        assert rules == []

    def test_engine_has_same_count_as_load(self) -> None:
        rules = load_intra_table_rules()
        engine = get_intra_table_engine()
        assert len(engine) == len(rules)


# ---------------------------------------------------------------------------
# 数据装配
# ---------------------------------------------------------------------------


class TestBuildDataForYear:
    def test_empty_db_returns_empty(self, conn) -> None:
        data = build_data_for_year(conn, 2024)
        assert data == {}

    def test_builds_emr_bucket(self, conn) -> None:
        _insert(conn, 2024, "emr", "discharge_count", 1234.0)
        data = build_data_for_year(conn, 2024, source_types=("emr",))
        assert "emr" in data
        assert data["emr"]["discharge_count"] == 1234.0

    def test_filter_by_year(self, conn) -> None:
        _insert(conn, 2023, "emr", "discharge_count", 100.0)
        _insert(conn, 2024, "emr", "discharge_count", 200.0)
        data = build_data_for_year(conn, 2024, source_types=("emr",))
        assert data["emr"]["discharge_count"] == 200.0

    def test_filter_by_source_type(self, conn) -> None:
        _insert(conn, 2024, "emr", "discharge_count", 100.0)
        _insert(conn, 2024, "his", "discharge_count", 999.0)
        data = build_data_for_year(conn, 2024, source_types=("emr",))
        assert "his" not in data
        assert data["emr"]["discharge_count"] == 100.0

    def test_default_source_types_includes_all_four(self, conn) -> None:
        for st in ("emr", "his", "finance", "medical"):
            _insert(conn, 2024, st, "x", 1.0)
        data = build_data_for_year(conn, 2024)
        assert set(data.keys()) == {"emr", "his", "finance", "medical"}

    def test_none_values_are_skipped(self, conn) -> None:
        conn.execute(
            "INSERT INTO hospital_src_facts (year, source_type, metric_key, value) "
            "VALUES (?, ?, ?, NULL)",
            (2024, "emr", "discharge_count"),
        )
        conn.commit()
        data = build_data_for_year(conn, 2024, source_types=("emr",))
        assert data == {}

    def test_invalid_values_skipped(self, conn) -> None:
        # 直接塞非数值（理论上不应，但兜底）
        conn.execute(
            "INSERT INTO hospital_src_facts (year, source_type, metric_key, value) "
            "VALUES (?, ?, ?, ?)",
            (2024, "emr", "discharge_count", "not-a-number"),
        )
        conn.commit()
        data = build_data_for_year(conn, 2024, source_types=("emr",))
        assert data == {}

    def test_duplicate_metric_last_value_wins(self, conn) -> None:
        """UNIQUE(year, source_type, metric_key) 约束下，第二次插入会替换。

        注：build_data_for_year 的 sum 合并是面向未来多批次聚合的防御性写法；
        当前 DDL 的 UNIQUE + INSERT OR REPLACE 会让「最后写」的值生效。
        """
        _insert(conn, 2024, "emr", "discharge_count", 100.0)
        _insert(conn, 2024, "emr", "discharge_count", 50.0)
        data = build_data_for_year(conn, 2024, source_types=("emr",))
        # UNIQUE 约束 → INSERT OR REPLACE → 最后写覆盖之前
        assert data["emr"]["discharge_count"] == 50.0

    def test_none_conn_raises(self) -> None:
        with pytest.raises(ValueError):
            build_data_for_year(None, 2024)  # type: ignore[arg-type]

    def test_empty_source_types_returns_empty(self, conn) -> None:
        _insert(conn, 2024, "emr", "discharge_count", 100.0)
        data = build_data_for_year(conn, 2024, source_types=())
        assert data == {}


# ---------------------------------------------------------------------------
# run_intra_table
# ---------------------------------------------------------------------------


class TestRunIntraTable:
    def test_none_conn_returns_empty(self) -> None:
        assert run_intra_table(None, year=2024) == []  # type: ignore[arg-type]

    def test_none_year_returns_empty(self, conn) -> None:
        assert run_intra_table(conn, year=None) == []

    def test_clean_year_no_violations(self, conn) -> None:
        _seed_clean_year(conn, 2024)
        violations = run_intra_table(conn, year=2024)
        assert violations == []

    def test_dirty_year_produces_violations(self, conn) -> None:
        _seed_dirty_year(conn, 2024)
        violations = run_intra_table(conn, year=2024)
        assert len(violations) >= 10  # 至少 10 条违规

    def test_filter_by_indicator(self, conn) -> None:
        _seed_dirty_year(conn, 2024)
        violations = run_intra_table(conn, indicator="K09", year=2024)
        assert all(v.target_indicator == "K09" for v in violations)
        assert len(violations) >= 1  # 至少 medical 抢救成功违规

    def test_indicator_with_no_matching_rules(self, conn) -> None:
        _seed_dirty_year(conn, 2024)
        violations = run_intra_table(conn, indicator="Z99", year=2024)
        assert violations == []

    def test_violations_carry_year(self, conn) -> None:
        _seed_dirty_year(conn, 2024)
        violations = run_intra_table(conn, year=2024)
        for v in violations:
            assert v.year == 2024

    def test_violations_carry_severity(self, conn) -> None:
        _seed_dirty_year(conn, 2024)
        violations = run_intra_table(conn, year=2024)
        sev_set = {v.severity for v in violations}
        # 至少有 error 和 warn（人员 > 总成本是 error，complaint 是 info）
        assert "error" in sev_set or "warn" in sev_set

    def test_no_db_data_no_violations(self, conn) -> None:
        # 没有数据 = 全部缺数 = 不报违规（按规则引擎约定）
        violations = run_intra_table(conn, year=2024)
        assert violations == []

    def test_only_partially_available_data(self, conn) -> None:
        # 只种 emr：his/finance/medical 缺数
        _insert(conn, 2024, "emr", "discharge_count", 100.0)
        _insert(conn, 2024, "emr", "death_count", 200.0)  # emr 违规
        violations = run_intra_table(conn, year=2024)
        # 只应有 emr 规则违规，his/finance/medical 缺数不报
        emr_violations = [v for v in violations if v.rule_id.startswith("RULE-IT-")]
        for v in emr_violations:
            ev = dict(v.evidence) if v.evidence else {}
            left = ev.get("left") or {}
            assert left.get("source") == "emr"


# ---------------------------------------------------------------------------
# run_intra_table_year
# ---------------------------------------------------------------------------


class TestRunIntraTableYear:
    def test_returns_structured_result(self, conn) -> None:
        _seed_clean_year(conn, 2024)
        result = run_intra_table_year(conn, 2024)
        assert isinstance(result, IntraTableRunResult)
        assert result.year == 2024
        assert result.violation_count == 0
        assert result.applied_rules >= 10

    def test_year_with_violations(self, conn) -> None:
        _seed_dirty_year(conn, 2024)
        result = run_intra_table_year(conn, 2024)
        assert result.violation_count >= 10
        assert result.violation_count == len(result.violations)
        # by_severity 应当 sum == violation_count
        assert sum(result.by_severity.values()) == result.violation_count

    def test_none_conn_returns_empty_result(self) -> None:
        result = run_intra_table_year(None, 2024)  # type: ignore[arg-type]
        assert result.violation_count == 0
        assert result.applied_rules == 0
        assert result.violations == ()

    def test_to_dict_roundtrip(self, conn) -> None:
        _seed_dirty_year(conn, 2024)
        result = run_intra_table_year(conn, 2024)
        d = result.to_dict()
        assert d["year"] == 2024
        assert "by_severity" in d
        assert isinstance(d["violations"], list)
        assert len(d["violations"]) == result.violation_count


# ---------------------------------------------------------------------------
# run_intra_table_indicator
# ---------------------------------------------------------------------------


class TestRunIntraTableIndicator:
    def test_across_years(self, conn) -> None:
        _seed_clean_year(conn, 2023)
        _seed_dirty_year(conn, 2024)
        result = run_intra_table_indicator(conn, "K06", years=[2023, 2024])
        assert set(result.keys()) == {2023, 2024}
        # 2023 全合规；2024 有违规
        assert result[2023] == []
        assert len(result[2024]) >= 1

    def test_empty_indicator_returns_empty(self, conn) -> None:
        _seed_clean_year(conn, 2024)
        result = run_intra_table_indicator(conn, "")
        assert result == {}

    def test_none_conn_returns_empty(self) -> None:
        result = run_intra_table_indicator(None, "K06")  # type: ignore[arg-type]
        assert result == {}

    def test_auto_enumerate_years(self, conn) -> None:
        _seed_clean_year(conn, 2022)
        _seed_dirty_year(conn, 2024)
        result = run_intra_table_indicator(conn, "K06")
        # 应当自动枚举出含 K06 的年度
        assert 2022 in result
        assert 2024 in result

    def test_indicator_not_in_any_year_returns_empty(self, conn) -> None:
        _seed_clean_year(conn, 2024)
        # 自动枚举时若该 indicator 在 DB 中不存在，结果为 {}
        result = run_intra_table_indicator(conn, "Z99_NOT_EXIST")
        # 自动枚举拿不到 year → 空
        assert result == {}


# ---------------------------------------------------------------------------
# summarize_violations
# ---------------------------------------------------------------------------


class TestSummarizeViolations:
    def test_empty(self) -> None:
        s = summarize_violations([])
        assert s["total"] == 0
        assert s["by_indicator"] == {}
        assert s["by_severity"] == {"info": 0, "warn": 0, "error": 0, "critical": 0}

    def test_aggregates_by_indicator(self, conn) -> None:
        _seed_dirty_year(conn, 2024)
        violations = run_intra_table(conn, year=2024)
        s = summarize_violations(violations)
        assert s["total"] == len(violations)
        # 至少有 1 个 indicator 被记录
        non_empty = {k: v for k, v in s["by_indicator"].items() if v > 0}
        assert len(non_empty) >= 1

    def test_aggregates_by_severity(self, conn) -> None:
        _seed_dirty_year(conn, 2024)
        violations = run_intra_table(conn, year=2024)
        s = summarize_violations(violations)
        assert sum(s["by_severity"].values()) == len(violations)

    def test_aggregates_by_source(self, conn) -> None:
        _seed_dirty_year(conn, 2024)
        violations = run_intra_table(conn, year=2024)
        s = summarize_violations(violations)
        # 至少 emr 应有违规
        assert s["by_source"].get("emr", 0) >= 1


# ---------------------------------------------------------------------------
# list_intra_table_source_types
# ---------------------------------------------------------------------------


class TestListSourceTypes:
    def test_returns_tuple(self) -> None:
        sts = list_intra_table_source_types()
        assert isinstance(sts, tuple)
        assert sts == HOSPITAL_SOURCE_TYPES
        assert "emr" in sts
        assert "his" in sts
        assert "finance" in sts
        assert "medical" in sts


# ---------------------------------------------------------------------------
# engine / RuleEngine 集成（确认 RuleEngine 与 reconciler 无缝对接）
# ---------------------------------------------------------------------------


class TestEngineIntegration:
    def test_engine_runs_real_yaml(self) -> None:
        engine = get_intra_table_engine()
        assert isinstance(engine, RuleEngine)
        assert len(engine) >= 10

    def test_engine_filter_by_intra_table(self) -> None:
        engine = get_intra_table_engine()
        intra = engine.filter_rules(rule_type=RULE_INTRA_TABLE, enabled_only=True)
        assert len(intra) == len(engine)

    def test_engine_filter_by_indicator(self) -> None:
        engine = get_intra_table_engine()
        k06 = engine.filter_rules(target_indicator="K06", enabled_only=True)
        for r in k06:
            assert r.target_indicator == "K06"

    def test_engine_evaluate_clean_data(self) -> None:
        engine = get_intra_table_engine()
        data = {"emr": {"discharge_count": 1000, "death_count": 10}}
        # 找到 death_count 相关的规则：RULE-IT-001
        rule = next(r for r in engine if r.id == "RULE-IT-001")
        violations = engine.evaluate(rule, data, year=2024)
        assert violations == []

    def test_engine_evaluate_dirty_data(self) -> None:
        engine = get_intra_table_engine()
        data = {"emr": {"discharge_count": 100, "death_count": 200}}
        rule = next(r for r in engine if r.id == "RULE-IT-001")
        violations = engine.evaluate(rule, data, year=2024)
        assert len(violations) == 1
        assert violations[0].rule_id == "RULE-IT-001"


# ---------------------------------------------------------------------------
# 端到端：完整链路
# ---------------------------------------------------------------------------


class TestEndToEnd:
    def test_clean_year_full_audit_no_violation(self, conn) -> None:
        _seed_clean_year(conn, 2024)
        result = run_intra_table_year(conn, 2024)
        assert result.violation_count == 0

    def test_dirty_year_full_audit_with_violations(self, conn) -> None:
        _seed_dirty_year(conn, 2024)
        result = run_intra_table_year(conn, 2024)
        # 至少要有 error / warn 级别的违规
        assert result.by_severity.get("error", 0) >= 1
        assert result.violation_count >= 10

    def test_multi_year_audit(self, conn) -> None:
        _seed_clean_year(conn, 2022)
        _seed_clean_year(conn, 2023)
        _seed_dirty_year(conn, 2024)
        all_violations = []
        for y in (2022, 2023, 2024):
            r = run_intra_table_year(conn, y)
            all_violations.extend(r.violations)
        assert len(all_violations) >= 10
        # 2022/2023 不应有违规
        v22 = run_intra_table_year(conn, 2022)
        v23 = run_intra_table_year(conn, 2023)
        assert v22.violation_count == 0
        assert v23.violation_count == 0