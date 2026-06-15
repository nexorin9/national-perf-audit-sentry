"""同表 / 跨表 勾稽规则执行器（reconciler）。

任务 10 落地：

- 从 ``meta/rules_intra_table.yaml`` 加载同表勾稽规则；
- 通过 ``RuleEngine``（rule_engine.RuleEngine）对同一年份、同 source_type 内的字段做
  字段级一致性检查（同表 = intra_table）；
- 提供 ``run_intra_table(conn, indicator=None, year=None, ...)`` 等便捷接口
  返回 :class:`~rule_engine.Violation` 列表；
- ``build_data_for_year(conn, year)`` 把院内源（emr/his/finance/medical）聚合为
  ``{source_type: {field: value}}`` 字典供引擎消费；
- 缺数 / DB 未连接 / 无规则等场景均做防御性兜底，不抛错阻塞流程。

任务 11 落地：

- 从 ``meta/rules_cross_table.yaml`` 加载跨表勾稽规则；
- ``build_cross_table_data(conn, year)`` 同时拉取 national_kpi_facts / weitong_facts /
  hospital_src_facts（emr/his/finance/medical）四类源，按 ``{source: {field: value}}``
  形式组装数据；
- 提供 ``run_cross_table(conn, indicator=None, year=None, ...)`` /
  ``run_cross_table_year`` / ``run_cross_table_indicator`` 接口返回违规列表。
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

from .rule_engine import (
    RULE_CROSS_TABLE,
    RULE_INTRA_TABLE,
    Rule,
    RuleEngine,
    Violation,
    load_rules,
)


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

# 任务 10 默认从 meta/rules_intra_table.yaml 加载
DEFAULT_INTRA_TABLE_RULES_FILENAME = "rules_intra_table.yaml"

# 任务 11 默认从 meta/rules_cross_table.yaml 加载
DEFAULT_CROSS_TABLE_RULES_FILENAME = "rules_cross_table.yaml"

# 院内 4 类 source_type
HOSPITAL_SOURCE_TYPES: tuple[str, ...] = ("emr", "his", "finance", "medical")

# 跨表规则涉及的全部 source（含国考/卫统/院内 4 类）
CROSS_TABLE_SOURCES: tuple[str, ...] = (
    "national_kpi",
    "weitong",
    "emr",
    "his",
    "finance",
    "medical",
)


# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IntraTableRunResult:
    """一次 ``run_intra_table`` 调用的结构化结果（便于 CLI / 报告消费）。"""

    indicator: str | None
    year: int | None
    applied_rules: int
    violation_count: int
    by_severity: dict[str, int]
    violations: tuple[Violation, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "indicator": self.indicator,
            "year": self.year,
            "applied_rules": self.applied_rules,
            "violation_count": self.violation_count,
            "by_severity": dict(self.by_severity),
            "violations": [v.to_dict() for v in self.violations],
        }


@dataclass(frozen=True)
class CrossTableRunResult:
    """一次 ``run_cross_table`` 调用的结构化结果（便于 CLI / 报告消费）。"""

    indicator: str | None
    year: int | None
    applied_rules: int
    violation_count: int
    by_severity: dict[str, int]
    violations: tuple[Violation, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "indicator": self.indicator,
            "year": self.year,
            "applied_rules": self.applied_rules,
            "violation_count": self.violation_count,
            "by_severity": dict(self.by_severity),
            "violations": [v.to_dict() for v in self.violations],
        }


# ---------------------------------------------------------------------------
# 路径与加载
# ---------------------------------------------------------------------------


def intra_table_rules_path(meta_dir: str | Path | None = None) -> Path:
    """返回 ``meta/rules_intra_table.yaml`` 的绝对路径。

    - ``meta_dir`` 缺省：使用 ``src/reconciler.py`` 的上两级目录的 ``meta/`` 子目录。
    """
    if meta_dir is None:
        meta_dir = Path(__file__).resolve().parent.parent / "meta"
    return Path(meta_dir) / DEFAULT_INTRA_TABLE_RULES_FILENAME


@lru_cache(maxsize=4)
def _load_intra_rules_cached(path_str: str) -> tuple[Rule, ...]:
    """从 YAML 加载并缓存同表规则。"""
    return tuple(load_rules(path_str))


def load_intra_table_rules(
    path: str | Path | None = None,
) -> list[Rule]:
    """加载同表勾稽规则列表。

    - ``path`` 缺省或为目录：按 ``intra_table_rules_path`` 拼接文件名后加载；
    - ``path`` 为 yaml 文件绝对路径：直接加载该文件。
    - 文件不存在时返回 ``[]``，不抛错，便于 CLI 在未配置规则时仍能跑。
    """
    if path is None:
        p: Path = intra_table_rules_path()
    else:
        p = Path(path)
        # 如果传入的是目录（meta_dir），则按默认文件名拼接
        if p.is_dir():
            p = p / DEFAULT_INTRA_TABLE_RULES_FILENAME
    if not p.exists():
        return []
    return list(_load_intra_rules_cached(str(p)))


def get_intra_table_engine(
    path: str | Path | None = None,
) -> RuleEngine:
    """获取仅含同表规则的 RuleEngine。"""
    return RuleEngine(load_intra_table_rules(path))


# ---------------------------------------------------------------------------
# 数据装配：从 DB 拉数 -> engine.data 形式
# ---------------------------------------------------------------------------


def build_data_for_year(
    conn: sqlite3.Connection,
    year: int,
    source_types: Sequence[str] | None = None,
) -> dict[str, dict[str, float]]:
    """按年度从 ``hospital_src_facts`` 拉取数据，组装成 ``{source_type: {field: value}}``。

    - ``source_types`` 缺省：拉取 emr/his/finance/medical 四类。
    - 若同一 (source_type, metric_key) 出现多条（理论上不应，但允许按 sum 合并
      以兼容按月/按季度聚合后再写入的场景），按 sum 聚合。
    - 返回 None / 缺数会被 :func:`rule_engine._lookup` 视作「缺数」，不会
      产生违规。
    """
    if conn is None:
        raise ValueError("conn 不能为 None")
    if source_types is None:
        types: tuple[str, ...] = HOSPITAL_SOURCE_TYPES
    else:
        types = tuple(source_types)
        if not types:
            # 显式传入空列表 = 不要任何 source
            return {}
    placeholders = ",".join("?" for _ in types)
    sql = (
        "SELECT source_type, metric_key, value FROM hospital_src_facts "
        "WHERE year=? AND source_type IN (" + placeholders + ")"
    )
    rows = conn.execute(sql, (int(year), *types)).fetchall()
    out: dict[str, dict[str, float]] = {}
    for row in rows:
        src = str(row["source_type"])
        key = str(row["metric_key"])
        raw = row["value"]
        if raw is None:
            continue
        try:
            v = float(raw)
        except (TypeError, ValueError):
            continue
        out.setdefault(src, {})[key] = out.get(src, {}).get(key, 0.0) + v
    return out


def build_data_for_year_multi_source(
    conn: sqlite3.Connection,
    year: int,
    source_types: Sequence[str] | None = None,
) -> dict[str, dict[str, float]]:
    """同 :func:`build_data_for_year`，但兼容一个 source_type 多次出现的情况。

    当前实现与 :func:`build_data_for_year` 等价；保留此接口以便未来扩展
    多 DB schema（如同年同 metric 同时来自同 source_type 的不同表）时复用。
    """
    return build_data_for_year(conn, year, source_types=source_types)


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def run_intra_table(
    conn: sqlite3.Connection,
    indicator: str | None = None,
    year: int | None = None,
    *,
    rules_path: str | Path | None = None,
    source_types: Sequence[str] | None = None,
) -> list[Violation]:
    """对 ``(indicator, year)`` 跑同表勾稽规则，返回违规列表。

    - ``indicator`` 为空：跑所有同表规则；
    - ``indicator`` 指定：仅跑 ``target_indicator == indicator`` 的同表规则；
    - ``year`` 为空：返回空列表（无年度无法拉数）；
    - 缺数据 / DB 未连接 / 无规则 → 返回 ``[]``，不抛错。
    """
    if conn is None or year is None:
        return []
    rules = load_intra_table_rules(rules_path)
    if not rules:
        return []
    engine = RuleEngine(rules)
    data = build_data_for_year(conn, year, source_types=source_types)
    return engine.run(
        data,
        year=year,
        rule_type=RULE_INTRA_TABLE,
        target_indicator=indicator,
    )


def run_intra_table_year(
    conn: sqlite3.Connection,
    year: int,
    *,
    rules_path: str | Path | None = None,
    source_types: Sequence[str] | None = None,
) -> IntraTableRunResult:
    """对单一年份跑所有同表规则，返回结构化结果（含摘要）。"""
    if conn is None or year is None:
        return IntraTableRunResult(
            indicator=None,
            year=year,
            applied_rules=0,
            violation_count=0,
            by_severity={},
            violations=(),
        )
    rules = load_intra_table_rules(rules_path)
    engine = RuleEngine(rules)
    data = build_data_for_year(conn, year, source_types=source_types)
    violations = engine.run(
        data, year=year, rule_type=RULE_INTRA_TABLE, target_indicator=None
    )
    by_sev: dict[str, int] = {"info": 0, "warn": 0, "error": 0, "critical": 0}
    for v in violations:
        by_sev[v.severity] = by_sev.get(v.severity, 0) + 1
    applied = len(engine.filter_rules(rule_type=RULE_INTRA_TABLE, enabled_only=True))
    return IntraTableRunResult(
        indicator=None,
        year=year,
        applied_rules=applied,
        violation_count=len(violations),
        by_severity=by_sev,
        violations=tuple(violations),
    )


def run_intra_table_indicator(
    conn: sqlite3.Connection,
    indicator: str,
    years: Sequence[int] | None = None,
    *,
    rules_path: str | Path | None = None,
    source_types: Sequence[str] | None = None,
) -> dict[int, list[Violation]]:
    """对单个 ``indicator`` 跑多年同表规则，返回 ``{year: [Violation, ...]}``。

    - ``years`` 缺省：自动从 ``hospital_src_facts`` 中枚举该 indicator 相关年度；
    - 若指标在 ``kpi_indicators.yaml`` 中未配置 ``target_indicator``，则返回 ``{}``。
    """
    if conn is None or not indicator:
        return {}
    if years is None:
        years = _list_years_with_indicator(conn, indicator, source_types=source_types)
    out: dict[int, list[Violation]] = {}
    for y in years:
        out[int(y)] = run_intra_table(
            conn,
            indicator=indicator,
            year=int(y),
            rules_path=rules_path,
            source_types=source_types,
        )
    return out


# ---------------------------------------------------------------------------
# 辅助：枚举与统计
# ---------------------------------------------------------------------------


def _list_years_with_indicator(
    conn: sqlite3.Connection,
    indicator: str,
    *,
    source_types: Sequence[str] | None = None,
) -> list[int]:
    """从 ``hospital_src_facts`` 中枚举含 ``indicator_code == indicator`` 的年度。"""
    types = tuple(source_types) if source_types else HOSPITAL_SOURCE_TYPES
    placeholders = ",".join("?" for _ in types)
    sql = (
        "SELECT DISTINCT year FROM hospital_src_facts "
        "WHERE indicator_code=? AND source_type IN (" + placeholders + ") "
        "ORDER BY year ASC"
    )
    rows = conn.execute(sql, (indicator, *types)).fetchall()
    return [int(r["year"]) for r in rows]


def list_intra_table_source_types() -> tuple[str, ...]:
    """返回同表规则涉及的 source_type 集合（用于 CLI 报告）。"""
    return HOSPITAL_SOURCE_TYPES


# ---------------------------------------------------------------------------
# 任务 11：跨表（cross_table）勾稽
# ---------------------------------------------------------------------------


def cross_table_rules_path(meta_dir: str | Path | None = None) -> Path:
    """返回 ``meta/rules_cross_table.yaml`` 的绝对路径。

    - ``meta_dir`` 缺省：使用 ``src/reconciler.py`` 的上两级目录的 ``meta/`` 子目录。
    """
    if meta_dir is None:
        meta_dir = Path(__file__).resolve().parent.parent / "meta"
    return Path(meta_dir) / DEFAULT_CROSS_TABLE_RULES_FILENAME


@lru_cache(maxsize=4)
def _load_cross_rules_cached(path_str: str) -> tuple[Rule, ...]:
    """从 YAML 加载并缓存跨表规则。"""
    return tuple(load_rules(path_str))


def load_cross_table_rules(
    path: str | Path | None = None,
) -> list[Rule]:
    """加载跨表勾稽规则列表。

    - ``path`` 缺省或为目录：按 ``cross_table_rules_path`` 拼接文件名后加载；
    - ``path`` 为 yaml 文件绝对路径：直接加载该文件。
    - 文件不存在时返回 ``[]``，不抛错，便于 CLI 在未配置规则时仍能跑。
    """
    if path is None:
        p: Path = cross_table_rules_path()
    else:
        p = Path(path)
        if p.is_dir():
            p = p / DEFAULT_CROSS_TABLE_RULES_FILENAME
    if not p.exists():
        return []
    return list(_load_cross_rules_cached(str(p)))


def get_cross_table_engine(
    path: str | Path | None = None,
) -> RuleEngine:
    """获取仅含跨表规则的 RuleEngine。"""
    return RuleEngine(load_cross_table_rules(path))


# ---------------------------------------------------------------------------
# 跨表数据装配
# ---------------------------------------------------------------------------


def _safe_float(raw: Any) -> float | None:
    """安全转 float；非数值/None 返回 None。"""
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _accumulate(
    bucket: dict[str, float],
    key: str,
    value: float,
    *,
    strategy: str = "sum",
) -> None:
    """按 strategy 累加到 bucket[key]（sum / first / max）。"""
    if strategy == "first":
        if key not in bucket:
            bucket[key] = value
        return
    if strategy == "max":
        if key not in bucket or value > bucket[key]:
            bucket[key] = value
        return
    # 默认 sum
    bucket[key] = bucket.get(key, 0.0) + value


def _bucket_from_rows(
    rows: Sequence[sqlite3.Row],
    *,
    key_field: str,
    alias_fields: Sequence[str] = (),
    strategy: str = "sum",
) -> dict[str, float]:
    """把 rows 转成 {key_field_value: aggregated_value}。

    - ``key_field`` ：行内主键字段名（indicator_code / metric_key 等）；
    - ``alias_fields``：除主键外的额外键别名（如 indicator_code ↔ metric_key），
      把同一行同时登记到别名键下，方便规则用任意 key 查找。
    """
    out: dict[str, float] = {}
    for row in rows:
        v = _safe_float(row["value"])
        if v is None:
            continue
        k = row[key_field]
        if k is None or k == "":
            continue
        kk = str(k)
        _accumulate(out, kk, v, strategy=strategy)
        for alias in alias_fields:
            ak = row[alias] if alias in row.keys() else None
            if ak is None or ak == "":
                continue
            _accumulate(out, str(ak), v, strategy=strategy)
    return out


def build_cross_table_data(
    conn: sqlite3.Connection,
    year: int,
    *,
    source_types: Sequence[str] | None = None,
) -> dict[str, dict[str, float]]:
    """从 DB 拉取跨表规则所需的全部源数据并组装为 ``{source: {field: value}}``。

    拉取范围：

    - ``national_kpi``  ：从 ``national_kpi_facts`` 按 (year, indicator_code) 拉取
      指标 value；data["national_kpi"][indicator_code] = value。
    - ``weitong``       ：从 ``weitong_facts`` 按 (year, indicator_code) 拉取；
      仅保留 ``indicator_code`` 非空的行（卫统 4 表中无 indicator_code 的暂不参与跨表）。
    - 院内 4 类         ：从 ``hospital_src_facts`` 按 (year, source_type) 拉取；
      data["emr"][metric_key] = value，data["emr"][indicator_code] = value
      （同一 metric 既按 metric_key 索引，也按 indicator_code 索引，方便规则
      同时支持 ``emr.discharge_count`` 与 ``emr.K02`` 两种写法）。

    - ``source_types`` 缺省：拉取 emr/his/finance/medical 四类；
    - 同一 (source, field) 出现多行时按 sum 聚合（兼容按月/季度分批入库）。
    """
    if conn is None:
        raise ValueError("conn 不能为 None")
    types: tuple[str, ...] = (
        tuple(source_types) if source_types else HOSPITAL_SOURCE_TYPES
    )

    out: dict[str, dict[str, float]] = {}

    # ---- 1. national_kpi_facts ----
    try:
        rows = conn.execute(
            "SELECT year, indicator_code, value FROM national_kpi_facts "
            "WHERE year=?",
            (int(year),),
        ).fetchall()
    except sqlite3.OperationalError:
        rows = []
    out["national_kpi"] = _bucket_from_rows(
        rows, key_field="indicator_code", alias_fields=()
    )

    # ---- 2. weitong_facts（仅取 indicator_code 非空的行） ----
    try:
        rows = conn.execute(
            "SELECT year, table_no, weitong_code, indicator_code, value "
            "FROM weitong_facts WHERE year=? AND indicator_code IS NOT NULL "
            "AND indicator_code != ''",
            (int(year),),
        ).fetchall()
    except sqlite3.OperationalError:
        rows = []
    out["weitong"] = _bucket_from_rows(
        rows, key_field="indicator_code", alias_fields=("weitong_code",)
    )

    # ---- 3. 院内 4 类 ----
    if types:
        placeholders = ",".join("?" for _ in types)
        try:
            rows = conn.execute(
                "SELECT year, source_type, metric_key, indicator_code, value "
                "FROM hospital_src_facts WHERE year=? "
                "AND source_type IN (" + placeholders + ")",
                (int(year), *types),
            ).fetchall()
        except sqlite3.OperationalError:
            rows = []
        # 按 source_type 分桶，再在桶内按 metric_key + indicator_code 索引
        per_source: dict[str, list[sqlite3.Row]] = {t: [] for t in types}
        for row in rows:
            per_source.setdefault(str(row["source_type"]), []).append(row)
        for src, src_rows in per_source.items():
            out[src] = _bucket_from_rows(
                src_rows,
                key_field="metric_key",
                alias_fields=("indicator_code",),
            )

    # 兜底：未涉及的 source 置空 dict，方便调用方按 source 索引
    for src in CROSS_TABLE_SOURCES:
        out.setdefault(src, {})
    return out


def list_cross_table_sources() -> tuple[str, ...]:
    """返回跨表规则涉及的 source 集合。"""
    return CROSS_TABLE_SOURCES


# ---------------------------------------------------------------------------
# 跨表主入口
# ---------------------------------------------------------------------------


def run_cross_table(
    conn: sqlite3.Connection,
    indicator: str | None = None,
    year: int | None = None,
    *,
    rules_path: str | Path | None = None,
    source_types: Sequence[str] | None = None,
) -> list[Violation]:
    """对 ``(indicator, year)`` 跑跨表勾稽规则，返回违规列表。

    - ``indicator`` 为空：跑所有跨表规则；
    - ``indicator`` 指定：仅跑 ``target_indicator == indicator`` 的跨表规则；
    - ``year`` 为空：返回空列表（无年度无法拉数）；
    - 缺数据 / DB 未连接 / 无规则 → 返回 ``[]``，不抛错。
    """
    if conn is None or year is None:
        return []
    rules = load_cross_table_rules(rules_path)
    if not rules:
        return []
    engine = RuleEngine(rules)
    data = build_cross_table_data(conn, year, source_types=source_types)
    return engine.run(
        data,
        year=year,
        rule_type=RULE_CROSS_TABLE,
        target_indicator=indicator,
    )


def run_cross_table_year(
    conn: sqlite3.Connection,
    year: int,
    *,
    rules_path: str | Path | None = None,
    source_types: Sequence[str] | None = None,
) -> CrossTableRunResult:
    """对单一年份跑所有跨表规则，返回结构化结果（含摘要）。"""
    if conn is None or year is None:
        return CrossTableRunResult(
            indicator=None,
            year=year,
            applied_rules=0,
            violation_count=0,
            by_severity={},
            violations=(),
        )
    rules = load_cross_table_rules(rules_path)
    engine = RuleEngine(rules)
    data = build_cross_table_data(conn, year, source_types=source_types)
    violations = engine.run(
        data, year=year, rule_type=RULE_CROSS_TABLE, target_indicator=None
    )
    by_sev: dict[str, int] = {"info": 0, "warn": 0, "error": 0, "critical": 0}
    for v in violations:
        by_sev[v.severity] = by_sev.get(v.severity, 0) + 1
    applied = len(
        engine.filter_rules(rule_type=RULE_CROSS_TABLE, enabled_only=True)
    )
    return CrossTableRunResult(
        indicator=None,
        year=year,
        applied_rules=applied,
        violation_count=len(violations),
        by_severity=by_sev,
        violations=tuple(violations),
    )


def run_cross_table_indicator(
    conn: sqlite3.Connection,
    indicator: str,
    years: Sequence[int] | None = None,
    *,
    rules_path: str | Path | None = None,
    source_types: Sequence[str] | None = None,
) -> dict[int, list[Violation]]:
    """对单个 ``indicator`` 跑多年跨表规则，返回 ``{year: [Violation, ...]}``。

    - ``years`` 缺省：自动从 ``national_kpi_facts`` + ``weitong_facts`` +
      ``hospital_src_facts`` 三表中合并与 ``indicator`` 相关的年度。
    """
    if conn is None or not indicator:
        return {}
    if years is None:
        years = _list_years_with_indicator_cross(conn, indicator, source_types=source_types)
    out: dict[int, list[Violation]] = {}
    for y in years:
        out[int(y)] = run_cross_table(
            conn,
            indicator=indicator,
            year=int(y),
            rules_path=rules_path,
            source_types=source_types,
        )
    return out


def _list_years_with_indicator_cross(
    conn: sqlite3.Connection,
    indicator: str,
    *,
    source_types: Sequence[str] | None = None,
) -> list[int]:
    """枚举跨表中与 ``indicator`` 相关的年度（national_kpi/weitong/院内 三表并集）。"""
    types = tuple(source_types) if source_types else HOSPITAL_SOURCE_TYPES
    years: set[int] = set()
    try:
        rows = conn.execute(
            "SELECT DISTINCT year FROM national_kpi_facts WHERE indicator_code=?",
            (indicator,),
        ).fetchall()
        for r in rows:
            years.add(int(r["year"]))
    except sqlite3.OperationalError:
        pass
    try:
        rows = conn.execute(
            "SELECT DISTINCT year FROM weitong_facts "
            "WHERE indicator_code=? OR weitong_code=?",
            (indicator, indicator),
        ).fetchall()
        for r in rows:
            years.add(int(r["year"]))
    except sqlite3.OperationalError:
        pass
    if types:
        placeholders = ",".join("?" for _ in types)
        try:
            rows = conn.execute(
                "SELECT DISTINCT year FROM hospital_src_facts "
                "WHERE (indicator_code=? OR metric_key=?) "
                "AND source_type IN (" + placeholders + ")",
                (indicator, indicator, *types),
            ).fetchall()
            for r in rows:
                years.add(int(r["year"]))
        except sqlite3.OperationalError:
            pass
    return sorted(years)


def summarize_violations(
    violations: Sequence[Violation],
) -> dict[str, Any]:
    """生成跨年的同表违规摘要（按指标 + 严重度）。"""
    by_indicator: dict[str, int] = {}
    by_severity: dict[str, int] = {"info": 0, "warn": 0, "error": 0, "critical": 0}
    by_source: dict[str, int] = {}
    for v in violations:
        ind = v.target_indicator or ""
        by_indicator[ind] = by_indicator.get(ind, 0) + 1
        by_severity[v.severity] = by_severity.get(v.severity, 0) + 1
        ev = dict(v.evidence) if v.evidence else {}
        left = ev.get("left") or {}
        src = left.get("source") if isinstance(left, Mapping) else None
        if src:
            by_source[str(src)] = by_source.get(str(src), 0) + 1
    return {
        "total": len(violations),
        "by_indicator": by_indicator,
        "by_severity": by_severity,
        "by_source": by_source,
    }


# ---------------------------------------------------------------------------
# 包内导出
# ---------------------------------------------------------------------------


__all__ = [
    "DEFAULT_INTRA_TABLE_RULES_FILENAME",
    "DEFAULT_CROSS_TABLE_RULES_FILENAME",
    "HOSPITAL_SOURCE_TYPES",
    "CROSS_TABLE_SOURCES",
    "IntraTableRunResult",
    "CrossTableRunResult",
    "intra_table_rules_path",
    "load_intra_table_rules",
    "get_intra_table_engine",
    "build_data_for_year",
    "build_data_for_year_multi_source",
    "run_intra_table",
    "run_intra_table_year",
    "run_intra_table_indicator",
    "list_intra_table_source_types",
    "summarize_violations",
    # ---- 任务 11 跨表 ----
    "cross_table_rules_path",
    "load_cross_table_rules",
    "get_cross_table_engine",
    "build_cross_table_data",
    "run_cross_table",
    "run_cross_table_year",
    "run_cross_table_indicator",
    "list_cross_table_sources",
]