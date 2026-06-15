"""卫统 4 表（国家卫生健康统计调查制度）数据加载器。

卫统 4 表为公立医院每年向卫健委 / 病案室上报的标准化统计台账：

- 卫统 1 表 — 医疗业务情况（含出院患者手术情况、出院患者微创手术、
  平均住院日、床位使用率等）
- 卫统 2 表 — 抢救情况（含抢救成功率相关指标）
- 卫统 3 表 — 满意度调查（门诊 / 住院患者满意度）
- 卫统 4 表 — 床位 / 人力资源 / 设备一般情况

数据通过 ``weitong_facts`` 表落库，按 ``(year, table_no, weitong_code)`` 唯一键
upsert；与国考 ``national_kpi_facts`` 之间的口径桥接通过 ``indicator_code`` 完成
（来自 ``meta/field_mapping.yaml`` 或内置默认表）。

CSV / Excel 期望列名（大小写不敏感、可识别中英文别名）：

- year / 年度
- weitong_code / 卫统指标编号（必填）
- value / 数值 / 指标值
- unit / 单位（可选）
- indicator_code / 国考指标编号（可选；缺省时按 ``_DEFAULT_FIELD_MAPPING`` 自动映射）
- responsible_dept / 责任科室（可选）
- note / 备注（可选）

公共接口：

- ``dataframe_to_rows(df, table_no, ...)``
- ``upsert_facts(conn, rows)``
- ``load_from_dataframe(df, conn, table_no, ...)``
- ``load_table1/2/3/4(path, conn, ...)``
- ``load_path(path, conn, table_no=None, ...)``
- ``load_weitong_mapping(meta_dir=None)``（从 yaml 加载自定义映射）
- ``list_years / count_facts / fetch_facts``（查询）
"""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd

import indicators_meta as _im  # noqa: F402  (sys.path 在测试时含 src/)
from indicators_meta import get_indicator  # re-export for direct import


# ---------------------------------------------------------------------------
# 列名同义映射（中文 → 规范名）
# ---------------------------------------------------------------------------

_COLUMN_ALIASES: dict[str, str] = {
    "年度": "year",
    "年份": "year",
    "year": "year",
    "卫统指标编号": "weitong_code",
    "卫统编号": "weitong_code",
    "指标编号": "weitong_code",
    "weitong_code": "weitong_code",
    "数值": "value",
    "指标值": "value",
    "value": "value",
    "单位": "unit",
    "unit": "unit",
    "国考指标编号": "indicator_code",
    "国考编号": "indicator_code",
    "indicator_code": "indicator_code",
    "责任科室": "responsible_dept",
    "主管部门": "responsible_dept",
    "responsible_dept": "responsible_dept",
    "备注": "note",
    "说明": "note",
    "note": "note",
}


REQUIRED_COLUMNS: tuple[str, ...] = ("year", "weitong_code", "value")


class WeitongLoaderError(ValueError):
    """数据加载错误（如未知表号、缺列、值非数值等）。"""


# ---------------------------------------------------------------------------
# 卫统 4 表 → 国考指标 的默认字段映射
#
# 数据约定：key 为 ``(table_no, weitong_code)``；value 含 ``indicator_code`` 与
# 默认 ``unit``。未列出的卫统指标允许在 df 中显式提供 ``indicator_code`` 列。
# ---------------------------------------------------------------------------

_DEFAULT_FIELD_MAPPING: dict[tuple[int, str], dict[str, str]] = {
    # 卫统 1 表 — 医疗业务情况
    (1, "WT1-01"): {
        "indicator_code": "K01",
        "name": "出院患者手术占比",
        "unit": "%",
    },
    (1, "WT1-02"): {
        "indicator_code": "K02",
        "name": "出院患者微创手术占比",
        "unit": "%",
    },
    (1, "WT1-03"): {
        "indicator_code": "Z01",
        "name": "平均住院日",
        "unit": "日",
    },
    (1, "WT1-04"): {
        "indicator_code": "Z02",
        "name": "床位使用率",
        "unit": "%",
    },
    # 卫统 2 表 — 抢救情况
    (2, "WT2-01"): {
        "indicator_code": "K09",
        "name": "抢救成功率",
        "unit": "%",
    },
    # 卫统 3 表 — 满意度调查
    (3, "WT3-01"): {
        "indicator_code": "M01",
        "name": "门诊患者满意度",
        "unit": "分",
    },
    (3, "WT3-02"): {
        "indicator_code": "M02",
        "name": "住院患者满意度",
        "unit": "分",
    },
    # 卫统 4 表 — 床位 / 人力资源 / 设备一般情况
    # 此表主要作为通用统计台账；与国考关联较弱，默认不映射。
    (4, "WT4-01"): {
        "indicator_code": None,
        "name": "核定床位数",
        "unit": "张",
    },
    (4, "WT4-02"): {
        "indicator_code": None,
        "name": "实际开放床位数",
        "unit": "张",
    },
    (4, "WT4-03"): {
        "indicator_code": None,
        "name": "在岗职工数",
        "unit": "人",
    },
    (4, "WT4-04"): {
        "indicator_code": None,
        "name": "卫生技术人员数",
        "unit": "人",
    },
}


_TABLE_NAMES: dict[int, str] = {
    1: "卫统1表-医疗业务情况",
    2: "卫统2表-抢救情况",
    3: "卫统3表-满意度",
    4: "卫统4表-床位/人力资源/设备",
}


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def get_table_name(table_no: int) -> str:
    """返回卫统 X 表的官方表名（中文）。未知表号抛错。"""
    if table_no not in _TABLE_NAMES:
        raise WeitongLoaderError(f"未知的卫统表号：{table_no}")
    return _TABLE_NAMES[table_no]


def list_supported_tables() -> list[int]:
    """返回受支持的卫统表号列表（升序）。"""
    return sorted(_TABLE_NAMES.keys())


def lookup_mapping(
    table_no: int,
    weitong_code: str,
    custom: Mapping[tuple[int, str], dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """查找 ``(table_no, weitong_code)`` → 默认/自定义映射。

    返回 ``None`` 表示未找到（调用方可决定是否抛错或写入无 indicator_code 的行）。
    """
    if custom is not None and (table_no, weitong_code) in custom:
        return custom[(table_no, weitong_code)]
    return _DEFAULT_FIELD_MAPPING.get((table_no, weitong_code))


def load_weitong_mapping(
    meta_dir: str | os.PathLike[str] | None = None,
) -> dict[tuple[int, str], dict[str, Any]]:
    """从 ``meta/field_mapping.yaml`` 加载卫统 → 国考 字段映射。

    文件结构（可选；不存在时返回空 dict）：

    .. code-block:: yaml

        weitong_to_kpi:
          - table_no: 1
            weitong_code: WT1-01
            indicator_code: K01
            name: 出院患者手术占比
            unit: "%"

    返回 ``{(table_no, weitong_code): {indicator_code, name, unit, ...}, ...}``。
    """
    if meta_dir is None:
        meta_dir = Path(__file__).resolve().parent.parent / "meta"
    mapping_path = Path(meta_dir) / "field_mapping.yaml"
    if not mapping_path.exists():
        return {}
    try:
        import yaml  # type: ignore
    except ImportError as exc:  # pragma: no cover - 环境问题
        raise WeitongLoaderError("读取 field_mapping.yaml 需要 PyYAML") from exc

    with mapping_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    entries = raw.get("weitong_to_kpi") or []
    out: dict[tuple[int, str], dict[str, Any]] = {}
    for entry in entries:
        try:
            tno = int(entry["table_no"])
            wcode = str(entry["weitong_code"]).strip()
        except (KeyError, TypeError, ValueError) as exc:
            raise WeitongLoaderError(
                f"field_mapping.yaml 记录缺少 table_no / weitong_code：{entry!r}"
            ) from exc
        out[(tno, wcode)] = {
            "indicator_code": entry.get("indicator_code"),
            "name": entry.get("name"),
            "unit": entry.get("unit"),
        }
    return out


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename = {}
    for col in df.columns:
        key = str(col).strip().lower()
        if key in _COLUMN_ALIASES:
            rename[col] = _COLUMN_ALIASES[key]
    return df.rename(columns=rename)


def _coerce_value(raw: Any) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        if pd.isna(raw):
            return None
        return float(raw)
    s = str(raw).strip()
    if s == "" or s.lower() in {"nan", "none", "null", "-"}:
        return None
    if s.endswith("%"):
        s = s[:-1].strip()
    s = s.replace(",", "").replace("，", "")
    try:
        return float(s)
    except ValueError as exc:
        raise WeitongLoaderError(f"无法解析为数值：{raw!r}") from exc


def _coerce_year(raw: Any) -> int:
    if raw is None:
        raise WeitongLoaderError("年度不能为空")
    if isinstance(raw, (int, float)):
        if pd.isna(raw):
            raise WeitongLoaderError("年度不能为空")
        return int(raw)
    s = str(raw).strip().replace("年", "")
    if not s:
        raise WeitongLoaderError("年度不能为空")
    try:
        return int(s)
    except ValueError as exc:
        raise WeitongLoaderError(f"年度非整数：{raw!r}") from exc


def _resolve_indicator_code(
    table_no: int,
    weitong_code: str,
    explicit: str | None,
    custom: Mapping[tuple[int, str], dict[str, Any]] | None,
    strict: bool,
) -> str | None:
    """确定本行对应的国考 indicator_code（可能为 None）。"""
    if explicit is not None and str(explicit).strip():
        return str(explicit).strip()
    mapping = lookup_mapping(table_no, weitong_code, custom=custom)
    if mapping is None:
        if strict:
            raise WeitongLoaderError(
                f"未知卫统指标：table_no={table_no}, weitong_code={weitong_code!r}"
            )
        return None
    return mapping.get("indicator_code") or None


def _resolve_unit(
    table_no: int,
    weitong_code: str,
    explicit: str | None,
    indicator_code: str | None,
    custom: Mapping[tuple[int, str], dict[str, Any]] | None,
) -> str | None:
    """按优先级确定 unit：行内 > 默认映射 > 指标元数据。"""
    if explicit is not None and str(explicit).strip():
        return str(explicit).strip()
    mapping = lookup_mapping(table_no, weitong_code, custom=custom)
    if mapping and mapping.get("unit"):
        return str(mapping["unit"])
    if indicator_code:
        try:
            ind = get_indicator(indicator_code)
            return ind.unit or None
        except KeyError:
            return None
    return None


def dataframe_to_rows(
    df: pd.DataFrame,
    *,
    table_no: int,
    source_file: str | None = None,
    custom_mapping: Mapping[tuple[int, str], dict[str, Any]] | None = None,
    strict_indicator: bool = False,
    strict_table: bool = True,
) -> list[dict[str, Any]]:
    """把原始 DataFrame 转成行记录列表（落库前标准化）。

    Parameters
    ----------
    df : 原始 DataFrame；列名按 _COLUMN_ALIASES 归一
    table_no : 卫统表号（1–4）
    source_file : 数据来源文件名（可选）
    custom_mapping : 自定义卫统→国考字段映射（覆盖默认）
    strict_indicator : 是否对未知 indicator_code 抛错（默认 False：允许为空）
    strict_table : 是否对未知 table_no 抛错（默认 True）
    """
    if table_no not in _TABLE_NAMES:
        if strict_table:
            raise WeitongLoaderError(f"未知的卫统表号：{table_no}")
    if df.empty:
        return []
    df = _normalize_columns(df)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise WeitongLoaderError(f"缺少必需列：{missing}")

    rows: list[dict[str, Any]] = []
    for idx, raw in df.iterrows():
        # 跳过完全空白行
        if all(pd.isna(raw.get(c)) for c in REQUIRED_COLUMNS):
            continue
        year = _coerce_year(raw["year"])
        weitong_code = str(raw["weitong_code"]).strip()
        if not weitong_code:
            raise WeitongLoaderError("卫统指标编号不能为空")
        value = _coerce_value(raw["value"])

        explicit_indicator = raw.get("indicator_code")
        explicit_indicator_str = (
            None
            if explicit_indicator is None
            or pd.isna(explicit_indicator)
            or str(explicit_indicator).strip() == ""
            else str(explicit_indicator).strip()
        )
        indicator_code = _resolve_indicator_code(
            table_no,
            weitong_code,
            explicit_indicator_str,
            custom_mapping,
            strict=strict_indicator,
        )
        # 当显式给出 indicator_code 时，校验元数据存在性
        if indicator_code is not None:
            try:
                get_indicator(indicator_code)
            except KeyError:
                if strict_indicator:
                    raise WeitongLoaderError(
                        f"未知指标编号：{indicator_code!r}"
                    ) from None
                # 非严格模式：丢弃 indicator_code（保持 FK 不会失败）
                indicator_code = None

        unit_explicit = raw.get("unit")
        unit_str = _resolve_unit(
            table_no,
            weitong_code,
            unit_explicit,
            indicator_code,
            custom_mapping,
        )

        responsible_dept = raw.get("responsible_dept")
        responsible_dept_str = (
            None
            if responsible_dept is None
            or pd.isna(responsible_dept)
            or str(responsible_dept).strip() == ""
            else str(responsible_dept).strip()
        )

        note = raw.get("note")
        note_str = (
            None
            if note is None or pd.isna(note) or str(note).strip() == ""
            else str(note).strip()
        )

        rows.append(
            {
                "year": year,
                "table_no": int(table_no),
                "weitong_code": weitong_code,
                "indicator_code": indicator_code,
                "value": value,
                "unit": unit_str,
                "source_file": source_file,
                "loaded_at": _now_iso(),
                "note": note_str,
                "_orig_row": int(idx) if isinstance(idx, (int,)) else -1,
            }
        )
    return rows


def upsert_facts(conn: sqlite3.Connection, rows: Iterable[Mapping[str, Any]]) -> int:
    """把行记录 upsert 到 ``weitong_facts``（按 year+table_no+weitong_code 唯一）。

    返回写入条数。
    """
    sql = """
        INSERT INTO weitong_facts (
            year, table_no, weitong_code, indicator_code, value, unit,
            source_file, loaded_at, note
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(year, table_no, weitong_code) DO UPDATE SET
            indicator_code = excluded.indicator_code,
            value          = excluded.value,
            unit           = excluded.unit,
            source_file    = excluded.source_file,
            loaded_at      = excluded.loaded_at,
            note           = excluded.note
    """
    count = 0
    with conn:
        for r in rows:
            conn.execute(
                sql,
                (
                    int(r["year"]),
                    int(r["table_no"]),
                    str(r["weitong_code"]).strip(),
                    r.get("indicator_code"),
                    r.get("value"),
                    r.get("unit"),
                    r.get("source_file"),
                    r.get("loaded_at") or _now_iso(),
                    r.get("note"),
                ),
            )
            count += 1
    return count


def load_from_dataframe(
    df: pd.DataFrame,
    conn: sqlite3.Connection,
    *,
    table_no: int,
    source_file: str | None = None,
    custom_mapping: Mapping[tuple[int, str], dict[str, Any]] | None = None,
    strict_indicator: bool = False,
    strict_table: bool = True,
) -> int:
    """DataFrame → 行 → upsert。返回写入条数。"""
    rows = dataframe_to_rows(
        df,
        table_no=table_no,
        source_file=source_file,
        custom_mapping=custom_mapping,
        strict_indicator=strict_indicator,
        strict_table=strict_table,
    )
    return upsert_facts(conn, rows)


def _read_table(path: str | os.PathLike[str]) -> pd.DataFrame:
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in {".csv", ".txt"}:
        try:
            return pd.read_csv(p, encoding="utf-8-sig")
        except UnicodeDecodeError:
            return pd.read_csv(p, encoding="gbk")
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(p)
    if suffix == ".tsv":
        return pd.read_csv(p, sep="\t", encoding="utf-8-sig")
    raise WeitongLoaderError(f"不支持的文件格式：{suffix}")


# ---------------------------------------------------------------------------
# 4 张表各自的便捷入口
# ---------------------------------------------------------------------------


def _load_table(
    path: str | os.PathLike[str],
    conn: sqlite3.Connection,
    table_no: int,
    **kw: Any,
) -> int:
    df = _read_table(path)
    return load_from_dataframe(
        df,
        conn,
        table_no=table_no,
        source_file=str(path),
        **kw,
    )


def load_table1(
    path: str | os.PathLike[str],
    conn: sqlite3.Connection,
    **kw: Any,
) -> int:
    """读取卫统 1 表（医疗业务情况）并 upsert。"""
    return _load_table(path, conn, table_no=1, **kw)


def load_table2(
    path: str | os.PathLike[str],
    conn: sqlite3.Connection,
    **kw: Any,
) -> int:
    """读取卫统 2 表（抢救情况）并 upsert。"""
    return _load_table(path, conn, table_no=2, **kw)


def load_table3(
    path: os.PathLike[str] | str,
    conn: sqlite3.Connection,
    **kw: Any,
) -> int:
    """读取卫统 3 表（满意度）并 upsert。"""
    return _load_table(path, conn, table_no=3, **kw)


def load_table4(
    path: str | os.PathLike[str],
    conn: sqlite3.Connection,
    **kw: Any,
) -> int:
    """读取卫统 4 表（床位 / 人力资源 / 设备一般情况）并 upsert。"""
    return _load_table(path, conn, table_no=4, **kw)


def load_path(
    path: str | os.PathLike[str],
    conn: sqlite3.Connection,
    *,
    table_no: int | None = None,
    **kw: Any,
) -> int:
    """根据后缀分派 CSV/Excel；若未指定 ``table_no``，尝试从文件名的 ``_t1/_t2/...`` 后缀推断。

    文件名约定（可选）：``weitong_t1_2023.csv`` → table_no=1；
    ``wt2.xlsx`` → table_no=2；``卫统3.csv`` → table_no=3；``table4.csv`` → table_no=4。
    """
    if table_no is None:
        table_no = _infer_table_no_from_path(path)
    if table_no is None:
        raise WeitongLoaderError(
            f"load_path 无法从文件名推断 table_no，请显式传入：{path}"
        )
    return _load_table(path, conn, table_no=table_no, **kw)


def _infer_table_no_from_path(path: str | os.PathLike[str]) -> int | None:
    p = Path(os.fspath(path))
    name = p.stem.lower()
    # 匹配优先级：显式 t1/t2/t3/t4 → 卫统1/2/3/4 → table1/2/3/4 → wt1/2/3/4
    import re

    m = re.search(r"(?:^|[_-])(t|wt|table|卫统)[\-_]?([1-4])(?:$|[^0-9])", name)
    if m:
        return int(m.group(2))
    return None


# ---------------------------------------------------------------------------
# 查询辅助
# ---------------------------------------------------------------------------


def list_years(conn: sqlite3.Connection) -> list[int]:
    cur = conn.execute("SELECT DISTINCT year FROM weitong_facts ORDER BY year ASC")
    return [int(row["year"]) for row in cur.fetchall()]


def count_facts(
    conn: sqlite3.Connection,
    *,
    year: int | None = None,
    table_no: int | None = None,
) -> int:
    clauses: list[str] = []
    params: list[Any] = []
    if year is not None:
        clauses.append("year = ?")
        params.append(int(year))
    if table_no is not None:
        clauses.append("table_no = ?")
        params.append(int(table_no))
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    cur = conn.execute(f"SELECT COUNT(*) AS c FROM weitong_facts {where}", params)
    return int(cur.fetchone()["c"])


def fetch_facts(
    conn: sqlite3.Connection,
    *,
    year: int | None = None,
    table_no: int | None = None,
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if year is not None:
        clauses.append("year = ?")
        params.append(int(year))
    if table_no is not None:
        clauses.append("table_no = ?")
        params.append(int(table_no))
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    cur = conn.execute(
        f"""
        SELECT year, table_no, weitong_code, indicator_code, value, unit,
               source_file, loaded_at, note
        FROM weitong_facts
        {where}
        ORDER BY year, table_no, weitong_code
        """,
        params,
    )
    return [dict(row) for row in cur.fetchall()]


__all__ = [
    "REQUIRED_COLUMNS",
    "WeitongLoaderError",
    "_DEFAULT_FIELD_MAPPING",
    "get_table_name",
    "list_supported_tables",
    "lookup_mapping",
    "load_weitong_mapping",
    "dataframe_to_rows",
    "upsert_facts",
    "load_from_dataframe",
    "load_table1",
    "load_table2",
    "load_table3",
    "load_table4",
    "load_path",
    "list_years",
    "count_facts",
    "fetch_facts",
]
