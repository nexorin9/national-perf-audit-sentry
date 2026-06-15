"""国考（公立医院绩效考核）55 项指标数据加载器。

职责：
- 读取国考逐年（5 年或更久）CSV / Excel 数据
- 字段标准化（year / indicator_code / value / unit / responsible_dept / source_file / note）
- 写入或更新 SQLite 表 ``national_kpi_facts``（按 ``year + indicator_code`` 唯一键 upsert）
- 集成指标元数据校验：未知 indicator_code 应当报错或记录 warning
- 提供 ``load_from_dataframe`` 以便测试与未来接入 pandas 管道

CSV / Excel 期望列名（大小写不敏感、可识别中英别名）：
- year / 年度
- indicator_code / 指标编号 / code
- value / 数值 / 指标值
- unit / 单位（可选；若缺省则用 meta 中 indicator.unit）
- responsible_dept / 责任科室（可选）
- note / 备注（可选）

CLI 友好接口：
- ``load_csv(path, conn)``
- ``load_excel(path, conn)``
- ``load_path(path, conn)``（根据后缀自动分派）
- ``upsert_facts(conn, rows)``
- ``list_years(conn)``
- ``count_facts(conn, year=None)``
"""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd

import indicators_meta as _im  # noqa: E402  (sys.path 在测试时含 src/)
from indicators_meta import get_indicator  # re-export for direct import


# 列名同义映射（中文 → 规范名）
_COLUMN_ALIASES: dict[str, str] = {
    "年度": "year",
    "年份": "year",
    "指标编号": "indicator_code",
    "指标代码": "indicator_code",
    "编号": "indicator_code",
    "code": "indicator_code",
    "数值": "value",
    "指标值": "value",
    "value": "value",
    "单位": "unit",
    "unit": "unit",
    "责任科室": "responsible_dept",
    "主管部门": "responsible_dept",
    "responsible_dept": "responsible_dept",
    "备注": "note",
    "note": "note",
    "说明": "note",
}


REQUIRED_COLUMNS: tuple[str, ...] = ("year", "indicator_code", "value")


class NationalKpiLoaderError(ValueError):
    """数据加载错误（如未知指标编号、缺列、值非数值等）。"""


def _now_iso() -> str:
    """当前 UTC 时间的 ISO 字符串，便于溯源。"""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """把列名按 _COLUMN_ALIASES 归一到规范名。"""
    rename = {}
    for col in df.columns:
        key = str(col).strip().lower()
        if key in _COLUMN_ALIASES:
            rename[col] = _COLUMN_ALIASES[key]
    return df.rename(columns=rename)


def _coerce_value(raw: Any) -> float | None:
    """把 cell 强转 float。允许：123、'12.3'、'12.3%'、'1,234.5'、空 → None。"""
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        if pd.isna(raw):
            return None
        return float(raw)
    s = str(raw).strip()
    if s == "" or s.lower() in {"nan", "none", "null", "-"}:
        return None
    # 百分号 / 千分位逗号
    if s.endswith("%"):
        s = s[:-1].strip()
    s = s.replace(",", "").replace("，", "")
    try:
        return float(s)
    except ValueError as exc:
        raise NationalKpiLoaderError(f"无法解析为数值：{raw!r}") from exc


def _coerce_year(raw: Any) -> int:
    """把年度强转 int。支持 '2023' / '2023年' / 2023。"""
    if raw is None:
        raise NationalKpiLoaderError("年度不能为空")
    if isinstance(raw, (int, float)):
        if pd.isna(raw):
            raise NationalKpiLoaderError("年度不能为空")
        return int(raw)
    s = str(raw).strip().replace("年", "")
    if not s:
        raise NationalKpiLoaderError("年度不能为空")
    try:
        return int(s)
    except ValueError as exc:
        raise NationalKpiLoaderError(f"年度非整数：{raw!r}") from exc


def _validate_indicator_code(code: str, *, strict: bool) -> str | None:
    """若 strict=True，未知 indicator_code 抛错；否则返回 warning 信息。"""
    code = code.strip()
    if not code:
        raise NationalKpiLoaderError("指标编号不能为空")
    try:
        ind = get_indicator(code)
    except KeyError as exc:
        if strict:
            raise NationalKpiLoaderError(f"未知指标编号：{code!r}") from exc
        return f"未知指标编号：{code!r}"
    return None


def dataframe_to_rows(
    df: pd.DataFrame,
    *,
    source_file: str | None = None,
    default_unit_lookup: bool = True,
    strict_indicator: bool = False,
) -> list[dict[str, Any]]:
    """把原始 DataFrame 转成行记录列表（含字段标准化 + 元数据回填）。

    Parameters
    ----------
    df : 原始 DataFrame，列名按 _COLUMN_ALIASES 归一
    source_file : 数据来源文件名（可选）
    default_unit_lookup : 若行内无 unit，是否从指标元数据回填
    strict_indicator : 是否对未知 indicator_code 抛错（默认 False：跳过该行）

    返回标准化后的行列表；strict_indicator=False 时未知 indicator_code 的行
    会被静默跳过（避免下游 FK 失败），调用方可比较 ``len(df)`` 与返回长度。
    """
    if df.empty:
        return []
    df = _normalize_columns(df)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise NationalKpiLoaderError(f"缺少必需列：{missing}")

    rows: list[dict[str, Any]] = []
    for idx, raw in df.iterrows():
        # 跳过完全空白行
        if all(pd.isna(raw.get(c)) for c in REQUIRED_COLUMNS):
            continue
        try:
            year = _coerce_year(raw["year"])
            indicator_code = str(raw["indicator_code"]).strip()
            try:
                get_indicator(indicator_code)
                unknown = False
            except KeyError:
                if strict_indicator:
                    raise NationalKpiLoaderError(
                        f"未知指标编号：{indicator_code!r}"
                    ) from None
                # 非严格模式：跳过未知指标，避免 FK 失败
                unknown = True
            if unknown:
                continue
            value = _coerce_value(raw["value"])
        except NationalKpiLoaderError:
            raise
        # 可选字段
        unit = raw.get("unit")
        unit_str = None if unit is None or pd.isna(unit) else str(unit).strip()
        if (not unit_str) and default_unit_lookup:
            try:
                unit_str = get_indicator(indicator_code).unit or None
            except KeyError:
                unit_str = None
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
                "indicator_code": indicator_code,
                "value": value,
                "unit": unit_str,
                "responsible_dept": responsible_dept_str,
                "source_file": source_file,
                "loaded_at": _now_iso(),
                "note": note_str,
                "_orig_row": int(idx) if isinstance(idx, (int,)) else -1,
            }
        )
    return rows


def upsert_facts(conn: sqlite3.Connection, rows: Iterable[Mapping[str, Any]]) -> int:
    """把行记录 upsert 到 national_kpi_facts（按 year+indicator_code 唯一）。

    返回写入条数。
    """
    sql = """
        INSERT INTO national_kpi_facts
            (year, indicator_code, value, unit, responsible_dept, source_file, loaded_at, note)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(year, indicator_code) DO UPDATE SET
            value            = excluded.value,
            unit             = excluded.unit,
            responsible_dept = excluded.responsible_dept,
            source_file      = excluded.source_file,
            loaded_at        = excluded.loaded_at,
            note             = excluded.note
    """
    count = 0
    with conn:
        for r in rows:
            conn.execute(
                sql,
                (
                    int(r["year"]),
                    str(r["indicator_code"]).strip(),
                    r.get("value"),
                    r.get("unit"),
                    r.get("responsible_dept"),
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
    source_file: str | None = None,
    default_unit_lookup: bool = True,
    strict_indicator: bool = False,
) -> int:
    """入口：DataFrame → 行 → upsert。返回写入条数。

    若 ``strict_indicator=False`` 且 DataFrame 含未知指标编号的行，会被跳过。
    """
    rows = dataframe_to_rows(
        df,
        source_file=source_file,
        default_unit_lookup=default_unit_lookup,
        strict_indicator=strict_indicator,
    )
    return upsert_facts(conn, rows)


def _read_table(path: str | os.PathLike[str]) -> pd.DataFrame:
    """根据后缀读取 CSV / Excel；其他后缀尝试 CSV。"""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in {".csv", ".txt"}:
        # 尝试 utf-8-sig 兼容带 BOM 的导出文件
        try:
            return pd.read_csv(p, encoding="utf-8-sig")
        except UnicodeDecodeError:
            return pd.read_csv(p, encoding="gbk")
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(p)
    if suffix == ".tsv":
        return pd.read_csv(p, sep="\t", encoding="utf-8-sig")
    raise NationalKpiLoaderError(f"不支持的文件格式：{suffix}")


def load_csv(path: str | os.PathLike[str], conn: sqlite3.Connection, **kw: Any) -> int:
    """读取 CSV 并 upsert。"""
    df = _read_table(path)
    return load_from_dataframe(df, conn, source_file=str(path), **kw)


def load_excel(path: str | os.PathLike[str], conn: sqlite3.Connection, **kw: Any) -> int:
    """读取 Excel 并 upsert。"""
    df = _read_table(path)
    return load_from_dataframe(df, conn, source_file=str(path), **kw)


def load_path(path: str | os.PathLike[str], conn: sqlite3.Connection, **kw: Any) -> int:
    """根据后缀自动分派 CSV / Excel。"""
    return load_csv(path, conn, **kw) if str(path).lower().endswith(
        (".csv", ".tsv", ".txt")
    ) else load_excel(path, conn, **kw)


def list_years(conn: sqlite3.Connection) -> list[int]:
    """返回库内已存在的年度列表（升序）。"""
    cur = conn.execute(
        "SELECT DISTINCT year FROM national_kpi_facts ORDER BY year ASC"
    )
    return [int(row["year"]) for row in cur.fetchall()]


def count_facts(conn: sqlite3.Connection, year: int | None = None) -> int:
    """统计条数；可选按年度过滤。"""
    if year is None:
        cur = conn.execute("SELECT COUNT(*) AS c FROM national_kpi_facts")
    else:
        cur = conn.execute(
            "SELECT COUNT(*) AS c FROM national_kpi_facts WHERE year=?",
            (int(year),),
        )
    return int(cur.fetchone()["c"])


def fetch_facts(
    conn: sqlite3.Connection, year: int | None = None
) -> list[dict[str, Any]]:
    """按年度（可选）查询事实，返回 dict 列表。"""
    if year is None:
        cur = conn.execute(
            "SELECT year, indicator_code, value, unit, responsible_dept, source_file, loaded_at, note "
            "FROM national_kpi_facts ORDER BY year, indicator_code"
        )
    else:
        cur = conn.execute(
            "SELECT year, indicator_code, value, unit, responsible_dept, source_file, loaded_at, note "
            "FROM national_kpi_facts WHERE year=? ORDER BY indicator_code",
            (int(year),),
        )
    return [dict(row) for row in cur.fetchall()]


__all__ = [
    "REQUIRED_COLUMNS",
    "NationalKpiLoaderError",
    "dataframe_to_rows",
    "upsert_facts",
    "load_from_dataframe",
    "load_csv",
    "load_excel",
    "load_path",
    "list_years",
    "count_facts",
    "fetch_facts",
]
