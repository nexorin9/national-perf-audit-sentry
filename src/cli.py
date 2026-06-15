"""national-perf-audit-sentry 命令行入口（基于 Click + Rich）。

提供 5 个核心子命令：

- ``run``          ：跑完整审计（同表+跨表+跨年 SPC+异常聚合+排行榜+工具自检+预测+Markdown 简报）
- ``show-indicator``：查看单个指标的元数据 / 多源事实 / 阈值 / SPC 配置
- ``meta-audit``   ：对工具自身做体检（指标覆盖率 + 规则触发率 + 报告一致性）
- ``forecast``     ：基于历史时序预测下一年填报值（Holt-Winters/线性回归/移动平均/朴素法）
- ``show-top``     ：按严重度展示 TOP N 不自洽排行榜（可按年份/类型/最低严重度过滤）

设计要点：

- **零外部 API 依赖**：所有命令在缺库 / 空 DB / 缺数据时给出明确提示，不抛 stacktrace。
- **Rich 优先**：Table / Panel / Progress / Tree 分类使用，避免大段裸文字。
- **可测**：``main_cli`` 是 ``click.Group``；每个子命令返回 ``int`` 退出码（0=OK, 1=ERROR）。
- **降级**：缺 Rich 时退化为纯文本输出（便于 CI / 无 TTY 环境）。

CLI 入口：

>>> from src.cli import main_cli
>>> main_cli(["run", "--year", "2024", "--db", "data/audit.db"])
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import click

from . import db as db_module
from . import forecast as forecast_module
from . import indicators_meta as indicators_meta_module
from . import meta_audit as meta_audit_module
from . import ranking as ranking_module
from . import report as report_module
from . import timeseries_anomaly as timeseries_anomaly_module

# Rich 是软依赖：缺时退化为纯文本。
try:  # pragma: no cover - 导入分支
    from rich.console import Console as _RichConsole
    from rich.panel import Panel as _RichPanel
    from rich.progress import (
        BarColumn as _RichBarColumn,
        Progress as _RichProgress,
        SpinnerColumn as _RichSpinnerColumn,
        TextColumn as _RichTextColumn,
        TimeElapsedColumn as _RichTimeElapsedColumn,
    )
    from rich.table import Table as _RichTable
    from rich.tree import Tree as _RichTree

    _RICH_AVAILABLE = True
except Exception:  # pragma: no cover - 缺 Rich 时退化
    _RichConsole = None  # type: ignore[assignment]
    _RichPanel = None  # type: ignore[assignment]
    _RichProgress = None  # type: ignore[assignment]
    _RichTable = None  # type: ignore[assignment]
    _RichTree = None  # type: ignore[assignment]
    _RichBarColumn = None  # type: ignore[assignment]
    _RichSpinnerColumn = None  # type: ignore[assignment]
    _RichTextColumn = None  # type: ignore[assignment]
    _RichTimeElapsedColumn = None  # type: ignore[assignment]
    _RICH_AVAILABLE = False


__all__: list[str] = [
    # 常量
    "DEFAULT_DB_FILENAME",
    "DEFAULT_META_DIRNAME",
    "DEFAULT_REPORTS_DIRNAME",
    "SEVERITY_COLOR",
    "BAND_COLOR",
    "ANOMALY_TYPE_COLOR",
    # Console 工厂
    "make_console",
    "make_plain_console",
    # 工具
    "resolve_paths",
    "open_db",
    # Rich 构造器
    "make_summary_table",
    "make_severity_table",
    "make_anomaly_table",
    "make_top_table",
    "make_forecast_table",
    "make_meta_audit_panel",
    "make_indicator_panel",
    "make_anomaly_tree",
    # 子命令实现
    "cmd_run",
    "cmd_show_indicator",
    "cmd_meta_audit",
    "cmd_forecast",
    "cmd_show_top",
    # CLI 主入口
    "main_cli",
]


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

DEFAULT_DB_FILENAME = "audit.db"
DEFAULT_META_DIRNAME = "meta"
DEFAULT_REPORTS_DIRNAME = "reports"

# 严重度 → 配色（中文国考场景下保留红/黄/蓝的语义）
SEVERITY_COLOR: dict[str, str] = {
    "critical": "bold red",
    "error": "red",
    "warn": "yellow",
    "warning": "yellow",
    "info": "cyan",
    "ok": "green",
    "degraded": "yellow",
    "unknown": "white",
}

BAND_COLOR: dict[str, str] = {
    "critical": "bold red",
    "high": "red",
    "medium": "yellow",
    "low": "cyan",
}

# anomaly_type → 配色（勾稽偏暖，统计偏冷，缺数偏灰）
ANOMALY_TYPE_COLOR: dict[str, str] = {
    "reconciliation": "magenta",
    "cusum": "cyan",
    "ewma": "cyan",
    "variance_change": "cyan",
    "yoy_jump": "blue",
    "mom_jump": "blue",
    "jump": "blue",
    "missing": "white",
}


# ---------------------------------------------------------------------------
# Console 工厂
# ---------------------------------------------------------------------------


class _PlainConsole:
    """缺 Rich 时的最小替代品：同时记录到缓冲 + 写入 stdout，兼容 CliRunner 捕获。"""

    def __init__(self, record: bool = True, file: Any = None) -> None:
        self.record = record
        self._captured: list[str] = []
        self._file = file or sys.stdout

    def print(self, *args: Any, **kwargs: Any) -> None:
        text = " ".join(str(a) for a in args)
        if self.record:
            self._captured.append(text)
        # 始终写一份到 stdout（CliRunner 才会捕获到）
        try:
            print(text, file=self._file)
        except Exception:
            pass

    def captured(self) -> str:
        return "\n".join(self._captured)


def make_console(force_plain: bool = False, record: bool = True) -> Any:
    """构造 Console：Rich 可用且非强制 plain 时返回 ``rich.console.Console``，否则返回 ``_PlainConsole``。

    ``record=True`` 时输出可被 ``.captured()`` 取回（仅 plain 模式有效，Rich 走 stdout）。
    Plain 模式同时写一份到 stdout，兼容 CliRunner 捕获。
    """
    if _RICH_AVAILABLE and not force_plain:
        return _RichConsole(record=record, force_terminal=False)
    return _PlainConsole(record=record)


def make_plain_console(record: bool = True) -> Any:
    """强制 plain 模式（便于测试）。"""
    return make_console(force_plain=True, record=record)


# ---------------------------------------------------------------------------
# 路径与 DB 工具
# ---------------------------------------------------------------------------


def resolve_paths(
    db_path: Optional[str],
    meta_dir: Optional[str],
    reports_dir: Optional[str],
    project_root: Optional[Path] = None,
) -> dict[str, Path]:
    """把 CLI 传入的相对路径解析到 ``project_root`` 下；缺省取约定目录名。

    返回 dict 含 ``db / meta / reports / project_root`` 四个键（均为 ``Path``）。
    """
    root = (project_root or Path.cwd()).resolve()
    db = Path(db_path).expanduser().resolve() if db_path else (root / DEFAULT_DB_FILENAME)
    meta = Path(meta_dir).expanduser().resolve() if meta_dir else (root / DEFAULT_META_DIRNAME)
    reports = (
        Path(reports_dir).expanduser().resolve()
        if reports_dir
        else (root / DEFAULT_REPORTS_DIRNAME)
    )
    return {"db": db, "meta": meta, "reports": reports, "project_root": root}


def open_db(db_path: Path) -> Any:
    """打开 SQLite 连接：缺文件时自动 ``init_db``。

    返回 ``sqlite3.Connection``。
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if not db_path.exists():
        return db_module.init_db(str(db_path))
    return db_module.get_connection(str(db_path))


# ---------------------------------------------------------------------------
# Rich 构造器（无 Rich 时返回纯字符串，便于测试断言）
# ---------------------------------------------------------------------------


def _table_to_plain(title: str, headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    """无 Rich 时把 table 渲染为制表符分隔的纯文本。"""
    out_lines: list[str] = []
    if title:
        out_lines.append(f"== {title} ==")
    if headers:
        out_lines.append(" | ".join(str(h) for h in headers))
    for row in rows:
        out_lines.append(" | ".join(str(c) for c in row))
    return "\n".join(out_lines)


def make_summary_table(
    console: Any,
    year: int,
    total: int,
    by_type: dict[str, int],
    by_band: dict[str, int],
    sections: Sequence[str] = (),
    use_rich: Optional[bool] = None,
) -> Any:
    """渲染「审计摘要」表（年份 + 总数 + 类型分布 + 严重度分档）。"""
    headers = ["维度", "项目", "数量"]
    rows: list[list[Any]] = [
        ["年度", str(year), ""],
        ["异常总数", str(total), ""],
    ]
    for k, v in by_type.items():
        rows.append(["类型", k, str(v)])
    for k, v in by_band.items():
        rows.append(["严重度", k, str(v)])
    for s in sections:
        rows.append(["章节", s, ""])

    if use_rich is None:
        use_rich = _RICH_AVAILABLE and not isinstance(console, _PlainConsole)
    if use_rich:
        table = _RichTable(title=f"审计摘要 · {year}", show_lines=False)
        table.add_column("维度", style="bold")
        table.add_column("项目")
        table.add_column("数量", justify="right")
        for r in rows:
            table.add_row(str(r[0]), str(r[1]), str(r[2]))
        return table
    return _table_to_plain(f"审计摘要 · {year}", headers, rows)


def make_severity_table(
    console: Any,
    anomalies: Sequence[Any],
    limit: int = 20,
    use_rich: Optional[bool] = None,
) -> Any:
    """渲染「异常明细」表（前 ``limit`` 条）。"""
    headers = ["指标", "类型", "严重度", "分档", "年份", "归因"]
    rows: list[list[Any]] = []
    items = list(anomalies[:limit]) if anomalies else []
    for a in items:
        if isinstance(a, dict):
            ind = a.get("indicator_code", "")
            at = a.get("anomaly_type", "")
            sev = a.get("severity", "")
            yr = a.get("year", "")
            attr = a.get("attribution_text", "")
        else:
            ind = getattr(a, "indicator_code", "")
            at = getattr(a, "anomaly_type", "")
            sev = getattr(a, "severity", "")
            yr = getattr(a, "year", "")
            attr = getattr(a, "attribution_text", "")
        band = timeseries_anomaly_module.severity_band(_safe_float(sev))
        rows.append([ind, at, sev, band, yr, _truncate(attr, 40)])

    if use_rich is None:
        use_rich = _RICH_AVAILABLE and not isinstance(console, _PlainConsole)
    if use_rich:
        table = _RichTable(title=f"异常明细（≤{limit}）", show_lines=False)
        for h in headers:
            table.add_column(h, overflow="fold")
        for r in rows:
            sev_str = str(r[2])
            color = SEVERITY_COLOR.get(str(r[2]).lower(), "white")
            table.add_row(
                str(r[0]),
                f"[{ANOMALY_TYPE_COLOR.get(str(r[1]), 'white')}]{r[1]}[/]",
                f"[{color}]{sev_str}[/]",
                f"[{BAND_COLOR.get(str(r[3]), 'white')}]{r[3]}[/]",
                str(r[4]),
                str(r[5]),
            )
        return table
    return _table_to_plain(f"异常明细（≤{limit}）", headers, rows)


def make_anomaly_table(
    console: Any,
    anomalies_by_type: dict[str, Sequence[Any]],
    limit_per_type: int = 5,
    use_rich: Optional[bool] = None,
) -> Any:
    """按 anomaly_type 渲染异常明细（按类型分组的小表）。"""
    headers = ["指标", "严重度", "分档", "年份", "归因"]
    rows: list[list[Any]] = []
    if use_rich is None:
        use_rich = _RICH_AVAILABLE and not isinstance(console, _PlainConsole)
    if use_rich:
        table = _RichTable(title="异常分类型", show_lines=False)
        for h in headers:
            table.add_column(h, overflow="fold")
        for atype, items in anomalies_by_type.items():
            table.add_row(
                f"[bold {ANOMALY_TYPE_COLOR.get(atype, 'white')}]{atype}[/]",
                f"共 {len(items)} 条",
                "",
                "",
                "",
            )
            for a in list(items[:limit_per_type]):
                if isinstance(a, dict):
                    ind = a.get("indicator_code", "")
                    sev = a.get("severity", "")
                    yr = a.get("year", "")
                    attr = a.get("attribution_text", "")
                else:
                    ind = getattr(a, "indicator_code", "")
                    sev = getattr(a, "severity", "")
                    yr = getattr(a, "year", "")
                    attr = getattr(a, "attribution_text", "")
                band = timeseries_anomaly_module.severity_band(_safe_float(sev))
                rows.append([ind, sev, band, yr, _truncate(attr, 32)])
                color = SEVERITY_COLOR.get(str(sev).lower(), "white")
                table.add_row(
                    str(ind),
                    f"[{color}]{sev}[/]",
                    f"[{BAND_COLOR.get(band, 'white')}]{band}[/]",
                    str(yr),
                    _truncate(attr, 32),
                )
            if len(items) > limit_per_type:
                table.add_row("...", f"还有 {len(items) - limit_per_type} 条", "", "", "")
        return table
    for atype, items in anomalies_by_type.items():
        rows.append([f"== {atype}（共 {len(items)} 条）==", "", "", "", ""])
        for a in list(items[:limit_per_type]):
            if isinstance(a, dict):
                ind = a.get("indicator_code", "")
                sev = a.get("severity", "")
                yr = a.get("year", "")
                attr = a.get("attribution_text", "")
            else:
                ind = getattr(a, "indicator_code", "")
                sev = getattr(a, "severity", "")
                yr = getattr(a, "year", "")
                attr = getattr(a, "attribution_text", "")
            band = timeseries_anomaly_module.severity_band(_safe_float(sev))
            rows.append([ind, sev, band, yr, _truncate(attr, 32)])
    return _table_to_plain("异常分类型", headers, rows)


def make_top_table(
    console: Any,
    top_result: Any,
    use_rich: Optional[bool] = None,
) -> Any:
    """渲染 TOP N 不自洽排行榜。"""
    headers = ["#", "指标", "类型", "严重度", "分档", "责任科室", "优先级"]
    rows: list[list[Any]] = []
    for row in top_result.rows:
        rows.append(
            [
                row.rank,
                f"{row.indicator_code} · {row.indicator_name}",
                row.anomaly_type_cn,
                f"{row.max_severity:.1f}",
                timeseries_anomaly_module.severity_band(row.max_severity),
                row.responsible_dept,
                row.fix_priority,
            ]
        )

    if use_rich is None:
        use_rich = _RICH_AVAILABLE and not isinstance(console, _PlainConsole)
    if use_rich:
        table = _RichTable(
            title=f"TOP {top_result.n} 不自洽指标（共扫描 {top_result.total_anomalies_scanned} 条异常）",
            show_lines=False,
        )
        for h in headers:
            table.add_column(h, overflow="fold")
        for r, rd in zip(rows, top_result.rows):
            sev_str = str(r[3])
            color = SEVERITY_COLOR.get(str(rd.max_severity).lower(), "white")
            if isinstance(sev_str, str) and _is_float(sev_str):
                fval = float(sev_str)
                color = (
                    "bold red" if fval >= 8.0
                    else "red" if fval >= 6.0
                    else "yellow" if fval >= 3.0
                    else "cyan"
                )
            table.add_row(
                str(r[0]),
                str(r[1]),
                str(r[2]),
                f"[{color}]{sev_str}[/]",
                str(r[4]),
                str(r[5]),
                f"[bold]{r[6]}[/]",
            )
        return table
    return _table_to_plain(
        f"TOP {top_result.n} 不自洽指标（共扫描 {top_result.total_anomalies_scanned} 条异常）",
        headers,
        rows,
    )


def make_forecast_table(
    console: Any,
    forecast_result: Any,
    limit: int = 20,
    use_rich: Optional[bool] = None,
) -> Any:
    """渲染预测结果表。"""
    headers = ["指标", "指标名", "历史年数", "预测值", "区间下", "区间上", "方法"]
    rows: list[list[Any]] = []
    items = list(forecast_result.forecasts[:limit])
    for f in items:
        rows.append(
            [
                f.indicator_code,
                f.indicator_name or "",
                f"{len(f.history_years)} 年",
                _fmt_num(f.forecast_value),
                _fmt_num(f.lower_bound),
                _fmt_num(f.upper_bound),
                f.method,
            ]
        )

    if use_rich is None:
        use_rich = _RICH_AVAILABLE and not isinstance(console, _PlainConsole)
    if use_rich:
        table = _RichTable(
            title=(
                f"下一年预测 · target={forecast_result.target_year} · "
                f"method={forecast_result.method} · 共 {forecast_result.n_indicators} 个"
                f"（有效 {forecast_result.n_with_history} / 跳过 {forecast_result.n_skipped}）"
            ),
            show_lines=False,
        )
        for h in headers:
            table.add_column(h, overflow="fold")
        for r in rows:
            table.add_row(*[str(x) for x in r])
        return table
    return _table_to_plain(
        f"下一年预测 · target={forecast_result.target_year} · method={forecast_result.method}",
        headers,
        rows,
    )


def make_meta_audit_panel(console: Any, meta_audit_result: Any, use_rich: Optional[bool] = None) -> Any:
    """渲染「工具自检」面板。"""
    content_lines = [
        f"状态: [bold]{meta_audit_result.status}[/]",
        f"指标覆盖: {meta_audit_result.indicator_coverage_pct:.1f}% "
        f"（meta {meta_audit_result.total_indicators_in_meta} / facts {meta_audit_result.total_indicators_in_facts} / 期望 {meta_audit_result.total_indicators_expected}）",
        f"规则触发率: {meta_audit_result.rule_trigger_rate_pct:.1f}% "
        f"（{meta_audit_result.rules_triggered_recently} / {meta_audit_result.total_rules_defined}）",
        f"报告一致性: Jaccard={meta_audit_result.consistency_jaccard:.2f} status={meta_audit_result.consistency_status}",
        f"缺失指标: {len(meta_audit_result.missing_from_facts)} 个",
        f"多余指标: {len(meta_audit_result.extra_in_facts)} 个",
    ]
    notes = meta_audit_result.notes or []
    if notes:
        content_lines.append("Notes:")
        for n in notes:
            content_lines.append(f"  - {n}")

    if use_rich is None:
        use_rich = _RICH_AVAILABLE and not isinstance(console, _PlainConsole)
    if use_rich:
        body = "\n".join(content_lines)
        return _RichPanel(body, title="工具自检 (meta-audit)", border_style="cyan")
    return "== 工具自检 ==\n" + "\n".join(content_lines)


def make_indicator_panel(console: Any, indicator: Any, fact_series: Any = None, use_rich: Optional[bool] = None) -> Any:
    """渲染「单指标详情」面板。"""
    lines = [
        f"编号: {indicator.code}",
        f"名称: {indicator.name}",
        f"维度: {indicator.dimension_cn or indicator.dimension}",
        f"单位: {indicator.unit}",
        f"类型: {indicator.type}",
        f"方向: {indicator.direction}",
        f"公式: {indicator.formula}",
        f"责任科室: {indicator.responsible_dept}",
        f"阈值: {indicator.thresholds}",
        f"卫统引用: {indicator.weitong_ref}",
        f"标签: {indicator.tags}",
    ]
    if fact_series is not None and getattr(fact_series, "rows", None):
        lines.append("--- 历年事实 ---")
        for row in fact_series.rows[:10]:
            lines.append(f"  {row.year}: {row.value} {row.unit or ''}")
        if len(fact_series.rows) > 10:
            lines.append(f"  ... 共 {len(fact_series.rows)} 年")

    if use_rich is None:
        use_rich = _RICH_AVAILABLE and not isinstance(console, _PlainConsole)
    if use_rich:
        return _RichPanel("\n".join(lines), title=f"指标详情 · {indicator.code}", border_style="green")
    return "== 指标详情 ==\n" + "\n".join(lines)


def make_anomaly_tree(
    console: Any,
    anomalies_by_type: dict[str, Sequence[Any]],
    use_rich: Optional[bool] = None,
) -> Any:
    """渲染「异常树」（按类型分枝，列出前若干指标）。"""
    if use_rich is None:
        use_rich = _RICH_AVAILABLE and not isinstance(console, _PlainConsole)
    if use_rich:
        root = _RichTree("异常树（按类型分组）", guide_style="bold bright_blue")
        for atype, items in anomalies_by_type.items():
            branch = root.add(
                f"[{ANOMALY_TYPE_COLOR.get(atype, 'white')}]{atype}[/] · {len(items)} 条"
            )
            for a in list(items[:8]):
                if isinstance(a, dict):
                    ind = a.get("indicator_code", "")
                    sev = a.get("severity", "")
                    yr = a.get("year", "")
                else:
                    ind = getattr(a, "indicator_code", "")
                    sev = getattr(a, "severity", "")
                    yr = getattr(a, "year", "")
                try:
                    sev_f = float(sev)
                    color = (
                        "bold red" if sev_f >= 8.0
                        else "red" if sev_f >= 6.0
                        else "yellow" if sev_f >= 3.0
                        else "cyan"
                    )
                except Exception:
                    color = "white"
                branch.add(f"[{color}]{ind}[/] sev={sev} year={yr}")
            if len(items) > 8:
                branch.add(f"... 还有 {len(items) - 8} 条")
        return root

    # Plain: 文本化树
    lines = ["异常树（按类型分组）"]
    for atype, items in anomalies_by_type.items():
        lines.append(f"  {atype} · {len(items)} 条")
        for a in list(items[:8]):
            if isinstance(a, dict):
                ind = a.get("indicator_code", "")
                sev = a.get("severity", "")
                yr = a.get("year", "")
            else:
                ind = getattr(a, "indicator_code", "")
                sev = getattr(a, "severity", "")
                yr = getattr(a, "year", "")
            lines.append(f"    {ind} sev={sev} year={yr}")
        if len(items) > 8:
            lines.append(f"    ... 还有 {len(items) - 8} 条")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _safe_float(value: Any) -> float:
    try:
        if value is None:
            return 0.0
        f = float(value)
        if f != f:  # NaN
            return 0.0
        return f
    except (TypeError, ValueError):
        return 0.0


def _is_float(value: Any) -> bool:
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def _fmt_num(value: Any) -> str:
    if value is None:
        return "N/A"
    try:
        f = float(value)
        if f != f:
            return "NaN"
        return f"{f:.2f}"
    except (TypeError, ValueError):
        return str(value)


def _truncate(text: Any, max_len: int = 60) -> str:
    s = "" if text is None else str(text)
    if len(s) <= max_len:
        return s
    return s[: max_len - 1] + "…"


def _group_anomalies_by_type(anomalies: Sequence[Any]) -> dict[str, list[Any]]:
    """按 anomaly_type 聚合；空类型归 __unknown__。"""
    out: dict[str, list[Any]] = {}
    for a in anomalies or []:
        if isinstance(a, dict):
            at = a.get("anomaly_type") or "__unknown__"
        else:
            at = getattr(a, "anomaly_type", None) or "__unknown__"
        out.setdefault(str(at), []).append(a)
    return out


# ---------------------------------------------------------------------------
# 子命令实现
# ---------------------------------------------------------------------------


def cmd_run(
    year: int,
    db_path: Path,
    meta_dir: Path,
    reports_dir: Path,
    console: Any,
    *,
    include_meta_audit: bool = True,
    include_forecast: bool = True,
    forecast_method: str = "holt_winters",
    forecast_target_year: Optional[int] = None,
    write_markdown: bool = True,
) -> int:
    """``run`` 子命令实现：完整审计 + Rich 输出。

    返回 0 表示成功，1 表示失败。
    """
    conn = open_db(db_path)
    try:
        # 1. 异常聚合 + 落库
        with _maybe_progress(console, "异常聚合（含 SPC）") as advance:
            agg = timeseries_anomaly_module.aggregate_and_persist(
                conn,
                year,
                meta_dir=str(meta_dir),
                clear_first=True,
            )
            advance()

        anomalies_dicts = [a.to_dict() for a in agg.anomalies]

        # 2. 排行榜
        with _maybe_progress(console, "排行榜生成") as advance:
            top_result = ranking_module.top_inconsistencies(
                anomalies=anomalies_dicts,
                n=10,
                meta_dir=str(meta_dir),
            )
            ranking_module.write_top_inconsistencies_json(top_result, out_dir=str(reports_dir))
            advance()

        # 3. 工具自检
        meta_result = None
        if include_meta_audit:
            with _maybe_progress(console, "工具自检") as advance:
                meta_result = meta_audit_module.self_check(
                    conn,
                    meta_dir=str(meta_dir),
                    recent_years=3,
                )
                meta_audit_module.write_meta_audit_json(meta_result, out_dir=str(reports_dir))
                advance()

        # 4. 预测
        forecast_result = None
        if include_forecast:
            with _maybe_progress(console, f"下一年预测（{forecast_method}）") as advance:
                forecast_result = forecast_module.forecast_all_indicators(
                    conn,
                    target_year=forecast_target_year,
                    method=forecast_method,
                    meta_dir=str(meta_dir),
                )
                forecast_module.write_forecast_json(forecast_result, out_dir=str(reports_dir))
                advance()

        # 5. Markdown 简报
        md_path: Optional[Path] = None
        if write_markdown:
            with _maybe_progress(console, "Markdown 简报") as advance:
                brief = report_module.build_markdown_report(
                    year,
                    out_path=None,
                    conn=conn,
                    top_n=10,
                    meta_dir=str(meta_dir),
                    reports_dir=str(reports_dir),
                    include_forecast=include_forecast,
                    include_meta_audit=include_meta_audit,
                    forecast_method=forecast_method,
                    forecast_target_year=forecast_target_year,
                )
                md_path = Path(brief.out_path)
                advance()

        # ---- 输出 ----
        console.print(
            make_summary_table(
                console,
                year=year,
                total=agg.total,
                by_type=agg.by_type,
                by_band=agg.by_severity_band,
                sections=list(brief.sections) if write_markdown else [],
            )
        )
        grouped = _group_anomalies_by_type(agg.anomalies)
        console.print(make_anomaly_tree(console, grouped))
        console.print(make_severity_table(console, agg.anomalies, limit=20))
        console.print(make_top_table(console, top_result))
        if include_forecast and forecast_result is not None:
            console.print(make_forecast_table(console, forecast_result, limit=15))
        if include_meta_audit and meta_result is not None:
            console.print(make_meta_audit_panel(console, meta_result))

        console.print(
            f"[bold green]✓ 完成[/] · 年份={year} · 异常={agg.total} · "
            f"TOP={top_result.n} · 报告={md_path if md_path else '(未生成)'}"
        )
        return 0
    except Exception as exc:  # noqa: BLE001 - CLI 兜底
        console.print(f"[bold red]✗ run 失败[/] · {type(exc).__name__}: {exc}")
        return 1
    finally:
        conn.close()


def cmd_show_indicator(
    code: str,
    db_path: Path,
    meta_dir: Path,
    console: Any,
) -> int:
    """``show-indicator`` 子命令：查单个指标的元数据 + 历年事实。"""
    try:
        indicator = indicators_meta_module.get_indicator(code, meta_dir=str(meta_dir))
    except Exception as exc:
        console.print(f"[bold red]✗ 指标 {code} 未在 meta 中找到[/] · {exc}")
        return 1

    console.print(make_indicator_panel(console, indicator))

    # 拉历年事实
    try:
        conn = open_db(db_path)
        try:
            cur = conn.cursor()
            cur.execute(
                "SELECT year, value, unit FROM national_kpi_facts "
                "WHERE indicator_code = ? ORDER BY year ASC",
                (code,),
            )
            rows = cur.fetchall()
        finally:
            conn.close()
        if rows:
            # 构造一个简易 fact_series
            fact_series = _SimpleFactSeries(rows=rows)
            console.print(make_indicator_panel(console, indicator, fact_series=fact_series))
        else:
            console.print(f"[yellow]提示[/] · 指标 {code} 在 national_kpi_facts 中无事实")
    except Exception as exc:
        console.print(f"[yellow]提示[/] · 拉事实失败：{exc}")

    return 0


def cmd_meta_audit(
    db_path: Path,
    meta_dir: Path,
    reports_dir: Path,
    console: Any,
    *,
    recent_years: int = 3,
) -> int:
    """``meta-audit`` 子命令：对工具自身做体检。"""
    try:
        conn = open_db(db_path)
        try:
            result = meta_audit_module.self_check(
                conn,
                meta_dir=str(meta_dir),
                recent_years=recent_years,
            )
        finally:
            conn.close()
        meta_audit_module.write_meta_audit_json(result, out_dir=str(reports_dir))
        console.print(make_meta_audit_panel(console, result))
        return 0
    except Exception as exc:
        console.print(f"[bold red]✗ meta-audit 失败[/] · {type(exc).__name__}: {exc}")
        return 1


def cmd_forecast(
    db_path: Path,
    meta_dir: Path,
    reports_dir: Path,
    console: Any,
    *,
    method: str = "holt_winters",
    target_year: Optional[int] = None,
    confidence: float = 1.96,
    indicator_codes: Optional[Sequence[str]] = None,
) -> int:
    """``forecast`` 子命令：预测下一年填报值。"""
    try:
        conn = open_db(db_path)
        try:
            result = forecast_module.forecast_all_indicators(
                conn,
                target_year=target_year,
                method=method,
                confidence=confidence,
                meta_dir=str(meta_dir),
                indicator_codes=indicator_codes,
                skip_empty=True,
            )
        finally:
            conn.close()
        forecast_module.write_forecast_json(result, out_dir=str(reports_dir))
        console.print(make_forecast_table(console, result, limit=20))
        if result.notes:
            console.print("[yellow]Notes[/]:")
            for n in result.notes:
                console.print(f"  - {n}")
        return 0
    except Exception as exc:
        console.print(f"[bold red]✗ forecast 失败[/] · {type(exc).__name__}: {exc}")
        return 1


def cmd_show_top(
    db_path: Path,
    meta_dir: Path,
    reports_dir: Path,
    console: Any,
    *,
    n: int = 10,
    year: Optional[int] = None,
    anomaly_type: Optional[str] = None,
    min_severity: Optional[float] = None,
) -> int:
    """``show-top`` 子命令：展示 TOP N 不自洽排行榜。"""
    try:
        conn = open_db(db_path)
        try:
            result = ranking_module.top_inconsistencies(
                conn=conn,
                n=n,
                year=year,
                anomaly_type=anomaly_type,
                min_severity=min_severity,
                meta_dir=str(meta_dir),
            )
        finally:
            conn.close()
        if result.total_anomalies_scanned == 0:
            console.print(
                f"[yellow]无数据[/] · "
                f"{'year=' + str(year) if year else '所有年份'} "
                f"{'anomaly_type=' + anomaly_type if anomaly_type else ''} "
                f"{'min_severity=' + str(min_severity) if min_severity is not None else ''}"
            )
            return 0
        ranking_module.write_top_inconsistencies_json(result, out_dir=str(reports_dir))
        console.print(make_top_table(console, result))
        # 按优先级概览
        by_priority = result.by_priority
        if by_priority:
            console.print(
                f"优先级分布 · P0={by_priority.get('P0', 0)} "
                f"P1={by_priority.get('P1', 0)} "
                f"P2={by_priority.get('P2', 0)} "
                f"P3={by_priority.get('P3', 0)}"
            )
        return 0
    except Exception as exc:
        console.print(f"[bold red]✗ show-top 失败[/] · {type(exc).__name__}: {exc}")
        return 1


class _SimpleFactSeries:
    """最小 fact_series 替身，给 make_indicator_panel 用。"""

    def __init__(self, rows: Sequence[Any]) -> None:
        self.rows = [_SimpleFactRow(r) for r in rows]


class _SimpleFactRow:
    def __init__(self, row: Any) -> None:
        if isinstance(row, dict):
            self.year = row.get("year")
            self.value = row.get("value")
            self.unit = row.get("unit")
        elif isinstance(row, (tuple, list)) and len(row) >= 3:
            self.year = row[0]
            self.value = row[1]
            self.unit = row[2]
        else:
            self.year = None
            self.value = None
            self.unit = None


def _maybe_progress(console: Any, label: str) -> Any:
    """Rich 可用时返回进度上下文；否则返回一个空 do-nothing 上下文。

    用法::

        with _maybe_progress(console, "异常聚合") as advance:
            do_work()
            advance()
    """
    if _RICH_AVAILABLE and not isinstance(console, _PlainConsole):
        progress = _RichProgress(
            _RichSpinnerColumn(),
            _RichTextColumn(f"[bold]{label}[/]"),
            _RichBarColumn(),
            _RichTextColumn("{task.completed}/{task.total}"),
            _RichTimeElapsedColumn(),
            console=console,
            transient=True,
        )

        class _Ctx:
            def __enter__(self_inner) -> Any:
                progress.start()
                progress.add_task(label, total=1)
                return _advance_fn

            def __exit__(self_inner, exc_type: Any, exc: Any, tb: Any) -> None:
                progress.stop()

        def _advance_fn() -> None:
            # 单步任务，立即标记完成
            try:
                progress.update(progress.task_ids[0], completed=1)
            except Exception:
                pass

        return _Ctx()

    # Plain 退化：直接打印一行
    class _PlainCtx:
        def __enter__(self_inner) -> Any:
            console.print(f"... {label}")
            return _advance_fn_plain

        def __exit__(self_inner, exc_type: Any, exc: Any, tb: Any) -> None:
            pass

    def _advance_fn_plain() -> None:
        console.print(f"... {label} · done")

    return _PlainCtx()


# ---------------------------------------------------------------------------
# Click 主入口
# ---------------------------------------------------------------------------


@click.group(name="national-perf-audit-sentry", help="公立医院国考报表自检工具")
def main_cli() -> None:
    """CLI 主入口：仅作 Click group 容器，逻辑在子命令里。"""


@main_cli.command(name="run")
@click.option("--year", type=int, required=True, help="审计年份（如 2024）")
@click.option("--db", "db_path", default=None, help="SQLite 数据库路径（默认 ./audit.db）")
@click.option("--meta-dir", default=None, help="meta 目录（默认 ./meta）")
@click.option("--reports-dir", default=None, help="报告目录（默认 ./reports）")
@click.option("--no-meta-audit", is_flag=True, help="跳过工具自检")
@click.option("--no-forecast", is_flag=True, help="跳过下一年预测")
@click.option("--forecast-method", default="holt_winters", help="预测方法")
@click.option("--forecast-target-year", type=int, default=None, help="目标年份（缺省=历史末年+1）")
@click.option("--no-markdown", is_flag=True, help="不写 Markdown 简报")
@click.option("--plain", is_flag=True, help="强制 plain 输出（无 Rich 渲染）")
def _cli_run(
    year: int,
    db_path: Optional[str],
    meta_dir: Optional[str],
    reports_dir: Optional[str],
    no_meta_audit: bool,
    no_forecast: bool,
    forecast_method: str,
    forecast_target_year: Optional[int],
    no_markdown: bool,
    plain: bool,
) -> None:
    """跑完整审计（同表+跨表+SPC+排行榜+工具自检+预测+Markdown 简报）。"""
    paths = resolve_paths(db_path, meta_dir, reports_dir)
    console = make_console(force_plain=plain)
    exit_code = cmd_run(
        year,
        paths["db"],
        paths["meta"],
        paths["reports"],
        console,
        include_meta_audit=not no_meta_audit,
        include_forecast=not no_forecast,
        forecast_method=forecast_method,
        forecast_target_year=forecast_target_year,
        write_markdown=not no_markdown,
    )
    sys.exit(exit_code)


@main_cli.command(name="show-indicator")
@click.argument("code")
@click.option("--db", "db_path", default=None, help="SQLite 数据库路径")
@click.option("--meta-dir", default=None, help="meta 目录")
@click.option("--plain", is_flag=True, help="强制 plain 输出")
def _cli_show_indicator(
    code: str,
    db_path: Optional[str],
    meta_dir: Optional[str],
    plain: bool,
) -> None:
    """查看单个指标的元数据 + 历年事实。"""
    paths = resolve_paths(db_path, meta_dir, None)
    console = make_console(force_plain=plain)
    exit_code = cmd_show_indicator(code, paths["db"], paths["meta"], console)
    sys.exit(exit_code)


@main_cli.command(name="meta-audit")
@click.option("--db", "db_path", default=None, help="SQLite 数据库路径")
@click.option("--meta-dir", default=None, help="meta 目录")
@click.option("--reports-dir", default=None, help="报告目录")
@click.option("--recent-years", type=int, default=3, help="近 N 年窗口")
@click.option("--plain", is_flag=True, help="强制 plain 输出")
def _cli_meta_audit(
    db_path: Optional[str],
    meta_dir: Optional[str],
    reports_dir: Optional[str],
    recent_years: int,
    plain: bool,
) -> None:
    """对工具自身做体检（指标覆盖率 + 规则触发率 + 报告一致性）。"""
    paths = resolve_paths(db_path, meta_dir, reports_dir)
    console = make_console(force_plain=plain)
    exit_code = cmd_meta_audit(
        paths["db"], paths["meta"], paths["reports"], console, recent_years=recent_years
    )
    sys.exit(exit_code)


@main_cli.command(name="forecast")
@click.option("--db", "db_path", default=None, help="SQLite 数据库路径")
@click.option("--meta-dir", default=None, help="meta 目录")
@click.option("--reports-dir", default=None, help="报告目录")
@click.option("--method", default="holt_winters", help="预测方法")
@click.option("--target-year", type=int, default=None, help="目标年份")
@click.option("--confidence", type=float, default=1.96, help="置信区间 Z 值")
@click.option("--codes", multiple=True, help="指定指标编号（可多次）")
@click.option("--plain", is_flag=True, help="强制 plain 输出")
def _cli_forecast(
    db_path: Optional[str],
    meta_dir: Optional[str],
    reports_dir: Optional[str],
    method: str,
    target_year: Optional[int],
    confidence: float,
    codes: Sequence[str],
    plain: bool,
) -> None:
    """预测下一年填报值。"""
    paths = resolve_paths(db_path, meta_dir, reports_dir)
    console = make_console(force_plain=plain)
    indicator_codes = list(codes) if codes else None
    exit_code = cmd_forecast(
        paths["db"],
        paths["meta"],
        paths["reports"],
        console,
        method=method,
        target_year=target_year,
        confidence=confidence,
        indicator_codes=indicator_codes,
    )
    sys.exit(exit_code)


@main_cli.command(name="show-top")
@click.option("--db", "db_path", default=None, help="SQLite 数据库路径")
@click.option("--meta-dir", default=None, help="meta 目录")
@click.option("--reports-dir", default=None, help="报告目录")
@click.option("--n", type=int, default=10, help="TOP N（默认 10）")
@click.option("--year", type=int, default=None, help="过滤年份")
@click.option("--type", "anomaly_type", default=None, help="过滤 anomaly_type")
@click.option("--min-severity", type=float, default=None, help="最低严重度阈值")
@click.option("--plain", is_flag=True, help="强制 plain 输出")
def _cli_show_top(
    db_path: Optional[str],
    meta_dir: Optional[str],
    reports_dir: Optional[str],
    n: int,
    year: Optional[int],
    anomaly_type: Optional[str],
    min_severity: Optional[float],
    plain: bool,
) -> None:
    """展示 TOP N 不自洽排行榜。"""
    paths = resolve_paths(db_path, meta_dir, reports_dir)
    console = make_console(force_plain=plain)
    exit_code = cmd_show_top(
        paths["db"],
        paths["meta"],
        paths["reports"],
        console,
        n=n,
        year=year,
        anomaly_type=anomaly_type,
        min_severity=min_severity,
    )
    sys.exit(exit_code)


def main() -> None:
    """脚本入口（``python -m src.cli``）。"""
    main_cli()


if __name__ == "__main__":  # pragma: no cover
    main()
