"""国考 55 项指标元数据加载与查询模块。

提供：
- load_indicators(meta_dir): 读取 meta/indicator_schema.json + meta/kpi_indicators.yaml
- get_indicator(name_or_code): 按编号或名称查询
- list_by_dimension(dim): 按维度过滤
- list_dimensions(): 列出所有维度
- search(query): 按关键词模糊搜索

数据约定：
- indicator_schema.json 是 JSON Schema，仅作校验/参考用途
- kpi_indicators.yaml 是真实数据源（55 项指标）
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml


# 维度中文映射（用于报告/CLI）
DIMENSION_CN = {
    "medical_quality": "医疗质量",
    "operational_efficiency": "运营效率",
    "sustainable_development": "持续发展",
    "satisfaction": "满意度评价",
}

# 中文维度 → 英文 key（用于搜索）
DIMENSION_KEYS = set(DIMENSION_CN.keys())


@dataclass(frozen=True)
class Indicator:
    """单条国考指标元数据。"""

    code: str
    name: str
    dimension: str
    formula: str
    unit: str
    type: str
    direction: str = "target"
    sources: list[dict[str, Any]] = field(default_factory=list)
    thresholds: dict[str, float] = field(default_factory=dict)
    responsible_dept: str = ""
    weitong_ref: str = ""
    version: str = "2024"
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "name": self.name,
            "dimension": self.dimension,
            "formula": self.formula,
            "unit": self.unit,
            "type": self.type,
            "direction": self.direction,
            "sources": list(self.sources),
            "thresholds": dict(self.thresholds),
            "responsible_dept": self.responsible_dept,
            "weitong_ref": self.weitong_ref,
            "version": self.version,
            "tags": list(self.tags),
        }

    @property
    def dimension_cn(self) -> str:
        return DIMENSION_CN.get(self.dimension, self.dimension)

    @property
    def primary_source(self) -> str | None:
        if not self.sources:
            return None
        return self.sources[0].get("source")

    @property
    def lower_threshold(self) -> float | None:
        return self.thresholds.get("min")

    @property
    def upper_threshold(self) -> float | None:
        return self.thresholds.get("max")

    @property
    def target_threshold(self) -> float | None:
        return self.thresholds.get("target")

    def is_out_of_range(self, value: float) -> bool:
        """基于 direction + thresholds 判定是否越界。"""
        lo = self.lower_threshold
        hi = self.upper_threshold
        if self.direction == "higher_better":
            if lo is not None and value < lo:
                return True
            return False
        if self.direction == "lower_better":
            if hi is not None and value > hi:
                return True
            return False
        if self.direction == "target":
            target = self.target_threshold
            if target is None or lo is None or hi is None:
                return False
            return value < lo or value > hi
        return False

    def deviation_from_target(self, value: float) -> float | None:
        target = self.target_threshold
        if target is None or target == 0:
            return None
        return (value - target) / target * 100.0  # 百分比偏差


def _coerce_indicator(raw: dict[str, Any]) -> Indicator:
    """把 YAML 字典条目转成 Indicator。容错处理：sources/thresholds/tags 缺省。"""
    code = raw.get("code", "").strip()
    if not code:
        raise ValueError(f"指标缺少 code: {raw}")
    name = raw.get("name", "").strip()
    if not name:
        raise ValueError(f"指标 {code} 缺少 name")
    dimension = raw.get("dimension", "").strip()
    if dimension not in DIMENSION_KEYS:
        raise ValueError(f"指标 {code} 维度非法：{dimension}")
    return Indicator(
        code=code,
        name=name,
        dimension=dimension,
        formula=raw.get("formula", "").strip(),
        unit=raw.get("unit", ""),
        type=raw.get("type", "ratio"),
        direction=raw.get("direction", "target"),
        sources=list(raw.get("sources") or []),
        thresholds=dict(raw.get("thresholds") or {}),
        responsible_dept=raw.get("responsible_dept", ""),
        weitong_ref=raw.get("weitong_ref", ""),
        version=str(raw.get("version", "2024")),
        tags=list(raw.get("tags") or []),
    )


@lru_cache(maxsize=4)
def _load_cached(meta_dir_str: str) -> dict[str, Indicator]:
    meta_dir = Path(meta_dir_str)
    yaml_path = meta_dir / "kpi_indicators.yaml"
    schema_path = meta_dir / "indicator_schema.json"

    if not yaml_path.exists():
        raise FileNotFoundError(f"指标 YAML 不存在：{yaml_path}")
    if not schema_path.exists():
        # schema 仅用于参考，缺失时给出警告但不阻塞
        pass

    with yaml_path.open("r", encoding="utf-8") as f:
        raw_list = yaml.safe_load(f)
    if raw_list is None:
        raw_list = []
    if not isinstance(raw_list, list):
        raise ValueError(f"kpi_indicators.yaml 顶层必须是列表，得到 {type(raw_list)}")

    indicators: dict[str, Indicator] = {}
    by_code: dict[str, Indicator] = {}
    for raw in raw_list:
        ind = _coerce_indicator(raw)
        if ind.code in by_code:
            raise ValueError(f"指标编号重复：{ind.code}")
        by_code[ind.code] = ind
        indicators[ind.name] = ind  # 按名称索引也建立

    # 用按 code 索引的覆盖 indicators（key 用 code 更稳）
    indicators_by_code = by_code
    # 同时支持按 name 查询：合并到一个 dict，name 映射独立存
    combined: dict[str, Indicator] = {}
    for ind in by_code.values():
        combined[ind.code] = ind
        combined[ind.name] = ind
    return combined


def load_indicators(meta_dir: str | Path | None = None) -> dict[str, Indicator]:
    """加载所有指标，返回 dict（key 为 code 或 name）。

    参数：
        meta_dir: meta 目录路径；默认为本文件同级的 ../meta
    """
    if meta_dir is None:
        meta_dir = Path(__file__).resolve().parent.parent / "meta"
    meta_dir = Path(meta_dir)
    return _load_cached(str(meta_dir))


def get_indicator(name_or_code: str, meta_dir: str | Path | None = None) -> Indicator:
    """按编号（如 K01）或名称查询单条指标，未找到抛 KeyError。"""
    table = load_indicators(meta_dir)
    key = name_or_code.strip()
    if key not in table:
        raise KeyError(f"未找到指标：{name_or_code!r}")
    return table[key]


def list_by_dimension(dimension: str, meta_dir: str | Path | None = None) -> list[Indicator]:
    """按维度返回指标列表，按 code 升序。"""
    table = load_indicators(meta_dir)
    seen: set[str] = set()
    out: list[Indicator] = []
    for ind in table.values():
        if ind.code in seen:
            continue
        if ind.dimension == dimension:
            seen.add(ind.code)
            out.append(ind)
    out.sort(key=lambda i: i.code)
    return out


def list_dimensions(meta_dir: str | Path | None = None) -> list[str]:
    """列出所有出现的维度（按固定顺序）。"""
    table = load_indicators(meta_dir)
    dims: set[str] = set()
    for ind in table.values():
        dims.add(ind.dimension)
    return [d for d in DIMENSION_CN if d in dims]


def search(query: str, meta_dir: str | Path | None = None) -> list[Indicator]:
    """模糊搜索：匹配 code / name / formula / dept / tag，case-insensitive。"""
    table = load_indicators(meta_dir)
    q = query.strip().lower()
    if not q:
        return []
    seen: set[str] = set()
    out: list[Indicator] = []
    for ind in table.values():
        if ind.code in seen:
            continue
        haystack = " ".join(
            [
                ind.code.lower(),
                ind.name.lower(),
                ind.formula.lower(),
                ind.responsible_dept.lower(),
                ind.weitong_ref.lower(),
                " ".join(t.lower() for t in ind.tags),
            ]
        )
        if q in haystack:
            seen.add(ind.code)
            out.append(ind)
    out.sort(key=lambda i: i.code)
    return out


def indicator_count(meta_dir: str | Path | None = None) -> int:
    """返回指标总数（去重后）。"""
    table = load_indicators(meta_dir)
    codes = {ind.code for ind in table.values()}
    return len(codes)


def schema_path(meta_dir: str | Path | None = None) -> Path:
    """返回 indicator_schema.json 的路径。"""
    if meta_dir is None:
        meta_dir = Path(__file__).resolve().parent.parent / "meta"
    return Path(meta_dir) / "indicator_schema.json"


def load_schema(meta_dir: str | Path | None = None) -> dict[str, Any]:
    """读取并解析 JSON Schema 文件（用于校验或文档展示）。"""
    p = schema_path(meta_dir)
    if not p.exists():
        raise FileNotFoundError(f"JSON Schema 不存在：{p}")
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def validate_against_schema(
    indicator: Indicator | dict[str, Any], meta_dir: str | Path | None = None
) -> bool:
    """简单校验：检查必填字段是否齐全（不依赖 jsonschema 库）。

    返回 True 表示通过；False 表示失败。可用于轻量运行时校验。
    说明：
      - unit 允许为空（如 CMI 病例组合指数为无量纲指标）
      - direction 缺省时默认 "target"，允许为空字符串（向旧数据兼容）
    """
    if isinstance(indicator, Indicator):
        data = indicator.to_dict()
    else:
        data = indicator
    required = ["code", "name", "dimension", "formula", "type", "version"]
    for key in required:
        if not data.get(key):
            return False
    # unit 缺省时填 "-"（无量纲）
    if data.get("unit") is None:
        return False
    if data["dimension"] not in DIMENSION_KEYS:
        return False
    if not re.match(r"^[A-Z]\d{2}$", data["code"]):
        return False
    if data["type"] not in {"ratio", "count", "duration", "monetary", "score", "rate"}:
        return False
    return True


def sync_indicators_to_db(conn, meta_dir=None) -> int:
    """把指标元数据写入 SQLite 的 ``indicators`` 表（upsert）。

    依赖 ``db.init_db`` / ``db.get_connection`` 已建表（DDL 须含 ``indicators``）。
    JSON 字段（sources / thresholds / tags）以 JSON 字符串存储，便于跨读。
    返回写入条数。
    """
    import json
    import sqlite3 as _sqlite3  # 仅作类型提示
    from datetime import datetime, timezone

    table = load_indicators(meta_dir)
    by_code: dict[str, Indicator] = {}
    for ind in table.values():
        if ind.code not in by_code:
            by_code[ind.code] = ind

    sql = """
        INSERT INTO indicators (
            code, name, name_cn, dimension, dimension_cn, formula, unit,
            type, direction, sources, thresholds, responsible_dept,
            weitong_ref, version, tags
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(code) DO UPDATE SET
            name              = excluded.name,
            name_cn           = excluded.name_cn,
            dimension         = excluded.dimension,
            dimension_cn      = excluded.dimension_cn,
            formula           = excluded.formula,
            unit              = excluded.unit,
            type              = excluded.type,
            direction         = excluded.direction,
            sources           = excluded.sources,
            thresholds        = excluded.thresholds,
            responsible_dept  = excluded.responsible_dept,
            weitong_ref       = excluded.weitong_ref,
            version           = excluded.version,
            tags              = excluded.tags
    """
    count = 0
    with conn:
        for ind in by_code.values():
            conn.execute(
                sql,
                (
                    ind.code,
                    ind.name,
                    ind.name,
                    ind.dimension,
                    ind.dimension_cn,
                    ind.formula,
                    ind.unit,
                    ind.type,
                    ind.direction,
                    json.dumps(ind.sources, ensure_ascii=False),
                    json.dumps(ind.thresholds, ensure_ascii=False),
                    ind.responsible_dept,
                    ind.weitong_ref,
                    ind.version,
                    json.dumps(ind.tags, ensure_ascii=False),
                ),
            )
            count += 1
    # 抑制 unused imports
    _ = (_sqlite3, datetime, timezone)
    return count