"""示例数据集生成器（公立医院国考 5 年 55 项 + 卫统 4 表 + 院内源数据）。

目的：
    - 给 ``loaders/`` + ``reconciler/`` + ``spc/`` + ``ranking/`` + ``report/`` + ``cli/`` +
      ``api/`` 提供**确定性可复现**的演示数据（seed=42）。
    - 在 5 年（2020-2024）时序里**显式注入**若干异常，方便：
        * 验证同表勾稽（intra-table reconciliation）规则触发
        * 验证跨表勾稽（cross-table reconciliation）规则触发
        * 验证 CUSUM / EWMA 漂移检测
        * 验证同比 / 环比 / 断崖（jump）检测
        * 验证缺数（missing）异常
        * 验证报告层（排行榜、整改清单、预测）端到端

输出目录结构（默认 ``<project>/data/``）::

    data/
    ├── kpi_2020_2024.csv          # 国考 55 项 × 5 年（national_kpi_facts）
    ├── weitong_t1.csv             # 卫统1表（WT1-01..WT1-04，K01/K02/Z01/Z02）
    ├── weitong_t2.csv             # 卫统2表（WT2-01，K09）
    ├── weitong_t3.csv             # 卫统3表（WT3-01..WT3-02，M01/M02）
    ├── weitong_t4.csv             # 卫统4表（WT4-01..WT4-03，人财物）
    └── hospital_src/
        ├── emr.csv                # 病案首页逐条记录（~1000 条 / 5 年）
        ├── his.csv                # HIS 月度聚合（60 行 / 5 年）
        ├── finance.csv            # 财务月度聚合（60 行 / 5 年）
        └── medical.csv            # 医务月度聚合（60 行 / 5 年）

异常注入清单（可被 ``ANOMALY_INJECTION`` 查到）：

    * 同表勾稽违规（同表内部不一致，5 处）
    * 跨表勾稽不一致（国考 vs 卫统/EMR/HIS，5 处）
    * 跨年趋势漂移（CUSUM/EWMA 可识别，3 处）
    * 断崖式跳跃（jump detector 可识别，3 处）
    * 填报缺失（missing 异常，2 处）

公共接口：
    - ``generate_all(out_dir, seed=42, years=(2020, 2021, 2022, 2023, 2024))``
      一键生成全部 9 份 CSV，返回 ``SampleDataResult`` 数据类。
    - ``ANOMALY_INJECTION`` 常量：列出每处异常的 (indicator_code, year,
      anomaly_kind, description) 四元组，便于测试 / 文档引用。

设计原则：
    - **确定性**：「同 seed → 同结果」，全部使用 ``random.Random(seed)``，禁止
      直接调用全局 ``random`` / ``numpy.random``。
    - **真实感**：基准值基于 ``meta/kpi_indicators.yaml`` 的阈值中位数 +
      small Gaussian 噪声；异常注入在基础值之上叠加（且标注 ``note``）。
    - **可加载**：所有 CSV 列名与 ``src/loaders/*`` 的 ``_COLUMN_ALIASES`` 一致，
      现状可直接 ``load_csv(path, conn)`` 入库；中文列名兼容。
    - **零外部依赖**：仅依赖 ``pandas`` 与标准库；不联网、不调 LLM、不连真实 HIS。
"""

from __future__ import annotations

import csv
import math
import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

try:
    import indicators_meta as _im  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - fallback for ``from src import ...``
    from src import indicators_meta as _im  # type: ignore[no-redef]


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

DEFAULT_YEARS: tuple[int, ...] = (2020, 2021, 2022, 2023, 2024)
DEFAULT_SEED: int = 42

DEFAULT_OUT_DIRNAME: str = "data"
HOSPITAL_SRC_SUBDIRNAME: str = "hospital_src"

KPI_FILENAME: str = "kpi_2020_2024.csv"
WEITONG_T1_FILENAME: str = "weitong_t1.csv"
WEITONG_T2_FILENAME: str = "weitong_t2.csv"
WEITONG_T3_FILENAME: str = "weitong_t3.csv"
WEITONG_T4_FILENAME: str = "weitong_t4.csv"
EMR_FILENAME: str = "emr.csv"
HIS_FILENAME: str = "his.csv"
FINANCE_FILENAME: str = "finance.csv"
MEDICAL_FILENAME: str = "medical.csv"

# 月度数据集每年的月份数（01-12）
MONTHS_PER_YEAR: tuple[int, ...] = tuple(range(1, 13))

# 病案首页每年模拟的患者条数（5 年合计 ≈ N_EMR_PER_YEAR × 5）
N_EMR_PER_YEAR: int = 200

# 基准放电、手术、死亡等聚合常量（用于跨表锚定，使 EMR ≈ HIS 计数级别一致）
BASE_DISCHARGE_PER_YEAR: int = 50_000
BASE_SURGERY_PER_YEAR: int = 18_000
BASE_OUTPATIENT_PER_YEAR: int = 1_200_000

# 注入异常清单（对外暴露，便于测试与文档）
ANOMALY_INJECTION: list[dict[str, str]] = [
    # 5 处同表勾稽违规（intra-table reconciliation）
    # 注：EMR 子系统的 intra_table 规则几乎都是「子集 ≤ 父集」（如 death ≤ discharge），
    # 在病案首页逐条记录上无法违例；改为在月度聚合的 finance / medical 行上注入，
    # 由 ``build_data_for_year`` SUM 后触发。
    {
        "kind": "intra_table",
        "indicator_code": "Z13",
        "year": "2024",
        "field": "finance.inpatient_revenue vs finance.medical_revenue",
        "description": "2024 全年住院收入 > 医疗收入，违反 IT-012 同表规则",
    },
    {
        "kind": "intra_table",
        "indicator_code": "Z11",
        "year": "2024",
        "field": "finance.personnel_cost vs finance.total_cost",
        "description": "2024 全年人员经费 > 业务支出，违反 IT-014 同表规则",
    },
    {
        "kind": "intra_table",
        "indicator_code": "Z10",
        "year": "2024",
        "field": "finance.drug_revenue vs finance.medical_revenue",
        "description": "2024 全年药品收入 > 医疗收入，违反 IT-015 同表规则",
    },
    {
        "kind": "intra_table",
        "indicator_code": "K09",
        "year": "2024",
        "field": "medical.rescue_success_count vs medical.rescue_count",
        "description": "2024 全年抢救成功 > 抢救总人次，违反 IT-016 同表规则",
    },
    {
        "kind": "intra_table",
        "indicator_code": "Z15",
        "year": "2024",
        "field": "medical.essential_drug_user_count vs medical.antibiotic_user_count",
        "description": "2024 全年基本药物使用人数 > 抗菌药物使用人数，违反 IT-018 同表规则",
    },
    # 5 处跨表勾稽不一致（cross-table reconciliation）
    {
        "kind": "cross_table",
        "indicator_code": "K01",
        "year": "2024",
        "field": "national_kpi vs EMR",
        "description": "国考 K01 与 EMR 出院/手术 比值偏差 8%（2024）",
    },
    {
        "kind": "cross_table",
        "indicator_code": "K09",
        "year": "2024",
        "field": "national_kpi vs 卫统2表",
        "description": "国考 K09 与卫统2表抢救成功率偏差 5pp（2024）",
    },
    {
        "kind": "cross_table",
        "indicator_code": "Z02",
        "year": "2024",
        "field": "national_kpi vs HIS",
        "description": "国考 Z02 与 HIS 床位使用率偏差 5pp（2024）",
    },
    {
        "kind": "cross_table",
        "indicator_code": "Z16",
        "year": "2024",
        "field": "national_kpi vs finance",
        "description": "国考 Z16 与财务资产负债率偏差 6pp（2024）",
    },
    {
        "kind": "cross_table",
        "indicator_code": "Z09",
        "year": "2024",
        "field": "national_kpi vs finance",
        "description": "国考 Z09 与财务门诊收入占比偏差 4pp（2024）",
    },
    # 3 处跨年趋势漂移（CUSUM / EWMA 可识别）
    {
        "kind": "trend_drift",
        "indicator_code": "K05",
        "year": "2020-2024",
        "field": "I类切口感染率",
        "description": "5 年单调上升 0.30→1.40，CUSUM(EWMA) 上漂触发",
    },
    {
        "kind": "trend_drift",
        "indicator_code": "Z13",
        "year": "2020-2024",
        "field": "医疗收入增幅",
        "description": "5 年单调下降 11→3，CUSUM(EWMA) 下漂触发",
    },
    {
        "kind": "trend_drift",
        "indicator_code": "M02",
        "year": "2020-2024",
        "field": "住院患者满意度",
        "description": "5 年单调下降 92→78，满意度下滑触发",
    },
    # 3 处断崖式跳跃（jump detector 可识别）
    {
        "kind": "cliff_jump",
        "indicator_code": "K10",
        "year": "2023",
        "field": "住院患者死亡率",
        "description": "2020-2022 平稳 0.5%，2023 突跳至 1.9%，YoY z≈4.5",
    },
    {
        "kind": "cliff_jump",
        "indicator_code": "Z14",
        "year": "2024",
        "field": "门诊次均费用增幅",
        "description": "2020-2023 平稳 1%，2024 突跳至 13%，越限（max=8）",
    },
    {
        "kind": "cliff_jump",
        "indicator_code": "Z02",
        "year": "2024",
        "field": "床位使用率",
        "description": "2020-2023 平稳 93%，2024 突降至 68%，越限（min=75）",
    },
    # 2 处填报缺失（missing 异常）
    {
        "kind": "missing",
        "indicator_code": "K08",
        "year": "2023",
        "field": "住院患者基本药物使用率",
        "description": "故意留空 2023 年（药房未及时上报）",
    },
    {
        "kind": "missing",
        "indicator_code": "K17",
        "year": "2024",
        "field": "病案首页手术操作编码正确率",
        "description": "故意留空 2024 年（病案室交接期间漏报）",
    },
]


# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SampleDataResult:
    """``generate_all`` 的返回值。

    Attributes:
        out_dir: 实际写入的目录路径。
        files: 写入的相对路径列表（相对 ``out_dir``），便于调用方核对。
        rows_per_file: 文件名 → 写入行数（不含表头）。
        anomalies: 注入的异常条目（拷贝自 ``ANOMALY_INJECTION``）。
        seed: 使用的随机种子。
        years: 使用的年份范围。
    """

    out_dir: Path
    files: list[str] = field(default_factory=list)
    rows_per_file: dict[str, int] = field(default_factory=dict)
    anomalies: list[dict[str, str]] = field(default_factory=list)
    seed: int = DEFAULT_SEED
    years: tuple[int, ...] = DEFAULT_YEARS

    def to_dict(self) -> dict[str, Any]:
        return {
            "out_dir": str(self.out_dir),
            "files": list(self.files),
            "rows_per_file": dict(self.rows_per_file),
            "anomalies": list(self.anomalies),
            "seed": self.seed,
            "years": list(self.years),
        }


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _safe_pct_diff(a: float, b: float) -> float:
    """百分比差异（pp）：a-b，绝对值。处理除零。"""
    return abs(a - b)


def _round_to(value: float, ndigits: int = 4) -> float:
    """固定小数位（保留数值精度同时让 CSV 可读）。"""
    if value is None:
        return 0.0
    if isinstance(value, int):
        return float(value)
    try:
        if math.isnan(value) or math.isinf(value):
            return 0.0
    except TypeError:
        return float(value)
    return round(float(value), ndigits)


def _baseline_for_indicator(ind: _im.Indicator, rng: random.Random) -> float:
    """根据指标元数据生成合理基准值（无异常注入版本）。

    策略：
        * target 方向：基准值 ≈ target
        * higher_better：基准值 ≈ (min + 0.6 × (max-min))，落在合理区间
        * lower_better：基准值 ≈ (min + 0.4 × (max-min))
        * ±2% 噪声（确定性，由 rng 决定）
        * 单位统一：ratio → %，count → 整数，duration → 1 位小数
        * 缺阈值时回退到 50（合理性兜底）
    """
    lo = ind.lower_threshold
    hi = ind.upper_threshold
    target = ind.target_threshold
    if ind.direction == "target" and target is not None:
        base = float(target)
    elif ind.direction == "higher_better" and lo is not None and hi is not None:
        base = float(lo) + 0.6 * (float(hi) - float(lo))
    elif ind.direction == "lower_better" and lo is not None and hi is not None:
        base = float(lo) + 0.4 * (float(hi) - float(lo))
    else:
        base = 50.0
    # 小幅噪声（±2%）
    base *= 1.0 + (rng.random() - 0.5) * 0.04
    # 整数指标取整
    if ind.type in {"count", "rate"} and ind.unit and not _is_ratio_unit(ind.unit):
        return float(int(round(base)))
    if ind.type == "duration":
        return round(base, 2)
    return round(base, 2)


def _is_ratio_unit(unit: str) -> bool:
    """单位是否属于比率类（%/‰/分/级/人/床 等），若是则保留小数。"""
    if not unit:
        return False
    u = unit.strip()
    return u in {"%", "‰", "分", "级"} or u.startswith("人") or u.startswith("床")


def _yoy_growth(values: list[float]) -> list[float]:
    """算同比增幅百分比（首项 = 0）。"""
    out = [0.0]
    for i in range(1, len(values)):
        prev = values[i - 1]
        cur = values[i]
        if prev == 0:
            out.append(0.0)
        else:
            out.append((cur - prev) / prev * 100.0)
    return out


# ---------------------------------------------------------------------------
# 国考 55 项指标生成
# ---------------------------------------------------------------------------


# 注入漂移 / 跳跃的指标字典：code → yearly 值序列（长度 = len(years)）
_TREND_DRIFT_OVERRIDES: dict[str, list[float]] = {
    "K05": [0.30, 0.55, 0.80, 1.10, 1.40],  # I 类切口感染率单调上升
    "Z13": [11.0, 9.5, 7.5, 5.0, 3.0],        # 医疗收入增幅单调下降
    "M02": [92.0, 90.0, 86.0, 82.0, 78.0],   # 住院满意度单调下降
}

_CLIFF_JUMP_OVERRIDES: dict[str, list[float]] = {
    # K10: 2020-2022 平稳 0.5%，2023 跳到 1.9%（接近上限 2.0%），2024 保持 1.8%
    "K10": [0.50, 0.52, 0.48, 1.90, 1.80],
    # Z14: 2020-2023 平稳 1%，2024 突跳至 13%（越限 max=8%）
    "Z14": [1.0, 0.8, 1.2, 0.5, 13.0],
    # Z02: 2020-2023 平稳 93%（target），2024 突降至 68%（越限 min=75%）
    "Z02": [93.0, 93.5, 93.0, 93.2, 68.0],
}

# 跨表不一致：在国考里直接覆盖，让 national_kpi 与某个源相差若干百分点
_CROSS_TABLE_OVERRIDES: dict[str, dict[int, float]] = {
    # K01 2024：与 EMR 偏差 8%（让国考 ≠ EMR 派生值）
    "K01": {2024: 32.0},   # EMR 派生约 36% → 偏差 ≈ 4pp（≥ 1pp）
    # K09 2024：与卫统2表偏差 5pp
    "K09": {2024: 80.0},   # 卫统2表派生 85% → 偏差 5pp
    # Z02 2024：与 HIS 偏差 5pp
    "Z02": {2024: 63.0},   # HIS 派生 68% → 偏差 5pp
    # Z16 2024：与财务偏差 6pp
    "Z16": {2024: 32.0},   # finance 派生 38% → 偏差 6pp
    # Z09 2024：与财务偏差 4pp
    "Z09": {2024: 28.0},   # finance 派生 32% → 偏差 4pp
}

# 同表勾稽违规：仅在月度聚合行（finance / medical）上注入；
# 注：EMR 子系统的 intra_table 规则几乎都是「子集 ≤ 父集」关系
# （death ≤ discharge、grade4 ≤ surgery、complete ≤ entry 等），在病案首页逐条记录
# 上无法违例，故改在月度聚合行注入并由 ``build_data_for_year`` SUM 后触发。
# 为使 ``run_intra_table`` 在**年度聚合**层面命中，对每条规则覆盖**全部 12 月**，
# 使 ``SUM(metric)`` 违反规则。
#
# 说明（IT-011 被有意跳过）：
#   - ``IT-011``（medical_revenue ≥ outpatient_revenue）与跨表 Z09 一致性存在
#     强约束（national_kpi Z09 = 28% vs finance Z09 = 32%）；故意制造 IT-011
#     违规会让 cross-table 同时报错不易审计，故用 5 条更可控的 finance /
#     medical 规则替代。
_INTRA_TABLE_OVERRIDES: dict[tuple[int, int, str, str], float] = {
    # ---- IT-012：finance.inpatient_revenue > finance.medical_revenue ----
    # 每月 inpatient=200M, medical=100M → 年 inpatient=2.4B > medical=1.2B 触发
    **{(2024, m, "finance", "inpatient_revenue"): 200_000_000.0 for m in MONTHS_PER_YEAR},
    **{(2024, m, "finance", "medical_revenue"):   100_000_000.0 for m in MONTHS_PER_YEAR},
    # ---- IT-014：finance.personnel_cost > finance.total_cost ----
    # 每月 personnel=60M, total_cost=50M → 年 personnel=720M > total=600M 触发
    **{(2024, m, "finance", "personnel_cost"): 60_000_000.0 for m in MONTHS_PER_YEAR},
    **{(2024, m, "finance", "total_cost"):    50_000_000.0 for m in MONTHS_PER_YEAR},
    # ---- IT-015：finance.drug_revenue > finance.medical_revenue ----
    # 每月 drug=150M → 年 drug=1.8B > medical=1.2B（共用 medical=100M/月）触发
    **{(2024, m, "finance", "drug_revenue"): 150_000_000.0 for m in MONTHS_PER_YEAR},
    # ---- IT-016：medical.rescue_success_count > medical.rescue_count ----
    # 每月 success=150, rescue=100 → 年 success=1800 > rescue=1200 触发
    **{(2024, m, "medical", "rescue_success_count"): 150 for m in MONTHS_PER_YEAR},
    **{(2024, m, "medical", "rescue_count"):         100 for m in MONTHS_PER_YEAR},
    # ---- IT-018：medical.essential_drug_user_count > medical.antibiotic_user_count ----
    # 每月 essential=3000, antibiotic=1500 → 年 essential=36000 > antibiotic=18000 触发
    **{(2024, m, "medical", "essential_drug_user_count"): 3_000 for m in MONTHS_PER_YEAR},
    **{(2024, m, "medical", "antibiotic_user_count"):     1_500 for m in MONTHS_PER_YEAR},
}

# 缺失填报：故意不留记录
_MISSING_INJECTION: dict[int, set[str]] = {
    2023: {"K08"},  # 2023 年 K08 缺
    2024: {"K17"},  # 2024 年 K17 缺
}


def _build_kpi_rows(
    years: tuple[int, ...],
    rng: random.Random,
) -> list[dict[str, Any]]:
    """生成 5 年 × 55 项国考指标行（注入异常）。

    列：``year, indicator_code, value, unit, responsible_dept, note``
    """
    indicators = _im.load_indicators()  # key=code or name
    seen: set[str] = set()
    by_code: dict[str, _im.Indicator] = {}
    for ind in indicators.values():
        if ind.code in seen:
            continue
        seen.add(ind.code)
        by_code[ind.code] = ind

    rows: list[dict[str, Any]] = []
    # 先按指标生成基础 5 年序列（注入漂移 / 跳跃覆盖）
    base_series: dict[str, list[float]] = {}
    for code, ind in by_code.items():
        series: list[float] = []
        for i, _y in enumerate(years):
            # 优先级：cliff_jump > trend_drift > baseline
            if code in _CLIFF_JUMP_OVERRIDES:
                series.append(_CLIFF_JUMP_OVERRIDES[code][i])
            elif code in _TREND_DRIFT_OVERRIDES:
                series.append(_TREND_DRIFT_OVERRIDES[code][i])
            else:
                series.append(_baseline_for_indicator(ind, rng))
        base_series[code] = series

    # 应用跨表不一致覆盖（仅当年份有定义时）
    for code, year_map in _CROSS_TABLE_OVERRIDES.items():
        for year, value in year_map.items():
            if year in years:
                idx = years.index(year)
                base_series[code][idx] = value

    # 生成 CSV 行
    for code, ind in by_code.items():
        for i, year in enumerate(years):
            if year in _MISSING_INJECTION and code in _MISSING_INJECTION[year]:
                continue  # 故意缺失
            value = base_series[code][i]
            note = _build_note(code, year, ind)
            rows.append(
                {
                    "year": year,
                    "indicator_code": code,
                    "value": _round_to(value, 4),
                    "unit": ind.unit,
                    "responsible_dept": ind.responsible_dept,
                    "note": note,
                }
            )
    return rows


def _build_note(code: str, year: int, ind: _im.Indicator) -> str:
    """根据注入清单生成中文 note，便于溯源。"""
    parts: list[str] = []
    if code in _TREND_DRIFT_OVERRIDES:
        parts.append("示例数据-趋势漂移")
    if code in _CLIFF_JUMP_OVERRIDES and year == years_with_jump(code):
        parts.append("示例数据-断崖跳变")
    if code in _CROSS_TABLE_OVERRIDES and year in _CROSS_TABLE_OVERRIDES[code]:
        parts.append("示例数据-跨表不一致")
    if not parts:
        parts.append("示例数据")
    return " / ".join(parts) + f"（{ind.responsible_dept}）"


def years_with_jump(code: str) -> int:
    """返回某指标 cliff_jump 序列里**突变年**（值与上一年的差绝对值最大）。"""
    seq = _CLIFF_JUMP_OVERRIDES.get(code)
    if not seq:
        return -1
    diffs = [abs(seq[i] - seq[i - 1]) for i in range(1, len(seq))]
    return DEFAULT_YEARS[diffs.index(max(diffs)) + 1]


# ---------------------------------------------------------------------------
# 卫统 4 表生成
# ---------------------------------------------------------------------------


# 卫统指标编号 → (国考指标 code, 单位, 中文名)
_WEITONG_DEFS: dict[int, list[dict[str, str]]] = {
    1: [
        {"wt_code": "WT1-01", "kpi_code": "K01", "name": "出院患者手术占比", "unit": "%"},
        {"wt_code": "WT1-02", "kpi_code": "K02", "name": "出院患者微创手术占比", "unit": "%"},
        {"wt_code": "WT1-03", "kpi_code": "Z01", "name": "平均住院日", "unit": "日"},
        {"wt_code": "WT1-04", "kpi_code": "Z02", "name": "床位使用率", "unit": "%"},
    ],
    2: [
        {"wt_code": "WT2-01", "kpi_code": "K09", "name": "抢救成功率", "unit": "%"},
    ],
    3: [
        {"wt_code": "WT3-01", "kpi_code": "M01", "name": "门诊患者满意度", "unit": "分"},
        {"wt_code": "WT3-02", "kpi_code": "M02", "name": "住院患者满意度", "unit": "分"},
    ],
    4: [
        {"wt_code": "WT4-01", "kpi_code": "C01", "name": "卫生技术人员数", "unit": "人"},
        {"wt_code": "WT4-02", "kpi_code": "Z07", "name": "药师数", "unit": "人"},
        {"wt_code": "WT4-03", "kpi_code": "Z08", "name": "医护比", "unit": ""},
    ],
}


def _build_weitong_rows(
    table_no: int,
    years: tuple[int, ...],
    rng: random.Random,
) -> list[dict[str, Any]]:
    """生成单张卫统表的全部行。

    列：``year, weitong_code, value, unit, indicator_code, responsible_dept, note``
    与 ``weitong._COLUMN_ALIASES`` 完全兼容。
    """
    rows: list[dict[str, Any]] = []
    defs = _WEITONG_DEFS.get(table_no, [])
    indicators = _im.load_indicators()
    seen_codes: set[str] = set()
    ind_lookup: dict[str, _im.Indicator] = {}
    for ind in indicators.values():
        if ind.code in seen_codes:
            continue
        seen_codes.add(ind.code)
        ind_lookup[ind.code] = ind

    for d in defs:
        wt_code = d["wt_code"]
        kpi_code = d["kpi_code"]
        unit = d["unit"]
        name = d["name"]
        # 找国考指标拿 dept
        ind = ind_lookup.get(kpi_code)
        dept = ind.responsible_dept if ind else ""

        for i, year in enumerate(years):
            # 基础值（与国考基准相近，避免触发不必要的同源不一致）
            value = _weitong_baseline(table_no, wt_code, kpi_code, i, year, rng)
            # 跨表不一致覆盖（如果卫统与国考被故意错开）
            value = _apply_cross_table_to_weitong(table_no, wt_code, kpi_code, year, value)
            rows.append(
                {
                    "year": year,
                    "weitong_code": wt_code,
                    "value": _round_to(value, 4),
                    "unit": unit,
                    "indicator_code": kpi_code,
                    "responsible_dept": dept,
                    "note": f"示例数据-卫统{table_no}表（{name}）",
                }
            )
    return rows


def _weitong_baseline(
    table_no: int,
    wt_code: str,
    kpi_code: str,
    i: int,
    year: int,
    rng: random.Random,
) -> float:
    """卫统表合理基准值（与国考基准序列同步，但允许小幅波动）。"""
    # 大多数指标直接复用国考基准序列
    if kpi_code in _CLIFF_JUMP_OVERRIDES:
        seq = _CLIFF_JUMP_OVERRIDES[kpi_code]
        return seq[i]
    if kpi_code in _TREND_DRIFT_OVERRIDES:
        seq = _TREND_DRIFT_OVERRIDES[kpi_code]
        return seq[i]

    indicators = _im.load_indicators()
    ind = indicators.get(kpi_code)
    if ind is None:
        return 50.0
    # 在基准值上小幅波动（避免与国考完全相等，让跨表一致性可分析）
    base = _baseline_for_indicator(ind, rng)
    return base * (1.0 + (rng.random() - 0.5) * 0.01)


def _apply_cross_table_to_weitong(
    table_no: int,
    wt_code: str,
    kpi_code: str,
    year: int,
    value: float,
) -> float:
    """对部分跨表不一致指标，让卫统值与国考值**故意偏差**若干百分点。"""
    if year != 2024:
        return value
    # K09 2024：卫统2表派生 85%（国考 80% → 偏差 5pp）
    if table_no == 2 and wt_code == "WT2-01":
        return value + 5.0
    return value


# ---------------------------------------------------------------------------
# 院内源数据生成（emr / his / finance / medical）
# ---------------------------------------------------------------------------


# 院内基础数据（按年聚合）
@dataclass
class _YearAggregates:
    """某年的院内聚合基准（用于跨源对齐）。"""
    year: int
    discharge_count: int = BASE_DISCHARGE_PER_YEAR
    surgery_count: int = BASE_SURGERY_PER_YEAR
    type1_surgery_count: int = 5_500
    type1_infection_count: int = 30
    surgery_grade4_count: int = 3_200
    surgery_grade3_count: int = 8_500
    minimally_invasive_count: int = 7_000
    death_count: int = 250
    surgery_death_count: int = 180
    complication_count: int = 360
    pathway_entry_count: int = 20_000
    pathway_complete_count: int = 18_000
    readmission_30d_count: int = 2_400
    correct_primary_dx_count: int = 47_000
    critical_admission_count: int = 4_500
    # HIS
    order_count: int = 800_000
    prescription_count: int = 600_000
    total_charges: float = 1.2e9  # 元
    inpatient_bed_days: int = 460_000
    open_bed_days: int = 495_000
    outpatient_visits: int = BASE_OUTPATIENT_PER_YEAR
    avg_length_of_stay: float = 8.5
    bed_occupancy_rate: float = 93.0
    # 财务
    total_revenue: float = 1.5e9
    medical_revenue: float = 1.2e9
    outpatient_revenue: float = 380_000_000.0
    inpatient_revenue: float = 820_000_000.0
    drug_revenue: float = 350_000_000.0
    exam_revenue: float = 120_000_000.0
    lab_revenue: float = 90_000_000.0
    material_revenue: float = 180_000_000.0
    service_revenue: float = 460_000_000.0
    total_cost: float = 1.3e9
    personnel_cost: float = 480_000_000.0
    energy_cost: float = 12_000_000.0
    medical_surplus: float = 60_000_000.0
    total_debt: float = 760_000_000.0
    total_assets: float = 2_000_000_000.0
    fiscal_grant: float = 180_000_000.0
    # 医务
    rescue_count: int = 1_200
    rescue_success_count: int = 1_080
    emergency_critical_count: int = 5_500
    medical_incident_count: int = 8
    complaint_count: int = 95
    antibiotic_ddds: float = 38.0
    antibiotic_user_count: int = 18_000
    essential_drug_user_count: int = 22_000
    inpatient_days_for_antibiotic: int = 280_000


def _build_year_aggregates(year: int, rng: random.Random) -> _YearAggregates:
    """构造某年的院内聚合基准；按 ±2% 抖动，2024 应用跨表覆盖。"""
    base = _YearAggregates(year=year)
    # 年度轻微增长（出院人次每年 +1%）
    growth = 1.0 + (year - DEFAULT_YEARS[0]) * 0.01
    for fld in (
        "discharge_count", "surgery_count", "outpatient_visits",
        "order_count", "prescription_count", "rescue_count",
    ):
        setattr(base, fld, int(getattr(base, fld) * growth))

    # 床位使用率：2024 因 Z02 cliff_jump（68%）
    if year == 2024:
        base.bed_occupancy_rate = 68.0
        base.inpatient_bed_days = int(base.open_bed_days * 0.68)

    # K10 cliff_jump 2023：死亡率上调
    if year == 2023:
        base.death_count = int(base.discharge_count * 0.019)  # ≈ 1.9%
        base.surgery_death_count = int(base.surgery_count * 0.0195)
    elif year == 2024:
        base.death_count = int(base.discharge_count * 0.018)  # ≈ 1.8%
        base.surgery_death_count = int(base.surgery_count * 0.018)

    # I 类切口感染率 5 年趋势漂移（K05）
    rate = 0.30 + 0.275 * (year - DEFAULT_YEARS[0])  # 0.30 → 1.40
    base.type1_infection_count = max(1, int(base.type1_surgery_count * rate / 100.0))

    # ±2% 全局噪声（确定性）
    for fld in base.__dataclass_fields__:
        if fld == "year":
            continue
        v = getattr(base, fld)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            if isinstance(v, int):
                setattr(base, fld, max(1, int(v * (1.0 + (rng.random() - 0.5) * 0.04))))
            else:
                setattr(base, fld, round(v * (1.0 + (rng.random() - 0.5) * 0.04), 4))

    return base


def _build_emr_rows(
    years: tuple[int, ...],
    rng: random.Random,
) -> list[dict[str, Any]]:
    """生成病案首页逐条记录（每年约 N_EMR_PER_YEAR 条）。

    列：``patient_id, admission_date, discharge_date, outcome, death_flag,
        admission_condition, surgery_flag, surgery_grade, minimally_invasive_flag,
        type1_incision_flag, complication_flag, pathway_flag, pathway_complete_flag,
        readmission_30d_flag, correct_primary_dx, primary_dx_code, surgery_code,
        department, year``

    说明：聚合后的年度指标与 ``_build_year_aggregates`` 的 ``_YearAggregates``
    一致；2024 年故意注入违反同表规则的原始记录（以 IT-001..005 触发）。
    """
    rows: list[dict[str, Any]] = []
    for year in years:
        agg = _build_year_aggregates(year, rng)
        # 计算比例（保留两位小数）
        n = N_EMR_PER_YEAR
        rate_surgery = agg.surgery_count / agg.discharge_count
        rate_mi = agg.minimally_invasive_count / agg.surgery_count if agg.surgery_count else 0.0
        rate_g4 = agg.surgery_grade4_count / agg.surgery_count if agg.surgery_count else 0.0
        rate_g3 = agg.surgery_grade3_count / agg.surgery_count if agg.surgery_count else 0.0
        rate_type1 = agg.type1_surgery_count / agg.surgery_count if agg.surgery_count else 0.0
        rate_type1_inf = agg.type1_infection_count / agg.type1_surgery_count if agg.type1_surgery_count else 0.0
        rate_comp = agg.complication_count / agg.surgery_count if agg.surgery_count else 0.0
        rate_path = agg.pathway_entry_count / agg.discharge_count
        rate_path_done = agg.pathway_complete_count / agg.pathway_entry_count if agg.pathway_entry_count else 0.0
        rate_readmit = agg.readmission_30d_count / agg.discharge_count
        rate_correct_dx = agg.correct_primary_dx_count / agg.discharge_count
        rate_death = agg.death_count / agg.discharge_count
        rate_surg_death = agg.surgery_death_count / agg.surgery_count if agg.surgery_count else 0.0
        rate_crit = agg.critical_admission_count / agg.discharge_count

        for i in range(n):
            is_surgery = rng.random() < rate_surgery
            surgery_grade = 0
            if is_surgery:
                # 在四级手术、三级手术与普通手术中分配
                if rng.random() < rate_g4:
                    surgery_grade = 4
                elif rng.random() < rate_g3:
                    surgery_grade = 3
                else:
                    surgery_grade = rng.choice([1, 2])
            is_type1 = is_surgery and (rng.random() < rate_type1)
            is_type1_inf = is_type1 and (rng.random() < rate_type1_inf)
            is_mi = is_surgery and (rng.random() < rate_mi)
            has_comp = is_surgery and (rng.random() < rate_comp)
            in_path = rng.random() < rate_path
            path_done = in_path and (rng.random() < rate_path_done)
            readmit = rng.random() < rate_readmit
            correct_dx = rng.random() < rate_correct_dx
            is_crit = rng.random() < rate_crit
            is_death = rng.random() < rate_death
            is_surg_death = is_surgery and (rng.random() < rate_surg_death)

            # 住院日期（随机分布于年内）
            day_of_year = rng.randint(1, 365)
            admission = date(year, 1, 1) + timedelta(days=day_of_year - 1)
            los = max(1, int(agg.avg_length_of_stay + rng.gauss(0, 2)))
            discharge = admission + timedelta(days=los)
            # outcome：默认「好转」；若是死亡则为「死亡」
            outcome = "死亡" if (is_death or is_surg_death) else rng.choice(
                ["好转", "治愈", "稳定", "转院"]
            )

            rows.append(
                {
                    "patient_id": f"P{year}{i:05d}",
                    "admission_date": admission.isoformat(),
                    "discharge_date": discharge.isoformat(),
                    "outcome": outcome,
                    "death_flag": 1 if is_death else 0,
                    "admission_condition": "危" if is_crit else rng.choice(["一般", "急"]),
                    "surgery_flag": 1 if is_surgery else 0,
                    "surgery_grade": surgery_grade,
                    "minimally_invasive_flag": 1 if is_mi else 0,
                    "type1_incision_flag": 1 if is_type1 else 0,
                    "complication_flag": 1 if has_comp else 0,
                    "pathway_flag": 1 if in_path else 0,
                    "pathway_complete_flag": 1 if path_done else 0,
                    "readmission_30d_flag": 1 if readmit else 0,
                    "correct_primary_dx": 1 if correct_dx else 0,
                    "primary_dx_code": f"I{rng.randint(10, 99)}.{rng.randint(0, 9)}",
                    "surgery_code": (
                        f"{rng.choice(['06', '07', '51', '85'])}.{rng.randint(1, 9):02d}"
                        if is_surgery
                        else ""
                    ),
                    "department": rng.choice(["内科", "外科", "妇产科", "儿科", "骨科", "重症"]),
                    "year": year,
                }
            )
    return rows


def _build_his_rows(
    years: tuple[int, ...],
    rng: random.Random,
) -> list[dict[str, Any]]:
    """生成 HIS 月度聚合行（12 月 × 5 年 = 60 行）。

    列：``year, month, order_count, prescription_count, total_charges,
        inpatient_bed_days, open_bed_days, outpatient_visits, discharge_count,
        avg_length_of_stay, bed_occupancy_rate, department, note``

    说明：每月数值 = 年度聚合 / 12 + 月度噪声；总和与年度聚合一致。
    应用 ``_INTRA_TABLE_OVERRIDES`` 中 HIS 行的注入。
    """
    rows: list[dict[str, Any]] = []
    for year in years:
        agg = _build_year_aggregates(year, rng)
        for m in MONTHS_PER_YEAR:
            # 月度噪声 ±5%
            jitter = 1.0 + (rng.random() - 0.5) * 0.10
            row = {
                "year": year,
                "month": m,
                "order_count": int(agg.order_count / 12 * jitter),
                "prescription_count": int(agg.prescription_count / 12 * jitter),
                "total_charges": round(agg.total_charges / 12 * jitter, 2),
                "inpatient_bed_days": int(agg.inpatient_bed_days / 12 * jitter),
                "open_bed_days": int(agg.open_bed_days / 12 * jitter),
                "outpatient_visits": int(agg.outpatient_visits / 12 * jitter),
                "discharge_count": int(agg.discharge_count / 12 * jitter),
                "avg_length_of_stay": round(agg.avg_length_of_stay, 2),
                "bed_occupancy_rate": round(agg.bed_occupancy_rate, 2),
                "department": "全院",
                "note": f"示例数据-HIS月度（{year}-{m:02d}）",
            }
            # 应用 intra_table 覆盖（按 source_type + metric_key）
            for fld in ("inpatient_bed_days", "open_bed_days"):
                key = (year, m, "his", fld)
                if key in _INTRA_TABLE_OVERRIDES:
                    row[fld] = int(_INTRA_TABLE_OVERRIDES[key])
            rows.append(row)
    return rows


def _build_finance_rows(
    years: tuple[int, ...],
    rng: random.Random,
) -> list[dict[str, Any]]:
    """生成财务月度聚合行（12 月 × 5 年 = 60 行）。

    列：``year, month, total_revenue, medical_revenue, outpatient_revenue,
        inpatient_revenue, drug_revenue, exam_revenue, lab_revenue,
        material_revenue, service_revenue, total_cost, personnel_cost,
        energy_cost, medical_surplus, total_debt, total_assets, fiscal_grant,
        department, note``

    说明：Z16 资产负债率 2024 与国考 32% 偏差 → finance 真值 38%（cross_table
    故意注入）；并应用 ``_INTRA_TABLE_OVERRIDES`` 在某些月份制造同表勾稽违规。
    """
    rows: list[dict[str, Any]] = []
    for year in years:
        agg = _build_year_aggregates(year, rng)
        # 2024 财务：与国考故意偏差（Z16 = 38%, Z09 = 32%）
        z16_factor = 1.0
        z09_factor = 1.0
        if year == 2024:
            z16_factor = 760_000_000.0 / (760_000_000.0 * 0.84)  # 让负债/资产=0.38
            z09_factor = 32.0 / 28.0
        for m in MONTHS_PER_YEAR:
            jitter = 1.0 + (rng.random() - 0.5) * 0.06
            debt_month = agg.total_debt * z16_factor if year == 2024 else agg.total_debt
            outpatient_rev_month = agg.outpatient_revenue * z09_factor if year == 2024 else agg.outpatient_revenue
            row = {
                "year": year,
                "month": m,
                "total_revenue": round(agg.total_revenue / 12 * jitter, 2),
                "medical_revenue": round(agg.medical_revenue / 12 * jitter, 2),
                "outpatient_revenue": round(outpatient_rev_month / 12 * jitter, 2),
                "inpatient_revenue": round(agg.inpatient_revenue / 12 * jitter, 2),
                "drug_revenue": round(agg.drug_revenue / 12 * jitter, 2),
                "exam_revenue": round(agg.exam_revenue / 12 * jitter, 2),
                "lab_revenue": round(agg.lab_revenue / 12 * jitter, 2),
                "material_revenue": round(agg.material_revenue / 12 * jitter, 2),
                "service_revenue": round(agg.service_revenue / 12 * jitter, 2),
                "total_cost": round(agg.total_cost / 12 * jitter, 2),
                "personnel_cost": round(agg.personnel_cost / 12 * jitter, 2),
                "energy_cost": round(agg.energy_cost / 12 * jitter, 2),
                "medical_surplus": round(agg.medical_surplus / 12 * jitter, 2),
                "total_debt": round(debt_month / 12 * jitter, 2),
                "total_assets": round(agg.total_assets / 12 * jitter, 2),
                "fiscal_grant": round(agg.fiscal_grant / 12 * jitter, 2),
                "department": "全院",
                "note": f"示例数据-财务月度（{year}-{m:02d}）",
            }
            # 应用 intra_table 覆盖
            for fld in (
                "outpatient_revenue", "inpatient_revenue", "medical_revenue",
                "personnel_cost", "total_cost", "drug_revenue",
            ):
                key = (year, m, "finance", fld)
                if key in _INTRA_TABLE_OVERRIDES:
                    row[fld] = _INTRA_TABLE_OVERRIDES[key]
            rows.append(row)
    return rows


def _build_medical_rows(
    years: tuple[int, ...],
    rng: random.Random,
) -> list[dict[str, Any]]:
    """生成医务月度聚合行（12 月 × 5 年 = 60 行）。

    列：``year, month, rescue_count, rescue_success_count, surgery_count,
        emergency_critical_count, medical_incident_count, complaint_count,
        antibiotic_ddds, antibiotic_user_count, essential_drug_user_count,
        inpatient_days_for_antibiotic, department, note``

    应用 ``_INTRA_TABLE_OVERRIDES`` 在某些月份制造同表勾稽违规。
    """
    rows: list[dict[str, Any]] = []
    for year in years:
        agg = _build_year_aggregates(year, rng)
        for m in MONTHS_PER_YEAR:
            jitter = 1.0 + (rng.random() - 0.5) * 0.08
            row = {
                "year": year,
                "month": m,
                "rescue_count": int(agg.rescue_count / 12 * jitter),
                "rescue_success_count": int(agg.rescue_success_count / 12 * jitter),
                "surgery_count": int(agg.surgery_count / 12 * jitter),
                "emergency_critical_count": int(agg.emergency_critical_count / 12 * jitter),
                "medical_incident_count": max(0, int(agg.medical_incident_count / 12 * jitter)),
                "complaint_count": int(agg.complaint_count / 12 * jitter),
                "antibiotic_ddds": round(agg.antibiotic_ddds + rng.gauss(0, 0.5), 2),
                "antibiotic_user_count": int(agg.antibiotic_user_count / 12 * jitter),
                "essential_drug_user_count": int(agg.essential_drug_user_count / 12 * jitter),
                "inpatient_days_for_antibiotic": int(agg.inpatient_days_for_antibiotic / 12 * jitter),
                "department": "全院",
                "note": f"示例数据-医务月度（{year}-{m:02d}）",
            }
            # 应用 intra_table 覆盖
            for fld in (
                "rescue_count", "rescue_success_count",
                "antibiotic_user_count", "essential_drug_user_count",
            ):
                key = (year, m, "medical", fld)
                if key in _INTRA_TABLE_OVERRIDES:
                    row[fld] = int(_INTRA_TABLE_OVERRIDES[key])
            rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# 写入 CSV
# ---------------------------------------------------------------------------


def _write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> int:
    """写 CSV（UTF-8 BOM，便于 Excel 直接打开）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return len(rows)


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def generate_all(
    out_dir: str | Path | None = None,
    *,
    seed: int = DEFAULT_SEED,
    years: tuple[int, ...] = DEFAULT_YEARS,
    write_files: bool = True,
) -> SampleDataResult:
    """一键生成 9 份示例数据 CSV。

    Parameters:
        out_dir: 输出目录；默认 ``<project_root>/data``。
        seed: 随机种子（决定噪声与随机分布）。
        years: 年份范围（默认 5 年：2020-2024）。
        write_files: 是否落盘；为 False 时仅返回内存结果（便于测试）。

    Returns:
        :class:`SampleDataResult`，含写入路径 / 行数 / 异常清单。
    """
    if out_dir is None:
        out_dir = Path(__file__).resolve().parent.parent / DEFAULT_OUT_DIRNAME
    out_dir = Path(out_dir)

    rng = random.Random(seed)

    # 1) 国考 55 项
    kpi_rows = _build_kpi_rows(years, rng)
    # 2) 卫统 4 表
    weitong_t1 = _build_weitong_rows(1, years, rng)
    weitong_t2 = _build_weitong_rows(2, years, rng)
    weitong_t3 = _build_weitong_rows(3, years, rng)
    weitong_t4 = _build_weitong_rows(4, years, rng)
    # 3) 院内源
    emr_rows = _build_emr_rows(years, rng)
    his_rows = _build_his_rows(years, rng)
    finance_rows = _build_finance_rows(years, rng)
    medical_rows = _build_medical_rows(years, rng)

    files: list[str] = []
    rows_per: dict[str, int] = {}

    if write_files:
        kpi_path = out_dir / KPI_FILENAME
        _write_csv(
            kpi_path,
            kpi_rows,
            ["year", "indicator_code", "value", "unit", "responsible_dept", "note"],
        )
        files.append(KPI_FILENAME)
        rows_per[KPI_FILENAME] = len(kpi_rows)

        wt_dir = out_dir
        _write_csv(
            wt_dir / WEITONG_T1_FILENAME,
            weitong_t1,
            ["year", "weitong_code", "value", "unit", "indicator_code", "responsible_dept", "note"],
        )
        _write_csv(
            wt_dir / WEITONG_T2_FILENAME,
            weitong_t2,
            ["year", "weitong_code", "value", "unit", "indicator_code", "responsible_dept", "note"],
        )
        _write_csv(
            wt_dir / WEITONG_T3_FILENAME,
            weitong_t3,
            ["year", "weitong_code", "value", "unit", "indicator_code", "responsible_dept", "note"],
        )
        _write_csv(
            wt_dir / WEITONG_T4_FILENAME,
            weitong_t4,
            ["year", "weitong_code", "value", "unit", "indicator_code", "responsible_dept", "note"],
        )
        for fname, n in [
            (WEITONG_T1_FILENAME, len(weitong_t1)),
            (WEITONG_T2_FILENAME, len(weitong_t2)),
            (WEITONG_T3_FILENAME, len(weitong_t3)),
            (WEITONG_T4_FILENAME, len(weitong_t4)),
        ]:
            files.append(fname)
            rows_per[fname] = n

        hs_dir = out_dir / HOSPITAL_SRC_SUBDIRNAME
        _write_csv(
            hs_dir / EMR_FILENAME,
            emr_rows,
            [
                "patient_id", "admission_date", "discharge_date", "outcome",
                "death_flag", "admission_condition", "surgery_flag", "surgery_grade",
                "minimally_invasive_flag", "type1_incision_flag", "complication_flag",
                "pathway_flag", "pathway_complete_flag", "readmission_30d_flag",
                "correct_primary_dx", "primary_dx_code", "surgery_code",
                "department", "year",
            ],
        )
        _write_csv(
            hs_dir / HIS_FILENAME,
            his_rows,
            [
                "year", "month", "order_count", "prescription_count",
                "total_charges", "inpatient_bed_days", "open_bed_days",
                "outpatient_visits", "discharge_count", "avg_length_of_stay",
                "bed_occupancy_rate", "department", "note",
            ],
        )
        _write_csv(
            hs_dir / FINANCE_FILENAME,
            finance_rows,
            [
                "year", "month", "total_revenue", "medical_revenue",
                "outpatient_revenue", "inpatient_revenue", "drug_revenue",
                "exam_revenue", "lab_revenue", "material_revenue",
                "service_revenue", "total_cost", "personnel_cost",
                "energy_cost", "medical_surplus", "total_debt",
                "total_assets", "fiscal_grant", "department", "note",
            ],
        )
        _write_csv(
            hs_dir / MEDICAL_FILENAME,
            medical_rows,
            [
                "year", "month", "rescue_count", "rescue_success_count",
                "surgery_count", "emergency_critical_count",
                "medical_incident_count", "complaint_count",
                "antibiotic_ddds", "antibiotic_user_count",
                "essential_drug_user_count", "inpatient_days_for_antibiotic",
                "department", "note",
            ],
        )
        for fname, n in [
            (f"{HOSPITAL_SRC_SUBDIRNAME}/{EMR_FILENAME}", len(emr_rows)),
            (f"{HOSPITAL_SRC_SUBDIRNAME}/{HIS_FILENAME}", len(his_rows)),
            (f"{HOSPITAL_SRC_SUBDIRNAME}/{FINANCE_FILENAME}", len(finance_rows)),
            (f"{HOSPITAL_SRC_SUBDIRNAME}/{MEDICAL_FILENAME}", len(medical_rows)),
        ]:
            files.append(fname)
            rows_per[fname] = n

    return SampleDataResult(
        out_dir=out_dir,
        files=files,
        rows_per_file=rows_per,
        anomalies=[dict(a) for a in ANOMALY_INJECTION],
        seed=seed,
        years=tuple(years),
    )


def build_dataframes(
    *,
    seed: int = DEFAULT_SEED,
    years: tuple[int, ...] = DEFAULT_YEARS,
) -> dict[str, pd.DataFrame]:
    """返回 9 份数据的 DataFrame 字典（不写文件）。便于测试做断言。

    Returns:
        dict：key ∈ {kpi, weitong_t1..t4, emr, his, finance, medical}，
        value 为 ``pandas.DataFrame``。
    """
    rng = random.Random(seed)
    return {
        "kpi": pd.DataFrame(_build_kpi_rows(years, rng)),
        "weitong_t1": pd.DataFrame(_build_weitong_rows(1, years, rng)),
        "weitong_t2": pd.DataFrame(_build_weitong_rows(2, years, rng)),
        "weitong_t3": pd.DataFrame(_build_weitong_rows(3, years, rng)),
        "weitong_t4": pd.DataFrame(_build_weitong_rows(4, years, rng)),
        "emr": pd.DataFrame(_build_emr_rows(years, rng)),
        "his": pd.DataFrame(_build_his_rows(years, rng)),
        "finance": pd.DataFrame(_build_finance_rows(years, rng)),
        "medical": pd.DataFrame(_build_medical_rows(years, rng)),
    }


__all__ = [
    "DEFAULT_YEARS",
    "DEFAULT_SEED",
    "DEFAULT_OUT_DIRNAME",
    "HOSPITAL_SRC_SUBDIRNAME",
    "KPI_FILENAME",
    "WEITONG_T1_FILENAME",
    "WEITONG_T2_FILENAME",
    "WEITONG_T3_FILENAME",
    "WEITONG_T4_FILENAME",
    "EMR_FILENAME",
    "HIS_FILENAME",
    "FINANCE_FILENAME",
    "MEDICAL_FILENAME",
    "N_EMR_PER_YEAR",
    "MONTHS_PER_YEAR",
    "BASE_DISCHARGE_PER_YEAR",
    "BASE_SURGERY_PER_YEAR",
    "BASE_OUTPATIENT_PER_YEAR",
    "ANOMALY_INJECTION",
    "SampleDataResult",
    "generate_all",
    "build_dataframes",
]
