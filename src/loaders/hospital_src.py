"""院内源数据加载器（病案首页 / HIS / 财务 / 医务）。

本模块负责把院内多源数据落库到 ``hospital_src_facts`` 表，覆盖：

- **EMR（病案首页）**：每位出院患者的住院诊疗记录 → ``source_type='emr'``
- **HIS**：医嘱 / 处方 / 收费 / 占用床日 / 门急诊等聚合指标 → ``source_type='his'``
- **财务**：医疗收入 / 药品 / 检查 / 成本 / 资产负债等指标 → ``source_type='finance'``
- **医务**：抢救 / 手术 / 死亡 / 抗菌药物 / 投诉台账 → ``source_type='medical'``

所有源使用同一个 ``hospital_src_facts`` 表，按 ``(year, source_type, metric_key)``
唯一键 upsert，供后续跨表勾稽、SPC、报告层使用。

不同源的列名别名和指标定义分别在 :data:`_HIS_COLUMN_ALIASES` / :data:`_HIS_METRIC_DEFS`、
:data:`_FINANCE_COLUMN_ALIASES` / :data:`_FINANCE_METRIC_DEFS`、
:data:`_MEDICAL_COLUMN_ALIASES` / :data:`_MEDICAL_METRIC_DEFS` 中维护。


CSV / Excel 期望列名（大小写不敏感、可识别中英文别名）：

- patient_id / 住院号 / 病案号
- admission_date / 入院日期
- discharge_date / 出院日期
- outcome / 出院方式 / 出院情况
- death_flag / 死亡标志（0/1、是/否、true/false）
- admission_condition / 入院病情（一般/急/危重）
- surgery_flag / 是否手术（0/1、是/否）
- surgery_grade / 手术级别（1/2/3/4）
- minimally_invasive_flag / 是否微创
- type1_incision_flag / I类切口标志
- complication_flag / 是否有并发症
- pathway_flag / 临床路径入径
- pathway_complete_flag / 临床路径完成
- readmission_30d_flag / 30天内再入院
- correct_primary_dx / 主要诊断编码正确
- primary_dx_code / 主要诊断编码（ICD-10）
- surgery_code / 主要手术编码（ICD-9-CM-3）
- department / 科室

公共接口：

- ``dataframe_to_rows(df, ...)``
- ``upsert_facts(conn, rows)``
- ``load_from_dataframe(df, conn, ...)``
- ``load_csv(path, conn, ...)``
- ``load_excel(path, conn, ...)``
- ``load_json(path, conn, ...)``
- ``load_path(path, conn, ...)``（按后缀自动分派 CSV/Excel/JSON）
- ``load_his(path, conn, ...)`` / ``load_finance(path, conn, ...)`` /
  ``load_medical(path, conn, ...)``
- ``list_years / count_facts / fetch_facts``（查询）

注：本模块聚合的是 **按年度** 的汇总指标（每条记录对应一年的某个 metric），
    每条 EMR 原始记录会先按 ``(admission_year)`` 分组，再聚合得到若干
    metric_key 的累计值/计数。
"""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd


# ---------------------------------------------------------------------------
# 列名同义映射（中文 → 规范名）
# ---------------------------------------------------------------------------

_COLUMN_ALIASES: dict[str, str] = {
    "住院号": "patient_id",
    "病案号": "patient_id",
    "病案首页号": "patient_id",
    "patient_id": "patient_id",
    "admission_id": "patient_id",
    "入院日期": "admission_date",
    "admission_date": "admission_date",
    "出院日期": "discharge_date",
    "discharge_date": "discharge_date",
    "出院方式": "outcome",
    "出院情况": "outcome",
    "outcome": "outcome",
    "死亡标志": "death_flag",
    "是否死亡": "death_flag",
    "death_flag": "death_flag",
    "入院病情": "admission_condition",
    "admission_condition": "admission_condition",
    "是否手术": "surgery_flag",
    "手术标志": "surgery_flag",
    "surgery_flag": "surgery_flag",
    "手术级别": "surgery_grade",
    "surgery_grade": "surgery_grade",
    "是否微创": "minimally_invasive_flag",
    "微创标志": "minimally_invasive_flag",
    "minimally_invasive_flag": "minimally_invasive_flag",
    "i类切口": "type1_incision_flag",
    "i类切口标志": "type1_incision_flag",
    "type1_incision_flag": "type1_incision_flag",
    "并发症标志": "complication_flag",
    "是否有并发症": "complication_flag",
    "complication_flag": "complication_flag",
    "临床路径入径": "pathway_flag",
    "pathway_flag": "pathway_flag",
    "临床路径完成": "pathway_complete_flag",
    "pathway_complete_flag": "pathway_complete_flag",
    "30天内再入院": "readmission_30d_flag",
    "30天再入院": "readmission_30d_flag",
    "readmission_30d_flag": "readmission_30d_flag",
    "主要诊断编码正确": "correct_primary_dx",
    "诊断编码正确": "correct_primary_dx",
    "correct_primary_dx": "correct_primary_dx",
    "主要诊断编码": "primary_dx_code",
    "primary_dx_code": "primary_dx_code",
    "主要手术编码": "surgery_code",
    "surgery_code": "surgery_code",
    "科室": "department",
    "出院科室": "department",
    "主管科室": "department",
    "department": "department",
    "年度": "year",
    "年份": "year",
    "year": "year",
}

# 数值型 metric → 默认单位
_METRIC_UNITS: dict[str, str] = {
    "discharge_count": "人次",
    "surgery_count": "人次",
    "death_count": "人",
    "surgery_death_count": "人",
    "type1_surgery_count": "人次",
    "type1_infection_count": "例",
    "complication_count": "例",
    "minimally_invasive_count": "人次",
    "surgery_grade4_count": "人次",
    "surgery_grade3_count": "人次",
    "pathway_entry_count": "人次",
    "pathway_complete_count": "人次",
    "readmission_30d_count": "人次",
    "correct_primary_dx_count": "份",
    "avg_length_of_stay": "日",
    "critical_admission_count": "人次",
}

# metric_key → (metric_name, indicator_code or None)
_METRIC_DEFS: dict[str, dict[str, str]] = {
    "discharge_count": {
        "name": "出院人次",
        "indicator_code": None,  # 作为多个指标的分母
    },
    "surgery_count": {
        "name": "手术人次",
        "indicator_code": None,
    },
    "death_count": {
        "name": "住院死亡人数",
        "indicator_code": "K10",
    },
    "surgery_death_count": {
        "name": "手术患者死亡人数",
        "indicator_code": "K12",
    },
    "type1_surgery_count": {
        "name": "I类切口手术例数",
        "indicator_code": "K05",
    },
    "type1_infection_count": {
        "name": "I类切口感染例数",
        "indicator_code": "K05",
    },
    "complication_count": {
        "name": "手术并发症例数",
        "indicator_code": "K04",
    },
    "minimally_invasive_count": {
        "name": "微创手术人次",
        "indicator_code": "K02",
    },
    "surgery_grade4_count": {
        "name": "四级手术人次",
        "indicator_code": "K03",
    },
    "surgery_grade3_count": {
        "name": "三级手术人次",
        "indicator_code": None,
    },
    "pathway_entry_count": {
        "name": "临床路径入径人次",
        "indicator_code": "K13",
    },
    "pathway_complete_count": {
        "name": "临床路径完成人次",
        "indicator_code": "K13",
    },
    "readmission_30d_count": {
        "name": "30天内再入院人次",
        "indicator_code": "K11",
    },
    "correct_primary_dx_count": {
        "name": "主要诊断编码正确份数",
        "indicator_code": "K16",
    },
    "critical_admission_count": {
        "name": "危重入院人次",
        "indicator_code": None,
    },
}


# ---------------------------------------------------------------------------
# HIS（医嘱 / 收费 / 住院日 / 门急诊）列名同义 + 指标定义
# ---------------------------------------------------------------------------

_HIS_COLUMN_ALIASES: dict[str, str] = {
    "年度": "year",
    "年份": "year",
    "year": "year",
    "月份": "month",
    "month": "month",
    "医嘱数": "order_count",
    "医嘱总数": "order_count",
    "order_count": "order_count",
    "处方数": "prescription_count",
    "处方总数": "prescription_count",
    "prescription_count": "prescription_count",
    "收费总额": "total_charges",
    "总费用": "total_charges",
    "医疗费用合计": "total_charges",
    "total_charges": "total_charges",
    "住院床日数": "inpatient_bed_days",
    "占用床日": "inpatient_bed_days",
    "实际占用总床日": "inpatient_bed_days",
    "inpatient_bed_days": "inpatient_bed_days",
    "开放床日": "open_bed_days",
    "实际开放总床日": "open_bed_days",
    "open_bed_days": "open_bed_days",
    "门急诊人次": "outpatient_visits",
    "门诊急诊人次": "outpatient_visits",
    "outpatient_visits": "outpatient_visits",
    "出院人次": "discharge_count",
    "discharge_count": "discharge_count",
    "平均住院日": "avg_length_of_stay",
    "avg_length_of_stay": "avg_length_of_stay",
    "病床使用率": "bed_occupancy_rate",
    "床位使用率": "bed_occupancy_rate",
    "bed_occupancy_rate": "bed_occupancy_rate",
    "科室": "department",
    "出院科室": "department",
    "department": "department",
}

_HIS_METRIC_UNITS: dict[str, str] = {
    "order_count": "条",
    "prescription_count": "张",
    "total_charges": "元",
    "inpatient_bed_days": "日",
    "open_bed_days": "日",
    "outpatient_visits": "人次",
    "discharge_count": "人次",
    "avg_length_of_stay": "日",
    "bed_occupancy_rate": "%",
}

# HIS 端聚合后映射到国考指标的字段：HIS 端的 metric_key 与 indicator_code 对应关系。
_HIS_METRIC_DEFS: dict[str, dict[str, str]] = {
    "order_count": {
        "name": "医嘱总数",
        "indicator_code": None,  # 仅内部使用，不直接挂指标
    },
    "prescription_count": {
        "name": "处方总数",
        "indicator_code": "K07",  # 抗菌药物使用率可由处方侧派生
    },
    "total_charges": {
        "name": "医疗费用合计",
        "indicator_code": None,
    },
    "inpatient_bed_days": {
        "name": "实际占用总床日",
        "indicator_code": "Z01",  # 平均住院日 = 占用床日 / 出院人次
    },
    "open_bed_days": {
        "name": "实际开放总床日",
        "indicator_code": "Z02",  # 床位使用率 = 占用床日 / 开放床日
    },
    "outpatient_visits": {
        "name": "门急诊人次",
        "indicator_code": "Z04",  # 每职工门急诊人次分母
    },
    "discharge_count": {
        "name": "出院人次（HIS）",
        "indicator_code": None,  # 与 EMR 互为交叉验证
    },
    "avg_length_of_stay": {
        "name": "平均住院日（HIS）",
        "indicator_code": "Z01",
    },
    "bed_occupancy_rate": {
        "name": "床位使用率（HIS）",
        "indicator_code": "Z02",
    },
}

# ---------------------------------------------------------------------------
# 财务（收入 / 成本 / 资产负债）列名同义 + 指标定义
# ---------------------------------------------------------------------------

_FINANCE_COLUMN_ALIASES: dict[str, str] = {
    "年度": "year",
    "年份": "year",
    "year": "year",
    "月份": "month",
    "month": "month",
    "总收入": "total_revenue",
    "total_revenue": "total_revenue",
    "医疗收入": "medical_revenue",
    "medical_revenue": "medical_revenue",
    "门诊收入": "outpatient_revenue",
    "outpatient_revenue": "outpatient_revenue",
    "住院收入": "inpatient_revenue",
    "inpatient_revenue": "inpatient_revenue",
    "药品收入": "drug_revenue",
    "drug_revenue": "drug_revenue",
    "检查收入": "exam_revenue",
    "化验收入": "lab_revenue",
    "卫生材料收入": "material_revenue",
    "医疗服务收入": "service_revenue",
    "exam_revenue": "exam_revenue",
    "lab_revenue": "lab_revenue",
    "material_revenue": "material_revenue",
    "service_revenue": "service_revenue",
    "业务支出": "total_cost",
    "总支出": "total_cost",
    "total_cost": "total_cost",
    "人员经费": "personnel_cost",
    "personnel_cost": "personnel_cost",
    "能耗支出": "energy_cost",
    "energy_cost": "energy_cost",
    "医疗盈余": "medical_surplus",
    "medical_surplus": "medical_surplus",
    "负债总额": "total_debt",
    "资产总额": "total_assets",
    "total_debt": "total_debt",
    "total_assets": "total_assets",
    "财政拨款收入": "fiscal_grant",
    "fiscal_grant": "fiscal_grant",
    "科室": "department",
    "department": "department",
}

_FINANCE_METRIC_UNITS: dict[str, str] = {
    "total_revenue": "元",
    "medical_revenue": "元",
    "outpatient_revenue": "元",
    "inpatient_revenue": "元",
    "drug_revenue": "元",
    "exam_revenue": "元",
    "lab_revenue": "元",
    "material_revenue": "元",
    "service_revenue": "元",
    "total_cost": "元",
    "personnel_cost": "元",
    "energy_cost": "元",
    "medical_surplus": "元",
    "total_debt": "元",
    "total_assets": "元",
    "fiscal_grant": "元",
}

_FINANCE_METRIC_DEFS: dict[str, dict[str, str]] = {
    "total_revenue": {"name": "总收入", "indicator_code": "Z18"},
    "medical_revenue": {"name": "医疗收入", "indicator_code": "Z13"},
    "outpatient_revenue": {"name": "门诊收入", "indicator_code": "Z09"},
    "inpatient_revenue": {"name": "住院收入", "indicator_code": None},
    "drug_revenue": {"name": "药品收入", "indicator_code": "Z10"},
    "exam_revenue": {"name": "检查收入", "indicator_code": "Z10"},
    "lab_revenue": {"name": "化验收入", "indicator_code": "Z10"},
    "material_revenue": {
        "name": "卫生材料收入",
        "indicator_code": "Z10",
    },
    "service_revenue": {"name": "医疗服务收入", "indicator_code": "Z10"},
    "total_cost": {"name": "业务支出", "indicator_code": "Z11"},
    "personnel_cost": {"name": "人员经费", "indicator_code": "Z11"},
    "energy_cost": {"name": "能耗支出", "indicator_code": "Z12"},
    "medical_surplus": {"name": "医疗盈余", "indicator_code": "Z17"},
    "total_debt": {"name": "负债总额", "indicator_code": "Z16"},
    "total_assets": {"name": "资产总额", "indicator_code": "Z16"},
    "fiscal_grant": {"name": "财政拨款收入", "indicator_code": "Z18"},
}

# ---------------------------------------------------------------------------
# 医务（抢救 / 手术台账 / 死亡 / 抗菌药物 / 投诉）列名同义 + 指标定义
# ---------------------------------------------------------------------------

_MEDICAL_COLUMN_ALIASES: dict[str, str] = {
    "年度": "year",
    "年份": "year",
    "year": "year",
    "月份": "month",
    "month": "month",
    "抢救例数": "rescue_count",
    "抢救总例数": "rescue_count",
    "rescue_count": "rescue_count",
    "抢救成功例数": "rescue_success_count",
    "rescue_success_count": "rescue_success_count",
    "手术台次": "surgery_count",
    "手术例数": "surgery_count",
    "surgery_count": "surgery_count",
    "急危重人次": "emergency_critical_count",
    "急诊危重人次": "emergency_critical_count",
    "emergency_critical_count": "emergency_critical_count",
    "医疗事故例数": "medical_incident_count",
    "医疗事故": "medical_incident_count",
    "medical_incident_count": "medical_incident_count",
    "投诉例数": "complaint_count",
    "患者投诉例数": "complaint_count",
    "complaint_count": "complaint_count",
    "抗菌药物消耗量": "antibiotic_ddds",
    "ddds": "antibiotic_ddds",
    "antibiotic_ddds": "antibiotic_ddds",
    "抗菌药物使用人次": "antibiotic_user_count",
    "antibiotic_user_count": "antibiotic_user_count",
    "基本药物使用人次": "essential_drug_user_count",
    "essential_drug_user_count": "essential_drug_user_count",
    "住院日": "inpatient_days_for_antibiotic",
    "同期收治患者人天数": "inpatient_days_for_antibiotic",
    "inpatient_days_for_antibiotic": "inpatient_days_for_antibiotic",
    "科室": "department",
    "department": "department",
}

_MEDICAL_METRIC_UNITS: dict[str, str] = {
    "rescue_count": "例",
    "rescue_success_count": "例",
    "surgery_count": "台次",
    "emergency_critical_count": "人次",
    "medical_incident_count": "例",
    "complaint_count": "例",
    "antibiotic_ddds": "DDD",
    "antibiotic_user_count": "人次",
    "essential_drug_user_count": "人次",
    "inpatient_days_for_antibiotic": "天",
}

_MEDICAL_METRIC_DEFS: dict[str, dict[str, str]] = {
    "rescue_count": {"name": "抢救总例数", "indicator_code": "K09"},
    "rescue_success_count": {"name": "抢救成功例数", "indicator_code": "K09"},
    "surgery_count": {"name": "手术台次（医务）", "indicator_code": None},
    "emergency_critical_count": {
        "name": "急诊危重人次",
        "indicator_code": None,
    },
    "medical_incident_count": {
        "name": "医疗事故例数",
        "indicator_code": None,
    },
    "complaint_count": {"name": "患者投诉例数", "indicator_code": None},
    "antibiotic_ddds": {
        "name": "抗菌药物消耗量（DDDs）",
        "indicator_code": "K06",
    },
    "antibiotic_user_count": {
        "name": "抗菌药物使用人次",
        "indicator_code": "K07",
    },
    "essential_drug_user_count": {
        "name": "基本药物使用人次",
        "indicator_code": "K08",
    },
    "inpatient_days_for_antibiotic": {
        "name": "同期收治患者人天数",
        "indicator_code": "K06",
    },
}


class HospitalSrcLoaderError(ValueError):
    """院内源数据加载错误（如字段缺失、值非数值等）。"""


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """把列名按 _COLUMN_ALIASES 归一到规范名。"""
    rename = {}
    for col in df.columns:
        key = str(col).strip().lower()
        if key in _COLUMN_ALIASES:
            rename[col] = _COLUMN_ALIASES[key]
    return df.rename(columns=rename)


def _truthy(raw: Any) -> bool:
    """把 cell 解析为布尔。允许：1/0、是/否、true/false、yes/no。"""
    if raw is None:
        return False
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        if pd.isna(raw):
            return False
        return int(raw) != 0
    s = str(raw).strip().lower()
    if s in {"1", "true", "yes", "y", "是", "有", "t"}:
        return True
    if s in {"0", "false", "no", "n", "否", "无", "f", ""}:
        return False
    # 兜底：未知字符串 → False
    return False


def _parse_date(raw: Any) -> pd.Timestamp | None:
    """把日期字段解析为 Timestamp，无法解析返回 None。"""
    if raw is None:
        return None
    if isinstance(raw, pd.Timestamp):
        # pd.NaT 在比较时为 False；但 pd.isna 可以识别
        return None if pd.isna(raw) else raw
    s = str(raw).strip()
    if s == "" or s.lower() in {"nan", "none", "null", "-"}:
        return None
    try:
        ts = pd.to_datetime(s, errors="coerce")
    except (ValueError, TypeError):
        return None
    if ts is None or pd.isna(ts):
        return None
    return ts


def _safe_int(raw: Any, *, field: str) -> int | None:
    """把 cell 强转 int，无法解析返回 None。"""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    if isinstance(raw, bool):
        return int(raw)
    if isinstance(raw, (int,)):
        return int(raw)
    s = str(raw).strip()
    if s == "" or s.lower() in {"nan", "none", "null", "-"}:
        return None
    try:
        return int(float(s))
    except (ValueError, TypeError) as exc:
        raise HospitalSrcLoaderError(
            f"{field} 非整数：{raw!r}"
        ) from exc


def _derive_year(
    admission_date: pd.Timestamp | None,
    discharge_date: pd.Timestamp | None,
    explicit_year: Any,
) -> int | None:
    """从 admission_date / discharge_date / 显式 year 中推年度。

    优先级：显式 year > 入院日期所在年 > 出院日期所在年。
    """
    if explicit_year is not None and not (
        isinstance(explicit_year, float) and pd.isna(explicit_year)
    ):
        s = str(explicit_year).strip().replace("年", "")
        if s:
            try:
                return int(s)
            except ValueError:
                pass
    if admission_date is not None and not pd.isna(admission_date):
        try:
            return int(admission_date.year)
        except (AttributeError, ValueError):
            pass
    if discharge_date is not None and not pd.isna(discharge_date):
        try:
            return int(discharge_date.year)
        except (AttributeError, ValueError):
            pass
    return None


# ---------------------------------------------------------------------------
# 核心聚合：records → (year, metric_key, value) 行列表
# ---------------------------------------------------------------------------


def _aggregate_metrics(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """从每条 EMR 记录聚合出按年的指标列表。

    输入：records —— 每条 dict 至少包含 year 和若干布尔标志；
          若 admission_date/discharge_date 同时存在，额外计算 avg_length_of_stay。
    输出：[{year, metric_key, metric_name, value, unit, indicator_code, ...}, ...]
    """
    if not records:
        return []

    # 按 year 分组
    by_year: dict[int, list[dict[str, Any]]] = {}
    for r in records:
        y = r.get("year")
        if y is None:
            continue
        by_year.setdefault(int(y), []).append(r)

    rows: list[dict[str, Any]] = []
    for year in sorted(by_year.keys()):
        grp = by_year[year]
        total = len(grp)
        surgery = sum(1 for r in grp if r.get("surgery_flag"))
        death = sum(1 for r in grp if r.get("death_flag"))
        surgery_death = sum(
            1 for r in grp
            if r.get("surgery_flag") and r.get("death_flag")
        )
        type1_surgery = sum(
            1 for r in grp
            if r.get("surgery_flag") and r.get("type1_incision_flag")
        )
        type1_infection = sum(
            1 for r in grp
            if r.get("surgery_flag")
            and r.get("type1_incision_flag")
            and r.get("complication_flag")
        )
        complication = sum(1 for r in grp if r.get("complication_flag"))
        minimally_invasive = sum(
            1 for r in grp
            if r.get("surgery_flag") and r.get("minimally_invasive_flag")
        )
        grade4 = sum(
            1 for r in grp
            if r.get("surgery_flag") and int(r.get("surgery_grade") or 0) >= 4
        )
        grade3 = sum(
            1 for r in grp
            if r.get("surgery_flag") and int(r.get("surgery_grade") or 0) == 3
        )
        pathway_entry = sum(1 for r in grp if r.get("pathway_flag"))
        pathway_complete = sum(
            1 for r in grp
            if r.get("pathway_flag") and r.get("pathway_complete_flag")
        )
        readmission_30d = sum(1 for r in grp if r.get("readmission_30d_flag"))
        correct_dx = sum(1 for r in grp if r.get("correct_primary_dx"))
        critical = sum(
            1 for r in grp
            if str(r.get("admission_condition") or "").strip() == "危"
            or str(r.get("admission_condition") or "").strip() == "危重"
        )

        values: dict[str, float] = {
            "discharge_count": total,
            "surgery_count": surgery,
            "death_count": death,
            "surgery_death_count": surgery_death,
            "type1_surgery_count": type1_surgery,
            "type1_infection_count": type1_infection,
            "complication_count": complication,
            "minimally_invasive_count": minimally_invasive,
            "surgery_grade4_count": grade4,
            "surgery_grade3_count": grade3,
            "pathway_entry_count": pathway_entry,
            "pathway_complete_count": pathway_complete,
            "readmission_30d_count": readmission_30d,
            "correct_primary_dx_count": correct_dx,
            "critical_admission_count": critical,
        }

        # 计算平均住院日
        los_list: list[float] = []
        for r in grp:
            adm = r.get("admission_date")
            dis = r.get("discharge_date")
            if (
                adm is not None
                and dis is not None
                and not pd.isna(adm)
                and not pd.isna(dis)
            ):
                try:
                    days = (dis - adm).days
                    if days >= 0:
                        los_list.append(float(days))
                except (TypeError, AttributeError):
                    continue
        if los_list:
            values["avg_length_of_stay"] = round(
                sum(los_list) / len(los_list), 2
            )
        else:
            values["avg_length_of_stay"] = 0.0

        for mk, mv in values.items():
            defn = _METRIC_DEFS.get(mk, {"name": mk, "indicator_code": None})
            rows.append(
                {
                    "year": year,
                    "metric_key": mk,
                    "metric_name": defn["name"],
                    "value": mv,
                    "unit": _METRIC_UNITS.get(mk, ""),
                    "indicator_code": defn.get("indicator_code"),
                }
            )

    return rows


# ---------------------------------------------------------------------------
# DataFrame → rows（落库前的标准化）
# ---------------------------------------------------------------------------


def dataframe_to_rows(
    df: pd.DataFrame,
    *,
    source_file: str | None = None,
    source_type: str = "emr",
    department: str | None = None,
    strict: bool = False,
) -> list[dict[str, Any]]:
    """把原始 EMR DataFrame 转成行记录列表（含字段标准化 + 聚合）。

    Parameters
    ----------
    df : 原始 DataFrame，列名按 _COLUMN_ALIASES 归一
    source_file : 数据来源文件名（可选）
    source_type : 数据来源类别，默认 'emr'
    department : 单一科室过滤/聚合（如不传则全院）
    strict : 严格模式，未知字段或日期解析失败时抛错

    返回标准化后的行列表（按 year+metric_key 唯一）。
    """
    if df.empty:
        return []
    df = _normalize_columns(df)

    records: list[dict[str, Any]] = []
    for _, raw in df.iterrows():
        # 跳过完全空白行（patient_id 与日期都为空）
        if (
            (raw.get("patient_id") is None or pd.isna(raw.get("patient_id")))
            and pd.isna(raw.get("admission_date"))
            and pd.isna(raw.get("discharge_date"))
            and pd.isna(raw.get("year"))
        ):
            continue

        try:
            admission_date = _parse_date(raw.get("admission_date"))
            discharge_date = _parse_date(raw.get("discharge_date"))
        except (ValueError, TypeError) as exc:
            if strict:
                raise HospitalSrcLoaderError(f"日期解析失败：{exc}") from exc
            admission_date = None
            discharge_date = None

        # 出院方式中含「死亡」字样自动设置 death_flag
        outcome_raw = raw.get("outcome")
        outcome_str = (
            None
            if outcome_raw is None or pd.isna(outcome_raw)
            else str(outcome_raw).strip()
        )
        explicit_death = _truthy(raw.get("death_flag"))
        death_flag = explicit_death or (
            outcome_str is not None and "死亡" in outcome_str
        )

        admission_condition = (
            None
            if raw.get("admission_condition") is None
            or pd.isna(raw.get("admission_condition"))
            else str(raw.get("admission_condition")).strip()
        )

        # 手术级别容错
        sg_raw = raw.get("surgery_grade")
        try:
            surgery_grade = (
                None if sg_raw is None or pd.isna(sg_raw)
                else _safe_int(sg_raw, field="surgery_grade")
            )
        except HospitalSrcLoaderError:
            if strict:
                raise
            surgery_grade = None

        record = {
            "patient_id": (
                None
                if raw.get("patient_id") is None or pd.isna(raw.get("patient_id"))
                else str(raw.get("patient_id")).strip()
            ),
            "year": _derive_year(
                admission_date, discharge_date, raw.get("year")
            ),
            "admission_date": admission_date,
            "discharge_date": discharge_date,
            "outcome": outcome_str,
            "death_flag": death_flag,
            "admission_condition": admission_condition,
            "surgery_flag": _truthy(raw.get("surgery_flag")),
            "surgery_grade": surgery_grade,
            "minimally_invasive_flag": _truthy(
                raw.get("minimally_invasive_flag")
            ),
            "type1_incision_flag": _truthy(raw.get("type1_incision_flag")),
            "complication_flag": _truthy(raw.get("complication_flag")),
            "pathway_flag": _truthy(raw.get("pathway_flag")),
            "pathway_complete_flag": _truthy(raw.get("pathway_complete_flag")),
            "readmission_30d_flag": _truthy(raw.get("readmission_30d_flag")),
            "correct_primary_dx": _truthy(raw.get("correct_primary_dx")),
            "primary_dx_code": (
                None
                if raw.get("primary_dx_code") is None
                or pd.isna(raw.get("primary_dx_code"))
                else str(raw.get("primary_dx_code")).strip()
            ),
            "surgery_code": (
                None
                if raw.get("surgery_code") is None
                or pd.isna(raw.get("surgery_code"))
                else str(raw.get("surgery_code")).strip()
            ),
            "department": (
                None
                if raw.get("department") is None
                or pd.isna(raw.get("department"))
                else str(raw.get("department")).strip()
            ) or department,
        }
        records.append(record)

    # 聚合 + 落库行
    aggregated = _aggregate_metrics(records)
    rows: list[dict[str, Any]] = []
    for agg in aggregated:
        rows.append(
            {
                "year": int(agg["year"]),
                "source_type": source_type,
                "metric_key": agg["metric_key"],
                "metric_name": agg["metric_name"],
                "value": agg["value"],
                "unit": agg["unit"],
                "indicator_code": agg["indicator_code"],
                "department": department,
                "source_file": source_file,
                "loaded_at": _now_iso(),
                "note": None,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# upsert / load
# ---------------------------------------------------------------------------


def upsert_facts(
    conn: sqlite3.Connection, rows: Iterable[Mapping[str, Any]]
) -> int:
    """把行记录 upsert 到 hospital_src_facts（按 year+source_type+metric_key 唯一）。

    返回写入条数。
    """
    sql = """
        INSERT INTO hospital_src_facts
            (year, source_type, metric_key, metric_name, value, unit,
             indicator_code, department, source_file, loaded_at, note)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(year, source_type, metric_key) DO UPDATE SET
            metric_name    = excluded.metric_name,
            value          = excluded.value,
            unit           = excluded.unit,
            indicator_code = excluded.indicator_code,
            department     = excluded.department,
            source_file    = excluded.source_file,
            loaded_at      = excluded.loaded_at,
            note           = excluded.note
    """
    count = 0
    with conn:
        for r in rows:
            indicator_code = r.get("indicator_code")
            # FK 校验：indicator_code 可能为空或不在 indicators 表
            if indicator_code:
                cur = conn.execute(
                    "SELECT 1 FROM indicators WHERE code=?", (indicator_code,)
                )
                if cur.fetchone() is None:
                    indicator_code = None
            conn.execute(
                sql,
                (
                    int(r["year"]),
                    str(r["source_type"]).strip(),
                    str(r["metric_key"]).strip(),
                    r.get("metric_name"),
                    r.get("value"),
                    r.get("unit"),
                    indicator_code,
                    r.get("department"),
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
    source_type: str = "emr",
    department: str | None = None,
    strict: bool = False,
) -> int:
    """入口：DataFrame → 行 → upsert。返回写入条数。"""
    rows = dataframe_to_rows(
        df,
        source_file=source_file,
        source_type=source_type,
        department=department,
        strict=strict,
    )
    return upsert_facts(conn, rows)


# ---------------------------------------------------------------------------
# HIS / 财务 / 医务 数据加载（已聚合数据）
# ---------------------------------------------------------------------------
#
# 这三类源在真实系统中通常以「年/月汇总」形式导出（每月/全年已聚合）。
# 因此加载器只做：列名归一 → 解析 year 与指标值 → 按 (year, metric_key) 聚合。
# 输出列写入 hospital_src_facts（按 year+source_type+metric_key 唯一）。


def _parse_year_value(raw: Any) -> int | None:
    """从 cell 解析年度；支持 2024、2024年、'2024-03' 取首段。"""
    if raw is None:
        return None
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        if pd.isna(raw):
            return None
        return int(raw)
    s = str(raw).strip()
    if not s or s.lower() in {"nan", "none", "null", "-"}:
        return None
    s = s.replace("年", "")
    # 处理 'YYYY-MM' / 'YYYY/MM' / 'YYYY-MM-DD'
    for sep in ("-", "/", "."):
        if sep in s:
            head = s.split(sep, 1)[0]
            if head.isdigit() and len(head) == 4:
                return int(head)
    if s.isdigit():
        return int(s)
    try:
        return int(float(s))
    except (ValueError, TypeError):
        return None


def _parse_numeric_value(
    raw: Any, *, field: str, strict: bool = False
) -> float | None:
    """把 cell 解析为 float；空/NaN/无效返回 None。

    支持：纯数字、千分位逗号、百分号、货币符号、负号。
    """
    if raw is None:
        return None
    if isinstance(raw, bool):
        return float(int(raw))
    if isinstance(raw, (int, float)):
        if pd.isna(raw):
            return None
        return float(raw)
    s = str(raw).strip()
    if not s or s.lower() in {"nan", "none", "null", "-", ""}:
        return None
    # 去除常见前缀/后缀：货币符号、%、千分位、空白
    s = s.replace(",", "").replace(" ", "")
    for prefix in ("¥", "$", "€", "￥"):
        if s.startswith(prefix):
            s = s[len(prefix):]
    if s.endswith("%"):
        s = s[:-1]
    if s.startswith("+"):
        s = s[1:]
    try:
        return float(s)
    except (ValueError, TypeError) as exc:
        if strict:
            raise HospitalSrcLoaderError(
                f"{field} 非数值：{raw!r}"
            ) from exc
        return None


def _aggregate_by_year_metric(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """把 [(year, metric_key, value), ...] 按 (year, metric_key) 求和。"""
    buckets: dict[tuple[int, str], float] = {}
    for r in records:
        y = r.get("year")
        mk = r.get("metric_key")
        v = r.get("value")
        if y is None or mk is None or v is None:
            continue
        key = (int(y), str(mk))
        buckets[key] = buckets.get(key, 0.0) + float(v)
    return [
        {"year": y, "metric_key": mk, "value": v}
        for (y, mk), v in sorted(buckets.items())
    ]


def _build_aggregated_rows(
    df: pd.DataFrame,
    *,
    column_aliases: dict[str, str],
    metric_defs: dict[str, dict[str, str]],
    metric_units: dict[str, str],
    source_type: str,
    source_file: str | None,
    department: str | None,
    strict: bool,
) -> list[dict[str, Any]]:
    """通用 DataFrame → 行（已聚合型数据源）。

    适用 HIS / 财务 / 医务：每行可含 year 与多个 metric_key=value 列。
    """
    if df.empty:
        return []
    df = _normalize_columns_for(df, column_aliases)

    flat_records: list[dict[str, Any]] = []
    for _, raw in df.iterrows():
        # 必须有显式 year，否则跳过该行
        y = _parse_year_value(raw.get("year"))
        if y is None:
            continue
        dept = (
            None
            if raw.get("department") is None or pd.isna(raw.get("department"))
            else str(raw.get("department")).strip()
        ) or department
        for mk in metric_defs.keys():
            v = _parse_numeric_value(
                raw.get(mk), field=mk, strict=strict
            )
            if v is None:
                continue
            flat_records.append(
                {"year": y, "metric_key": mk, "value": v, "department": dept}
            )

    aggregated = _aggregate_by_year_metric(flat_records)
    rows: list[dict[str, Any]] = []
    for agg in aggregated:
        defn = metric_defs.get(agg["metric_key"], {})
        rows.append(
            {
                "year": int(agg["year"]),
                "source_type": source_type,
                "metric_key": agg["metric_key"],
                "metric_name": defn.get("name", agg["metric_key"]),
                "value": float(agg["value"]),
                "unit": metric_units.get(agg["metric_key"], ""),
                "indicator_code": defn.get("indicator_code"),
                "department": department,
                "source_file": source_file,
                "loaded_at": _now_iso(),
                "note": None,
            }
        )
    return rows


def _normalize_columns_for(
    df: pd.DataFrame, aliases: dict[str, str]
) -> pd.DataFrame:
    """按给定别名表归一列名（不破坏未知列，便于按 metric_key 透传）。"""
    rename = {}
    for col in df.columns:
        key = str(col).strip().lower()
        if key in aliases:
            rename[col] = aliases[key]
    return df.rename(columns=rename)


def dataframe_to_rows_his(
    df: pd.DataFrame,
    *,
    source_file: str | None = None,
    department: str | None = None,
    strict: bool = False,
) -> list[dict[str, Any]]:
    """HIS 端 DataFrame → 行（按 (year, metric_key) 聚合）。"""
    return _build_aggregated_rows(
        df,
        column_aliases=_HIS_COLUMN_ALIASES,
        metric_defs=_HIS_METRIC_DEFS,
        metric_units=_HIS_METRIC_UNITS,
        source_type="his",
        source_file=source_file,
        department=department,
        strict=strict,
    )


def dataframe_to_rows_finance(
    df: pd.DataFrame,
    *,
    source_file: str | None = None,
    department: str | None = None,
    strict: bool = False,
) -> list[dict[str, Any]]:
    """财务端 DataFrame → 行（按 (year, metric_key) 聚合）。"""
    return _build_aggregated_rows(
        df,
        column_aliases=_FINANCE_COLUMN_ALIASES,
        metric_defs=_FINANCE_METRIC_DEFS,
        metric_units=_FINANCE_METRIC_UNITS,
        source_type="finance",
        source_file=source_file,
        department=department,
        strict=strict,
    )


def dataframe_to_rows_medical(
    df: pd.DataFrame,
    *,
    source_file: str | None = None,
    department: str | None = None,
    strict: bool = False,
) -> list[dict[str, Any]]:
    """医务端 DataFrame → 行（按 (year, metric_key) 聚合）。"""
    return _build_aggregated_rows(
        df,
        column_aliases=_MEDICAL_COLUMN_ALIASES,
        metric_defs=_MEDICAL_METRIC_DEFS,
        metric_units=_MEDICAL_METRIC_UNITS,
        source_type="medical",
        source_file=source_file,
        department=department,
        strict=strict,
    )


def load_his_from_dataframe(
    df: pd.DataFrame,
    conn: sqlite3.Connection,
    *,
    source_file: str | None = None,
    department: str | None = None,
    strict: bool = False,
) -> int:
    """HIS 端 DataFrame → upsert。"""
    rows = dataframe_to_rows_his(
        df, source_file=source_file, department=department, strict=strict
    )
    return upsert_facts(conn, rows)


def load_finance_from_dataframe(
    df: pd.DataFrame,
    conn: sqlite3.Connection,
    *,
    source_file: str | None = None,
    department: str | None = None,
    strict: bool = False,
) -> int:
    """财务端 DataFrame → upsert。"""
    rows = dataframe_to_rows_finance(
        df, source_file=source_file, department=department, strict=strict
    )
    return upsert_facts(conn, rows)


def load_medical_from_dataframe(
    df: pd.DataFrame,
    conn: sqlite3.Connection,
    *,
    source_file: str | None = None,
    department: str | None = None,
    strict: bool = False,
) -> int:
    """医务端 DataFrame → upsert。"""
    rows = dataframe_to_rows_medical(
        df, source_file=source_file, department=department, strict=strict
    )
    return upsert_facts(conn, rows)


def _read_aggregated_json(path: str | os.PathLike[str]) -> pd.DataFrame:
    """读取已聚合 JSON 数据（顶层数组或 {'records': [...]}）。"""
    p = Path(path)
    text = p.read_text(encoding="utf-8-sig")
    obj = json.loads(text)
    if isinstance(obj, list):
        records = obj
    elif isinstance(obj, dict):
        for key in ("records", "data", "rows", "items"):
            if key in obj and isinstance(obj[key], list):
                records = obj[key]
                break
        else:
            raise HospitalSrcLoaderError(
                f"JSON 顶层对象未找到记录数组：{p}"
            )
    else:
        raise HospitalSrcLoaderError(
            f"JSON 顶层结构不支持（应为数组或对象）：{p}"
        )
    return pd.DataFrame(records)


def load_his(
    path: str | os.PathLike[str],
    conn: sqlite3.Connection,
    **kw: Any,
) -> int:
    """读取 HIS CSV/Excel/JSON 并 upsert。"""
    suffix = Path(path).suffix.lower()
    if suffix in {".csv", ".tsv", ".txt"}:
        df = _read_csv(path)
    elif suffix in {".xlsx", ".xls"}:
        df = _read_excel(path)
    elif suffix == ".json":
        df = _read_aggregated_json(path)
    else:
        raise HospitalSrcLoaderError(f"不支持的文件格式：{suffix}")
    return load_his_from_dataframe(df, conn, source_file=str(path), **kw)


def load_finance(
    path: str | os.PathLike[str],
    conn: sqlite3.Connection,
    **kw: Any,
) -> int:
    """读取财务 CSV/Excel/JSON 并 upsert。"""
    suffix = Path(path).suffix.lower()
    if suffix in {".csv", ".tsv", ".txt"}:
        df = _read_csv(path)
    elif suffix in {".xlsx", ".xls"}:
        df = _read_excel(path)
    elif suffix == ".json":
        df = _read_aggregated_json(path)
    else:
        raise HospitalSrcLoaderError(f"不支持的文件格式：{suffix}")
    return load_finance_from_dataframe(
        df, conn, source_file=str(path), **kw
    )


def load_medical(
    path: str | os.PathLike[str],
    conn: sqlite3.Connection,
    **kw: Any,
) -> int:
    """读取医务 CSV/Excel/JSON 并 upsert。"""
    suffix = Path(path).suffix.lower()
    if suffix in {".csv", ".tsv", ".txt"}:
        df = _read_csv(path)
    elif suffix in {".xlsx", ".xls"}:
        df = _read_excel(path)
    elif suffix == ".json":
        df = _read_aggregated_json(path)
    else:
        raise HospitalSrcLoaderError(f"不支持的文件格式：{suffix}")
    return load_medical_from_dataframe(
        df, conn, source_file=str(path), **kw
    )


def _read_csv(path: str | os.PathLike[str]) -> pd.DataFrame:
    p = Path(path)
    try:
        return pd.read_csv(p, encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(p, encoding="gbk")


def _read_excel(path: str | os.PathLike[str]) -> pd.DataFrame:
    return pd.read_excel(path)


def _read_json(path: str | os.PathLike[str]) -> pd.DataFrame:
    """读取 JSON 病案首页数据。两种格式都支持：

    1) 顶层是数组 ``[{...}, {...}]``
    2) 顶层是对象 ``{"records": [...]}``
    """
    p = Path(path)
    text = p.read_text(encoding="utf-8-sig")
    obj = json.loads(text)
    if isinstance(obj, list):
        records = obj
    elif isinstance(obj, dict):
        # 兼容不同键名
        for key in ("records", "data", "rows", "items"):
            if key in obj and isinstance(obj[key], list):
                records = obj[key]
                break
        else:
            raise HospitalSrcLoaderError(
                f"JSON 顶层对象未找到记录数组：{p}"
            )
    else:
        raise HospitalSrcLoaderError(
            f"JSON 顶层结构不支持（应为数组或对象）：{p}"
        )
    return pd.DataFrame(records)


def load_csv(
    path: str | os.PathLike[str],
    conn: sqlite3.Connection,
    **kw: Any,
) -> int:
    """读取 CSV 并 upsert。"""
    df = _read_csv(path)
    return load_from_dataframe(df, conn, source_file=str(path), **kw)


def load_excel(
    path: str | os.PathLike[str],
    conn: sqlite3.Connection,
    **kw: Any,
) -> int:
    """读取 Excel 并 upsert。"""
    df = _read_excel(path)
    return load_from_dataframe(df, conn, source_file=str(path), **kw)


def load_json(
    path: str | os.PathLike[str],
    conn: sqlite3.Connection,
    **kw: Any,
) -> int:
    """读取 JSON 并 upsert。"""
    df = _read_json(path)
    return load_from_dataframe(df, conn, source_file=str(path), **kw)


def load_path(
    path: str | os.PathLike[str],
    conn: sqlite3.Connection,
    **kw: Any,
) -> int:
    """根据后缀自动分派 CSV / Excel / JSON。"""
    suffix = Path(path).suffix.lower()
    if suffix in {".csv", ".tsv", ".txt"}:
        return load_csv(path, conn, **kw)
    if suffix in {".xlsx", ".xls"}:
        return load_excel(path, conn, **kw)
    if suffix == ".json":
        return load_json(path, conn, **kw)
    raise HospitalSrcLoaderError(f"不支持的文件格式：{suffix}")


# ---------------------------------------------------------------------------
# 查询接口
# ---------------------------------------------------------------------------


def list_years(
    conn: sqlite3.Connection, source_type: str | None = None
) -> list[int]:
    """返回库内已存在的年度列表（升序）。"""
    if source_type:
        cur = conn.execute(
            "SELECT DISTINCT year FROM hospital_src_facts "
            "WHERE source_type=? ORDER BY year ASC",
            (source_type,),
        )
    else:
        cur = conn.execute(
            "SELECT DISTINCT year FROM hospital_src_facts ORDER BY year ASC"
        )
    return [int(row["year"]) for row in cur.fetchall()]


def count_facts(
    conn: sqlite3.Connection,
    *,
    year: int | None = None,
    source_type: str | None = None,
) -> int:
    """统计条数；可选按年度 / source_type 过滤。"""
    sql = "SELECT COUNT(*) AS c FROM hospital_src_facts WHERE 1=1"
    params: list[Any] = []
    if year is not None:
        sql += " AND year=?"
        params.append(int(year))
    if source_type:
        sql += " AND source_type=?"
        params.append(source_type)
    cur = conn.execute(sql, params)
    return int(cur.fetchone()["c"])


def fetch_facts(
    conn: sqlite3.Connection,
    *,
    year: int | None = None,
    source_type: str | None = None,
) -> list[dict[str, Any]]:
    """按年度 / source_type 查询事实，返回 dict 列表。"""
    sql = (
        "SELECT year, source_type, metric_key, metric_name, value, unit, "
        "indicator_code, department, source_file, loaded_at, note "
        "FROM hospital_src_facts WHERE 1=1"
    )
    params: list[Any] = []
    if year is not None:
        sql += " AND year=?"
        params.append(int(year))
    if source_type:
        sql += " AND source_type=?"
        params.append(source_type)
    sql += " ORDER BY year, source_type, metric_key"
    cur = conn.execute(sql, params)
    return [dict(row) for row in cur.fetchall()]


__all__ = [
    "HospitalSrcLoaderError",
    "_COLUMN_ALIASES",
    "_METRIC_DEFS",
    "_METRIC_UNITS",
    "_HIS_COLUMN_ALIASES",
    "_HIS_METRIC_DEFS",
    "_HIS_METRIC_UNITS",
    "_FINANCE_COLUMN_ALIASES",
    "_FINANCE_METRIC_DEFS",
    "_FINANCE_METRIC_UNITS",
    "_MEDICAL_COLUMN_ALIASES",
    "_MEDICAL_METRIC_DEFS",
    "_MEDICAL_METRIC_UNITS",
    "dataframe_to_rows",
    "dataframe_to_rows_his",
    "dataframe_to_rows_finance",
    "dataframe_to_rows_medical",
    "upsert_facts",
    "load_from_dataframe",
    "load_his_from_dataframe",
    "load_finance_from_dataframe",
    "load_medical_from_dataframe",
    "load_csv",
    "load_excel",
    "load_json",
    "load_path",
    "load_his",
    "load_finance",
    "load_medical",
    "list_years",
    "count_facts",
    "fetch_facts",
]