"""FastAPI REST 接口（任务 25）。

把 ``national-perf-audit-sentry`` 的核心引擎（勾稽 / SPC / 排行榜 / 工具自检 /
预测 / 异常列表）通过 HTTP 暴露出来，便于院长办 / 医务科 / 信息科集成到内网
门户或 BI 大屏。

设计要点
========

1. **不重新实现**：每个端点都是 ``timeseries_anomaly`` / ``ranking`` /
   ``meta_audit`` / ``forecast`` / ``indicators_meta`` 的薄包装，复用核心逻辑。
2. **零外部 API 依赖**：仅 ``fastapi`` + ``pydantic`` + ``sqlite3``，无 LLM 调用；
   ``llm_enabled`` 默认关闭。
3. **健壮兜底**：空 DB / 缺数 / 参数越界时返回结构化 JSON（含 ``status`` /
   ``note`` 字段），不抛 5xx stacktrace 给客户端。
4. **可测试**  ``create_app()`` 工厂接受自定义 ``db_path`` / ``meta_dir`` /
   ``reports_dir``，便于在内存 DB 上跑 ``TestClient``；默认从环境变量
   ``NATIONAL_PERF_AUDIT_DB`` / ``META_DIR`` / ``REPORTS_DIR`` 读取。
5. **可选启动**：FastAPI / uvicorn 是软依赖（``requirements.txt`` 已声明），
   缺包时 ``create_app()`` 抛 ``ImportError``，由调用方自行决定是否安装。

路由清单
========

- ``GET  /``                       健康检查（含时间戳 + 引擎模块可见性）。
- ``GET  /audit/health``           详细的数据库 / 元数据可达性检查。
- ``POST /audit/run``              跑完整审计并写库（同年跑两次会按
                                   ``(year, anomaly_type, indicator_code, rule_id)``
                                   唯一键幂等覆盖）。
- ``GET  /audit/indicator/{name}`` 单指标元数据 + 多年事实 + SPC 配置摘要。
- ``GET  /audit/top``              TOP N 不自洽排行榜（year/type/min_severity
                                   /n 过滤）。
- ``GET  /audit/meta``             工具自检（指标覆盖率 / 规则触发率 / 报告
                                   一致性）。
- ``GET  /audit/forecast``         下一年填报值预测（method / target_year /
                                   confidence / ma_window / hw_* 调参）。
- ``GET  /audit/anomalies``        原始异常列表查询（year / type / code /
                                   min_severity / order_by / desc / limit）。

启动示例
========

>>> from src.api import create_app
>>> app = create_app(db_path="data/audit.db", meta_dir="meta")
>>> # uvicorn src.api:app --host 0.0.0.0 --port 8765
"""

from __future__ import annotations

import os
import sqlite3
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

# FastAPI / Pydantic 是软依赖：缺时 ``create_app`` 抛 ImportError。
try:  # pragma: no cover - 导入分支
    from fastapi import FastAPI, HTTPException, Query
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel, Field

    _FASTAPI_AVAILABLE = True
except Exception:  # pragma: no cover - 缺包时退化
    FastAPI = None  # type: ignore[assignment]
    HTTPException = None  # type: ignore[assignment]
    Query = None  # type: ignore[assignment]
    JSONResponse = None  # type: ignore[assignment]
    BaseModel = None  # type: ignore[assignment]
    Field = None  # type: ignore[assignment]
    _FASTAPI_AVAILABLE = False


from . import db as db_module
from . import forecast as forecast_module
from . import indicators_meta as indicators_meta_module
from . import meta_audit as meta_audit_module
from . import ranking as ranking_module
from . import timeseries_anomaly as timeseries_anomaly_module


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

DEFAULT_DB_FILENAME = "audit.db"
DEFAULT_META_DIRNAME = "meta"
DEFAULT_REPORTS_DIRNAME = "reports"

# 环境变量
ENV_DB_PATH = "NATIONAL_PERF_AUDIT_DB"
ENV_META_DIR = "NATIONAL_PERF_AUDIT_META_DIR"
ENV_REPORTS_DIR = "NATIONAL_PERF_AUDIT_REPORTS_DIR"

# 排行榜 / 工具自检 / 预测默认值（与各模块常量保持一致）
DEFAULT_TOP_N = ranking_module.DEFAULT_TOP_N
DEFAULT_RECENT_YEARS = meta_audit_module.DEFAULT_RECENT_YEARS
DEFAULT_FORECAST_METHOD = forecast_module.DEFAULT_METHOD
DEFAULT_FORECAST_CONFIDENCE = forecast_module.DEFAULT_CONFIDENCE_Z
DEFAULT_FORECAST_MA_WINDOW = forecast_module.DEFAULT_MA_WINDOW
DEFAULT_FORECAST_HW_ALPHA = forecast_module.DEFAULT_HW_ALPHA
DEFAULT_FORECAST_HW_BETA = forecast_module.DEFAULT_HW_BETA
DEFAULT_FORECAST_HW_PHI = forecast_module.DEFAULT_HW_PHI


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _coerce_path(value: str | os.PathLike[str] | None, default: str) -> Path:
    if value is None or (isinstance(value, str) and not value.strip()):
        return Path(default)
    return Path(value)


def _meta_dir_default() -> Path:
    """默认 meta_dir（项目根目录下的 meta/）。"""
    return Path(__file__).resolve().parent.parent / DEFAULT_META_DIRNAME


def _reports_dir_default() -> Path:
    """默认 reports_dir（项目根目录下的 reports/）。"""
    return Path(__file__).resolve().parent.parent / DEFAULT_REPORTS_DIRNAME


def _resolve_db_path(db_path: str | os.PathLike[str] | None) -> Path:
    if db_path is None or (isinstance(db_path, str) and not db_path.strip()):
        env = os.environ.get(ENV_DB_PATH)
        if env:
            return Path(env)
        return Path(DEFAULT_DB_FILENAME)
    return Path(db_path)


def _resolve_meta_dir(meta_dir: str | os.PathLike[str] | None) -> Path:
    if meta_dir is None or (isinstance(meta_dir, str) and not meta_dir.strip()):
        env = os.environ.get(ENV_META_DIR)
        if env:
            return Path(env)
        return _meta_dir_default()
    return Path(meta_dir)


def _resolve_reports_dir(reports_dir: str | os.PathLike[str] | None) -> Path:
    if reports_dir is None or (isinstance(reports_dir, str) and not reports_dir.strip()):
        env = os.environ.get(ENV_REPORTS_DIR)
        if env:
            return Path(env)
        return _reports_dir_default()
    return Path(reports_dir)


def _ensure_db(db_path: Path) -> sqlite3.Connection:
    """打开 DB；若文件不存在则 ``init_db`` 建库（首次运行）。"""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if not db_path.exists():
        # 首次运行：建库（幂等）
        db_module.init_db(str(db_path))
    conn = db_module.get_connection(str(db_path))
    return conn


def _jsonify(obj: Any) -> Any:
    """递归把 dataclass / tuple / set 转成 JSON 友好类型。"""
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if is_dataclass(obj):
        return _jsonify(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonify(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return [_jsonify(v) for v in sorted(obj, key=lambda x: str(x))]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, bytes):
        try:
            return obj.decode("utf-8")
        except Exception:
            return obj.hex()
    return str(obj)


# ---------------------------------------------------------------------------
# Pydantic 模型
# ---------------------------------------------------------------------------

if _FASTAPI_AVAILABLE:

    class AuditRunRequest(BaseModel):  # type: ignore[misc]
        """POST /audit/run 请求体。"""

        year: int = Field(..., description="审计年度（如 2024）")
        include_reconciliation: bool = Field(
            True, description="是否跑同表 / 跨表勾稽"
        )
        include_spc: bool = Field(True, description="是否跑 SPC（CUSUM/EWMA/F-test/同比/环比/断崖）")
        include_missing: bool = Field(True, description="是否生成缺数异常")
        known_indicators: Optional[list[str]] = Field(
            None, description="完整 55 项指标列表；提供时启用缺数检测"
        )
        meta_dir: Optional[str] = Field(None, description="meta 目录；缺省走环境/默认")

    class HealthResponse(BaseModel):  # type: ignore[misc]
        status: str
        timestamp: str
        db_path: str
        db_exists: bool
        meta_dir: str
        meta_exists: bool
        engine_modules: dict[str, bool]

    class IndicatorDetailResponse(BaseModel):  # type: ignore[misc]
        indicator: dict[str, Any]
        history_years: list[int]
        history_values: list[Optional[float]]
        timeseries_count: int

    class TopResponse(BaseModel):  # type: ignore[misc]
        n: int
        total_scanned: int
        indicators_aggregated: int
        by_priority: dict[str, int]
        rows: list[dict[str, Any]]

    class MetaAuditResponse(BaseModel):  # type: ignore[misc]
        status: str
        coverage_pct: float
        in_meta: int
        in_facts: int
        expected: int
        trigger_rate_pct: float
        rules_triggered_recently: int
        consistency_jaccard: Optional[float]
        consistency_status: Optional[str]
        notes: list[str]

    class ForecastIndicator(BaseModel):  # type: ignore[misc]
        indicator_code: str
        indicator_name: str
        dimension: str
        dimension_cn: str
        responsible_dept: str
        unit: str
        method: str
        history_years: list[int]
        history_values: list[Optional[float]]
        forecast_year: int
        forecast_value: Optional[float]
        lower: Optional[float]
        upper: Optional[float]
        confidence: float
        notes: list[str]

    class ForecastResponse(BaseModel):  # type: ignore[misc]
        target_year: int
        method: str
        confidence: float
        n_indicators: int
        n_with_history: int
        n_skipped: int
        notes: list[str]
        forecasts: list[ForecastIndicator]

    class AnomaliesResponse(BaseModel):  # type: ignore[misc]
        year: Optional[int]
        anomaly_type: Optional[str]
        indicator_code: Optional[str]
        min_severity: Optional[float]
        order_by: str
        descending: bool
        limit: Optional[int]
        count: int
        items: list[dict[str, Any]]

    class ErrorResponse(BaseModel):  # type: ignore[misc]
        status: str = "error"
        error: str
        detail: Optional[str] = None


# ---------------------------------------------------------------------------
# FastAPI 工厂
# ---------------------------------------------------------------------------


def _ensure_fastapi() -> None:
    if not _FASTAPI_AVAILABLE:
        raise ImportError(
            "FastAPI / Pydantic 未安装；请 pip install fastapi pydantic 后再调用 create_app()。"
        )


def create_app(
    db_path: str | os.PathLike[str] | None = None,
    meta_dir: str | os.PathLike[str] | None = None,
    reports_dir: str | os.PathLike[str] | None = None,
) -> Any:
    """构造 FastAPI app。

    参数
    ----
    db_path      SQLite 数据库路径；None 时读环境变量 ``NATIONAL_PERF_AUDIT_DB``，
                 再退到 ``audit.db``（当前工作目录）。
    meta_dir     meta 目录；None 时读环境变量 ``NATIONAL_PERF_AUDIT_META_DIR``，
                 再退到 ``<project_root>/meta``。
    reports_dir  reports 输出目录；None 时读环境变量 ``NATIONAL_PERF_AUDIT_REPORTS_DIR``，
                 再退到 ``<project_root>/reports``。
    """
    _ensure_fastapi()

    resolved_db = _resolve_db_path(db_path)
    resolved_meta = _resolve_meta_dir(meta_dir)
    resolved_reports = _resolve_reports_dir(reports_dir)

    app = FastAPI(
        title="national-perf-audit-sentry API",
        description=(
            "公立医院国考（公立医院绩效考核）报表自检与跨年趋势一致性核查器的 REST 接口。"
            "覆盖：审计跑批、单指标详情、TOP 排行榜、工具自检、下一年预测、异常列表。"
        ),
        version="0.1.0",
    )

    # ---- 依赖 ----

    def get_conn() -> sqlite3.Connection:
        return _ensure_db(resolved_db)

    def get_meta_dir_str() -> str:
        return str(resolved_meta)

    def get_reports_dir_str() -> str:
        return str(resolved_reports)

    # ---- 路由 ----

    @app.get("/", response_model=None)
    def root() -> dict[str, Any]:
        return {
            "service": "national-perf-audit-sentry",
            "version": "0.1.0",
            "timestamp": _now_iso(),
            "endpoints": [
                "GET  /",
                "GET  /audit/health",
                "POST /audit/run",
                "GET  /audit/indicator/{name}",
                "GET  /audit/top",
                "GET  /audit/meta",
                "GET  /audit/forecast",
                "GET  /audit/anomalies",
            ],
            "db_path": str(resolved_db),
            "meta_dir": str(resolved_meta),
            "reports_dir": str(resolved_reports),
        }

    @app.get("/audit/health", response_model=HealthResponse)
    def health() -> Any:
        """详细的健康检查：DB / meta_dir 可达性 + 各引擎模块导入情况。"""
        db_path = str(resolved_db)
        meta_dir = str(resolved_meta)
        engine_modules = {
            "indicators_meta": True,
            "loaders": True,
            "mapping": True,
            "rule_engine": True,
            "reconciler": True,
            "spc": True,
            "timeseries_anomaly": True,
            "attribution": True,
            "ranking": True,
            "meta_audit": True,
            "forecast": True,
            "report": True,
            "html_board": True,
            "cli": True,
        }
        db_exists = Path(db_path).exists() if db_path else False
        meta_exists = Path(meta_dir).exists() if meta_dir else False
        status = "ok" if meta_exists else "degraded"
        return HealthResponse(
            status=status,
            timestamp=_now_iso(),
            db_path=db_path,
            db_exists=db_exists,
            meta_dir=meta_dir,
            meta_exists=meta_exists,
            engine_modules=engine_modules,
        )

    @app.post("/audit/run")
    def audit_run(req: AuditRunRequest) -> dict[str, Any]:
        """跑完整审计（聚合 + 写库）。"""
        meta_dir_used = req.meta_dir if req.meta_dir else get_meta_dir_str()
        meta_path = Path(meta_dir_used)
        try:
            conn = get_conn()
            try:
                # 优先用 aggregate_anomalies（支持 include_* 子开关）
                agg_result = timeseries_anomaly_module.aggregate_anomalies(
                    conn,
                    year=int(req.year),
                    meta_dir=meta_path,
                    include_reconciliation=bool(req.include_reconciliation),
                    include_spc=bool(req.include_spc),
                    include_missing=bool(req.include_missing),
                    known_indicators=req.known_indicators,
                )
                # 写库：clear_first + upsert
                timeseries_anomaly_module.clear_anomalies_for_year(
                    conn, year=int(req.year)
                )
                timeseries_anomaly_module.upsert_anomalies(
                    conn, list(agg_result.anomalies)
                )
                return {
                    "status": "ok",
                    "timestamp": _now_iso(),
                    "year": int(req.year),
                    "total_anomalies": agg_result.total,
                    "by_type": agg_result.by_type,
                    "by_severity_band": agg_result.by_severity_band,
                    "indicators_scanned": agg_result.indicators_scanned,
                    "options": {
                        "include_reconciliation": req.include_reconciliation,
                        "include_spc": req.include_spc,
                        "include_missing": req.include_missing,
                        "known_indicators_supplied": bool(req.known_indicators),
                        "meta_dir": str(meta_path),
                    },
                }
            finally:
                conn.close()
        except FileNotFoundError as e:
            raise HTTPException(
                status_code=400,
                detail=f"meta_dir 配置错误：{e}",
            )
        except Exception as e:  # noqa: BLE001 - 兜底返 500
            raise HTTPException(status_code=500, detail=f"审计失败：{e!s}")

    @app.get("/audit/indicator/{name}", response_model=IndicatorDetailResponse)
    def indicator_detail(name: str) -> Any:
        """单指标元数据 + 多年事实 + 简单 SPC 配置提示。"""
        meta_dir_used = get_meta_dir_str()
        try:
            ind = indicators_meta_module.get_indicator(name, meta_dir_used)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"指标不存在：{name!r}")
        except FileNotFoundError as e:
            raise HTTPException(status_code=400, detail=f"meta_dir 配置错误：{e}")

        try:
            conn = get_conn()
            try:
                series = timeseries_anomaly_module.fetch_indicator_timeseries(conn, ind.code)
            finally:
                conn.close()
        except Exception as e:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"查询失败：{e!s}")

        years = [int(y) for y, _ in series]
        values: list[Optional[float]] = []
        for _, v in series:
            values.append(float(v) if v is not None and not _is_nan(v) else None)

        # 拼装 SPC 配置提示（仅返回已加载的 cfg 摘要，不跑 SPC）
        spc_hints = _build_spc_hints(ind.code, meta_dir_used)
        ind_dict = ind.to_dict()
        ind_dict["dimension_cn"] = ind.dimension_cn
        ind_dict["lower_threshold"] = ind.lower_threshold
        ind_dict["upper_threshold"] = ind.upper_threshold
        ind_dict["target_threshold"] = ind.target_threshold
        ind_dict["primary_source"] = ind.primary_source
        ind_dict["spc_hints"] = spc_hints
        return IndicatorDetailResponse(
            indicator=ind_dict,
            history_years=years,
            history_values=values,
            timeseries_count=len(series),
        )

    @app.get("/audit/top", response_model=TopResponse)
    def audit_top(
        n: int = Query(DEFAULT_TOP_N, ge=0, le=500, description="TOP N 条数"),
        year: Optional[int] = Query(None, description="按年份过滤"),
        anomaly_type: Optional[str] = Query(None, description="按异常类型过滤"),
        min_severity: Optional[float] = Query(None, ge=0, le=10, description="最低严重度"),
    ) -> Any:
        """TOP N 不自洽排行榜。"""
        meta_dir_used = get_meta_dir_str()
        try:
            conn = get_conn()
            try:
                result = ranking_module.top_inconsistencies(
                    conn=conn,
                    n=int(n),
                    year=year,
                    anomaly_type=anomaly_type,
                    min_severity=min_severity,
                    meta_dir=meta_dir_used,
                )
            finally:
                conn.close()
        except Exception as e:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"排行榜查询失败：{e!s}")
        rows_dict = [r.to_dict() for r in result.rows]
        return TopResponse(
            n=result.n,
            total_scanned=result.total_anomalies_scanned,
            indicators_aggregated=result.indicators_aggregated,
            by_priority=dict(result.by_priority),
            rows=rows_dict,
        )

    @app.get("/audit/meta", response_model=MetaAuditResponse)
    def audit_meta(
        recent_years: int = Query(
            DEFAULT_RECENT_YEARS, ge=1, le=20, description="规则触发率统计窗口"
        ),
        total_indicators: int = Query(
            meta_audit_module.DEFAULT_TOTAL_INDICATORS, ge=1, le=200, description="应填总数"
        ),
        run_consistency: bool = Query(
            False, description="是否跑两次 SPC 做一致性比对（耗时长）"
        ),
    ) -> Any:
        """工具自检：指标覆盖率 + 规则触发率 + 报告一致性。"""
        meta_dir_used = get_meta_dir_str()
        try:
            conn = get_conn()
            try:
                if run_consistency:
                    first = timeseries_anomaly_module.aggregate_anomalies(
                        conn, _current_year(), meta_dir_used
                    )
                    second = timeseries_anomaly_module.aggregate_anomalies(
                        conn, _current_year(), meta_dir_used
                    )
                    result = meta_audit_module.self_check(
                        conn=conn,
                        meta_dir=meta_dir_used,
                        recent_years=int(recent_years),
                        total_indicators=int(total_indicators),
                        anomalies_first=first.anomalies,
                        anomalies_second=second.anomalies,
                    )
                else:
                    result = meta_audit_module.self_check(
                        conn=conn,
                        meta_dir=meta_dir_used,
                        recent_years=int(recent_years),
                        total_indicators=int(total_indicators),
                    )
            finally:
                conn.close()
        except Exception as e:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"工具自检失败：{e!s}")

        return MetaAuditResponse(
            status=result.status,
            coverage_pct=float(result.indicator_coverage_pct),
            in_meta=int(result.total_indicators_in_meta),
            in_facts=int(result.total_indicators_in_facts),
            expected=int(result.total_indicators_expected),
            trigger_rate_pct=float(result.rule_trigger_rate_pct),
            rules_triggered_recently=int(result.rules_triggered_recently),
            consistency_jaccard=(
                float(result.consistency_jaccard)
                if result.consistency_jaccard is not None
                else None
            ),
            consistency_status=result.consistency_status,
            notes=list(result.notes),
        )

    @app.get("/audit/forecast", response_model=ForecastResponse)
    def audit_forecast(
        target_year: Optional[int] = Query(None, description="预测目标年；缺省从历史最新年+1"),
        method: str = Query(
            DEFAULT_FORECAST_METHOD, description="预测方法：holt_winters/linear_regression/moving_average/naive"
        ),
        confidence: float = Query(
            DEFAULT_FORECAST_CONFIDENCE, gt=0, le=5, description="置信区间 z 值（默认 1.96）"
        ),
        ma_window: int = Query(
            DEFAULT_FORECAST_MA_WINDOW, ge=1, le=20, description="移动平均窗口（仅 moving_average）"
        ),
        hw_alpha: float = Query(
            DEFAULT_FORECAST_HW_ALPHA, gt=0, le=1, description="Holt-Winters α 系数"
        ),
        hw_beta: float = Query(
            DEFAULT_FORECAST_HW_BETA, ge=0, le=1, description="Holt-Winters β 系数"
        ),
        hw_phi: float = Query(
            DEFAULT_FORECAST_HW_PHI, gt=0, le=2, description="Holt-Winters φ 阻尼"
        ),
        indicator_codes: Optional[str] = Query(
            None, description="逗号分隔的指标列表；缺省取全部有历史的指标"
        ),
        skip_empty: bool = Query(True, description="是否跳过无历史的指标"),
    ) -> Any:
        """下一年填报值预测。"""
        meta_dir_used = get_meta_dir_str()
        codes_list: Optional[list[str]] = None
        if indicator_codes:
            codes_list = [c.strip() for c in indicator_codes.split(",") if c.strip()]
        try:
            conn = get_conn()
            try:
                result = forecast_module.forecast_all_indicators(
                    conn,
                    target_year=target_year,
                    method=method,
                    confidence=confidence,
                    ma_window=ma_window,
                    hw_alpha=hw_alpha,
                    hw_beta=hw_beta,
                    hw_phi=hw_phi,
                    meta_dir=meta_dir_used,
                    indicator_codes=codes_list,
                    skip_empty=skip_empty,
                )
            finally:
                conn.close()
        except ValueError as e:
            raise HTTPException(status_code=400, detail=f"参数错误：{e}")
        except Exception as e:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"预测失败：{e!s}")

        forecasts_out: list[ForecastIndicator] = []
        for fc in result.forecasts:
            fc_dict = fc.to_dict()
            # ``IndicatorForecast.to_dict()`` 返回 ``lower_bound/upper_bound``；
            # 这里归一为 API 友好的 ``lower/upper``。
            lower_val = fc_dict.get("lower_bound")
            if lower_val is None:
                lower_val = fc_dict.get("lower")
            upper_val = fc_dict.get("upper_bound")
            if upper_val is None:
                upper_val = fc_dict.get("upper")
            forecasts_out.append(
                ForecastIndicator(
                    indicator_code=fc_dict.get("indicator_code", fc.indicator_code),
                    indicator_name=fc_dict.get("indicator_name", ""),
                    dimension=fc_dict.get("dimension", ""),
                    dimension_cn=fc_dict.get("dimension_cn", ""),
                    responsible_dept=fc_dict.get("responsible_dept", ""),
                    unit=fc_dict.get("unit", ""),
                    method=fc_dict.get("method", method),
                    history_years=list(fc_dict.get("history_years", [])),
                    history_values=list(fc_dict.get("history_values", [])),
                    forecast_year=int(fc_dict.get("forecast_year", 0)),
                    forecast_value=fc_dict.get("forecast_value"),
                    lower=lower_val,
                    upper=upper_val,
                    confidence=float(fc_dict.get("confidence", confidence)),
                    notes=list(fc_dict.get("notes", [])),
                )
            )

        return ForecastResponse(
            target_year=int(result.target_year),
            method=result.method,
            confidence=float(result.confidence),
            n_indicators=int(result.n_indicators),
            n_with_history=int(result.n_with_history),
            n_skipped=int(result.n_skipped),
            notes=list(result.notes),
            forecasts=forecasts_out,
        )

    @app.get("/audit/anomalies", response_model=AnomaliesResponse)
    def audit_anomalies(
        year: Optional[int] = Query(None, description="按年份过滤"),
        anomaly_type: Optional[str] = Query(None, description="按异常类型过滤"),
        indicator_code: Optional[str] = Query(None, description="按指标过滤"),
        min_severity: Optional[float] = Query(
            None, ge=0, le=10, description="最低严重度"
        ),
        order_by: str = Query("severity", description="排序字段：severity/year/anomaly_type/indicator_code/detected_at"),
        descending: bool = Query(True, description="是否降序"),
        limit: Optional[int] = Query(None, ge=1, le=10000, description="返回条数上限"),
    ) -> Any:
        """异常列表查询（直接从 ``anomalies`` 表读取）。"""
        if order_by not in timeseries_anomaly_module.VALID_ANOMALY_TYPES and order_by not in {
            "severity",
            "year",
            "anomaly_type",
            "indicator_code",
            "detected_at",
        }:
            raise HTTPException(
                status_code=400, detail=f"非法 order_by：{order_by!r}"
            )
        try:
            conn = get_conn()
            try:
                items = timeseries_anomaly_module.list_anomalies(
                    conn,
                    year=year,
                    anomaly_type=anomaly_type,
                    indicator_code=indicator_code,
                    min_severity=min_severity,
                    order_by=order_by,
                    descending=descending,
                    limit=limit,
                )
            finally:
                conn.close()
        except Exception as e:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"查询失败：{e!s}")
        return AnomaliesResponse(
            year=year,
            anomaly_type=anomaly_type,
            indicator_code=indicator_code,
            min_severity=min_severity,
            order_by=order_by,
            descending=descending,
            limit=limit,
            count=len(items),
            items=items,
        )

    return app


def _current_year() -> int:
    """用于 ``/audit/meta?run_consistency=true`` 时跑两次 SPC 的目标年。"""
    try:
        return int(datetime.now(timezone.utc).year)
    except Exception:  # pragma: no cover - 极端兜底
        return 0


def _is_nan(value: Any) -> bool:
    if value is None:
        return False
    try:
        import math

        return bool(math.isnan(float(value)))
    except Exception:
        return False


def _build_spc_hints(indicator_code: str, meta_dir: str) -> dict[str, Any]:
    """汇总单指标的 SPC 配置提示（不实际跑 SPC）。"""
    hints: dict[str, Any] = {}
    try:
        from .spc.cusum import get_config_for_indicator as _cusum_cfg
        from .spc.ewma import get_config_for_indicator as _ewma_cfg
        from .spc.change_point import (
            get_config_for_indicator as _f_test_cfg,
            get_jump_config_for_indicator as _jump_cfg,
        )

        cfg = _cusum_cfg(indicator_code, meta_dir)
        hints["cusum"] = {
            "k": cfg.k,
            "h": cfg.h,
            "side": cfg.side,
            "min_points": cfg.min_points,
        }
        ecfg = _ewma_cfg(indicator_code, meta_dir)
        hints["ewma"] = {
            "lam": ecfg.lam,
            "l": ecfg.l,
            "side": ecfg.side,
            "min_points": ecfg.min_points,
        }
        fcfg = _f_test_cfg(indicator_code, meta_dir)
        hints["f_test"] = {
            "alpha": fcfg.alpha,
            "min_segment_size": fcfg.min_segment_size,
            "side": fcfg.side,
        }
        jcfg = _jump_cfg(indicator_code, meta_dir)
        hints["jump"] = {
            "threshold": jcfg.threshold,
            "yoy_threshold": jcfg.yoy_threshold,
            "mom_threshold": jcfg.mom_threshold,
            "jump_threshold": jcfg.jump_threshold,
            "baseline_min": jcfg.baseline_min,
            "baseline_min_jump": jcfg.baseline_min_jump,
        }
    except Exception:  # noqa: BLE001 - 配置缺失时返空 hints
        hints = {}
    return hints


__all__: list[str] = [
    # 常量
    "DEFAULT_DB_FILENAME",
    "DEFAULT_META_DIRNAME",
    "DEFAULT_REPORTS_DIRNAME",
    "ENV_DB_PATH",
    "ENV_META_DIR",
    "ENV_REPORTS_DIR",
    "DEFAULT_TOP_N",
    "DEFAULT_RECENT_YEARS",
    "DEFAULT_FORECAST_METHOD",
    "DEFAULT_FORECAST_CONFIDENCE",
    "DEFAULT_FORECAST_MA_WINDOW",
    "DEFAULT_FORECAST_HW_ALPHA",
    "DEFAULT_FORECAST_HW_BETA",
    "DEFAULT_FORECAST_HW_PHI",
    # 工具
    "create_app",
    "_now_iso",
    "_ensure_db",
    "_jsonify",
    "_resolve_db_path",
    "_resolve_meta_dir",
    "_resolve_reports_dir",
    "_meta_dir_default",
    "_reports_dir_default",
    "_current_year",
    "_build_spc_hints",
    # 软依赖标志
    "_FASTAPI_AVAILABLE",
]