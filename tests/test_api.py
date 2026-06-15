"""Tests for src/api.py — FastAPI REST 接口。

覆盖：

- 模块常量与默认值
- 工具函数（_now_iso / _resolve_*_path / _jsonify / _is_nan / _build_spc_hints）
- Pydantic 模型
- FastAPI ``create_app`` 工厂 + TestClient 端到端覆盖：

    - ``GET  /``                       健康/路由清单
    - ``GET  /audit/health``           DB + meta_dir 可达性
    - ``POST /audit/run``              聚合 + 写库（同年幂等）
    - ``GET  /audit/indicator/{name}`` 单指标元数据 + 多年事实 + SPC hints
    - ``GET  /audit/top``              TOP N（year/type/min_severity/n 过滤）
    - ``GET  /audit/meta``             工具自检（指标覆盖 / 规则触发）
    - ``GET  /audit/forecast``         预测（method / target_year / confidence）
    - ``GET  /audit/anomalies``        异常列表（year/type/code/min_severity/order_by/desc/limit）
- 错误路径：参数越界（422 / 400）/ 未知指标（404）/ 未知 method（400）

测试策略：

- 全部用 ``:memory:`` SQLite + 真实 ``meta/``（与 ``test_cli.py`` 共用 fixture 风格）
- ``TestClient`` 走完整 HTTP 路径；用 ``with`` 上下文确保 lifespan 不残留
- ``httpx`` 与 ``fastapi.testclient.TestClient`` 兼容
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest

from src import api as api_module
from src import db as db_module
from src import indicators_meta as indicators_meta_module


PROJECT_ROOT = Path(__file__).resolve().parents[1]
META_DIR = PROJECT_ROOT / "meta"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_db(tmp_path: Path) -> Path:
    """临时空 DB（已 init_db）。"""
    db_path = tmp_path / "audit.db"
    db_module.init_db(str(db_path))
    return db_path


@pytest.fixture
def populated_db(tmp_path: Path) -> Path:
    """带 K01 / K05 5 年事实 + 指标元数据的临时 DB。"""
    db_path = tmp_path / "audit.db"
    db_module.init_db(str(db_path))
    conn = db_module.get_connection(str(db_path))
    try:
        cur = conn.cursor()
        indicators_meta_module.sync_indicators_to_db(conn, meta_dir=str(META_DIR))
        k01 = [(2020, 35.0), (2021, 36.0), (2022, 37.0), (2023, 38.0), (2024, 39.0)]
        for y, v in k01:
            cur.execute(
                "INSERT INTO national_kpi_facts (year, indicator_code, value, unit) "
                "VALUES (?, ?, ?, ?)",
                (y, "K01", v, "%"),
            )
        k05 = [(2020, 0.020), (2021, 0.022), (2022, 0.021), (2023, 0.080), (2024, 0.090)]
        for y, v in k05:
            cur.execute(
                "INSERT INTO national_kpi_facts (year, indicator_code, value, unit) "
                "VALUES (?, ?, ?, ?)",
                (y, "K05", v, "%"),
            )
        conn.commit()
    finally:
        conn.close()
    return db_path


@pytest.fixture
def app_empty(tmp_db: Path):
    """空 DB 的 FastAPI app。"""
    from fastapi.testclient import TestClient

    app = api_module.create_app(db_path=str(tmp_db), meta_dir=str(META_DIR))
    return TestClient(app)


@pytest.fixture
def app_populated(populated_db: Path):
    """含事实的 FastAPI app。"""
    from fastapi.testclient import TestClient

    app = api_module.create_app(db_path=str(populated_db), meta_dir=str(META_DIR))
    return TestClient(app)


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------


class TestConstants:
    def test_default_filenames(self) -> None:
        assert api_module.DEFAULT_DB_FILENAME == "audit.db"
        assert api_module.DEFAULT_META_DIRNAME == "meta"
        assert api_module.DEFAULT_REPORTS_DIRNAME == "reports"

    def test_env_vars(self) -> None:
        # 模块以常量 ENV_DB_PATH / ENV_META_DIR / ENV_REPORTS_DIR 持有环境变量名
        assert api_module.ENV_DB_PATH == "NATIONAL_PERF_AUDIT_DB"
        assert api_module.ENV_META_DIR == "NATIONAL_PERF_AUDIT_META_DIR"
        assert api_module.ENV_REPORTS_DIR == "NATIONAL_PERF_AUDIT_REPORTS_DIR"

    def test_default_top_n(self) -> None:
        from src import ranking as ranking_module

        assert api_module.DEFAULT_TOP_N == ranking_module.DEFAULT_TOP_N

    def test_default_forecast_params(self) -> None:
        from src import forecast as forecast_module

        assert api_module.DEFAULT_FORECAST_METHOD == forecast_module.DEFAULT_METHOD
        assert api_module.DEFAULT_FORECAST_CONFIDENCE == forecast_module.DEFAULT_CONFIDENCE_Z
        assert api_module.DEFAULT_FORECAST_MA_WINDOW == forecast_module.DEFAULT_MA_WINDOW
        assert api_module.DEFAULT_FORECAST_HW_ALPHA == forecast_module.DEFAULT_HW_ALPHA
        assert api_module.DEFAULT_FORECAST_HW_BETA == forecast_module.DEFAULT_HW_BETA
        assert api_module.DEFAULT_FORECAST_HW_PHI == forecast_module.DEFAULT_HW_PHI

    def test_recent_years_default(self) -> None:
        from src import meta_audit as meta_audit_module

        assert api_module.DEFAULT_RECENT_YEARS == meta_audit_module.DEFAULT_RECENT_YEARS

    def test_fastapi_available_flag(self) -> None:
        # 只要装上 fastapi 即可
        assert isinstance(api_module._FASTAPI_AVAILABLE, bool)
        assert api_module._FASTAPI_AVAILABLE

    def test_all_exports(self) -> None:
        for name in (
            "create_app",
            "DEFAULT_DB_FILENAME",
            "DEFAULT_META_DIRNAME",
            "DEFAULT_REPORTS_DIRNAME",
            "ENV_DB_PATH",
            "ENV_META_DIR",
            "ENV_REPORTS_DIR",
            "DEFAULT_TOP_N",
            "DEFAULT_RECENT_YEARS",
            "DEFAULT_FORECAST_METHOD",
            "_FASTAPI_AVAILABLE",
            "_now_iso",
            "_jsonify",
            "_resolve_db_path",
            "_resolve_meta_dir",
            "_resolve_reports_dir",
        ):
            assert name in api_module.__all__, name


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


class TestHelpers:
    def test_now_iso_format(self) -> None:
        s = api_module._now_iso()
        assert isinstance(s, str)
        assert "T" in s
        assert s.endswith("+00:00") or s.endswith("Z")

    def test_resolve_db_path_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("NATIONAL_PERF_AUDIT_DB", raising=False)
        p = api_module._resolve_db_path(None)
        assert p == Path("audit.db")

    def test_resolve_db_path_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("NATIONAL_PERF_AUDIT_DB", str(Path("data") / "foo.db"))
        p = api_module._resolve_db_path(None)
        assert p == Path("data") / "foo.db"

    def test_resolve_db_path_explicit(self) -> None:
        p = api_module._resolve_db_path("data/x.db")
        assert p == Path("data/x.db")

    def test_resolve_db_path_empty_string(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("NATIONAL_PERF_AUDIT_DB", raising=False)
        p = api_module._resolve_db_path("   ")
        assert p == Path("audit.db")

    def test_resolve_meta_dir_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("NATIONAL_PERF_AUDIT_META_DIR", raising=False)
        p = api_module._resolve_meta_dir(None)
        assert p.name == "meta"

    def test_resolve_meta_dir_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("NATIONAL_PERF_AUDIT_META_DIR", str(Path("data") / "meta"))
        p = api_module._resolve_meta_dir(None)
        assert p == Path("data") / "meta"

    def test_resolve_reports_dir_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("NATIONAL_PERF_AUDIT_REPORTS_DIR", raising=False)
        p = api_module._resolve_reports_dir(None)
        assert p.name == "reports"

    def test_resolve_reports_dir_explicit(self) -> None:
        p = api_module._resolve_reports_dir("data/rep")
        assert p == Path("data/rep")

    def test_meta_dir_default_path(self) -> None:
        assert api_module._meta_dir_default().name == "meta"

    def test_reports_dir_default_path(self) -> None:
        assert api_module._reports_dir_default().name == "reports"

    def test_is_nan_basic(self) -> None:
        assert api_module._is_nan(float("nan")) is True
        assert api_module._is_nan(1.0) is False
        assert api_module._is_nan(None) is False
        assert api_module._is_nan("not-a-number") is False

    def test_jsonify_primitives(self) -> None:
        assert api_module._jsonify(None) is None
        assert api_module._jsonify(1) == 1
        assert api_module._jsonify("x") == "x"
        assert api_module._jsonify(True) is True
        assert api_module._jsonify(3.14) == 3.14

    def test_jsonify_collections(self) -> None:
        assert api_module._jsonify({"a": 1, "b": [2, 3]}) == {"a": 1, "b": [2, 3]}
        assert api_module._jsonify((1, 2)) == [1, 2]
        assert api_module._jsonify([1, 2]) == [1, 2]

    def test_jsonify_path(self) -> None:
        p = Path("data") / "x"
        out = api_module._jsonify(p)
        assert out == str(p)

    def test_jsonify_set(self) -> None:
        out = api_module._jsonify({3, 1, 2})
        assert isinstance(out, list)
        assert sorted(out) == [1, 2, 3]

    def test_jsonify_dataclass(self) -> None:
        from dataclasses import dataclass

        @dataclass
        class _P:
            a: int
            b: str

        assert api_module._jsonify(_P(1, "x")) == {"a": 1, "b": "x"}

    def test_current_year_int(self) -> None:
        y = api_module._current_year()
        assert isinstance(y, int)
        assert 2024 <= y <= 2030

    def test_build_spc_hints_known(self) -> None:
        # K01 在 cusum_params.yaml 中应有覆盖
        hints = api_module._build_spc_hints("K01", str(META_DIR))
        assert "cusum" in hints
        assert "k" in hints["cusum"]
        assert "h" in hints["cusum"]
        assert "side" in hints["cusum"]
        assert "ewma" in hints
        assert "lam" in hints["ewma"]
        assert "l" in hints["ewma"]
        assert "f_test" in hints
        assert "jump" in hints

    def test_build_spc_hints_unknown_returns_dict(self) -> None:
        hints = api_module._build_spc_hints("Z99", str(META_DIR))
        assert isinstance(hints, dict)

    def test_build_spc_hints_invalid_meta_dir(self) -> None:
        # 不存在的 meta_dir 会让 load_*_params 返回空 → get_config_for_indicator
        # 退到模块常量默认值；不会抛错。
        hints = api_module._build_spc_hints("K01", "Z:/nonexistent_meta_dir_xyz")
        assert isinstance(hints, dict)
        assert "cusum" in hints  # 默认值 k=0.5, h=5.0
        assert "ewma" in hints


# ---------------------------------------------------------------------------
# create_app 工厂
# ---------------------------------------------------------------------------


class TestCreateApp:
    def test_create_app_with_path(self, tmp_db: Path) -> None:
        app = api_module.create_app(db_path=str(tmp_db), meta_dir=str(META_DIR))
        assert app.title.startswith("national-perf-audit-sentry")
        paths = {r.path for r in app.routes if hasattr(r, "path")}
        for must in ("/", "/audit/health", "/audit/run", "/audit/top",
                     "/audit/meta", "/audit/forecast", "/audit/anomalies"):
            assert must in paths

    def test_create_app_no_db_path(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("NATIONAL_PERF_AUDIT_DB", str(tmp_path / "auto.db"))
        app = api_module.create_app(meta_dir=str(META_DIR))
        paths = {r.path for r in app.routes if hasattr(r, "path")}
        assert "/audit/health" in paths

    def test_create_app_ensure_db(self, tmp_path: Path) -> None:
        # DB 在第一次请求时自动 init_db（_ensure_db 懒初始化）
        db_path = tmp_path / "new" / "audit.db"
        from fastapi.testclient import TestClient

        app = api_module.create_app(db_path=str(db_path), meta_dir=str(META_DIR))
        client = TestClient(app)
        # /audit/anomalies 会触发 get_conn → _ensure_db
        r = client.get("/audit/anomalies")
        assert r.status_code == 200
        assert db_path.exists()

    def test_create_app_meta_dir_via_env(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("NATIONAL_PERF_AUDIT_META_DIR", str(META_DIR))
        app = api_module.create_app()
        assert app is not None


# ---------------------------------------------------------------------------
# Pydantic 模型
# ---------------------------------------------------------------------------


class TestPydanticModels:
    def test_audit_run_request_defaults(self) -> None:
        from src.api import AuditRunRequest

        req = AuditRunRequest(year=2024)
        assert req.year == 2024
        assert req.include_reconciliation is True
        assert req.include_spc is True
        assert req.include_missing is True
        assert req.known_indicators is None
        assert req.meta_dir is None

    def test_health_response_minimal(self) -> None:
        from src.api import HealthResponse

        resp = HealthResponse(
            status="ok",
            timestamp="2024-01-01T00:00:00+00:00",
            db_path="/tmp/x.db",
            db_exists=True,
            meta_dir="/tmp/meta",
            meta_exists=True,
            engine_modules={"x": True},
        )
        assert resp.status == "ok"
        assert resp.engine_modules["x"] is True

    def test_forecast_indicator_minimal(self) -> None:
        from src.api import ForecastIndicator

        fi = ForecastIndicator(
            indicator_code="K01",
            indicator_name="出院患者手术占比",
            dimension="medical_quality",
            dimension_cn="医疗质量",
            responsible_dept="医务科",
            unit="%",
            method="holt_winters",
            history_years=[2020, 2021, 2022],
            history_values=[35.0, 36.0, 37.0],
            forecast_year=2023,
            forecast_value=38.0,
            lower=37.5,
            upper=38.5,
            confidence=1.96,
            notes=[],
        )
        assert fi.indicator_code == "K01"
        assert fi.lower == 37.5


# ---------------------------------------------------------------------------
# 路由：根路径 + 健康检查
# ---------------------------------------------------------------------------


class TestRootAndHealth:
    def test_root(self, app_empty: Any) -> None:
        r = app_empty.get("/")
        assert r.status_code == 200
        body = r.json()
        assert body["service"] == "national-perf-audit-sentry"
        assert "endpoints" in body
        endpoints = body["endpoints"]
        assert any("/audit/run" in e for e in endpoints)
        assert any("/audit/top" in e for e in endpoints)
        assert any("/audit/forecast" in e for e in endpoints)

    def test_health_empty_db(self, app_empty: Any) -> None:
        r = app_empty.get("/audit/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] in {"ok", "degraded"}
        assert body["meta_exists"] is True
        assert body["db_exists"] is True
        assert body["engine_modules"]["indicators_meta"] is True
        assert body["engine_modules"]["forecast"] is True

    def test_health_degraded_missing_meta(self, tmp_db: Path) -> None:
        from fastapi.testclient import TestClient

        app = api_module.create_app(db_path=str(tmp_db), meta_dir="Z:/no_meta")
        client = TestClient(app)
        r = client.get("/audit/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "degraded"
        assert body["meta_exists"] is False


# ---------------------------------------------------------------------------
# 路由：/audit/run
# ---------------------------------------------------------------------------


class TestAuditRun:
    def test_run_clean(self, app_populated: Any) -> None:
        payload = {"year": 2024}
        r = app_populated.post("/audit/run", json=payload)
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["status"] == "ok"
        assert body["year"] == 2024
        assert body["total_anomalies"] >= 0
        assert "by_type" in body
        assert "by_severity_band" in body

    def test_run_idempotent(self, app_populated: Any) -> None:
        r1 = app_populated.post("/audit/run", json={"year": 2024})
        r2 = app_populated.post("/audit/run", json={"year": 2024})
        assert r1.status_code == 200
        assert r2.status_code == 200
        b1 = r1.json()
        b2 = r2.json()
        assert b1["total_anomalies"] == b2["total_anomalies"]

    def test_run_with_meta_dir_override(self, app_populated: Any) -> None:
        payload = {"year": 2024, "meta_dir": str(META_DIR)}
        r = app_populated.post("/audit/run", json=payload)
        assert r.status_code == 200, r.text

    def test_run_invalid_year(self, app_populated: Any) -> None:
        r = app_populated.post("/audit/run", json={"year": "not-int"})
        assert r.status_code == 422  # Pydantic validation error

    def test_run_missing_year(self, app_populated: Any) -> None:
        r = app_populated.post("/audit/run", json={})
        assert r.status_code == 422

    def test_run_invalid_meta_dir(self, app_populated: Any) -> None:
        # meta_dir 不存在时：aggregate_and_persist 会用默认 SPC/规则参数兜底，
        # 仍然跑完审计，不抛错；返回 status=ok + options.meta_dir 原样回填。
        r = app_populated.post(
            "/audit/run",
            json={"year": 2024, "meta_dir": "Z:/no_such_dir_xyz"},
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["status"] == "ok"
        assert body["options"]["meta_dir"] == "Z:\\no_such_dir_xyz"

    def test_run_skip_spc(self, app_populated: Any) -> None:
        r = app_populated.post(
            "/audit/run",
            json={"year": 2024, "include_spc": False},
        )
        assert r.status_code == 200
        body = r.json()
        # 不跑 SPC → cusum/ewma/variance_change/jump 类异常应为 0
        for k in ("cusum", "ewma", "variance_change", "yoy_jump", "mom_jump", "jump"):
            assert body["by_type"].get(k, 0) == 0


# ---------------------------------------------------------------------------
# 路由：/audit/indicator/{name}
# ---------------------------------------------------------------------------


class TestIndicatorDetail:
    def test_indicator_known(self, app_populated: Any) -> None:
        r = app_populated.get("/audit/indicator/K01")
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["indicator"]["code"] == "K01"
        assert body["indicator"]["dimension_cn"]
        assert body["timeseries_count"] == 5
        assert body["history_years"] == [2020, 2021, 2022, 2023, 2024]
        assert len(body["history_values"]) == 5
        # SPC hints
        assert "spc_hints" in body["indicator"]
        assert "cusum" in body["indicator"]["spc_hints"]

    def test_indicator_unknown(self, app_populated: Any) -> None:
        r = app_populated.get("/audit/indicator/ZZZZ")
        assert r.status_code == 404
        assert "不存在" in r.json()["detail"]

    def test_indicator_no_facts(self, app_empty: Any) -> None:
        r = app_empty.get("/audit/indicator/K01")
        assert r.status_code == 200
        body = r.json()
        assert body["timeseries_count"] == 0
        assert body["history_years"] == []
        assert body["history_values"] == []

    def test_indicator_by_name(self, app_populated: Any) -> None:
        # indicators_meta 支持按 name 查
        from src.indicators_meta import get_indicator

        ind_name = get_indicator("K01", str(META_DIR)).name
        r = app_populated.get(f"/audit/indicator/{ind_name}")
        assert r.status_code == 200
        assert r.json()["indicator"]["code"] == "K01"

    def test_indicator_invalid_meta_dir(self, tmp_db: Path) -> None:
        # get_indicator 在 meta_dir 不存在时会抛 FileNotFoundError → 400
        from fastapi.testclient import TestClient

        app = api_module.create_app(db_path=str(tmp_db), meta_dir="Z:/no_meta_xyz")
        client = TestClient(app)
        r = client.get("/audit/indicator/K01")
        assert r.status_code == 400
        assert "meta_dir" in r.json()["detail"]


# ---------------------------------------------------------------------------
# 路由：/audit/top
# ---------------------------------------------------------------------------


class TestAuditTop:
    def _seed_anomalies(self, populated_db: Path) -> None:
        """插入 2 条已知异常用于排行榜测试。"""
        conn = db_module.get_connection(str(populated_db))
        try:
            cur = conn.cursor()
            cur.execute(
                "INSERT OR REPLACE INTO anomalies (year, anomaly_type, indicator_code, "
                "severity, score_breakdown, evidence, attribution, attribution_text, "
                "rule_id, detected_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    2024, "reconciliation", "K01", 8.5, "{}", "{}", "()", "K01 异常", "RULE-IT-001", "2024-12-31",
                ),
            )
            cur.execute(
                "INSERT OR REPLACE INTO anomalies (year, anomaly_type, indicator_code, "
                "severity, score_breakdown, evidence, attribution, attribution_text, "
                "rule_id, detected_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    2024, "cusum", "K05", 7.0, "{}", "{}", "()", "K05 漂移", "cusum-K05", "2024-12-31",
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def test_top_basic(self, populated_db: Path) -> None:
        self._seed_anomalies(populated_db)
        from fastapi.testclient import TestClient

        app = api_module.create_app(db_path=str(populated_db), meta_dir=str(META_DIR))
        client = TestClient(app)
        r = client.get("/audit/top")
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["total_scanned"] >= 2
        assert body["indicators_aggregated"] >= 2
        assert len(body["rows"]) >= 2
        first = body["rows"][0]
        assert first["rank"] == 1
        assert first["indicator_code"] in {"K01", "K05"}
        # 严重度降序
        if len(body["rows"]) >= 2:
            assert body["rows"][0]["max_severity"] >= body["rows"][1]["max_severity"]

    def test_top_with_year_filter(self, populated_db: Path) -> None:
        self._seed_anomalies(populated_db)
        from fastapi.testclient import TestClient

        app = api_module.create_app(db_path=str(populated_db), meta_dir=str(META_DIR))
        client = TestClient(app)
        r = client.get("/audit/top?year=2024")
        assert r.status_code == 200
        body = r.json()
        assert all(2024 in row["years"] for row in body["rows"])

    def test_top_with_anomaly_type_filter(self, populated_db: Path) -> None:
        self._seed_anomalies(populated_db)
        from fastapi.testclient import TestClient

        app = api_module.create_app(db_path=str(populated_db), meta_dir=str(META_DIR))
        client = TestClient(app)
        r = client.get("/audit/top?anomaly_type=reconciliation")
        assert r.status_code == 200
        body = r.json()
        assert all(row["anomaly_type"] == "reconciliation" for row in body["rows"])

    def test_top_with_min_severity(self, populated_db: Path) -> None:
        self._seed_anomalies(populated_db)
        from fastapi.testclient import TestClient

        app = api_module.create_app(db_path=str(populated_db), meta_dir=str(META_DIR))
        client = TestClient(app)
        r = client.get("/audit/top?min_severity=8.0")
        assert r.status_code == 200
        body = r.json()
        assert all(row["max_severity"] >= 8.0 for row in body["rows"])

    def test_top_with_n(self, populated_db: Path) -> None:
        self._seed_anomalies(populated_db)
        from fastapi.testclient import TestClient

        app = api_module.create_app(db_path=str(populated_db), meta_dir=str(META_DIR))
        client = TestClient(app)
        r = client.get("/audit/top?n=1")
        assert r.status_code == 200
        assert len(r.json()["rows"]) <= 1

    def test_top_invalid_n(self, app_populated: Any) -> None:
        r = app_populated.get("/audit/top?n=999")
        assert r.status_code == 422

    def test_top_negative_min_severity(self, app_populated: Any) -> None:
        r = app_populated.get("/audit/top?min_severity=-1")
        assert r.status_code == 422

    def test_top_empty_db(self, app_empty: Any) -> None:
        r = app_empty.get("/audit/top")
        assert r.status_code == 200
        body = r.json()
        assert body["rows"] == []
        assert body["total_scanned"] == 0

    def test_top_by_priority_keys(self, populated_db: Path) -> None:
        self._seed_anomalies(populated_db)
        from fastapi.testclient import TestClient

        app = api_module.create_app(db_path=str(populated_db), meta_dir=str(META_DIR))
        client = TestClient(app)
        body = client.get("/audit/top").json()
        for k in ("P0", "P1", "P2", "P3"):
            assert k in body["by_priority"]


# ---------------------------------------------------------------------------
# 路由：/audit/meta
# ---------------------------------------------------------------------------


class TestAuditMeta:
    def test_meta_basic(self, app_empty: Any) -> None:
        r = app_empty.get("/audit/meta")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] in {"ok", "degraded", "error"}
        assert body["expected"] == 55
        assert body["in_meta"] >= 0
        assert body["coverage_pct"] >= 0
        assert body["trigger_rate_pct"] >= 0

    def test_meta_with_facts(self, app_populated: Any) -> None:
        r = app_populated.get("/audit/meta")
        assert r.status_code == 200
        body = r.json()
        # K01 + K05 至少应被记入 in_facts
        assert body["in_facts"] >= 2
        assert body["coverage_pct"] > 0

    def test_meta_with_recent_years(self, app_populated: Any) -> None:
        r = app_populated.get("/audit/meta?recent_years=2")
        assert r.status_code == 200
        assert r.json()["status"] in {"ok", "degraded", "error"}

    def test_meta_invalid_recent_years(self, app_populated: Any) -> None:
        r = app_populated.get("/audit/meta?recent_years=0")
        assert r.status_code == 422

    def test_meta_invalid_total_indicators(self, app_populated: Any) -> None:
        r = app_populated.get("/audit/meta?total_indicators=0")
        assert r.status_code == 422

    def test_meta_consistency_run(self, app_populated: Any) -> None:
        # 显式跑两次 SPC 做一致性比对（耗时长但应不报错）
        r = app_populated.get("/audit/meta?run_consistency=true")
        assert r.status_code == 200, r.text
        body = r.json()
        # 跑两次后 consistency_jaccard 应该有值
        assert body["consistency_jaccard"] is not None
        assert body["consistency_status"] in {"ok", "degraded", "error"}

    def test_meta_notes_present(self, app_populated: Any) -> None:
        r = app_populated.get("/audit/meta")
        assert "notes" in r.json()
        assert isinstance(r.json()["notes"], list)


# ---------------------------------------------------------------------------
# 路由：/audit/forecast
# ---------------------------------------------------------------------------


class TestAuditForecast:
    def test_forecast_default(self, app_populated: Any) -> None:
        r = app_populated.get("/audit/forecast")
        assert r.status_code == 200, r.text
        body = r.json()
        # K01/K05 有 5 年历史 → 应至少返回 2 条
        assert body["n_indicators"] >= 2
        assert body["n_with_history"] >= 2
        assert body["target_year"] >= 2025
        assert body["method"] == "holt_winters"
        assert len(body["forecasts"]) >= 2
        first = body["forecasts"][0]
        assert first["indicator_code"] in {"K01", "K05"}
        assert first["forecast_year"] >= 2025
        assert first["forecast_value"] is not None
        assert first["lower"] is not None
        assert first["upper"] is not None
        # 置信区间上下界大小关系
        assert first["lower"] <= first["upper"]

    def test_forecast_with_target_year(self, app_populated: Any) -> None:
        r = app_populated.get("/audit/forecast?target_year=2030")
        assert r.status_code == 200
        body = r.json()
        assert body["target_year"] == 2030
        for fc in body["forecasts"]:
            assert fc["forecast_year"] == 2030

    def test_forecast_method_linear(self, app_populated: Any) -> None:
        r = app_populated.get("/audit/forecast?method=linear_regression")
        assert r.status_code == 200
        body = r.json()
        assert body["method"] == "linear_regression"
        for fc in body["forecasts"]:
            assert fc["method"] == "linear_regression"

    def test_forecast_method_ma(self, app_populated: Any) -> None:
        r = app_populated.get("/audit/forecast?method=moving_average&ma_window=2")
        assert r.status_code == 200
        body = r.json()
        assert body["method"] == "moving_average"

    def test_forecast_invalid_method(self, app_populated: Any) -> None:
        r = app_populated.get("/audit/forecast?method=unknown_method_xyz")
        assert r.status_code == 400
        assert "参数" in r.json()["detail"]

    def test_forecast_invalid_confidence(self, app_populated: Any) -> None:
        r = app_populated.get("/audit/forecast?confidence=0")
        assert r.status_code == 422

    def test_forecast_with_codes_filter(self, app_populated: Any) -> None:
        r = app_populated.get("/audit/forecast?indicator_codes=K01")
        assert r.status_code == 200
        body = r.json()
        assert body["n_indicators"] >= 1
        assert all(fc["indicator_code"] == "K01" for fc in body["forecasts"])

    def test_forecast_skip_empty_false(self, app_populated: Any) -> None:
        r = app_populated.get("/audit/forecast?skip_empty=false&indicator_codes=K01,K02")
        assert r.status_code == 200
        body = r.json()
        # K02 无历史；skip_empty=false 时也应返回（forecast_value 为 None）
        codes = {fc["indicator_code"] for fc in body["forecasts"]}
        assert "K01" in codes
        assert "K02" in codes

    def test_forecast_hw_alpha_out_of_range(self, app_populated: Any) -> None:
        r = app_populated.get("/audit/forecast?hw_alpha=1.5")
        assert r.status_code == 422


# ---------------------------------------------------------------------------
# 路由：/audit/anomalies
# ---------------------------------------------------------------------------


class TestAuditAnomalies:
    def _seed_anomalies(self, populated_db: Path) -> None:
        conn = db_module.get_connection(str(populated_db))
        try:
            cur = conn.cursor()
            cur.execute(
                "INSERT OR REPLACE INTO anomalies (year, anomaly_type, indicator_code, "
                "severity, score_breakdown, evidence, attribution, attribution_text, "
                "rule_id, detected_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (2023, "reconciliation", "K01", 5.0, "{}", "{}", "()", "x", "R1", "2023-12-31"),
            )
            cur.execute(
                "INSERT OR REPLACE INTO anomalies (year, anomaly_type, indicator_code, "
                "severity, score_breakdown, evidence, attribution, attribution_text, "
                "rule_id, detected_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (2024, "reconciliation", "K01", 8.5, "{}", "{}", "()", "x", "R1", "2024-12-31"),
            )
            cur.execute(
                "INSERT OR REPLACE INTO anomalies (year, anomaly_type, indicator_code, "
                "severity, score_breakdown, evidence, attribution, attribution_text, "
                "rule_id, detected_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (2024, "cusum", "K05", 7.0, "{}", "{}", "()", "x", "C1", "2024-12-31"),
            )
            conn.commit()
        finally:
            conn.close()

    def test_anomalies_basic(self, populated_db: Path) -> None:
        self._seed_anomalies(populated_db)
        from fastapi.testclient import TestClient

        app = api_module.create_app(db_path=str(populated_db), meta_dir=str(META_DIR))
        client = TestClient(app)
        r = client.get("/audit/anomalies")
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["count"] >= 3
        assert body["count"] == len(body["items"])

    def test_anomalies_filter_year(self, populated_db: Path) -> None:
        self._seed_anomalies(populated_db)
        from fastapi.testclient import TestClient

        app = api_module.create_app(db_path=str(populated_db), meta_dir=str(META_DIR))
        client = TestClient(app)
        r = client.get("/audit/anomalies?year=2024")
        assert r.status_code == 200
        body = r.json()
        assert all(item["year"] == 2024 for item in body["items"])

    def test_anomalies_filter_type(self, populated_db: Path) -> None:
        self._seed_anomalies(populated_db)
        from fastapi.testclient import TestClient

        app = api_module.create_app(db_path=str(populated_db), meta_dir=str(META_DIR))
        client = TestClient(app)
        r = client.get("/audit/anomalies?anomaly_type=cusum")
        assert r.status_code == 200
        body = r.json()
        assert all(item["anomaly_type"] == "cusum" for item in body["items"])

    def test_anomalies_filter_indicator(self, populated_db: Path) -> None:
        self._seed_anomalies(populated_db)
        from fastapi.testclient import TestClient

        app = api_module.create_app(db_path=str(populated_db), meta_dir=str(META_DIR))
        client = TestClient(app)
        r = client.get("/audit/anomalies?indicator_code=K05")
        assert r.status_code == 200
        body = r.json()
        assert all(item["indicator_code"] == "K05" for item in body["items"])

    def test_anomalies_filter_min_severity(self, populated_db: Path) -> None:
        self._seed_anomalies(populated_db)
        from fastapi.testclient import TestClient

        app = api_module.create_app(db_path=str(populated_db), meta_dir=str(META_DIR))
        client = TestClient(app)
        r = client.get("/audit/anomalies?min_severity=7.0")
        assert r.status_code == 200
        body = r.json()
        assert all(item["severity"] >= 7.0 for item in body["items"])

    def test_anomalies_order_by_year_asc(self, populated_db: Path) -> None:
        self._seed_anomalies(populated_db)
        from fastapi.testclient import TestClient

        app = api_module.create_app(db_path=str(populated_db), meta_dir=str(META_DIR))
        client = TestClient(app)
        r = client.get("/audit/anomalies?order_by=year&descending=false")
        assert r.status_code == 200
        body = r.json()
        years = [item["year"] for item in body["items"]]
        assert years == sorted(years)

    def test_anomalies_limit(self, populated_db: Path) -> None:
        self._seed_anomalies(populated_db)
        from fastapi.testclient import TestClient

        app = api_module.create_app(db_path=str(populated_db), meta_dir=str(META_DIR))
        client = TestClient(app)
        r = client.get("/audit/anomalies?limit=2")
        assert r.status_code == 200
        body = r.json()
        assert body["count"] == 2
        assert len(body["items"]) == 2

    def test_anomalies_invalid_order_by(self, app_populated: Any) -> None:
        r = app_populated.get("/audit/anomalies?order_by=bogus_field")
        assert r.status_code == 400
        assert "order_by" in r.json()["detail"]

    def test_anomalies_invalid_min_severity(self, app_populated: Any) -> None:
        r = app_populated.get("/audit/anomalies?min_severity=-1")
        assert r.status_code == 422

    def test_anomalies_empty_db(self, app_empty: Any) -> None:
        r = app_empty.get("/audit/anomalies")
        assert r.status_code == 200
        body = r.json()
        assert body["count"] == 0
        assert body["items"] == []

    def test_anomalies_meta_fields(self, populated_db: Path) -> None:
        self._seed_anomalies(populated_db)
        from fastapi.testclient import TestClient

        app = api_module.create_app(db_path=str(populated_db), meta_dir=str(META_DIR))
        client = TestClient(app)
        body = client.get("/audit/anomalies?limit=1").json()
        item = body["items"][0]
        # 关键字段
        for k in ("year", "anomaly_type", "indicator_code", "severity", "detected_at"):
            assert k in item


# ---------------------------------------------------------------------------
# 端到端冒烟
# ---------------------------------------------------------------------------


class TestEndToEnd:
    def test_full_pipeline(self, populated_db: Path) -> None:
        """完整流程：run → top → meta → forecast → indicator → anomalies。"""
        from fastapi.testclient import TestClient

        app = api_module.create_app(db_path=str(populated_db), meta_dir=str(META_DIR))
        client = TestClient(app)

        # 1) /audit/run
        r = client.post("/audit/run", json={"year": 2024})
        assert r.status_code == 200, r.text
        run_body = r.json()
        assert run_body["status"] == "ok"

        # 2) /audit/top
        r = client.get("/audit/top?n=10")
        assert r.status_code == 200
        top_body = r.json()
        # 同年跑出来的异常 ≥ 0 条
        assert top_body["total_scanned"] >= 0

        # 3) /audit/meta
        r = client.get("/audit/meta")
        assert r.status_code == 200
        meta_body = r.json()
        assert meta_body["in_facts"] >= 2

        # 4) /audit/forecast
        r = client.get("/audit/forecast?target_year=2025")
        assert r.status_code == 200
        fc_body = r.json()
        assert fc_body["target_year"] == 2025
        assert fc_body["n_indicators"] >= 2

        # 5) /audit/indicator/K01
        r = client.get("/audit/indicator/K01")
        assert r.status_code == 200
        ind_body = r.json()
        assert ind_body["timeseries_count"] == 5

        # 6) /audit/anomalies
        r = client.get("/audit/anomalies?year=2024")
        assert r.status_code == 200
        anom_body = r.json()
        assert anom_body["count"] >= 0
        # JSON 字段序列化（score_breakdown / evidence / attribution 应该被 json.loads）
        if anom_body["items"]:
            first = anom_body["items"][0]
            assert isinstance(first["score_breakdown"], dict)
            assert isinstance(first["evidence"], dict)
            assert isinstance(first["attribution"], (list, tuple, dict))