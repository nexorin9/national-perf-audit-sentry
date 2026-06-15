# Public Hospital National Performance Audit (Guokao) Report Self-Check & Cross-Year Trend Consistency Verifier

> **Chinese Name**: 国考哨兵 (Guokao Sentinel) ｜ **CLI Name**: `national-perf-audit-sentry` ｜ **Subsystems**: Performance Office / President's Office / Medical Affairs / IT / Medical Records / Finance ｜ **Approach**: Rule Engine + SPC + Report Generation (weak LLM, optional)

`national-perf-audit-sentry` is a "Guokao report self-check" three-in-one toolkit combining a **local CLI + HTML dashboard + FastAPI service**. It loads the **55 national KPI indicators**, **4 Weitong (Health Statistics) tables**, and **hospital-internal source data (medical record front sheets / HIS / Finance / Medical Affairs ledgers)** into SQLite, then automatically runs **three self-check passes**:

1. **Intra-table reconciliation**: verify decomposition / ratio / balance relationships within the same report (e.g., `surgery ≥ level-4 surgery`, `medical revenue ≥ drug revenue`)
2. **Cross-table reconciliation**: verify whether field definitions line up between national KPIs vs. Weitong same-indicator vs. HIS/Finance/Medical Records source data
3. **Cross-year SPC (Statistical Process Control)**: apply **CUSUM**, **EWMA**, **variance-change F-test**, and **cliff z-score** to year-over-year time series to detect mean drift and single-point jumps

It outputs three deliverables that can be pasted directly into the President's Office meeting:

- 📄 **Markdown briefing**: `reports/national_perf_audit_<year>.md` (with rectification checklist)
- 📊 **HTML dashboard**: `reports/national_perf_audit_<year>.html` (multi-year trend + SPC control charts + anomaly highlighting)
- 🖥️ **Rich CLI terminal report**: colorized tables + progress bars + tree-structured anomalies

It also provides a **FastAPI REST service** (`/audit/run`, `/audit/indicator/{name}`, `/audit/top`, `/audit/meta`, `/audit/forecast`, `/audit/anomalies`, `/audit/health`) so the IT department can plug it into internal BI dashboards.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Use Cases](#use-cases)
- [Core Capability Matrix](#core-capability-matrix)
- [Reverse Creativity (Not Just "Inspect", but "Be Inspected" and "Generate")](#reverse-creativity-not-just-inspect-but-be-inspected-and-generate)
- [Module List](#module-list)
- [Installation](#installation)
- [Quick Start (30 seconds)](#quick-start-30-seconds)
- [Full CLI Examples](#full-cli-examples)
- [API Usage](#api-usage)
- [Data Format](#data-format)
- [Anomaly Types & Attribution](#anomaly-types--attribution)
- [Design Tradeoffs](#design-tradeoffs)
- [Troubleshooting FAQ](#troubleshooting-faq)

---

## Use Cases

- **Before Guokao submission season**: run a self-check pass on indicators to spot "ledger-report mismatches" before submission, avoiding post-hoc returns
- **Cross-year review**: import 3–5 years of data, run SPC to find indicators with "silently drifting means" — exposing problems earlier than single-point comparisons
- **President's Office meeting**: Markdown briefing + HTML dashboard displayed directly; optional weak LLM produces attribution notes (template-filled when no LLM is available)
- **Multi-department hospital sign-off**: Medical / Finance / Medical Records / IT each upload their data, run cross-table reconciliation to locate definition conflicts
- **Pre-grade-review / pre-flight-inspection self-check**: run `meta-audit` to view indicator coverage + rule trigger rate, discovering "unmaintained" indicators
- **Before performance bonus allocation**: use `forecast` to preview next year's submission value, identifying departments that will clearly rank at the bottom for targeted coaching

---

## Core Capability Matrix

| Pass | Algorithm / Rule | Input | Output | Module |
|---|---|---|---|---|
| **Intra-table reconciliation** | 18 rules (`meta/rules_intra_table.yaml`) | emr / his / finance / medical same-table fields | `violations` | `src/reconciler.py::run_intra_table` |
| **Cross-table reconciliation** | 10 rules (`meta/rules_cross_table.yaml`) | national_kpi + weitong + 4 hospital-internal sources | `violations` | `src/reconciler.py::run_cross_table` |
| **CUSUM drift** | One-sided / two-sided cumulative sum (k=0.5, h=4.0 default) | Single-indicator multi-year values | `trigger_year + side + magnitude` | `src/spc/cusum.py` |
| **EWMA shift** | Exponentially weighted moving average (λ=0.25, L=2.7 default) | Single-indicator multi-year values | `trigger_year + ewma + UCL/LCL` | `src/spc/ewma.py` |
| **Variance change** | F-test (α=0.05 default + per-indicator override) | Single-indicator multi-year values | `split_year + ratio + p_value` | `src/spc/change_point.py::f_test_variance_change` |
| **YoY / MoM / Cliff** | z-score (YoY 2.5 / MoM 2.5 / Jump 3.0 default) | Single-indicator multi-year values | `trigger_year + z + direction` | `src/spc/change_point.py::zscore_yoy / zscore_mom / jump_detector` |
| **Cross-year anomaly aggregation** | 3 anomaly categories + scoring + severity bands (low/medium/high/critical) | Outputs from above 6 categories | `anomalies` table + JSON | `src/timeseries_anomaly.py` |
| **Rule-based attribution** | YAML rules + placeholder rendering (`{left_source}.{left_field}` etc.) | anomaly.evidence | `attribution_types + reasons + title` | `src/attribution.py` |
| **LLM attribution** | Chat Completions (OpenAI-compatible, optional) | anomaly summary | Natural-language explanation (≤200 chars) | `src/attribution.py::explain_with_llm` |
| **Inconsistency ranking** | Sort by max_severity DESC + P0-P3 priority | anomalies | TOP N table | `src/ranking.py::top_inconsistencies` |
| **Tool self-check** | Indicator coverage + rule trigger rate + report consistency (Jaccard) | meta + facts + anomalies | `meta_audit.json` | `src/meta_audit.py` |
| **Next-year preview** | Holt-Winters / linear regression / moving average / naive | Single-indicator history | forecast + confidence interval | `src/forecast.py` |
| **Markdown briefing** | Jinja2 template (`templates/report.md.j2`) | All of the above | `national_perf_audit_<year>.md` | `src/report.py` |
| **HTML dashboard** | Plotly.js + Jinja2 (`templates/board.html.j2`) | All of the above | `national_perf_audit_<year>.html` | `src/html_board.py` |
| **REST API** | FastAPI 8 routes | HTTP requests | JSON responses | `src/api.py` |
| **Rich CLI** | Click + Rich (soft dependency) | Command line | Colorized terminal report | `src/cli.py` |

---

## Reverse Creativity (Not Just "Inspect", but "Be Inspected" and "Generate")

The project itself is a "report that audits reports", but **being only an inspector makes it a single-point tool**. To avoid this, three reverse-creativity features are introduced so the tool can both "**self-check**", "**evaluate itself**", and "**preview ahead**":

| Reverse Type | Project Module | One-line Description | Where to Find It |
|---|---|---|---|
| **Subject-object swap** (Who audits whom?) | `meta_audit` tool self-check | Health-check the "self-check tool" itself: of the 55 indicators, how many do I have configured? How many times have rules been triggered in the last N years? Are results consistent when running the same data twice? | `meta-audit` subcommand / `GET /audit/meta` |
| **Input-output swap** (audited vs. submitting) | `forecast` next-year preview | Use historical time series to back-derive "which range next-year submission will fall into", turning "**diagnosis**" into "**submission assistance**" | `forecast` subcommand / `GET /audit/forecast` |
| **Scale inversion** (granular vs. ranking) | `top_inconsistencies` inconsistency ranking | Sort all fine-grained anomalies by severity DESC, TOP N outputs responsible department + rectification priority P0-P3, upgrading from "**single-point diagnosis**" to "**department dashboard**" | `show-top` subcommand / `GET /audit/top` |

> These reverse designs avoid the flatness of "the tool only outputs a checklist", making the product **both usable, evaluable, and capable of previewing ahead**.

---

## Module List

```
national-perf-audit-sentry/
├── src/
│   ├── loaders/                  # National KPI / Weitong / hospital-internal source loaders
│   │   ├── national_kpi.py       # 55 national KPI indicators loader
│   │   ├── weitong.py            # Weitong tables 1–4 loader
│   │   └── hospital_src.py       # emr / his / finance / medical loader
│   ├── spc/                      # 4 SPC engines
│   │   ├── cusum.py              # CUSUM mean drift
│   │   ├── ewma.py               # EWMA shift
│   │   └── change_point.py       # F-test + z-score YoY/MoM/cliff
│   ├── db.py                     # SQLite schema + init/reset
│   ├── indicators_meta.py        # 55-indicator metadata schema + query interface
│   ├── mapping.py                # Indicator ↔ multi-source field mapping + unit conversion
│   ├── rule_engine.py            # Generic rule engine (intra/cross/threshold)
│   ├── reconciler.py             # Intra-table / cross-table reconciliation
│   ├── timeseries_anomaly.py     # Cross-year anomaly aggregation + DB persistence
│   ├── attribution.py            # Attribution (rule version + LLM stub)
│   ├── ranking.py                # Inconsistency ranking
│   ├── meta_audit.py             # Tool self-check
│   ├── forecast.py               # Next-year forecast
│   ├── report.py                 # Markdown briefing generation
│   ├── html_board.py             # HTML dashboard generation
│   ├── cli.py                    # Rich CLI (5 subcommands)
│   ├── api.py                    # FastAPI REST (8 routes)
│   └── generate_sample_data.py   # 5-year 55-indicator sample data generator
├── meta/
│   ├── kpi_indicators.yaml       # 55-indicator metadata
│   ├── indicator_schema.json     # JSON Schema
│   ├── field_mapping.yaml        # Indicator ↔ multi-source field mapping
│   ├── rules_intra_table.yaml    # 18 intra-table reconciliation rules
│   ├── rules_cross_table.yaml    # 10 cross-table reconciliation rules
│   ├── cusum_params.yaml         # CUSUM tuning
│   ├── ewma_params.yaml          # EWMA tuning
│   ├── jump_params.yaml          # YoY/MoM/cliff tuning
│   └── attribution_rules.yaml    # Attribution rules
├── templates/
│   ├── report.md.j2              # Markdown briefing template
│   └── board.html.j2             # HTML dashboard template
├── data/                         # Sample data (minimal reproducible set)
│   ├── kpi_2020_2024.csv
│   ├── weitong_t1.csv / t2 / t3 / t4
│   └── hospital_src/emr.csv / his.csv / finance.csv / medical.csv
├── tests/                        # 1460 unit + end-to-end tests
├── requirements.txt
├── .gitignore
├── README.md
└── buymeacoffee.png
```

---

## Installation

```bash
# Recommended in a virtual environment (avoid polluting global site-packages)
python -m venv .venv
source .venv/bin/activate          # Linux / macOS
.venv\Scripts\activate             # Windows (PowerShell / CMD)

pip install -r requirements.txt
```

**Core dependencies** (see `requirements.txt` for details): `click` / `rich` (soft dependency, falls back to plain if missing) / `pandas` / `numpy` / `scipy` / `pyyaml` / `jinja2` / `plotly` / `fastapi` / `uvicorn` / `pytest` / `pytest-cov` / `httpx`.

> For offline / intranet deployment, replace `pip install` with offline wheels: `pip install --no-index --find-links=wheels/ -r requirements.txt`.

---

## Quick Start (30 seconds)

```bash
# 1) Generate sample data (5 years × 55 indicators + 4 Weitong tables + 4 hospital-internal sources, with 18 injected anomalies)
python -m src.generate_sample_data --out data/ --seed 42

# 2) Run full audit (load → intra-table reconciliation → cross-table reconciliation → cross-year SPC → ranking → self-check → forecast → Markdown briefing)
national-perf-audit-sentry run --year 2024 --db ./audit.db

# 3) View ranking / self-check / forecast / single indicator
national-perf-audit-sentry show-top --n 10
national-perf-audit-sentry meta-audit
national-perf-audit-sentry forecast --name 出院患者手术占比
national-perf-audit-sentry show-indicator --name 出院患者手术占比
```

After running, deliverables are in `reports/`:

```
reports/
├── national_perf_audit_2024.md         # Markdown briefing (9 complete sections)
├── national_perf_audit_2024.html       # HTML dashboard (with Plotly control charts)
├── top_inconsistencies.json            # TOP N ranking
├── meta_audit.json                     # Tool self-check result
└── forecast.json                       # Next-year submission preview
```

---

## Full CLI Examples

CLI name: `national-perf-audit-sentry`, with **5 subcommands**: `run` / `show-indicator` / `meta-audit` / `forecast` / `show-top`. All subcommands support `--plain` to force plain-text output (convenient for CI / no-TTY environments).

### 1. `run` — Run full audit

```bash
# Most common: audit 2024, write to ./audit.db, all deliverables to reports/
national-perf-audit-sentry run --year 2024 --db ./audit.db

# Skip tool self-check (faster)
national-perf-audit-sentry run --year 2024 --no-meta-audit

# Skip next-year forecast
national-perf-audit-sentry run --year 2024 --no-forecast

# Use linear regression instead of Holt-Winters for forecast
national-perf-audit-sentry run --year 2024 --forecast-method linear_regression

# Lock forecast target year (default = last historical year + 1)
national-perf-audit-sentry run --year 2024 --forecast-target-year 2026

# Don't write Markdown briefing (only write JSON ranking / self-check / forecast)
national-perf-audit-sentry run --year 2024 --no-markdown

# Force plain mode (no Rich colorization / progress bar / tree)
national-perf-audit-sentry run --year 2024 --plain
```

**Options summary**:

| Option | Description | Default |
|---|---|---|
| `--year` (required) | Audit year (e.g., `2024`) | — |
| `--db` | SQLite database path | `./audit.db` |
| `--meta-dir` | meta directory | `./meta` |
| `--reports-dir` | reports directory | `./reports` |
| `--no-meta-audit` | Skip tool self-check | False |
| `--no-forecast` | Skip next-year forecast | False |
| `--forecast-method` | `holt_winters` / `linear_regression` / `moving_average` / `naive` | `holt_winters` |
| `--forecast-target-year` | Forecast target year | last historical year + 1 |
| `--no-markdown` | Don't write Markdown briefing | False |
| `--plain` | Force plain output (no Rich) | False |

### 2. `show-indicator` — View single indicator

```bash
# By name (Chinese)
national-perf-audit-sentry show-indicator --name 出院患者手术占比

# By indicator code
national-perf-audit-sentry show-indicator K01
```

Output: indicator metadata (code / name / dimension / threshold / responsible department) + multi-year facts + SPC config summary (cusum/ewma/f_test/jump four-category parameters).

### 3. `meta-audit` — Tool self-check

```bash
# Default recent 3-year window
national-perf-audit-sentry meta-audit

# Recent 5-year window
national-perf-audit-sentry meta-audit --recent-years 5

# Custom reports directory
national-perf-audit-sentry meta-audit --reports-dir ./reports/audit/
```

Output: `reports/meta_audit.json`, containing `status` (ok/degraded/error), `indicator_coverage_pct`, `rules_triggered_recently`, `consistency_jaccard` and other fields.

### 4. `forecast` — Next-year forecast

```bash
# Single indicator (by name)
national-perf-audit-sentry forecast --name 出院患者手术占比

# Single indicator (by code)
national-perf-audit-sentry forecast --name K01

# Specify method
national-perf-audit-sentry forecast --name K01 --method linear_regression
national-perf-audit-sentry forecast --name Z13 --method moving_average

# Moving average window
national-perf-audit-sentry forecast --name Z13 --method moving_average --confidence 2.58

# Specify multiple indicators
national-perf-audit-sentry forecast --codes K01 --codes K05 --codes Z13

# Lock target year
national-perf-audit-sentry forecast --name K01 --target-year 2026
```

Output: `reports/forecast.json`, containing `forecasts` list (each entry `history_values + forecast_value + lower + upper + method`).

### 5. `show-top` — Inconsistency ranking

```bash
# TOP 10 (default)
national-perf-audit-sentry show-top

# TOP 20
national-perf-audit-sentry show-top --n 20

# Only see 2024 CUSUM drift
national-perf-audit-sentry show-top --year 2024 --type cusum

# Severity ≥ 8.0 (P0/P1)
national-perf-audit-sentry show-top --min-severity 8.0
```

Output: terminal Rich table (indicator / dimension / responsible department / anomaly type / severity / priority P0-P3) + simultaneously writes `reports/top_inconsistencies.json`.

### Exit Code Convention

- `0`: success (including "data normal no anomaly" and "data has anomaly, report generated")
- `1`: error (missing file / invalid parameter / database unreachable)

---

## API Usage

Start the service:

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8765
# Or with custom paths:
NATIONAL_PERF_AUDIT_DB=./audit.db \
NATIONAL_PERF_AUDIT_META_DIR=./meta \
NATIONAL_PERF_AUDIT_REPORTS_DIR=./reports \
uvicorn src.api:app --host 0.0.0.0 --port 8765
```

**Route List**:

| Method | Path | Description |
|---|---|---|
| GET | `/` | Health check + route list + engine module visibility |
| GET | `/audit/health` | Detailed database / metadata reachability + 14 engine module status |
| POST | `/audit/run` | Run full audit and write to DB (idempotent overwrite for same year) |
| GET | `/audit/indicator/{name}` | Single indicator metadata + multi-year facts + SPC config summary |
| GET | `/audit/top` | TOP N ranking (year/type/min_severity/n filtering) |
| GET | `/audit/meta` | Tool self-check (coverage / trigger rate / consistency) |
| GET | `/audit/forecast` | Next-year submission value forecast |
| GET | `/audit/anomalies` | Raw anomaly list query |

### curl Examples

```bash
# 1) Health check
curl http://localhost:8765/

# 2) Detailed health (including engine module visibility)
curl http://localhost:8765/audit/health

# 3) Run full audit (POST, write to DB)
curl -X POST 'http://localhost:8765/audit/run?year=2024'

# Skip SPC (only reconciliation + missing data)
curl -X POST 'http://localhost:8765/audit/run?year=2024&include_spc=false'

# 4) Query single indicator (by code)
curl 'http://localhost:8765/audit/indicator/K01'

# By Chinese name
curl 'http://localhost:8765/audit/indicator/出院患者手术占比'

# 5) TOP N ranking
curl 'http://localhost:8765/audit/top?n=10'

# Only see 2024 cusum drift, severity ≥ 8.0
curl 'http://localhost:8765/audit/top?year=2024&type=cusum&min_severity=8.0'

# 6) Tool self-check (default recent 3 years)
curl 'http://localhost:8765/audit/meta'

# Enable consistency comparison (run aggregate_anomalies twice and compute Jaccard)
curl 'http://localhost:8765/audit/meta?recent_years=5&run_consistency=true'

# 7) Next-year forecast (default holt_winters)
curl 'http://localhost:8765/audit/forecast'

# Specify method + confidence
curl 'http://localhost:8765/audit/forecast?method=linear_regression&confidence=1.96'

# Only K01
curl 'http://localhost:8765/audit/forecast?indicator_codes=K01'

# 8) Anomaly list (support sorting + limit)
curl 'http://localhost:8765/audit/anomalies?year=2024&limit=20'
curl 'http://localhost:8765/audit/anomalies?min_severity=7.0&order_by=severity&desc=true'
```

### Error Response Convention

- `422`: parameter out of range (e.g., `year < 2000`, `n < 1`, `confidence <= 0`)
- `404`: indicator not found (e.g., `/audit/indicator/ZZZZ`)
- `400`: illegal parameter (e.g., `order_by=bogus`)

All error responses are JSON: `{"detail": "..."}` or modeled `ErrorResponse`.

---

## Data Format

The tool accepts CSV / Excel / JSON (medical record front sheet) input, with column-name Chinese-English synonym normalization. The most common types:

### 1) National KPIs (`data/kpi_*.csv`)

```csv
year,indicator_code,value,unit,responsible_dept,note
2024,K01,12.5,%,医务科,
2024,K05,0.020,%,院感科,
2024,Z13,150.30,元/人次,财务科,
```

Required columns: `year` / `indicator_code` / `value`. Optional: `unit` / `responsible_dept` / `note`.
Synonym normalization: `年度` / `年份` → `year`; `指标编号` / `编号` / `code` → `indicator_code`; `数值` / `指标值` / `value` → `value`.

### 2) Weitong 4 Tables (`data/weitong_t{1..4}.csv`)

```csv
year,weitong_code,value,unit,indicator_code,responsible_dept,note
2024,WT1-01,56.33,%,K01,医务科,卫统1表（出院患者手术占比）
2024,WT2-01,87.99,%,K09,医务科,卫统2表（抢救成功率）
2024,WT3-01,93.81,分,M01,党办,卫统3表（门诊满意度）
2024,WT4-01,30.04,人,C01,人事科,卫统4表（卫生技术人员数）
```

Table number auto-inference rules (filename): contains `t1` / `wt1` / `卫统1` / `table1` → table 1; `WT2-01` code prefix `WTn-` also infers.
`indicator_code` column optional (defaults to mapping in `meta/field_mapping.yaml`).

### 3) Medical Record Front Sheet (`data/hospital_src/emr.csv`)

```csv
patient_id,admission_date,discharge_date,outcome,death_flag,admission_condition,surgery_flag,surgery_grade,minimally_invasive_flag,type1_incision_flag,complication_flag,pathway_flag,pathway_complete_flag,readmission_30d_flag,correct_primary_dx,primary_dx_code,surgery_code,department,year
P202000000,2020-06-02,2020-06-07,稳定,0,急,0,0,0,0,0,1,1,0,1,I99.4,,骨科,2020
P202000001,2020-04-19,2020-04-27,转院,0,一般,1,1,1,0,0,1,1,0,1,I94.1,51.09,重症,2020
```

`year` can be auto-derived from `admission_date` / `discharge_date`. `death_flag` supports `1/0/是/否/yes/no/true/false`; if `outcome` contains "死亡", `death_flag=1` is auto-derived.

### 4) HIS / Finance / Medical Affairs Ledger (`data/hospital_src/{his,finance,medical}.csv`)

```csv
# his.csv (HIS monthly)
year,month,order_count,prescription_count,total_charges,inpatient_bed_days,open_bed_days,outpatient_visits,discharge_count,avg_length_of_stay,bed_occupancy_rate,department,note
2024,1,63129,47441,97742670.54,36900,39691,95637,3983,8.59,91.62,全院,

# finance.csv (Finance monthly)
year,month,total_revenue,medical_revenue,outpatient_revenue,inpatient_revenue,drug_revenue,exam_revenue,lab_revenue,material_revenue,service_revenue,total_cost,personnel_cost,energy_cost,medical_surplus,total_debt,total_assets,fiscal_grant,department,note
2024,1,123408012.86,99988571.03,31748413.9,68667322.75,28953868.88,10023067.75,7573463.77,15227726.26,38522789.62,107438732.86,40469902.0,996953.22,5070002.37,63410157.96,169125988.11,15225519.06,全院,

# medical.csv (Medical Affairs ledger monthly)
year,month,rescue_count,rescue_success_count,surgery_count,emergency_critical_count,medical_incident_count,complaint_count,antibiotic_ddds,antibiotic_user_count,essential_drug_user_count,inpatient_days_for_antibiotic,department,note
2024,1,98,89,1491,457,0,7,36.62,1456,1833,23377,全院,
```

Loaders perform **upsert** with the unique key `(year, source_type, metric_key)`, allowing multi-file append / overwrite.

### Field Mapping & Unit Conversion

- Full field mapping in `meta/field_mapping.yaml` (covering 7 source types × 50+ Chinese-English aliases + 5 unit conversions)
- Explicit indicator ↔ source mapping in `meta/field_mapping.yaml::indicator_mappings` (29 entries, covering K01-K16 / Z01-Z19 / C01)
- Unit conversion examples: `元 ↔ 万元` (factor=0.0001), `千 ↔ 个` (factor=1000), `万 ↔ 个` (factor=10000)

---

## Anomaly Types & Attribution

The tool categorizes anomalies into **8 types** (`src/timeseries_anomaly.py::VALID_ANOMALY_TYPES`):

| anomaly_type | Chinese | Trigger Condition | Algorithm |
|---|---|---|---|
| `reconciliation` | Reconciliation violation | Intra-table or cross-table rule failure | `rule_engine` |
| `cusum` | CUSUM drift | CUSUM cumulative sum exceeds limit (k=0.5, h=4.0) | `cusum.two_sided_cusum` |
| `ewma` | EWMA shift | EWMA crosses control limit (λ=0.25, L=2.7) | `ewma.ewma_control_limits` |
| `variance_change` | Variance change | F-test two-tailed p < α (α=0.05) | `change_point.f_test_variance_change` |
| `yoy_jump` | YoY jump | YoY z-score ≥ 2.5 | `change_point.zscore_yoy` |
| `mom_jump` | MoM jump | MoM z-score ≥ 2.5 | `change_point.zscore_mom` |
| `jump` | Single-point jump | median+MAD robust z ≥ 3.0 | `change_point.jump_detector` |
| `missing` | Data missing | Known indicator has no facts that year | `aggregate_anomalies` |

**Severity Bands** (score 0–10):

| band | Range | Color (HTML) |
|---|---|---|
| `low` | < 3.0 | Gray |
| `medium` | 3.0 – 6.0 | Blue |
| `high` | 6.0 – 8.0 | Yellow |
| `critical` | ≥ 8.0 | Red |

**Priority Mapping** (only used for ranking P0-P3, consistent with severity):

| Priority | Threshold | Meaning |
|---|---|---|
| **P0** | severity ≥ 8.0 | Immediate rectification (critical) |
| **P1** | 6.0 – 8.0 | This-week rectification (high) |
| **P2** | 3.0 – 6.0 | This-month rectification (medium) |
| **P3** | < 3.0 | Monitor (low) |

**Attribution** (rule version + LLM optional):
- Rule version: see `src/attribution.py` + `meta/attribution_rules.yaml`, select rule by anomaly_type + filter by condition, output `attribution_types + reasons + title`
- LLM version: see `src/attribution.py::explain_with_llm`, requires `OPENAI_API_KEY` + `NATIONAL_PERF_USE_LLM=1`; falls back to template on failure / no SDK / no key

---

## Design Tradeoffs

- **Weak LLM**: core detection is **pure rules + SPC + reconciliation** (no hallucination risk); LLM is only used for **attribution note wording**, falls back to template when no LLM is available
- **Zero external API dependencies**: local SQLite + local CLI + local FastAPI, can run offline on intranet; LLM invocation is an **optional enhancement** and does not block main flow
- **Chinese-context practical fit**: closely aligned with national 55 KPIs / Weitong 4 tables / medical record front sheets / Finance / Medical Affairs multi-source data, using natural Chinese-context terminology (self-check, reconciliation, SPC control charts, rectification checklist, responsible department, pre-inspection prep); no Western courtroom / legal drama metaphors imported
- **Single Source of Truth (SSOT)**: all 18 intra-table reconciliation + 10 cross-table reconciliation + 4 SPC parameter categories reside in `meta/*.yaml`, business experts can adjust thresholds / k / h / λ without touching code
- **Idempotent persistence**: running `aggregate_anomalies` twice for the same year will **overwrite** by the unique key `(year, anomaly_type, indicator_code, rule_id)`, avoiding duplicate rows
- **Soft dependencies**: Rich / Plotly / FastAPI are all soft dependencies, automatically degrading when packages are missing (CLI → plain, HTML → error message, API → ImportError)

---

## Troubleshooting FAQ

### Installation / Environment

- **Q: `pip install -r requirements.txt` fails on intranet?**
  A: First `pip download -r requirements.txt -d wheels/` to download offline, then `pip install --no-index --find-links=wheels/ -r requirements.txt`.

- **Q: No `national-perf-audit-sentry` command (`command not found`)?**
  A: Choose one of two paths:
  1. `pip install -e .` (when project root contains `pyproject.toml`);
  2. Use directly `python -m src.cli run --year 2024`.

- **Q: Rich is not installed, can the CLI still be used?**
  A: Yes. `src/cli.py` detects missing Rich and automatically degrades to plain text (`--plain` to force-enable). Tables degrade to tab-separated.

### Data / Loading

- **Q: No data under `data/`, running `run` leaves `reports/` empty?**
  A: First run `python -m src.generate_sample_data --out data/ --seed 42` to generate sample data, or put your own CSV into `data/` then explicitly load via `src.loaders.*.load_path(...)`.

- **Q: Inconsistent column names (e.g., `年度` vs. `year`)?**
  A: Loader has column-name synonym normalization (covering 25+ Chinese-English aliases), see `src/loaders/*.py::column_aliases`.

- **Q: Mixed year formats (`2024` / `2024年` / `2024-03`)?**
  A: Loader supports auto-parsing; explicit `year` column takes priority, defaults are derived from date columns.

- **Q: Values contain thousands separators / `%` / `¥`?**
  A: `_parse_numeric_value` will automatically strip them, see `src/loaders/hospital_src.py`.

### SPC / Threshold Tuning

- **Q: Too many SPC false positives?**
  A: Adjust `meta/cusum_params.yaml` / `meta/ewma_params.yaml` / `meta/jump_params.yaml` / `meta/f_test_params.yaml` (recommend simultaneously raising h / L / threshold three gears).

- **Q: SPC missing real drift?**
  A: Lower h / L / threshold (more sensitive), or add more aggressive parameters for that indicator in the `per_indicator` section.

- **Q: Ranking priorities P0/P1/P2/P3 don't align with hospital rectification flow?**
  A: Adjust the 4-tier thresholds in `src/ranking.py::SEVERITY_PRIORITY_THRESHOLDS`, or add custom tiers in `meta/ranking_thresholds.yaml` (currently uses code constants).

### API / Service

- **Q: `uvicorn` startup reports `ImportError: fastapi`?**
  A: `pip install fastapi uvicorn`, or confirm `requirements.txt` is installed.

- **Q: `GET /audit/forecast?method=bogus` returns 400?**
  A: Legal methods are only `holt_winters` / `linear_regression` / `moving_average` / `naive`.

- **Q: `POST /audit/run` finishes but doesn't write to `audit.db`?**
  A: Default path uses environment variable `NATIONAL_PERF_AUDIT_DB`, defaulting to `./audit.db`; can be explicitly overridden with query parameter `db_path` (only effective when `create_app(db_path=...)` factory is customized).

### Reports / Export

- **Q: Markdown briefing sections missing?**
  A: When `meta_audit` / `forecast` is empty, corresponding sections are noted in `sections_skipped`. Check whether DB has facts, or temporarily skip (`run --no-meta-audit --no-forecast`).

- **Q: HTML dashboard won't open / Plotly chart not displayed?**
  A: Check whether the network can access `cdn.plot.ly`; for intranet deployment, change `plotly_cdn` in `templates/board.html.j2` to an intranet static file path.

### Debugging Tips

- **Q: Want to see Rich CLI actual output during debugging?**
  A: Use `--plain` to force plain text + copy-paste into terminal, or use `pytest tests/test_cli.py` to see CliRunner capture.
- **Q: Want to see how a specific anomaly is computed?**
  A: Run `national-perf-audit-sentry show-indicator --name <Chinese name or code>`, see SPC config summary; or directly in Python: `from src.spc import cusum; cusum.detect_drift(values)`.

---

## License

MIT
