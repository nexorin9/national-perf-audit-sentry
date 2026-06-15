# 公立医院国考（绩效考核）报表自检与跨年趋势一致性核查器

> **中文名**：国考哨兵 ｜ **CLI 名**：`national-perf-audit-sentry` ｜ **子系统**：绩效办 / 院长办 / 医务科 / 信息科 / 病案室 / 财务科 ｜ **手段**：规则引擎 + SPC + 报告生成（弱 LLM，可选）

`national-perf-audit-sentry` 是一款**本地命令行工具 + HTML 看板 + FastAPI 服务**的「国考报表自检」三件套。它把**国考 55 项指标**、**卫统 4 表**、**院内源数据（病案首页 / HIS / 财务 / 医务台账）**装入 SQLite，自动跑 **三道自检关**：

1. **同表勾稽**（intra-table reconciliation）：同一报表内部分解/比例/平衡关系是否成立（如 `手术≥四级手术`、`医疗收入≥药品收入`）
2. **跨表勾稽**（cross-table reconciliation）：国考指标 vs 卫统同指标 vs HIS/财务/病案源数据，字段口径是否对得上
3. **跨年 SPC**（statistical process control）：逐年时序用 **CUSUM**、**EWMA**、**方差突变 F-test**、**断崖 z-score** 检测均值漂移与单点跳跃

输出三件可直接贴进院长办公会的产物：

- 📄 **Markdown 简报**：`reports/national_perf_audit_<year>.md`（含整改清单）
- 📊 **HTML 看板**：`reports/national_perf_audit_<year>.html`（多年趋势 + SPC 控制图 + 异常高亮）
- 🖥️ **Rich CLI 终端报告**：彩色表格 + 进度条 + 树形异常

并提供 **FastAPI REST 服务**（`/audit/run`、`/audit/indicator/{name}`、`/audit/top`、`/audit/meta`、`/audit/forecast`、`/audit/anomalies`、`/audit/health`），便于信息科接入内部 BI 大屏。

---

## 目录

- [项目简介](#项目简介)
- [适用场景](#适用场景)
- [核心能力矩阵](#核心能力矩阵)
- [反向创意（不止是「检查」，也「被检查」「生成」）](#反向创意不止是检查也被检查生成)
- [模块清单](#模块清单)
- [安装](#安装)
- [快速上手（30 秒）](#快速上手30-秒)
- [CLI 完整示例](#cli-完整示例)
- [API 用法](#api-用法)
- [数据格式](#数据格式)
- [异常类型与归因](#异常类型与归因)
- [设计取舍](#设计取舍)
- [故障排查 FAQ](#故障排查-faq)

---

## 适用场景

- **国考填报季前**：先把指标拉一遍自检，提前发现「账表不符」再上报，避免事后被退回
- **跨年度评审**：把 3–5 年数据导入，跑 SPC 找出「均值悄悄漂移」的指标，比单点比较更早暴露问题
- **院长办公会汇报**：Markdown 简报 + HTML 看板直接展示，弱 LLM 可选归因说明（无 LLM 时用模板填充）
- **院内多部门会签**：医务 / 财务 / 病案 / 信息科各自上传数据，跑跨表勾稽定位口径冲突
- **等级评审 / 飞行检查前的自查**：跑 `meta-audit` 看指标覆盖率 + 规则触发率，发现「无人维护」的指标
- **绩效奖金分配前**：用 `forecast` 预演下一年填报值，提前识别「明显会垫底」的科室做专项辅导

---

## 核心能力矩阵

| 关卡 | 算法 / 规则 | 输入 | 输出 | 对应模块 |
|---|---|---|---|---|
| **同表勾稽** | 18 条规则（`meta/rules_intra_table.yaml`） | emr / his / finance / medical 同表字段 | `violations` | `src/reconciler.py::run_intra_table` |
| **跨表勾稽** | 10 条规则（`meta/rules_cross_table.yaml`） | national_kpi + weitong + 4 类院内源 | `violations` | `src/reconciler.py::run_cross_table` |
| **CUSUM 漂移** | 单边 / 双边累积和（k=0.5, h=4.0 默认） | 单指标多年值 | `trigger_year + side + magnitude` | `src/spc/cusum.py` |
| **EWMA 位移** | 指数加权移动平均（λ=0.25, L=2.7 默认） | 单指标多年值 | `trigger_year + ewma + UCL/LCL` | `src/spc/ewma.py` |
| **方差突变** | F-test（α=0.05 默认 + per-indicator 覆盖） | 单指标多年值 | `split_year + ratio + p_value` | `src/spc/change_point.py::f_test_variance_change` |
| **同比 / 环比 / 断崖** | z-score（YoY 2.5 / MoM 2.5 / Jump 3.0 默认） | 单指标多年值 | `trigger_year + z + direction` | `src/spc/change_point.py::zscore_yoy / zscore_mom / jump_detector` |
| **跨年异常聚合** | 三类异常 + 评分 + 严重度分档（low/medium/high/critical） | 上述 6 类输出 | `anomalies` 表 + JSON | `src/timeseries_anomaly.py` |
| **规则归因** | YAML 规则 + 占位符渲染（`{left_source}.{left_field}` 等） | anomaly.evidence | `attribution_types + reasons + title` | `src/attribution.py` |
| **LLM 归因** | Chat Completions（OpenAI 兼容，可选） | anomaly summary | 自然语言说明（≤200 字） | `src/attribution.py::explain_with_llm` |
| **不自洽排行榜** | 按 max_severity DESC 排序 + P0-P3 优先级 | anomalies | TOP N 表 | `src/ranking.py::top_inconsistencies` |
| **工具自检** | 指标覆盖率 + 规则触发率 + 报告一致性（Jaccard） | meta + facts + anomalies | `meta_audit.json` | `src/meta_audit.py` |
| **下一年预演** | Holt-Winters / 线性回归 / 移动平均 / 朴素法 | 单指标历史 | forecast + 置信区间 | `src/forecast.py` |
| **Markdown 简报** | Jinja2 模板（`templates/report.md.j2`） | 上述所有 | `national_perf_audit_<year>.md` | `src/report.py` |
| **HTML 看板** | Plotly.js + Jinja2（`templates/board.html.j2`） | 上述所有 | `national_perf_audit_<year>.html` | `src/html_board.py` |
| **REST API** | FastAPI 8 路由 | HTTP 请求 | JSON 响应 | `src/api.py` |
| **Rich CLI** | Click + Rich（软依赖） | 命令行 | 终端彩色报告 | `src/cli.py` |

---

## 反向创意（不止是「检查」，也「被检查」「生成」）

项目本身是一个「检查报表的报表」，但**只做检查容易沦为单点工具**。为此引入了三类反向创意，让工具既能「**自检**」也能「**预演**」：

| 反向类型 | 项目模块 | 一句话说明 | 在哪里看 |
|---|---|---|---|
| **主体客体互换**（谁检查谁？） | `meta_audit` 工具自检 | 对「自检工具」本身做体检：55 项指标中我配置了多少？规则近 N 年被触发了多少次？同一份数据跑两次结果是否一致？ | `meta-audit` 子命令 / `GET /audit/meta` |
| **输入输出互换**（被审 vs 填报） | `forecast` 下一年预演 | 用历史时序反推「下一年填报值会落在哪个区间」，把「**诊断**」变成「**辅助填报**」 | `forecast` 子命令 / `GET /audit/forecast` |
| **规模反转**（细查 vs 排行） | `top_inconsistencies` 不自洽排行榜 | 把所有细颗粒度异常按严重度倒序，TOP N 给出责任科室 + 整改优先级 P0-P3，从「**单点诊断**」升维到「**科室看板**」 | `show-top` 子命令 / `GET /audit/top` |

> 这些反向设计避免「工具只输出 checklist」的扁平感，让产品**既能用、也能评、还能提前推演**。

---

## 模块清单

```
national-perf-audit-sentry/
├── src/
│   ├── loaders/                  # 国考 / 卫统 / 院内源数据加载器
│   │   ├── national_kpi.py       # 国考 55 项指标加载
│   │   ├── weitong.py            # 卫统 1-4 表加载
│   │   └── hospital_src.py       # emr / his / finance / medical 加载
│   ├── spc/                      # 4 类 SPC 引擎
│   │   ├── cusum.py              # CUSUM 均值漂移
│   │   ├── ewma.py               # EWMA 位移
│   │   └── change_point.py       # F-test + z-score 同比/环比/断崖
│   ├── db.py                     # SQLite schema + init/reset
│   ├── indicators_meta.py        # 55 项指标元数据 schema + 查询接口
│   ├── mapping.py                # 指标 ↔ 多源字段映射 + 单位换算
│   ├── rule_engine.py            # 通用规则引擎（同表/跨表/阈值）
│   ├── reconciler.py             # 同表 / 跨表勾稽
│   ├── timeseries_anomaly.py     # 跨年异常聚合 + DB 落库
│   ├── attribution.py            # 归因（规则版 + LLM stub）
│   ├── ranking.py                # 不自洽排行榜
│   ├── meta_audit.py             # 工具自检
│   ├── forecast.py               # 下一年预测
│   ├── report.py                 # Markdown 简报生成
│   ├── html_board.py             # HTML 看板生成
│   ├── cli.py                    # Rich CLI（5 子命令）
│   ├── api.py                    # FastAPI REST（8 路由）
│   └── generate_sample_data.py   # 5 年 55 项示例数据生成器
├── meta/
│   ├── kpi_indicators.yaml       # 55 项指标元数据
│   ├── indicator_schema.json     # JSON Schema
│   ├── field_mapping.yaml        # 指标 ↔ 多源字段映射
│   ├── rules_intra_table.yaml    # 18 条同表勾稽
│   ├── rules_cross_table.yaml    # 10 条跨表勾稽
│   ├── cusum_params.yaml         # CUSUM 调参
│   ├── ewma_params.yaml          # EWMA 调参
│   ├── jump_params.yaml          # 同比/环比/断崖调参
│   └── attribution_rules.yaml    # 归因规则
├── templates/
│   ├── report.md.j2              # Markdown 简报模板
│   └── board.html.j2             # HTML 看板模板
├── data/                         # 示例数据（可复现的最小集）
│   ├── kpi_2020_2024.csv
│   ├── weitong_t1.csv / t2 / t3 / t4
│   └── hospital_src/emr.csv / his.csv / finance.csv / medical.csv
├── tests/                        # 1460 项单元 + 端到端测试
├── requirements.txt
├── .gitignore
├── README.md
└── buymeacoffee.png
```

---

## 安装

```bash
# 建议在虚拟环境中（避免污染全局 site-packages）
python -m venv .venv
source .venv/bin/activate          # Linux / macOS
.venv\Scripts\activate             # Windows (PowerShell / CMD)

pip install -r requirements.txt
```

**核心依赖**（详见 `requirements.txt`）：`click` / `rich`（软依赖，缺时退化为 plain）/ `pandas` / `numpy` / `scipy` / `pyyaml` / `jinja2` / `plotly` / `fastapi` / `uvicorn` / `pytest` / `pytest-cov` / `httpx`。

> 离线 / 内网部署时，`pip install` 可替换为离线 wheel：`pip install --no-index --find-links=wheels/ -r requirements.txt`。

---

## 快速上手（30 秒）

```bash
# 1) 生成示例数据（5 年 55 项 + 卫统 4 表 + 院内 4 类源，含 18 处故意注入异常）
python -m src.generate_sample_data --out data/ --seed 42

# 2) 跑完整审计（载入 → 同表勾稽 → 跨表勾稽 → 跨年 SPC → 排行榜 → 自检 → 预测 → Markdown 简报）
national-perf-audit-sentry run --year 2024 --db ./audit.db

# 3) 查看排行榜 / 自检 / 预测 / 单指标
national-perf-audit-sentry show-top --n 10
national-perf-audit-sentry meta-audit
national-perf-audit-sentry forecast --name 出院患者手术占比
national-perf-audit-sentry show-indicator --name 出院患者手术占比
```

跑完后产物在 `reports/`：

```
reports/
├── national_perf_audit_2024.md         # Markdown 简报（9 章节齐全）
├── national_perf_audit_2024.html       # HTML 看板（含 Plotly 控制图）
├── top_inconsistencies.json            # TOP N 排行榜
├── meta_audit.json                     # 工具自检结果
└── forecast.json                       # 下一年填报预演
```

---

## CLI 完整示例

CLI 名称：`national-perf-audit-sentry`，有 **5 个子命令**：`run` / `show-indicator` / `meta-audit` / `forecast` / `show-top`。所有子命令均支持 `--plain` 强制纯文本输出（便于 CI / 无 TTY 环境）。

### 1. `run` — 跑完整审计

```bash
# 最常用：审计 2024 年，写到 ./audit.db，所有产物落 reports/
national-perf-audit-sentry run --year 2024 --db ./audit.db

# 跳过工具自检（加快速度）
national-perf-audit-sentry run --year 2024 --no-meta-audit

# 跳过下一年预测
national-perf-audit-sentry run --year 2024 --no-forecast

# 用线性回归而不是 Holt-Winters 做预测
national-perf-audit-sentry run --year 2024 --forecast-method linear_regression

# 锁定预测目标年（缺省 = 历史末年 + 1）
national-perf-audit-sentry run --year 2024 --forecast-target-year 2026

# 不写 Markdown 简报（仅写 JSON 排行 / 自检 / 预测）
national-perf-audit-sentry run --year 2024 --no-markdown

# 强制 plain 模式（无 Rich 彩色 / 进度条 / 树形）
national-perf-audit-sentry run --year 2024 --plain
```

**选项汇总**：

| 选项 | 说明 | 默认 |
|---|---|---|
| `--year` (必填) | 审计年份（如 `2024`） | — |
| `--db` | SQLite 数据库路径 | `./audit.db` |
| `--meta-dir` | meta 目录 | `./meta` |
| `--reports-dir` | 报告目录 | `./reports` |
| `--no-meta-audit` | 跳过工具自检 | False |
| `--no-forecast` | 跳过下一年预测 | False |
| `--forecast-method` | `holt_winters` / `linear_regression` / `moving_average` / `naive` | `holt_winters` |
| `--forecast-target-year` | 预测目标年 | 历史末年 + 1 |
| `--no-markdown` | 不写 Markdown 简报 | False |
| `--plain` | 强制 plain 输出（无 Rich） | False |

### 2. `show-indicator` — 查看单个指标

```bash
# 按名称（中文）
national-perf-audit-sentry show-indicator --name 出院患者手术占比

# 按指标编号
national-perf-audit-sentry show-indicator K01
```

输出：指标元数据（编号 / 名称 / 维度 / 阈值 / 责任科室）+ 多年事实 + SPC 配置摘要（cusum/ewma/f_test/jump 四类参数）。

### 3. `meta-audit` — 工具自检

```bash
# 默认近 3 年窗口
national-perf-audit-sentry meta-audit

# 近 5 年窗口
national-perf-audit-sentry meta-audit --recent-years 5

# 自定义报告目录
national-perf-audit-sentry meta-audit --reports-dir ./reports/audit/
```

输出：`reports/meta_audit.json`，含 `status` (ok/degraded/error)、`indicator_coverage_pct`、`rules_triggered_recently`、`consistency_jaccard` 等字段。

### 4. `forecast` — 下一年预测

```bash
# 单指标（按名称）
national-perf-audit-sentry forecast --name 出院患者手术占比

# 单指标（按编号）
national-perf-audit-sentry forecast --name K01

# 指定方法
national-perf-audit-sentry forecast --name K01 --method linear_regression
national-perf-audit-sentry forecast --name Z13 --method moving_average

# 移动平均窗口
national-perf-audit-sentry forecast --name Z13 --method moving_average --confidence 2.58

# 指定多个指标
national-perf-audit-sentry forecast --codes K01 --codes K05 --codes Z13

# 锁定目标年
national-perf-audit-sentry forecast --name K01 --target-year 2026
```

输出：`reports/forecast.json`，含 `forecasts` 列表（每项 `history_values + forecast_value + lower + upper + method`）。

### 5. `show-top` — 不自洽排行榜

```bash
# TOP 10（默认）
national-perf-audit-sentry show-top

# TOP 20
national-perf-audit-sentry show-top --n 20

# 只看 2024 年的 CUSUM 漂移
national-perf-audit-sentry show-top --year 2024 --type cusum

# 严重度 ≥ 8.0（P0/P1）
national-perf-audit-sentry show-top --min-severity 8.0
```

输出：终端 Rich 表格（指标 / 维度 / 责任科室 / 异常类型 / 严重度 / 优先级 P0-P3）+ 同时写 `reports/top_inconsistencies.json`。

### 退出码约定

- `0`：成功（含「数据正常无异常」与「数据有异常已生成报告」）
- `1`：错误（缺文件 / 参数非法 / 数据库不可达）

---

## API 用法

启动服务：

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8765
# 或自定义路径：
NATIONAL_PERF_AUDIT_DB=./audit.db \
NATIONAL_PERF_AUDIT_META_DIR=./meta \
NATIONAL_PERF_AUDIT_REPORTS_DIR=./reports \
uvicorn src.api:app --host 0.0.0.0 --port 8765
```

**路由清单**：

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | 健康检查 + 路由清单 + 引擎模块可见性 |
| GET | `/audit/health` | 详细的数据库 / 元数据可达性 + 14 个引擎模块状态 |
| POST | `/audit/run` | 跑完整审计并写库（同年幂等覆盖） |
| GET | `/audit/indicator/{name}` | 单指标元数据 + 多年事实 + SPC 配置摘要 |
| GET | `/audit/top` | TOP N 排行榜（year/type/min_severity/n 过滤） |
| GET | `/audit/meta` | 工具自检（覆盖率 / 触发率 / 一致性） |
| GET | `/audit/forecast` | 下一年填报值预测 |
| GET | `/audit/anomalies` | 原始异常列表查询 |

### curl 示例

```bash
# 1) 健康检查
curl http://localhost:8765/

# 2) 详细健康（含引擎模块可见性）
curl http://localhost:8765/audit/health

# 3) 跑完整审计（POST，写库）
curl -X POST 'http://localhost:8765/audit/run?year=2024'

# 跳过 SPC（仅勾稽 + 缺数）
curl -X POST 'http://localhost:8765/audit/run?year=2024&include_spc=false'

# 4) 查询单指标（按名称）
curl 'http://localhost:8765/audit/indicator/K01'

# 按中文名
curl 'http://localhost:8765/audit/indicator/出院患者手术占比'

# 5) TOP N 排行榜
curl 'http://localhost:8765/audit/top?n=10'

# 只看 2024 年 cusum 漂移、严重度 ≥ 8.0
curl 'http://localhost:8765/audit/top?year=2024&type=cusum&min_severity=8.0'

# 6) 工具自检（默认近 3 年）
curl 'http://localhost:8765/audit/meta'

# 启用一致性比对（跑两次 aggregate_anomalies 算 Jaccard）
curl 'http://localhost:8765/audit/meta?recent_years=5&run_consistency=true'

# 7) 下一年预测（默认 holt_winters）
curl 'http://localhost:8765/audit/forecast'

# 指定方法 + 置信度
curl 'http://localhost:8765/audit/forecast?method=linear_regression&confidence=1.96'

# 只看 K01
curl 'http://localhost:8765/audit/forecast?indicator_codes=K01'

# 8) 异常列表（支持排序 + limit）
curl 'http://localhost:8765/audit/anomalies?year=2024&limit=20'
curl 'http://localhost:8765/audit/anomalies?min_severity=7.0&order_by=severity&desc=true'
```

### 错误响应约定

- `422`：参数越界（如 `year < 2000`、`n < 1`、`confidence <= 0`）
- `404`：找不到指标（如 `/audit/indicator/ZZZZ`）
- `400`：非法参数（如 `order_by=bogus`）

所有错误响应都是 JSON：`{"detail": "..."}` 或模型化的 `ErrorResponse`。

---

## 数据格式

工具吃 CSV / Excel / JSON（病案首页）三类输入，列名支持中英文同义归一。最常见的几种：

### 1) 国考指标 (`data/kpi_*.csv`)

```csv
year,indicator_code,value,unit,responsible_dept,note
2024,K01,12.5,%,医务科,
2024,K05,0.020,%,院感科,
2024,Z13,150.30,元/人次,财务科,
```

必填列：`year` / `indicator_code` / `value`。可选：`unit` / `responsible_dept` / `note`。
同义归一：`年度` / `年份` → `year`；`指标编号` / `编号` / `code` → `indicator_code`；`数值` / `指标值` / `value` → `value`。

### 2) 卫统 4 表 (`data/weitong_t{1..4}.csv`)

```csv
year,weitong_code,value,unit,indicator_code,responsible_dept,note
2024,WT1-01,56.33,%,K01,医务科,卫统1表（出院患者手术占比）
2024,WT2-01,87.99,%,K09,医务科,卫统2表（抢救成功率）
2024,WT3-01,93.81,分,M01,党办,卫统3表（门诊满意度）
2024,WT4-01,30.04,人,C01,人事科,卫统4表（卫生技术人员数）
```

表号自动推断规则（文件名）：包含 `t1` / `wt1` / `卫统1` / `table1` → 表 1；`WT2-01` 这种 code 前缀 `WTn-` 也可推断。
`indicator_code` 列可选（缺省走 `meta/field_mapping.yaml` 的映射）。

### 3) 病案首页 (`data/hospital_src/emr.csv`)

```csv
patient_id,admission_date,discharge_date,outcome,death_flag,admission_condition,surgery_flag,surgery_grade,minimally_invasive_flag,type1_incision_flag,complication_flag,pathway_flag,pathway_complete_flag,readmission_30d_flag,correct_primary_dx,primary_dx_code,surgery_code,department,year
P202000000,2020-06-02,2020-06-07,稳定,0,急,0,0,0,0,0,1,1,0,1,I99.4,,骨科,2020
P202000001,2020-04-19,2020-04-27,转院,0,一般,1,1,1,0,0,1,1,0,1,I94.1,51.09,重症,2020
```

`year` 可由 `admission_date` / `discharge_date` 自动派生。`death_flag` 支持 `1/0/是/否/yes/no/true/false`；`outcome` 含「死亡」字样会自动派生 `death_flag=1`。

### 4) HIS / 财务 / 医务台账 (`data/hospital_src/{his,finance,medical}.csv`)

```csv
# his.csv（HIS 月度）
year,month,order_count,prescription_count,total_charges,inpatient_bed_days,open_bed_days,outpatient_visits,discharge_count,avg_length_of_stay,bed_occupancy_rate,department,note
2024,1,63129,47441,97742670.54,36900,39691,95637,3983,8.59,91.62,全院,

# finance.csv（财务月度）
year,month,total_revenue,medical_revenue,outpatient_revenue,inpatient_revenue,drug_revenue,exam_revenue,lab_revenue,material_revenue,service_revenue,total_cost,personnel_cost,energy_cost,medical_surplus,total_debt,total_assets,fiscal_grant,department,note
2024,1,123408012.86,99988571.03,31748413.9,68667322.75,28953868.88,10023067.75,7573463.77,15227726.26,38522789.62,107438732.86,40469902.0,996953.22,5070002.37,63410157.96,169125988.11,15225519.06,全院,

# medical.csv（医务台账月度）
year,month,rescue_count,rescue_success_count,surgery_count,emergency_critical_count,medical_incident_count,complaint_count,antibiotic_ddds,antibiotic_user_count,essential_drug_user_count,inpatient_days_for_antibiotic,department,note
2024,1,98,89,1491,457,0,7,36.62,1456,1833,23377,全院,
```

加载器按 `(year, source_type, metric_key)` 唯一键 **upsert**，允许多文件追加 / 覆盖。

### 字段映射与单位换算

- 完整字段映射见 `meta/field_mapping.yaml`（覆盖 7 类 source × 50+ 中英文别名 + 5 条单位换算）
- 显式指标 ↔ 来源映射见 `meta/field_mapping.yaml::indicator_mappings`（29 条，覆盖 K01-K16 / Z01-Z19 / C01）
- 单位换算示例：`元 ↔ 万元`（factor=0.0001）、`千 ↔ 个`（factor=1000）、`万 ↔ 个`（factor=10000）

---

## 异常类型与归因

工具把异常归为 **8 类**（`src/timeseries_anomaly.py::VALID_ANOMALY_TYPES`）：

| anomaly_type | 中文 | 触发条件 | 对应算法 |
|---|---|---|---|
| `reconciliation` | 勾稽违规 | 同表或跨表规则失败 | `rule_engine` |
| `cusum` | CUSUM 漂移 | CUSUM 累积和越限（k=0.5, h=4.0） | `cusum.two_sided_cusum` |
| `ewma` | EWMA 位移 | EWMA 越过控制限（λ=0.25, L=2.7） | `ewma.ewma_control_limits` |
| `variance_change` | 方差突变 | F-test 双尾 p < α（α=0.05） | `change_point.f_test_variance_change` |
| `yoy_jump` | 同比跳变 | YoY z-score ≥ 2.5 | `change_point.zscore_yoy` |
| `mom_jump` | 环比跳变 | MoM z-score ≥ 2.5 | `change_point.zscore_mom` |
| `jump` | 单点跳跃 | median+MAD robust z ≥ 3.0 | `change_point.jump_detector` |
| `missing` | 数据缺失 | 已知指标该年无事实 | `aggregate_anomalies` |

**严重度分档**（按 score 0–10）：

| band | 区间 | 颜色（HTML） |
|---|---|---|
| `low` | < 3.0 | 灰 |
| `medium` | 3.0 – 6.0 | 蓝 |
| `high` | 6.0 – 8.0 | 黄 |
| `critical` | ≥ 8.0 | 红 |

**优先级映射**（仅用于排行榜 P0-P3，与严重度一致）：

| 优先级 | 阈值 | 含义 |
|---|---|---|
| **P0** | severity ≥ 8.0 | 立即整改（critical） |
| **P1** | 6.0 – 8.0 | 本周整改（high） |
| **P2** | 3.0 – 6.0 | 本月整改（medium） |
| **P3** | < 3.0 | 关注（low） |

**归因**（规则版 + LLM 可选）：
- 规则版：见 `src/attribution.py` + `meta/attribution_rules.yaml`，按 anomaly_type 选规则 + 按 condition 过滤，输出 `attribution_types + reasons + title`
- LLM 版：见 `src/attribution.py::explain_with_llm`，需设置 `OPENAI_API_KEY` + `NATIONAL_PERF_USE_LLM=1`；失败 / 无 SDK / 无 key 时降级为模板

---

## 设计取舍

- **弱 LLM**：核心检测为**纯规则 + SPC + 勾稽**（无幻觉风险）；LLM 仅用于**归因说明措辞**，无 LLM 时用模板填充
- **零外部 API 依赖**：本地 SQLite + 本地 CLI + 本地 FastAPI，可在内网离线运行；LLM 调用是**可选增强**，不阻塞主流程
- **中式实务**：贴近国考 55 项 / 卫统 4 表 / 病案首页 / 财务 / 医务多源数据，采用国内场景自然出现的说法（自检、勾稽、SPC 控制图、整改清单、责任科室、迎检），不引入西方法庭 / 律政式隐喻
- **单一事实来源（SSOT）**：所有 18 条同表勾稽 + 10 条跨表勾稽 + 4 类 SPC 参数均在 `meta/*.yaml`，业务专家可在不动代码的情况下调整阈值 / k / h / λ
- **幂等落库**：同年跑两次 `aggregate_anomalies` 会按 `(year, anomaly_type, indicator_code, rule_id)` 唯一键 **覆盖**，不会重复行
- **软依赖**：Rich / Plotly / FastAPI 都是软依赖，缺包时自动退化（CLI → plain、HTML → 错误提示、API → ImportError）

---

## 故障排查 FAQ

### 安装 / 环境

- **Q: `pip install -r requirements.txt` 在内网失败？**
  A: 提前 `pip download -r requirements.txt -d wheels/` 离线下载，然后 `pip install --no-index --find-links=wheels/ -r requirements.txt`。

- **Q: 没有 `national-perf-audit-sentry` 命令（`command not found`）？**
  A: 两条路径选一：
  1. `pip install -e .`（项目根目录含 `pyproject.toml` 时）；
  2. 直接用 `python -m src.cli run --year 2024`。

- **Q: Rich 没装，CLI 还能用吗？**
  A: 可以。`src/cli.py` 检测到 Rich 缺失会自动降级为纯文本（`--plain` 强制开启）。表格退化为制表符分隔。

### 数据 / 加载

- **Q: `data/` 下没数据，跑 `run` 后 `reports/` 为空？**
  A: 先跑 `python -m src.generate_sample_data --out data/ --seed 42` 生成示例数据，或把自家 CSV 放进 `data/` 后通过 `src.loaders.*.load_path(...)` 显式加载。

- **Q: 列名不一致（如 `年度` vs `year`）？**
  A: 加载器有列名同义归一（覆盖 25+ 中英文别名），详见 `src/loaders/*.py::column_aliases`。

- **Q: 年份格式混杂（`2024` / `2024年` / `2024-03`）？**
  A: 加载器支持自动解析；显式给 `year` 列优先，缺省从日期列派生。

- **Q: 数值带千分位逗号 / `%` / `¥`？**
  A: `_parse_numeric_value` 会自动剥离，详见 `src/loaders/hospital_src.py`。

### SPC / 阈值调参

- **Q: SPC 误报太多？**
  A: 调整 `meta/cusum_params.yaml` / `meta/ewma_params.yaml` / `meta/jump_params.yaml` / `meta/f_test_params.yaml`（建议同时调高 h / L / threshold 三档）。

- **Q: SPC 漏报真实漂移？**
  A: 调低 h / L / threshold（更灵敏），或在 `per_indicator` 段为该指标单独配置更激进的参数。

- **Q: 排行榜的优先级 P0/P1/P2/P3 与我院的整改流程对不上？**
  A: 调整 `src/ranking.py::SEVERITY_PRIORITY_THRESHOLDS` 的 4 档阈值，或在 `meta/ranking_thresholds.yaml` 增加自定义分档（当前走代码常量）。

### API / 服务

- **Q: `uvicorn` 启动报 `ImportError: fastapi`？**
  A: `pip install fastapi uvicorn`，或确认 `requirements.txt` 已安装。

- **Q: `GET /audit/forecast?method=bogus` 返回 400？**
  A: 合法方法仅 `holt_winters` / `linear_regression` / `moving_average` / `naive`。

- **Q: `POST /audit/run` 跑完没有写到 `audit.db`？**
  A: 默认路径走环境变量 `NATIONAL_PERF_AUDIT_DB`，缺省 `./audit.db`；可用 query 参数 `db_path` 显式覆盖（仅在 `create_app(db_path=...)` 工厂自定义时生效）。

### 报告 / 导出

- **Q: Markdown 简报章节缺失？**
  A: 当 `meta_audit` / `forecast` 为空时，对应章节在 `sections_skipped` 中标注。检查 DB 中是否有 facts，或临时跳过（`run --no-meta-audit --no-forecast`）。

- **Q: HTML 看板打不开 / Plotly 图不显示？**
  A: 检查网络能否访问 `cdn.plot.ly`；内网部署需把 `templates/board.html.j2` 中的 `plotly_cdn` 改为内网静态文件路径。

### 调试技巧

- **Q: 调试时想看 Rich CLI 真实输出？**
  A: 用 `--plain` 强制纯文本 + 复制粘贴到终端，或用 `pytest tests/test_cli.py` 看 CliRunner 捕获。
- **Q: 想看具体某个异常怎么算出来的？**
  A: 跑 `national-perf-audit-sentry show-indicator --name <中文名或编号>`，看 SPC 配置摘要；或直接在 Python 里 `from src.spc import cusum; cusum.detect_drift(values)`。

---

## License

MIT

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |