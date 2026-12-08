# DataPilot AI

> 让自然语言驱动数据分析，让 AI 输出可验证、可控、可解释的结果。

DataPilot 是一个**安全型智能数据分析 Agent**：大模型只生成结构化 JSON 分析计划，经 L1–L4 四层校验后，仅在 6 种白名单算子内执行——**不执行任何模型生成的代码**，关键数值由程序确定性计算。面向缺乏编程能力的业务人员与中小团队：上传 CSV，用中文提问，即可获得数据结果、图表与可追溯的解释。

与「让大模型直接写代码跑数」的工具不同，DataPilot 把模型能力约束在**决策层**，把执行风险隔离在**白名单层**。

---

## 核心功能

| 功能 | 说明 |
|---|---|
| CSV 接入与字段画像 | 支持任意 UTF-8 CSV；自动识别字段类型、缺失率、唯一值、数值/日期范围，敏感字段样例脱敏 |
| 数据质量诊断 | 缺失、重复、类型/格式、IQR 异常值与业务规则检查 |
| 自然语言分析 | 中文提问自动转为结构化分析计划，覆盖聚合、分组、趋势、同比环比、异常检测 |
| 安全执行 | L1–L4 四层校验 + 六算子白名单 + 执行前二次校验，禁止任意代码执行 |
| 智能解释与可视化 | 确定性提取关键发现 + 模型生成建议；趋势/柱线/散点/分组图表 |
| 多对话与 RAG 知识增强 | 对话间文件隔离；双集合 RAG（通用规则 + 数据集字典）与来源追溯 |

---

## 核心技术亮点

### 1. 自然语言 → 结构化分析计划
模型的输出被严格约束为 JSON 计划（`operation` + `params` + `output`），只能选择预定义算子、引用真实存在的字段，**不产出可执行代码**。

### 2. L1–L4 四层校验
计划在执行前逐层收窄：L1 JSON 语法 → L2 Schema 结构 → L3 输出/语义一致性 → L4 结合真实 DataFrame 的字段、类型与参数校验。任一层失败即拦截，并携带错误信息重试。

### 3. 白名单安全执行
仅 6 种预定义算子在白名单内执行（`aggregate / groupby_agg / date_groupby_agg / groupby_nunique_topn / period_comparison / anomaly_detection`）；`execute_plan` 只接受 `ValidatedPlan`，执行前再次校验，并设输入/分组/结果行数硬上限。**生产代码零 `exec` / `eval` / `subprocess`。**

### 4. 多文件、多对话隔离
每个对话独立绑定数据文件，切换/删除互不污染，支持并行多对话。

### 5. RAG 知识增强
通用规则与数据集字典双 collection 检索，为计划生成注入业务口径；结果附带可追溯的知识来源。

---

## 产品预览

| 首页 KPI 与数据概览 | 数据预览与字段画像 |
|---|---|
| ![dashboard](docs/images/dashboard.png) | ![data_profile](docs/images/data_profile.png) |

| 自然语言分析（月度趋势） | 同比环比 | 异常检测 |
|---|---|---|
| ![agent_analysis](docs/images/agent_analysis.png) | ![period_comparison](docs/images/period_comparison.png) | ![anomaly_detection](docs/images/anomaly_detection.png) |

> 全部截图来自真实运行界面（内置 Superstore 示例数据集）。

---

## 系统架构

```mermaid
flowchart LR
    U[用户提问] --> RW[问题改写 LLM]
    RW --> FP[字段画像]
    RW --> RG[RAG 知识检索]
    FP --> PG[计划生成 LLM]
    RG --> PG
    PG --> V[L1–L4 四层校验]
    V -->|通过| W[白名单算子执行]
    V -->|失败| ASK[追问 / 校验错误]
    W --> EX[结果解释 LLM]
    EX --> D[Streamlit 展示]
```

- 模型仅参与：**问题改写 → 计划生成 → 结果解释** 三个决策环节；
- 真正"跑数"发生在 `src/whitelist.py` 的确定性算子中，模型无权计算或修改数值。

---

## 技术栈

| 组件 | 用途 |
|---|---|
| Streamlit | Web 前端 |
| pandas / NumPy | 数据处理与算子执行 |
| Matplotlib | 图表绘制 |
| LangChain（openai/community/core） | LLM 调用与向量检索封装 |
| Chroma + sentence-transformers | 本地向量检索（双 collection） |
| jsonschema | L2 层 JSON Schema 校验 |
| DeepSeek（`deepseek-chat`） | 大语言模型服务（OpenAI 兼容协议） |
| pytest | 自动化测试 |

---

## 运行方式

### 1. 克隆仓库
```bash
git clone https://github.com/luke20310722-gif/DataPilot-AI.git
cd DataPilot-AI
```

### 2. 创建并激活虚拟环境（Python 3.10+）
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. 安装依赖
```bash
pip install -r requirements.txt
```
> `requirements.txt` 为运行依赖；开发/测试另需 `pip install pytest`。

### 4. 配置 DeepSeek API Key
在项目根目录新建 `.env` 文件：
```
DEEPSEEK_API_KEY=你的密钥
```

### 5. 启动
```bash
streamlit run app.py
```
浏览器访问 `http://localhost:8501`。

> **首次启动**会加载 HuggingFace Embedding 模型（约 390 MB）并构建 Chroma 向量库，耗时较长（数十秒）；后续提问使用内存缓存。

### 基本功能示例
- `总销售额是多少`
- `按地区统计销售额从高到低`
- `月度销售额趋势`
- `各地区的销售额同比`
- `检测销售额异常波动`

### 数据集说明
内置 `data/superstore_clean.csv` 为 **Global Superstore 公开示例数据集**（51,290 行 × 24 列），用于功能演示与分析流程展示，不代表任何真实企业的私密数据；也可在左侧上传自定义 UTF-8 CSV。

---

## 测试情况

主项目测试（`pytest tests/ -q`，Windows / Python 3.13）：

```
942 passed, 6 skipped
```

> 测试收集 948 项（`pytest --collect-only`）；`tests/acceptance_skeleton_template.py` 为未完成的设计骨架模板（49 项），已改为不被 pytest 收集的模板文件名，**未计入通过统计**。

覆盖：六种算子、L1–L4 四层校验、RAG 检索、结果解释、多对话与文件隔离、通用 CSV 适配、首页仪表盘与可视化、证据与安全。测试方案详见 [`docs/acceptance_test_plan.md`](docs/acceptance_test_plan.md)。

---

## 当前局限

1. **冷启动较长**：首次提问需加载 Embedding 模型并构建向量库（约数十秒），后续不受影响。
2. **不支持跨字段比率**：如「利润率」等派生指标会被比率语义守卫拦截，避免错误返回。
3. **依赖外部 LLM**：DeepSeek API 不可达时，改写/计划/解释将失败。
4. **数据规模上限**：输入 100,000 行、分组 10,000、结果 10,000 行。
5. **单用户模式**：基于 Streamlit 的单用户应用，不支持多用户并发。

---

## 深入阅读

| 文档 | 内容 |
|---|---|
| [`docs/architecture.md`](docs/architecture.md) | 系统架构、调用链、模块职责、L1–L4 详解 |
| [`docs/innovation.md`](docs/innovation.md) | 设计理念、安全架构与创新点 |
| [`docs/visualization_upgrade_design.md`](docs/visualization_upgrade_design.md) | 仪表盘与可视化设计 |
| [`docs/acceptance_test_plan.md`](docs/acceptance_test_plan.md) | 验收测试方案 |

---

## 研发说明（华为云 CodeArts 码道）

本项目全程使用**华为云码道 CodeArts** 作为 AI 编程工具，采用「AI 辅助研发 + 人工审核」协作模式：架构决策、领域口径与验收标准由人工确定，码道负责代码生成、重构、测试与排错，全程留痕、可交叉验证。

---

## 项目声明

- 依赖 **DeepSeek API**，运行前需配置有效 API Key。
- 模型输出经四层校验与白名单执行约束，但**分析结论的准确性取决于数据质量与业务口径**，结果仅供参考。
- 使用多项开源组件，版权与许可证归原作者所有。
- 内置示例数据集为 Global Superstore 公开数据，仅用于功能演示。