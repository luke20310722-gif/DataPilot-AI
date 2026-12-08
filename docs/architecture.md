# DataPilot 系统架构说明文档

> 本文档基于工作区真实代码编制，所有模块描述、函数引用、数据流均来自源文件核对。
> 文档版本：2026-11-19

---

## 目录

1. [系统概述](#1-系统概述)
2. [总体架构](#2-总体架构)
3. [Agent 完整调用链](#3-agent-完整调用链)
4. [RAG 知识检索架构](#4-rag-知识检索架构)
5. [JSON 结构化计划](#5-json-结构化计划)
6. [L1-L4 四层验证机制](#6-l1-l4-四层验证机制)
7. [白名单算子执行](#7-白名单算子执行)
8. [结果解释机制](#8-结果解释机制)
9. [多对话与多文件隔离](#9-多对话与多文件隔离)
10. [安全设计与风险控制](#10-安全设计与风险控制)
11. [性能与工程质量](#11-性能与工程质量)
12. [技术创新与差异化](#12-技术创新与差异化)
13. [当前局限](#13-当前局限)

---

## 1. 系统概述

### 1.1 项目定位

DataPilot 是一个**安全型 AI 数据分析 Agent**。用户通过自然语言提问，系统自动生成结构化分析计划、经多重安全校验后在白名单内执行，并给出确定性的结果解释。

### 1.2 目标用户

- 需要用自然语言快速分析 CSV 数据的业务人员
- 关注数据安全、不希望大模型执行任意代码的企业用户
- 需要可解释、可审计分析过程的技术人员

### 1.3 解决的问题

传统大模型数据分析工具让 LLM 生成并直接执行 Python 代码，存在任意代码执行风险、结果不可确定、过程不可审计等问题。DataPilot 通过**结构化计划 + 四层验证 + 白名单执行**架构，在保留自然语言交互灵活性的同时，消除任意代码执行风险，并确保关键数据结论的确定性。

---

## 2. 总体架构

### 2.1 系统总体架构图

```mermaid
graph TB
    subgraph 前端层
        APP["app.py<br/>Streamlit 前端"]
    end

    subgraph 核心调度层
        AGENT["src/agent.py<br/>ask_data_agent"]
    end

    subgraph LLM服务层
        LLM["src/llm.py<br/>get_llm → DeepSeek API"]
    end

    subgraph RAG检索层
        RAG["src/rag.py<br/>retrieve_context"]
        HF["HuggingFace Embedding<br/>shibing624/text2vec-base-chinese"]
        CHROMA["Chroma 向量数据库<br/>chroma_db/"]
        KG1["knowledge/general_rules.txt"]
        KG2["knowledge/data_dict.txt"]
    end

    subgraph 计划生成层
        PG["src/plan_generator.py<br/>generate_with_retry"]
    end

    subgraph 验证层
        VAL["src/validators.py<br/>validate_response"]
    end

    subgraph 执行层
        WL["src/whitelist.py<br/>execute_plan"]
    end

    subgraph 解释层
        RE["src/result_explainer.py<br/>extract + generate + assemble"]
        ED["src/explanation_display.py<br/>render_explanation"]
    end

    subgraph 辅助模块
        FP["src/field_profile.py<br/>字段画像"]
        DQ["src/data_quality.py<br/>数据质量检查"]
    end

    APP --> AGENT
    AGENT --> LLM
    AGENT --> RAG
    RAG --> HF
    RAG --> CHROMA
    RAG --> KG1
    RAG --> KG2
    AGENT --> FP
    AGENT --> PG
    PG --> LLM
    PG --> VAL
    AGENT --> WL
    WL --> VAL
    AGENT --> RE
    RE --> LLM
    APP --> ED
    APP --> DQ
```

### 2.2 模块职责与依赖关系

| 模块 | 文件 | 行数 | 职责 | 依赖 |
|---|---|---|---|---|
| 前端 | `app.py` | 480 | Streamlit Web 界面、对话管理、文件上传、结果展示 | agent, data_quality, explanation_display, dashboard |
| 核心调度 | `src/agent.py` | 998 | 编排完整调用链、日期预处理、计划后检查、图表生成 | llm, rag, plan_generator, validators, whitelist, field_profile, result_explainer |
| LLM 客户端 | `src/llm.py` | 12 | DeepSeek API 封装 | langchain_openai |
| RAG 检索 | `src/rag.py` | 203 | 双 collection 向量检索 | langchain_community, Chroma, HuggingFace |
| 计划生成 | `src/plan_generator.py` | 269 | LLM 计划生成 + 失败重试反思 | llm, validators |
| 四层验证 | `src/validators.py` | 590 | L1-L4 计划校验 | jsonschema, pandas |
| 白名单执行 | `src/whitelist.py` | 511 | 六种算子执行 + 资源限制 | validators, pandas, numpy |
| 结果解释 | `src/result_explainer.py` | 952 | 确定性 Finding 提取 + LLM 建议 + 校验组装 | validators |
| 解释展示 | `src/explanation_display.py` | 76 | Streamlit 解释渲染 | streamlit |
| 字段画像 | `src/field_profile.py` | 100 | 纯 Python 字段画像生成 | pandas |
| 数据质量 | `src/data_quality.py` | 267 | 纯 Python 数据质量检查 | pandas, numpy |
| 首页仪表盘 | `src/dashboard.py` | 417 | 动态 KPI、字段分布、数据预览渲染 | pandas, matplotlib, streamlit |
| 结果可视化 | `src/visualization.py` | 396 | 分组/趋势/同比/异常图表生成 | pandas, matplotlib |

### 2.3 数据流

```
用户提问 → app.py → ask_data_agent() → 返回结果字典 → app.py 渲染
```

`ask_data_agent` 返回的字典结构（`src/agent.py:1204-1216`）：

| 字段 | 类型 | 说明 |
|---|---|---|
| `status` | str | success / ask / validation_error / llm_error / execution_error / resource_limit / internal_error |
| `rewritten_question` | str | 改写后的问题 |
| `context` | str | RAG 检索到的知识文本 |
| `context_sources` | list | RAG 来源信息 |
| `data` | DataFrame/Series/scalar/str | 分析结果数据 |
| `figure` | matplotlib Figure / None | 图表对象 |
| `message` | str / None | 提示或警告信息 |
| `explanation` | dict / None | 结构化解释 |
| `_plan` | dict / None | 内部计划信息（生产环境不返回） |
| `_evidence` | dict / None | 内部证据信息（生产环境不返回） |

---

## 3. Agent 完整调用链

### 3.1 Agent 完整调用流程图

```mermaid
flowchart TD
    START(["用户提问 question"])

    START --> DATE_PRE["日期预处理<br/>自动检测并转换日期列<br/>agent.py:510-519"]
    DATE_PRE --> GET_LLM["get_llm()<br/>获取 DeepSeek 客户端<br/>llm.py:7"]
    GET_LLM --> REWRITE["问题改写 rewrite_question<br/>LLM 调用 #1<br/>agent.py:556"]
    REWRITE --> YR_CHECK["_check_year_out_of_range<br/>年份超范围检查<br/>agent.py:572"]

    YR_CHECK -->|"超范围"| RET_ASK(["返回 status=ask"])
    YR_CHECK -->|"通过"| RAG["RAG 检索 retrieve_context<br/>agent.py:592"]

    RAG --> FP["字段画像 generate_field_profile<br/>agent.py:611"]
    FP --> PLAN_GEN["计划生成 generate_with_retry<br/>LLM 调用 #2（含最多 2 次反思重试）<br/>agent.py:620"]

    PLAN_GEN -->|"LLMInvocationError"| RET_LLM_ERR(["返回 status=llm_error"])
    PLAN_GEN -->|"AskResult"| RET_ASK2(["返回 status=ask"])
    PLAN_GEN -->|"ValidationError"| RET_VAL_ERR(["返回 status=validation_error"])
    PLAN_GEN -->|"ValidatedPlan"| YR_PLAN["_check_year_out_of_range_for_plan<br/>计划级年份范围检查<br/>agent.py:708"]

    YR_PLAN -->|"超范围"| RET_ASK3(["返回 status=ask"])
    YR_PLAN -->|"通过"| YR_FILTER["_check_year_filter_completeness<br/>年份筛选完整性检查<br/>agent.py:726"])

    YR_FILTER -->|"不完整"| RET_ASK4(["返回 status=ask"])
    YR_FILTER -->|"通过"| RATIO["_check_ratio_metric_mismatch<br/>比率指标语义检查<br/>agent.py:744"])

    RATIO -->|"比率不匹配"| RET_ASK5(["返回 status=ask"])
    RATIO -->|"通过"| EXEC["白名单执行 execute_plan<br/>agent.py:764"])

    EXEC -->|"ResultLimitError"| RET_LIMIT(["返回 status=resource_limit"])
    EXEC -->|"PlanValidationError"| RET_PV(["返回 status=validation_error"])
    EXEC -->|"成功"| POST["结果后处理<br/>空值检查 + 图表生成<br/>agent.py:855-1125"])

    POST --> EXPLAIN["结果解释<br/>extract_key_findings<br/>→ generate_explanation LLM #3<br/>→ validate_and_assemble<br/>agent.py:1137-1188"]
    EXPLAIN --> RET_OK(["返回 status=success"])
```

> **流程图说明**：上图展示主流程和主要提前返回节点。完整的异常分支处理位于 `agent.py:520-853`，包括以下未在图中画出的提前返回：
> - 日期预处理失败（`agent.py:520-533`，返回 `status=internal_error`）
> - LLM 初始化失败（`agent.py:540-553`，返回 `status=internal_error`）
> - 问题改写失败（`agent.py:557-570`，返回 `status=internal_error`）
> - 计划生成非 `LLMInvocationError` 异常（`agent.py:646-663`，返回 `status=internal_error`）
> - 执行阶段 `ValueError`（`agent.py:800-817`，返回 `status=execution_error`）
> - 执行阶段 `TypeError`（`agent.py:818-835`，返回 `status=internal_error`）
> - 执行阶段其他异常（`agent.py:836-853`，返回 `status=internal_error`）

### 3.2 真实执行顺序（逐步说明）

以下按 `_ask_data_agent_impl`（`src/agent.py:497`）中的真实代码顺序说明：

| 步骤 | 代码位置 | 说明 | LLM 调用 |
|---|---|---|---|
| 1. 日期预处理 | `agent.py:510-519` | 遍历所有列，用 `_is_likely_date_column` 检测日期列，转为 datetime64 | 无 |
| 2. 获取 LLM | `agent.py:537` | `get_llm()` 返回 DeepSeek ChatOpenAI 实例 | 无 |
| 3. 问题改写 | `agent.py:556` | `rewrite_question(question, llm, history)`，结合多轮历史改写问题 | **LLM #1** |
| 4. 年份超范围检查 | `agent.py:572` | `_check_year_out_of_range`，检查用户提及年份是否超出数据集日期范围 | 无 |
| 5. RAG 检索 | `agent.py:592` | `retrieve_context(rewritten_question, df_work)`，检索知识上下文 | 无（仅向量检索） |
| 6. 字段画像 | `agent.py:611` | `generate_field_profile(df_work)`，纯 Python 生成字段画像 | 无 |
| 7. 计划生成 | `agent.py:620` | `generate_with_retry`，LLM 生成 JSON 计划 + L1-L4 验证 + 失败反思重试（最多 2 次） | **LLM #2（+0~2 次反思）** |
| 8. 计划级年份检查 | `agent.py:708` | `_check_year_out_of_range_for_plan`，按计划实际筛选字段检查年份范围 | 无 |
| 9. 年份筛选完整性 | `agent.py:726` | `_check_year_filter_completeness`，检查计划是否包含完整年份筛选 | 无 |
| 10. 比率指标检查 | `agent.py:744` | `_check_ratio_metric_mismatch`，检查比率类指标语义匹配 | 无 |
| 11. 白名单执行 | `agent.py:764` | `execute_plan(plan_result, df_work)`，在六种算子白名单内执行 | 无 |
| 12. 结果后处理 | `agent.py:855-1125` | 空值/NaN 检查、图表生成（date_groupby_agg / anomaly_detection / period_comparison） | 无 |
| 13. 结果解释 | `agent.py:1137-1188` | `extract_key_findings` → `generate_explanation` → `validate_and_assemble` | **LLM #3** |
| 14. 返回结果 | `agent.py:1204` | 组装结果字典返回 | 无 |

### 3.3 条件执行步骤

以下步骤仅在特定条件下执行：

| 条件步骤 | 触发条件 | 结果 |
|---|---|---|
| RAG 数据集知识检索 | `check_dataset_applicable(df)` 返回 True（字段重叠率 ≥ 0.8） | 检索 `data_dict.txt` 知识 |
| 计划反思重试 | 初始生成的计划 L1-L4 校验失败 | 最多 2 次反思重试（`max_retries=2`） |
| 图表生成 | 操作为 `date_groupby_agg` / `anomaly_detection` / `period_comparison` 且结果非空 | 生成 matplotlib Figure |
| 结果解释 LLM 调用 | `extract_key_findings` 提取成功（`extraction_succeeded=True`） | 调用 LLM 生成建议 |
| 日期转换警告 | 日期列转换时有值丢失 | 返回 `message` 警告 |

### 3.4 LLM 调用次数

单次提问的 LLM 调用次数：

| 场景 | LLM 调用次数 |
|---|---|
| 正常流程 | 3 次（改写 + 计划 + 解释） |
| 计划需反思 1 次 | 4 次 |
| 计划需反思 2 次 | 5 次 |
| 结果解释提取失败 | 2 次（改写 + 计划，跳过解释） |
| 问题改写后直接追问 | 1 次（仅改写） |

---

## 4. RAG 知识检索架构

### 4.1 架构概述

RAG 检索由 `src/rag.py` 实现，采用**双 collection** 设计：

| Collection | 知识来源 | 检索条件 | 用途 |
|---|---|---|---|
| `general` | `knowledge/general_rules.txt` | **始终检索** | 通用业务分析知识 |
| `langchain` | `knowledge/data_dict.txt` | **条件检索**（字段重叠率 ≥ 0.8） | 数据集字段说明 |

### 4.2 HuggingFace Embedding

- **模型**：`shibing624/text2vec-base-chinese`（`src/rag.py:36`）
- **镜像**：`HF_ENDPOINT=https://hf-mirror.com`（`src/rag.py:5`）
- **加载方式**：进程级懒加载，全局单例（`src/rag.py:32-40`）
  - 首次调用时从磁盘加载到内存（约 58.85 秒）
  - 后续调用直接返回缓存实例

### 4.3 Chroma 向量数据库

- **持久化目录**：`chroma_db/`（`src/rag.py:24`）
- **构建方式**（`_build_collection`，`src/rag.py:49-80`）：
  1. 创建 Chroma 实例，检查已有文档数
  2. 若已有文档（`count > 0`），直接返回
  3. 若为空，从知识文件加载文本，按 `\n\n` 分块，构建 `Document` 列表，调用 `Chroma.from_documents` 写入并持久化

### 4.4 数据集适用性检查

`check_dataset_applicable`（`src/rag.py:117-129`）：

1. 从 `knowledge/data_dict.txt` 提取所有 `字段名：xxx` 行的字段名集合
2. 与当前 DataFrame 列名集合做交集（均小写归一化）
3. 计算重叠率 = 交集大小 / 知识字段数
4. 若重叠率 ≥ 0.8（`_APPLICABILITY_THRESHOLD`），判定为适用

### 4.5 检索结果如何进入 Agent

`retrieve_context`（`src/rag.py:132-204`）返回 `(context_text, sources)`：

- `context_text`：拼接的知识文本，格式为 `【数据集字段说明】\n...\n\n【通用业务知识】\n...`
- `sources`：来源列表，每项含 `file`、`type`、`matched_content`

在 `agent.py:620-623` 中，`context` 作为参数传入 `generate_with_retry`，最终拼入计划生成 Prompt（`plan_generator.py:77`）的 `字段说明与知识` 部分。

**RAG 的实际作用范围**：RAG 检索结果仅用于**计划生成阶段**的 Prompt 上下文增强，帮助 LLM 理解业务术语和字段含义。RAG 不参与计划验证、执行和结果解释阶段。

---

## 5. JSON 结构化计划

### 5.1 设计目的

将 LLM 的输出从**可执行代码**限制为**JSON 结构化计划**，是 DataPilot 安全架构的核心。LLM 只负责"决定做什么"，不负责"怎么做"。

### 5.2 计划结构

LLM 输出为以下两种 JSON 之一（由 `TOP_LEVEL_SCHEMA` 定义，`src/validators.py:11-45`）：

**类型一：追问（问题模糊时）**

```json
{
  "type": "ask",
  "message": "追问内容"
}
```

**类型二：分析计划**

```json
{
  "type": "plan",
  "operation": "aggregate | groupby_agg | date_groupby_agg | groupby_nunique_topn | period_comparison | anomaly_detection",
  "params": { ... },
  "output": { "type": "number|table|chart", "format": "json|dataframe|png_base64" }
}
```

### 5.3 约束

- `operation` 仅允许六种预定义操作（`src/validators.py:30`）
- `output.type` 与 `output.format` 必须匹配（`src/validators.py:198-202`）
- 每种操作有独立的 `params` Schema（`src/validators.py:76-184`）
- `additionalProperties: False` 禁止额外字段
- `filters` 最多 10 条，每条 `field`/`operator`/`value` 三元组（`src/validators.py:47-74`）

### 5.4 Prompt 中的计划规范

`_build_prompt`（`src/plan_generator.py:73-165`）在 Prompt 中详细定义了：
- 每种操作的 params 结构和语义
- 筛选条件格式和支持的操作符（eq/ne/gt/lt/ge/le/in/between）
- 15 条生成规则（列名真实性、聚合语义、比率指标处理等）

---

## 6. L1-L4 四层验证机制

### 6.1 验证流程图

```mermaid
flowchart TD
    RAW["LLM 原始输出<br/>response_str"]

    RAW --> L1{"L1: JSON 语法<br/>json.loads<br/>validators.py:561"}
    L1 -->|"失败"| L1_ERR["ValidationError<br/>layer=L1"]
    L1 -->|"成功"| L2{"L2: 顶层 Schema<br/>TOP_LEVEL_SCHEMA<br/>validators.py:566"}

    L2 -->|"失败"| L2_ERR["ValidationError<br/>layer=L2"]
    L2 -->|"成功"| TYPE{"type 判断<br/>validators.py:570"}

    TYPE -->|"type=ask"| ASK["AskResult<br/>返回追问消息"]
    TYPE -->|"type=plan"| L2B["L2: params Schema<br/>PARAMS_SCHEMAS<br/>validators.py:382"]

    L2B -->|"失败"| L2B_ERR["ValidationError<br/>layer=L2"]
    L2B -->|"成功"| L3{"L3: 语义合法性<br/>output 类型匹配<br/>group_by 无重复<br/>validators.py:388-413"}

    L3 -->|"失败"| L3_ERR["ValidationError<br/>layer=L3"]
    L3 -->|"成功"| L4{"L4: 数据合法性<br/>字段存在性<br/>数据类型匹配<br/>聚合合法性<br/>日期类型验证<br/>filters 验证<br/>validators.py:415-548"}

    L4 -->|"失败"| L4_ERR["ValidationError<br/>layer=L4"]
    L4 -->|"成功"| VP["ValidatedPlan<br/>通过四层验证"]

    VP --> EXEC["进入白名单执行"]
    EXEC --> REVAL["执行前再次验证<br/>validate_plan_content<br/>whitelist.py:490"]
    REVAL -->|"失败"| PV_ERR["PlanValidationError<br/>阻止执行"]
    REVAL -->|"成功"| RUN["执行算子"]
```

### 6.2 逐层说明

#### L1 — JSON 语法合法性

| 项 | 说明 |
|---|---|
| 代码位置 | `src/validators.py:560-563` |
| 验证对象 | LLM 原始输出字符串 |
| 验证规则 | `json.loads(response_str)` 能否成功解析 |
| 失败处理 | 返回 `ValidationError(layer="L1", message="JSON 语法错误: ...")` |
| 阻止方式 | 不进入后续任何处理 |

#### L2 — Schema 结构合法性

| 项 | 说明 |
|---|---|
| 代码位置 | `src/validators.py:565-568`（顶层）+ `src/validators.py:381-386`（params） |
| 验证对象 | JSON 解析后的 dict |
| 验证规则 | 顶层用 `TOP_LEVEL_SCHEMA` 校验（type/operation/params/output 结构）；params 用操作对应的 `PARAMS_SCHEMAS` 校验（agg 枚举、group_by 数量、top_n 范围等） |
| 失败处理 | 返回 `ValidationError(layer="L2", message="Schema 校验失败: ...")` |
| 阻止方式 | 不进入 L3/L4 |

#### L3 — 操作语义合法性

| 项 | 说明 |
|---|---|
| 代码位置 | `src/validators.py:388-413` |
| 验证对象 | operation、output_type、output_format、params |
| 验证规则 | (1) output.type 与 output.format 匹配；(2) operation 对应的 output.type 正确；(3) group_by 无重复字段 |
| 失败处理 | 返回 `ValidationError(layer="L3", ...)` |
| 阻止方式 | 不进入 L4 |

#### L4 — 数据合法性

| 项 | 说明 |
|---|---|
| 代码位置 | `src/validators.py:415-548` |
| 验证对象 | params 中的字段名与实际 DataFrame 的匹配关系 |
| 验证规则 | (1) 字段存在于 df.columns；(2) 日期列为 datetime64 类型；(3) 数值聚合要求列为数值类型；(4) sort.by 在允许范围内；(5) filters 字段存在且 value 类型匹配；(6) period_comparison / anomaly_detection 的粒度与比较类型约束（year 不支持 mom） |
| 失败处理 | 返回 `ValidationError(layer="L4", ...)` |
| 阻止方式 | 不进入执行阶段 |

### 6.3 执行前二次验证

`execute_plan`（`src/whitelist.py:484-492`）在执行前**再次调用** `validate_plan_content`，确保即使 ValidatedPlan 被篡改或数据发生变化，也无法绕过验证执行。这是纵深防御设计。

### 6.4 如何阻止非法计划

非法计划在以下任一环节被拦截，**无法到达执行阶段**：

1. `generate_with_retry` 中 `_invoke_and_validate` 返回 `ValidationError` → 触发反思重试
2. 反思重试仍失败 → 返回 `ValidationError` 给 Agent
3. Agent 收到 `ValidationError` → 返回 `status="validation_error"`，不执行
4. 即使到达 `execute_plan`，执行前二次验证仍会拦截

---

## 7. 白名单算子执行

### 7.1 执行入口

`execute_plan`（`src/whitelist.py:484-512`）：

1. 类型检查：`plan` 必须是 `ValidatedPlan` 实例
2. 二次验证：`validate_plan_content(plan, df)`
3. 行数检查：`len(df) > MAX_INPUT_ROWS` → `ResultLimitError`
4. 算子分发：`OPERATIONS[plan.operation]["fn"](plan.params, df)`
5. 结果行数检查：`len(result) > MAX_RESULT_ROWS` → `ResultLimitError`

### 7.2 六种算子

| 算子 | 函数 | 输出类型 | 职责 |
|---|---|---|---|
| `aggregate` | `_aggregate` (`whitelist.py:61`) | number | 全表聚合（sum/mean/max/min/count/median/std） |
| `groupby_agg` | `_groupby_agg` (`whitelist.py:74`) | table | 分组聚合，支持 sort，group_by 最多 3 列 |
| `date_groupby_agg` | `_date_groupby_agg` (`whitelist.py:113`) | table | 按年/月/季度分组聚合，结果按时间升序 |
| `groupby_nunique_topn` | `_groupby_nunique_topn` (`whitelist.py:151`) | table | 分组去重计数取 Top N（top_n ≤ 100） |
| `period_comparison` | `_period_comparison` (`whitelist.py:239`) | table | 同比/环比分析，输出变化量和变化率 |
| `anomaly_detection` | `_anomaly_detection` (`whitelist.py:346`) | table | 异常检测，基于变化率阈值 + Z-Score 双重判定 |

### 7.3 执行边界与安全限制

| 限制项 | 值 | 代码位置 | 作用 |
|---|---|---|---|
| 最大输入行数 | 100,000 | `whitelist.py:6` | 防止过大数据集导致性能问题 |
| 最大分组数 | 10,000 | `whitelist.py:7` | 防止分组爆炸 |
| 最大结果行数 | 10,000 | `whitelist.py:8` | 防止结果集过大 |
| group_by 最多列数 | 3 | `validators.py:96` | 限制分组维度 |
| filters 最多条数 | 10 | `validators.py:73` | 限制筛选复杂度 |
| top_n 最大值 | 100 | `validators.py:141` | 限制 Top N 结果 |

### 7.4 筛选条件执行

`_apply_filters`（`src/whitelist.py:20-58`）支持八种操作符：`eq`、`ne`、`gt`、`lt`、`ge`、`le`、`in`、`between`。多个 filter 之间为 AND 逻辑。日期列的筛选值自动转换为 datetime 类型。

### 7.5 period_comparison 与 anomaly_detection 的关系

`_anomaly_detection`（`src/whitelist.py:346`）**复用** `_period_comparison` 的计算结果，在同比/环比基础上叠加异常判定逻辑：

- **变化率阈值法**：`abs(change_rate) > rate_threshold`（默认 50%）
- **Z-Score 法**：逐期留一法计算 Z 分数，`abs(z) > z_threshold`（默认 2.0，要求 N ≥ 5）
- 两种方法任一触发即判定为异常，`detection_method` 记录触发方式（threshold / z_score / both）

---

## 8. 结果解释机制

### 8.1 三层流水线

结果解释由 `src/result_explainer.py` 实现，采用三层流水线设计：

| 层 | 函数 | 实现方式 | 职责 |
|---|---|---|---|
| 第一层 | `extract_key_findings` (`result_explainer.py:114`) | **纯 Python** | 确定性提取关键发现（最高/最低/变化率/异常等） |
| 第二层 | `generate_explanation` (`result_explainer.py:684`) | **LLM 调用** | 生成结构化决策（引用哪些 Finding ID + 建议方向） |
| 第三层 | `validate_and_assemble` (`result_explainer.py:786`) | **纯 Python** | 校验 LLM 输出并组装完整 Explanation |

### 8.2 确定性 Finding 提取

`extract_key_findings` 根据操作类型分派到六个子函数：

| 操作 | 提取函数 | 提取内容 |
|---|---|---|
| `aggregate` | `_extract_aggregate` | 单值结果 |
| `groupby_agg` | `_extract_groupby_agg` | 最高/最低分组、分组数、合计 |
| `date_groupby_agg` | `_extract_date_groupby_agg` | 首末变化、峰值/谷值、平均值、标准差 |
| `groupby_nunique_topn` | `_extract_groupby_nunique_topn` | Top 1 / Bottom 1、排名数 |
| `period_comparison` | `_extract_period_comparison` | 最大增长/下降、平均变化率、异常基期数 |
| `anomaly_detection` | `_extract_anomaly_detection` | 异常总数、Top 3 异常详情、严重度分布 |

每个 Finding 包含：`finding_id`、`type`、`metric`、`period`、`value`、`unit`、`direction`、`source`、`description`。

**关键设计**：Finding 的 `value` 和 `description` 由纯 Python 从结果数据中确定性提取，不经过 LLM，保证数据结论的确定性。

### 8.3 LLM 生成建议

`generate_explanation`（`src/result_explainer.py:684-710`）调用 LLM，输入为：
- 改写后的问题
- 操作类型和参数
- 关键发现列表（仅 ID + type + fact）
- 可用字段列表

LLM 输出为 JSON：
```json
{
  "key_findings_ref": ["f1", "f2"],
  "recommendations": [
    {
      "type": "data_supported | hypothesis_to_verify",
      "basis": ["f1"],
      "direction_hint": "view_details | split_data | compare_groups | check_sample_size | check_data_quality | verify_hypothesis",
      "referenced_columns": ["字段名"]
    }
  ]
}
```

**LLM 仅决定引用哪些 Finding 和建议方向，不生成数值结论。**

### 8.4 校验与组装

`validate_and_assemble`（`src/result_explainer.py:786-843`）对 LLM 输出执行严格校验：

1. `key_findings_ref` 必须引用真实存在的 `finding_id`
2. `recommendations` 中每个 `basis` 必须引用已列出的 `finding_id`
3. `direction_hint` 必须与 `type` 匹配（`DIRECTION_HINTS` 映射）
4. `referenced_columns` 必须在 `available_columns` 中
5. `data_supported` 的 basis 必须引用数值对比型 Finding
6. `verify_hypothesis` 的 basis 必须引用异常型 Finding
7. 最多 3 条建议

校验通过后，用纯 Python 生成 `conclusion`、`data_interpretation`、`limitations`，组装完整 Explanation。

**校验失败时返回 None**，Agent 将 `explanation` 设为 None，页面不展示解释区域，但数据结果正常展示。

---

## 9. 多对话与多文件隔离

### 9.1 对话状态管理

在 `app.py:137-145` 中，对话存储于 `st.session_state.conversations` 字典：

```python
st.session_state.conversations = {
    conv_id_1: {"name": "对话 1", "messages": [...]},
    conv_id_2: {"name": "对话 2", "messages": [...]},
}
st.session_state.current_conversation_id = conv_id_1
```

每个对话支持以下操作：
- **新建**：`app.py:175-181`，生成新 UUID 作为对话 ID
- **切换**：`app.py:191-192`，更新 `current_conversation_id`
- **删除**：`app.py:194-208`，删除对话，若删空则自动创建一个新对话

### 9.2 文件隔离

每个对话独立绑定数据文件，存储于对话字典中：

| 字段 | 说明 | 代码位置 |
|---|---|---|
| `file_content` | 上传文件的原始字节内容 | `app.py:224` |
| `file_name` | 文件名 | `app.py:225` |
| `df_signature` | 文件 SHA256 哈希签名 | `app.py:226` |
| `dq_report` | 数据质量报告 | `app.py:311` |
| `dq_signature` | 报告对应的文件签名（用于判断是否需重新检查） | `app.py:320` |

**隔离机制**：
- 切换对话时，`app.py:144-145` 根据当前对话 ID 恢复该对话的 `messages` 列表
- 文件内容恢复由 `app.py:231-241` 独立完成：从当前对话的 `file_content` 字段读取字节并解析为 DataFrame；若当前对话未绑定文件，则使用内置示例数据集
- 上传文件时，仅写入当前对话的 `file_content`，不影响其他对话

### 9.3 数据质量报告隔离

数据质量报告按对话独立缓存（`app.py:308-321`）：

1. 检查当前对话的 `dq_signature` 是否等于当前 `df_signature`
2. 若不一致，重新执行 `check_data_quality(df)` 并更新报告和签名
3. 若一致，直接使用缓存的 `dq_report`

这确保每个对话的数据质量报告与其绑定的数据文件一致，且仅在文件变化时重新计算。

---

## 10. 安全设计与风险控制

### 10.1 核心安全原则

DataPilot **不允许大模型执行任意 Python 代码**。这是通过以下架构决策实现的：

| 层面 | 设计 | 效果 |
|---|---|---|
| LLM 输出约束 | LLM 只输出 JSON 结构化计划，不输出代码 | LLM 无法生成可执行代码 |
| 操作白名单 | 仅六种预定义算子可执行 | 执行能力被限制为安全的数据聚合操作 |
| 四层验证 | L1-L4 校验在执行前拦截非法计划 | 非法计划无法到达执行阶段 |
| 执行前二次验证 | `execute_plan` 内再次调用 `validate_plan_content` | 纵深防御，防止绕过 |
| 资源限制 | 输入行数/分组数/结果行数硬限制 | 防止资源耗尽攻击 |
| 字段画像脱敏 | 敏感字段名不输出样例值（`field_profile.py:34`） | 防止敏感数据泄露到 LLM Prompt |

### 10.2 与传统代码执行方案的对比

| 风险 | 传统方案（LLM 生成代码） | DataPilot |
|---|---|---|
| 任意代码执行 | LLM 可生成 `os.system()`、`eval()` 等危险调用 | 不可能，LLM 输出为 JSON，不含可执行代码 |
| 数据泄露 | 代码可将数据发送到外部 | 不可能，执行层仅做 Pandas 聚合，无网络能力 |
| 资源耗尽 | 代码可创建无限循环或大对象 | 受 `MAX_INPUT_ROWS` / `MAX_GROUPBY_GROUPS` / `MAX_RESULT_ROWS` 限制 |
| 结果不可审计 | 代码逻辑不可预测 | 计划为结构化 JSON，可完整审计 |

### 10.3 安全边界说明

DataPilot 的安全机制**显著降低**了任意代码执行风险，但不等同于"绝对安全"：

- LLM 仍可能生成语义错误但结构合法的计划（如错误的聚合字段），此时结果虽不正确但执行过程安全
- 四层验证覆盖了已知的结构性和数据性错误模式，但无法覆盖所有语义错误
- 系统安全性建立在"LLM 输出受限格式 + 验证层拦截非法计划 + 执行层仅做安全操作"的纵深防御上

---

## 11. 性能与工程质量

### 11.1 真实性能测试数据

以下数据为 2026-11-19 在当前测试环境（Python 3.13.7，Windows 11，本地 HuggingFace 模型缓存已存在）下的实测结果：

| 指标 | 耗时 | 说明 |
|---|---|---|
| 冷启动首次提问 | 约 71.67 秒 | 进程启动后首次完整提问 |
| 热启动后续提问 | 约 6.08 秒 | 模型已加载后的提问 |
| HuggingFace Embedding 首次加载 | 约 58.85 秒 | 占冷启动 82%，为进程内一次性开销 |
| DeepSeek API 单次调用 | 约 1.5-5 秒 | 取决于网络和 Prompt 长度 |

### 11.2 冷启动瓶颈分析

冷启动的主要耗时分布：

```
冷启动 71.67s
├── HuggingFace Embedding 加载: 58.85s (82%)
├── Chroma 首次构造:           1.53s  (2%)
├── LLM 调用（改写+计划+解释）: ~8s    (11%)
└── 其他（验证+执行+渲染）:     ~3.3s  (5%)
```

**热启动消除 Embedding 加载开销后，降至约 6 秒**，主要由 3 次 LLM 调用构成。

### 11.3 计时埋点

系统在四个文件中内置了性能计时埋点，通过 `DATAPILOT_PERF=1` 环境变量启用：

| 文件 | 埋点位置 |
|---|---|
| `src/rag.py:16-22` | Embedding 加载、Chroma 构造、检索总耗时 |
| `src/agent.py:25-31` | 改写、RAG、字段画像、计划生成、执行、解释、总耗时 |
| `src/plan_generator.py:16-22` | LLM 调用耗时 |
| `src/result_explainer.py:21-27` | 解释 LLM 调用耗时 |

默认不输出，仅调试时启用。

### 11.4 测试覆盖

| 指标 | 值 |
|---|---|
| 测试文件数 | 31 |
| 测试结果 | 942 passed, 6 skipped |
| skipped 原因 | `test_llm_stability.py` 中 6 个测试需真实 DeepSeek API 连接 |

测试覆盖范围包括：六种算子执行、L1-L4 验证、RAG 检索、结果解释、多对话隔离、通用 CSV 适配、异常检测、比率语义守卫、日期处理等。

### 11.5 工程质量实践

- **类型安全**：`ValidatedPlan` 为 `frozen=True` 的 dataclass（`validators.py:233`），防止篡改
- **异常分层**：`LLMInvocationError` / `PlanValidationError` / `ResultLimitError` 区分不同失败原因
- **证据收集**：`_evidence` 机制记录每步执行状态和耗时（生产环境由 `ask_data_agent` 清除）
- **白名单元数据**：从 LLM 响应中仅提取 `model_name`、`finish_reason`、`usage_metadata` 等白名单字段（`agent.py:34-35`）

---

## 12. 技术创新与差异化

### 12.1 创新点

| 创新点 | 实现位置 | 说明 |
|---|---|---|
| **结构化计划替代代码执行** | `validators.py` + `whitelist.py` | LLM 输出 JSON 计划而非代码，从架构层面消除任意代码执行风险 |
| **L1-L4 四层验证** | `validators.py:560-594` | 从 JSON 语法到数据合法性的分层校验，每层拦截不同类型的非法计划 |
| **执行前二次验证** | `whitelist.py:490` | 纵深防御，即使绕过计划生成阶段验证，执行前仍会再次校验 |
| **确定性 Finding 提取** | `result_explainer.py:114-134` | 关键数据结论由纯 Python 确定性提取，不依赖 LLM，保证结论可复现 |
| **LLM 仅决策引用** | `result_explainer.py:684` | LLM 在解释阶段仅决定引用哪些 Finding 和建议方向，不生成数值 |
| **双 collection RAG** | `rag.py:24-26` | 通用知识始终检索 + 数据集知识条件检索（字段重叠率 ≥ 0.8） |
| **比率指标语义守卫** | `agent.py:418-450` | 检测用户询问比率类指标（如"利润率"）但计划为单字段聚合时拦截并追问 |
| **年份筛选完整性检查** | `agent.py:184-248` | 检测用户提及年份但计划未包含对应筛选条件时拦截 |
| **反思重试机制** | `plan_generator.py:224-270` | 计划校验失败时，将错误信息反馈给 LLM 重新生成（最多 2 次） |

### 12.2 与普通大模型数据分析工具的对比

| 特性 | 普通大模型工具 | DataPilot |
|---|---|---|
| 执行方式 | LLM 生成代码直接执行 | LLM 生成 JSON 计划，白名单内执行 |
| 安全保障 | 依赖 LLM 自律或沙箱 | L1-L4 四层验证 + 白名单 + 执行前二次验证 |
| 任意代码风险 | 存在 | 不存在（LLM 输出不含可执行代码） |
| 结果确定性 | 完全依赖 LLM | 关键发现由纯 Python 确定性提取 |
| 结果可审计性 | 代码逻辑不可预测 | 结构化 JSON 计划可完整审计 |
| RAG 增强 | 通常无 | 双 collection 企业知识检索 |
| 错误处理 | LLM 自行处理 | 结构化错误返回 + 追问引导 + 反思重试 |
| 资源限制 | 通常无 | 输入/分组/结果行数硬限制 |

---

## 13. 当前局限

### 13.1 已知局限

| 局限 | 说明 | 代码依据 |
|---|---|---|
| **冷启动耗时较长** | 首次提问需加载 HuggingFace Embedding 模型（约 59 秒），后续提问不受影响 | `rag.py:32-40` 懒加载设计 |
| **不支持跨字段比率计算** | 如"利润率=利润/销售额"等派生比率指标，系统会提示用户改为查询分子或分母字段 | `agent.py:418-450` 比率守卫拦截 |
| **RAG 知识库需预构建** | `chroma_db/` 目录需存在且已初始化，首次使用前需确保知识库已构建 | `rag.py:49-80` 自动构建逻辑 |
| **LLM 依赖外部 API** | DeepSeek API 网络不可达时，问题改写、计划生成和结果解释将失败 | `llm.py:7-13` 唯一 LLM 来源 |
| **数据规模限制** | 最大输入行数 100,000，最大分组数 10,000，最大结果行数 10,000 | `whitelist.py:6-8` |
| **单用户模式** | 基于 Streamlit 的单用户应用，不支持多用户并发 | `app.py` Streamlit 架构 |
| **六种算子固定** | 不支持自定义算子或复杂嵌套查询 | `whitelist.py:474-481` OPERATIONS 字典 |
| **解释 LLM 可能返回无效** | LLM 解释输出校验失败时，`explanation` 为 None，仅展示数据不展示解释 | `agent.py:1172-1181` |

### 13.2 尚未实现的能力

以下能力**尚未实现**，不在当前代码中：

- 跨字段比率计算（如利润率 = 利润 / 销售额）
- 自定义算子扩展
- 多用户并发支持
- 流式输出
- 计划缓存
- 冷启动性能优化（如模型预加载）

---

## 附录：关键代码位置索引

| 模块 | 关键函数/类 | 文件:行号 |
|---|---|---|
| Agent 入口 | `ask_data_agent` | `src/agent.py:1235` |
| Agent 实现 | `_ask_data_agent_impl` | `src/agent.py:497` |
| 问题改写 | `rewrite_question` | `src/agent.py:453` |
| 比率守卫 | `_check_ratio_metric_mismatch` | `src/agent.py:418` |
| 年份筛选检查 | `_check_year_filter_completeness` | `src/agent.py:184` |
| LLM 客户端 | `get_llm` | `src/llm.py:7` |
| RAG 检索 | `retrieve_context` | `src/rag.py:132` |
| Embedding 加载 | `_get_embeddings` | `src/rag.py:32` |
| 数据集适用性 | `check_dataset_applicable` | `src/rag.py:117` |
| 计划生成 | `generate_with_retry` | `src/plan_generator.py:224` |
| Prompt 构建 | `_build_prompt` | `src/plan_generator.py:73` |
| 反思 Prompt | `_build_reflect_prompt` | `src/plan_generator.py:168` |
| 顶层 Schema | `TOP_LEVEL_SCHEMA` | `src/validators.py:11` |
| 验证入口 | `validate_response` | `src/validators.py:560` |
| 计划内容验证 | `_validate_plan_content` | `src/validators.py:377` |
| 执行入口 | `execute_plan` | `src/whitelist.py:484` |
| 算子注册 | `OPERATIONS` | `src/whitelist.py:474` |
| Finding 提取 | `extract_key_findings` | `src/result_explainer.py:114` |
| LLM 解释 | `generate_explanation` | `src/result_explainer.py:684` |
| 校验组装 | `validate_and_assemble` | `src/result_explainer.py:786` |
| 字段画像 | `generate_field_profile` | `src/field_profile.py:81` |
| 数据质量 | `check_data_quality` | `src/data_quality.py:63` |
| 解释渲染 | `render_explanation` | `src/explanation_display.py:19` |
