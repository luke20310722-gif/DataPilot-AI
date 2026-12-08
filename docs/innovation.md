# DataPilot 技术创新与核心竞争力说明

> 本文档面向技术评委，说明 DataPilot 的核心技术定位、创新点及工程实现证据。
> 所有技术声明均基于工作区真实代码核对，附代码位置和测试依据。
> 文档版本：2026-11-19

---

## 目录

1. [项目核心技术定位](#1-项目核心技术定位)
2. [两项核心架构创新](#2-两项核心架构创新)
3. [三项重要技术支撑](#3-三项重要技术支撑)
4. [产品工程能力](#4-产品工程能力)
5. [与普通大模型数据分析工具对比](#5-与普通大模型数据分析工具对比)
6. [测试与技术证据](#6-测试与技术证据)
7. [技术局限](#7-技术局限)

---

## 1. 项目核心技术定位

### 1.1 要解决的问题

传统大模型数据分析工具让 LLM 生成并直接执行 Python 代码，存在三类问题：

| 问题 | 说明 | 后果 |
|---|---|---|
| 任意代码执行风险 | LLM 可生成 `os.system()`、`eval()`、网络请求等危险调用 | 数据泄露、系统破坏 |
| 结果不可复现 | LLM 每次生成不同代码，相同问题得到不同结果 | 无法审计、无法信任 |
| 解释不可信 | LLM 生成解释时可能编造数值或混淆指标 | 用户无法区分事实与推测 |

### 1.2 DataPilot 的架构设计

DataPilot 采用 **"LLM 生成意图 + 白名单执行"** 架构，将 LLM 的职责从"生成代码"限制为"生成 JSON 结构化计划"，执行由确定性 Python 代码完成。

```
用户提问 → LLM 生成 JSON 计划 → L1-L4 验证 → 白名单执行 → Python 提取事实 → LLM 引用 → Python 组装解释
```

这一设计将 LLM 的不可预测性限制在"意图生成"阶段，而"执行"和"结果解释"阶段由确定性代码控制。

### 1.3 核心差异化

| 维度 | 普通大模型工具 | DataPilot |
|---|---|---|
| LLM 输出 | 可执行代码 | JSON 结构化计划 |
| 执行方式 | LLM 生成代码直接执行 | 六种预定义算子白名单执行 |
| 结果数值来源 | LLM 生成 | 纯 Python 确定性提取 |
| 安全验证 | 无或依赖沙箱 | L1-L4 四层验证 + 执行前二次验证 |

---

## 2. 两项核心架构创新

### 2.1 安全型 AI Agent：四道纵深防御

**创新类型：架构设计创新**

DataPilot 通过四道防线在架构层面消除任意代码执行风险：

| 防线 | 机制 | 代码位置 | 覆盖的风险 |
|---|---|---|---|
| 第一道 | LLM 输出约束为 JSON 计划 | `plan_generator.py:73-165` Prompt 规范 | LLM 无法生成可执行代码 |
| 第二道 | L1-L4 四层验证 | `validators.py:560-591` | 拦截非法计划 |
| 第三道 | 执行前二次验证 | `whitelist.py:490` | 防止绕过验证 |
| 第四道 | 白名单执行 | `whitelist.py:474-481` | 仅六种安全算子 |

#### L1-L4 四层验证

| 层 | 验证对象 | 验证规则 | 代码位置 |
|---|---|---|---|
| L1 | JSON 语法 | `json.loads` 能否解析 | `validators.py:560-563` |
| L2 | Schema 结构 | 顶层 `TOP_LEVEL_SCHEMA` + 操作对应 `PARAMS_SCHEMAS`，`additionalProperties: False` | `validators.py:11-184, 381-386, 565-568` |
| L3 | 语义合法性 | output 类型匹配、group_by 无重复 | `validators.py:388-413` |
| L4 | 数据合法性 | 字段存在性、日期类型、数值类型、filters、粒度约束 | `validators.py:415-548` |

#### 执行前二次验证

`execute_plan`（`whitelist.py:484-492`）在执行前**再次调用** `validate_plan_content`，即使 `ValidatedPlan` 在验证后被执行前被篡改，也无法绕过验证。`ValidatedPlan` 为 `frozen=True` dataclass（`validators.py:232`），防止正常代码路径的属性赋值篡改。

#### 六种白名单算子

| 算子 | 函数 | 输出类型 | 代码位置 |
|---|---|---|---|
| `aggregate` | `_aggregate` | number | `whitelist.py:61` |
| `groupby_agg` | `_groupby_agg` | table | `whitelist.py:74` |
| `date_groupby_agg` | `_date_groupby_agg` | table | `whitelist.py:113` |
| `groupby_nunique_topn` | `_groupby_nunique_topn` | table | `whitelist.py:151` |
| `period_comparison` | `_period_comparison` | table | `whitelist.py:239` |
| `anomaly_detection` | `_anomaly_detection` | table | `whitelist.py:346` |

执行层仅做 Pandas 聚合操作，无网络、文件系统、子进程能力。

#### 资源限制

| 限制项 | 值 | 代码位置 |
|---|---|---|
| 最大输入行数 | 100,000 | `whitelist.py:6` |
| 最大分组数 | 10,000 | `whitelist.py:7` |
| 最大结果行数 | 10,000 | `whitelist.py:8` |

**测试依据**：`test_validation.py`（36 个用例）覆盖 L1-L4 各层拦截，含 `test_exec_forged_validated_plan_rejected`、`test_exec_modified_params_rejected` 验证篡改防护；`test_core_fixes.py`（24 个用例）覆盖核心安全边界。

### 2.2 确定性结果解释：三层流水线

**创新类型：架构设计创新**

结果解释采用三层流水线，将"LLM 生成解释"转变为"Python 提取事实 + LLM 决策引用 + Python 校验组装"：

| 层 | 函数 | 实现方式 | 职责 | 代码位置 |
|---|---|---|---|---|
| 第一层 | `extract_key_findings` | 纯 Python | 确定性提取关键发现（Finding） | `result_explainer.py:114` |
| 第二层 | `generate_explanation` | LLM 调用 | 仅决策引用哪些 Finding ID + 建议方向 | `result_explainer.py:684` |
| 第三层 | `validate_and_assemble` | 纯 Python | 校验 LLM 输出并组装完整解释 | `result_explainer.py:786` |

#### 关键设计

- **Finding 的 `value` 和 `description` 由纯 Python 从结果数据中确定性提取**，不经过 LLM
- **LLM 仅引用 Finding ID，不生成任何数值**，保证数据结论的可复现性
- 六个操作类型均有对应的 Finding 提取函数：

| 操作 | 提取函数 | 代码位置 |
|---|---|---|
| `aggregate` | `_extract_aggregate` | `result_explainer.py:137` |
| `groupby_agg` | `_extract_groupby_agg` | `result_explainer.py:177` |
| `period_comparison` | `_extract_period_comparison` | `result_explainer.py:267` |
| `anomaly_detection` | `_extract_anomaly_detection` | `result_explainer.py:367` |
| `date_groupby_agg` | `_extract_date_groupby_agg` | `result_explainer.py:471` |
| `groupby_nunique_topn` | `_extract_groupby_nunique_topn` | `result_explainer.py:583` |

#### 7 条校验规则

`validate_and_assemble`（`result_explainer.py:786-843`）对 LLM 输出执行严格校验：

1. `key_findings_ref` 必须引用真实存在的 `finding_id`（`:806-808`）
2. `recommendations` 中每个 `basis` 必须引用已列出的 `finding_id`
3. `direction_hint` 必须与 `type` 匹配（`DIRECTION_HINTS` 映射，`:32-35`）
4. `referenced_columns` 必须在 `available_columns` 中
5. `data_supported` 的 basis 必须引用数值对比型 Finding
6. `verify_hypothesis` 的 basis 必须引用异常型 Finding
7. 最多 3 条建议（`:823-824`）

校验失败返回 None，数据结果正常展示但不展示解释（`agent.py:1172-1181`）。

**测试依据**：`test_result_explainer.py`（90 个用例）覆盖 Finding 提取、LLM 校验和组装；`test_explanation_display.py`（27 个用例）覆盖展示层。

---

## 3. 三项重要技术支撑

### 3.1 异常检测双重判定

**创新类型：算法实现**

异常检测（`whitelist.py:346-471`）复用 `period_comparison` 的计算结果（`:352`），在同比/环比基础上叠加双重异常判定：

| 判定方法 | 规则 | 默认阈值 | 代码位置 |
|---|---|---|---|
| 变化率阈值法 | `abs(change_rate) > rate_threshold` | 50% | `whitelist.py:384` |
| Z-Score 留一法 | `abs(z) > z_threshold`，要求 N ≥ 5 | 2.0 | `whitelist.py:388-394` |

两种方法任一触发即判定为异常，`detection_method` 记录触发方式（threshold / z_score / both）。

**留一法 Z-Score 的设计意义**：标准 Z-Score 用全部数据计算均值和标准差，异常值自身会拉偏这两个统计量，导致 Z 值被压缩。留一法排除当前点后计算参考统计量，更准确反映当前点偏离程度。

**异常分类与严重度**：

| 属性 | 取值 | 代码位置 |
|---|---|---|
| `anomaly_type` | spike（突增）/ drop（突降） | `whitelist.py:399-404` |
| `anomaly_severity` | high / medium / low | `whitelist.py:420-433` |
| `base_status` | normal / zero / negative / missing / empty | `whitelist.py:297-315` |

`base_status` 五状态处理基期为零、负数、缺失、空值等边界情况，避免除零错误和误导性变化率。

**测试依据**：`test_anomaly_detection.py`（40 个用例）+ `test_period_comparison.py`（51 个用例）。

### 3.2 企业 RAG 双 Collection 检索

**创新类型：成熟技术的工程化应用**

RAG 检索（`rag.py`，204 行）采用双 collection 设计：

| Collection | 知识来源 | 检索条件 | 代码位置 |
|---|---|---|---|
| `general` | `knowledge/general_rules.txt` | 始终检索 | `rag.py:151` |
| `langchain` | `knowledge/data_dict.txt` | 字段重叠率 ≥ 0.8 | `rag.py:165-169` |

**数据集适用性判断**（`check_dataset_applicable`，`rag.py:117-129`）：

1. 从 `data_dict.txt` 提取所有 `字段名：xxx` 行的字段名集合（`_extract_field_names`，`rag.py:99-110`）
2. 与当前 DataFrame 列名集合做交集（均小写归一化）
3. 计算重叠率 = 交集大小 / 知识字段数
4. 重叠率 ≥ 0.8（`_APPLICABILITY_THRESHOLD`，`rag.py:29`）才检索数据集专属知识

这一设计避免了不相关数据集的知识噪音注入。

**RAG 的作用范围**：检索结果（`context_text`）仅用于计划生成阶段的 Prompt 上下文增强（`plan_generator.py:77` 的"字段说明与知识"部分），不参与验证、执行和结果解释。

**技术栈**：
- HuggingFace 本地 Embedding：`shibing624/text2vec-base-chinese`（`rag.py:36`），进程级懒加载单例（`rag.py:32-40`）
- Chroma 向量数据库：持久化目录 `chroma_db/`（`rag.py:24`），自动构建（`rag.py:49-80`）

**测试依据**：`test_rag.py`（15 个用例）+ `test_rag_integration.py`（33 个用例）。

### 3.3 通用数据集适配

**创新类型：成熟技术的工程化应用**

| 机制 | 代码位置 | 说明 |
|---|---|---|
| 字段画像 | `field_profile.py:81` | 为每个字段生成类型、缺失率、唯一值数、数值/日期范围、样例值 |
| 敏感字段脱敏 | `field_profile.py:11-15, 21-23, 34` | 14 个关键词匹配，脱敏字段不输出样例值 |
| 日期列自动检测 | `agent.py:106-137` | 字段名关键词 + 样本解析成功率 ≥ 0.95 |
| 数据质量检查 | `data_quality.py:63` | 6 个子检查函数，生成 4 类 warnings |

**字段画像**（`generate_field_profile`，`field_profile.py:81-101`）为每个字段输出：

```
字段名：{col}
类型：{dtype}
非空数量：{non_null_count}
缺失数量：{null_count}
缺失率：{null_rate}
唯一值数：{nunique}
数值范围/日期范围：（数值列/日期列额外输出）
样例：{sample_values 或 [已脱敏，不展示样例值]}
```

字段画像和列名传入 Prompt（`plan_generator.py:78`），LLM 使用真实列名生成计划。

**敏感字段脱敏**：14 个关键词（name/phone/email/id_card/bank/customer/mobile/tel/address/password/ssn/姓名/电话/邮箱/身份证/银行卡/客户/地址/密码），基于子串匹配，保守策略（宁可误脱敏不漏脱敏）。

**数据质量检查**（`check_data_quality`，`data_quality.py:63-96`）包含 6 个子检查函数：

| 函数 | 类别 | 触发条件 | 代码位置 |
|---|---|---|---|
| `_check_summary` | 基础概况 | 始终执行 | `data_quality.py:99` |
| `_check_missing` | 字段缺失统计 | 始终执行 | `data_quality.py:117` |
| `_check_duplicates` | duplicate warning | row_count > 0 | `data_quality.py:135` |
| `_check_dates` | date warning | 字段名含日期关键词或解析率 ≥ 0.95 | `data_quality.py:168` |
| `_check_business_rules` | business warning | 特定字段存在时 | `data_quality.py:195` |
| `_check_numeric_outliers` | statistical warning | row_count ≥ 4, 数值列, IQR > 0 | `data_quality.py:229` |

**测试依据**：`test_universal_csv.py`（47 个用例）+ `test_cross_dataset_e2e.py`（10 个用例）+ `test_field_profile.py`（19 个用例）+ `test_data_quality.py`（27 个用例）。

---

## 4. 产品工程能力

### 4.1 多对话与多文件隔离

**创新类型：产品功能**

每个对话独立绑定数据文件，切换对话时数据不污染：

| 机制 | 代码位置 | 说明 |
|---|---|---|
| conversation_id | `app.py:137-145` | UUID 作为对话唯一标识 |
| file_content 字节存储 | `app.py:224` | 原始文件字节存入对话字典 |
| df_signature SHA256 | `app.py:226` | 文件内容哈希签名 |
| 文件内容恢复 | `app.py:231-241` | 从当前对话 file_content 恢复 DataFrame |
| dq_report 缓存 | `app.py:308-321` | 按 dq_signature 比对，仅文件变化时重新检查 |

**隔离机制**：
- 切换对话时，`app.py:144-145` 恢复该对话的 `messages` 列表
- 文件内容恢复由 `app.py:231-241` 独立完成：从当前对话的 `file_content` 读取字节并解析为 DataFrame；若未绑定文件则使用内置示例数据集
- 上传文件时仅写入当前对话的 `file_content`，不影响其他对话
- 数据质量报告按 `dq_signature` 与 `df_signature` 比对，仅文件变化时重新计算

**多轮历史改写**：问题改写（`agent.py:453-494`）结合历史对话补全省略实体（如"那华东区呢"→"查询9月份华东区的销售额"）。

**测试依据**：`test_conversation_management.py`（9 个用例）+ `test_conversation_file_isolation.py`（11 个用例）。

### 4.2 反思重试机制

计划校验失败时，将错误信息反馈给 LLM 重新生成（`plan_generator.py:224-270`），最多 2 次反思重试。每次反思使用 `_build_reflect_prompt`（`:168`）构建包含失败层级和错误信息的修正 Prompt。

### 4.3 语义层守卫

除 L1-L4 结构性验证外，Agent 在计划生成后执行三个语义层检查：

| 守卫 | 代码位置 | 作用 |
|---|---|---|
| 比率指标语义守卫 | `agent.py:418-450` | 检测用户询问比率类指标（如"利润率"）但计划为单字段聚合时拦截并追问 |
| 年份范围检查 | `agent.py:278-310` | 检查用户提及年份是否超出数据集日期范围 |
| 年份筛选完整性检查 | `agent.py:184-248` | 检测用户提及年份但计划未包含对应筛选条件时拦截 |

**测试依据**：`test_ratio_metric_guard.py`（31 个用例）+ `test_year_out_of_range.py`（21 个用例）+ `test_year_filter_check.py`（33 个用例）。

---

## 5. 与普通大模型数据分析工具对比

| 维度 | 普通大模型工具 | DataPilot | 代码依据 |
|---|---|---|---|
| **执行方式** | LLM 生成 Python 代码直接执行 | LLM 生成 JSON 计划，白名单内执行 | `plan_generator.py:73` + `whitelist.py:484` |
| **LLM 输出格式** | 可执行代码 | JSON 结构化计划 | `validators.py:11-45` |
| **安全验证** | 无或依赖沙箱 | L1-L4 四层验证 + 执行前二次验证 | `validators.py:560-591` + `whitelist.py:490` |
| **任意代码风险** | 存在 | 在当前架构下被消除（LLM 输出不含可执行代码） | `whitelist.py:474-481` |
| **结果数值来源** | LLM 生成 | 纯 Python 确定性提取 | `result_explainer.py:114` |
| **解释中的数值** | LLM 生成，可能错误 | Python 提取，LLM 仅引用 Finding ID | `result_explainer.py:684` |
| **结果可审计性** | 代码逻辑不可预测 | 结构化 JSON 计划可完整审计 | `validators.py:233` ValidatedPlan |
| **RAG 增强** | 通常无 | 双 collection + 适用性判断 | `rag.py:24-26, 117-129` |
| **数据集适配** | 硬编码字段名 | 动态字段画像 + 脱敏 | `field_profile.py:81` |
| **错误处理** | LLM 自行处理 | 结构化错误返回 + 追问引导 + 反思重试 | `agent.py:665-696` + `plan_generator.py:224-270` |
| **资源限制** | 通常无 | 输入/分组/结果行数硬限制 | `whitelist.py:6-8` |
| **异常检测** | 无或简单阈值 | 双重判定（阈值 + 留一法 Z-Score）+ 严重度分级 | `whitelist.py:346-471` |

---

## 6. 测试与技术证据

### 6.1 测试统计

| 项目 | 数值 | 说明 |
|---|---|---|
| 测试函数总数 | 841 | 无参数化测试，每个函数对应一个用例 |
| 通过 | 835 | |
| 跳过 | 6 | `test_llm_stability.py` 中 6 个 `skipif`，需真实 DeepSeek API Key |
| 执行耗时 | 372.20s | |

### 6.2 六项技术能力代码及测试证据

| 技术能力 | 核心代码 | 测试文件 | 测试用例数 |
|---|---|---|---|
| 安全型 AI Agent | `validators.py` (591行) + `whitelist.py` (512行) | `test_validation.py` + `test_core_fixes.py` + `test_plan_generator.py` + `test_ratio_metric_guard.py` | 36+24+21+31 = 112 |
| 确定性结果解释 | `result_explainer.py` (953行) | `test_result_explainer.py` + `test_explanation_display.py` | 90+27 = 117 |
| 异常检测双重判定 | `whitelist.py:346-471` | `test_anomaly_detection.py` + `test_period_comparison.py` | 40+51 = 91 |
| 企业 RAG 双 Collection | `rag.py` (204行) | `test_rag.py` + `test_rag_integration.py` | 15+33 = 48 |
| 通用数据集适配 | `field_profile.py` (101行) + `data_quality.py` (268行) | `test_universal_csv.py` + `test_cross_dataset_e2e.py` + `test_field_profile.py` + `test_data_quality.py` | 47+10+19+27 = 103 |
| 多对话文件隔离 | `app.py:137-321` | `test_conversation_management.py` + `test_conversation_file_isolation.py` | 9+11 = 20 |

> **统计口径说明**：上表按测试文件的**主要覆盖领域**归类。部分测试文件（如 `test_agent_integration.py` 的 71 个用例）覆盖完整 Agent 调用链，不专属于单一技术能力，未重复计入上表。上表用例数为各测试文件的独立用例数之和，不存在跨文件重复计数。

### 6.3 Agent 完整调用链测试

`test_agent_integration.py`（71 个用例）覆盖 Agent 从问题改写到结果返回的完整调用链，包括六种算子的端到端执行、异常分支、图表生成等。

---

## 7. 技术局限

### 7.1 已知局限

| 局限 | 说明 | 代码依据 |
|---|---|---|
| **CSV 编码限制** | 仅支持 UTF-8（含 BOM）编码，不支持 GBK/GB2312 等编码。上传非 UTF-8 文件返回错误提示 | `app.py:20` `encoding="utf-8-sig"` |
| **数据质量业务规则硬编码** | `_check_business_rules` 针对 3 个特定字段名（Row ID、Profit、Postal Code），这些字段不存在时自动跳过 | `data_quality.py:106, 153, 202, 214` |
| **RAG 冷启动性能** | HuggingFace Embedding 首次加载约 59 秒，为进程内一次性开销，热启动降至约 6 秒 | `rag.py:32-40` 懒加载设计 |
| **安全验证未形式化** | 安全性基于架构论证（LLM 输出为 JSON + 白名单执行），未做形式化安全验证或渗透测试 | — |
| **多对话无持久化** | 对话状态存于 `st.session_state`，刷新页面丢失，未实现持久化存储 | `app.py:137-145` |
| **单用户模式** | 基于 Streamlit 的单用户应用，不支持多用户并发 | `app.py` Streamlit 架构 |
| **不支持跨字段比率计算** | 如"利润率=利润/销售额"等派生比率指标，系统会提示用户改为查询分子或分母字段 | `agent.py:418-450` 比率守卫拦截 |
| **六种算子固定** | 不支持自定义算子扩展（白名单封闭性是安全保证的前提） | `whitelist.py:474-481` |
| **异常检测仅限时间序列** | 不支持横截面异常，无季节性调整 | `whitelist.py:346-471` |
| **LLM 依赖外部 API** | DeepSeek API 网络不可达时，问题改写、计划生成和结果解释将失败 | `llm.py:7-13` |

### 7.2 安全性边界说明

DataPilot 的安全机制在架构层面消除了任意代码执行风险，但不等同于"绝对安全"：

- LLM 仍可能生成语义错误但结构合法的计划（如错误的聚合字段），此时结果虽不正确但执行过程安全
- 四层验证覆盖了已知的结构性和数据性错误模式，不覆盖所有语义错误
- `frozen dataclass` 防止正常代码路径的属性赋值篡改，不防御反射攻击；在当前架构中 LLM 无法触达 Python 对象层，执行前二次验证是更核心的防线
- 系统安全性建立在"LLM 输出受限格式 + 验证层拦截非法计划 + 执行层仅做安全操作"的纵深防御上

---

## 附录：创新类型分类

| 创新点 | 类型 | 说明 |
|---|---|---|
| 安全型 AI Agent 架构 | **架构设计创新** | 将"LLM 生成代码"转变为"LLM 生成意图 + 白名单执行"的范式转变 |
| 确定性结果解释三层流水线 | **架构设计创新** | 将"LLM 生成解释"转变为"Python 提取 + LLM 引用 + Python 组装" |
| 异常检测双重判定 | **算法实现** | 阈值法 + 留一法 Z-Score + base_status 五状态处理 |
| 企业 RAG 双 Collection | **成熟技术工程化应用** | RAG 是成熟技术，双 collection + 适用性判断是精细化工程设计 |
| 通用数据集适配 | **成熟技术工程化应用** | 动态字段画像 + 脱敏 + IQR 异常值检测是工程最佳实践 |
| 多对话文件隔离 | **产品功能** | 文件字节级隔离 + SHA256 签名是细致的工程实现 |