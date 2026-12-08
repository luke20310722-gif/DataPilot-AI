# DataPilot 核心能力集中验收测试方案

> 基于真实源码审计（agent.py 604行 / whitelist.py 180行 / validators.py 435行 / plan_generator.py 146行 / field_profile.py 101行）设计。
> 本文档为只读设计，不修改任何现有代码。配套骨架文件：`tests/test_acceptance_skeleton.py`

---

## 1. 测试数据集设计

### 1.1 设计原则

- **非 Superstore 结构**：字段全部使用中性中文名，不依赖 Sales/Profit/Region 等特定字段
- **多日期字段**：`记录日期`（2022-2023）与 `发货日期`（2022-2024）范围不同，用于验证多日期字段精确检查
- **缺失值**：`指标值` 列含 4 个 NaN，用于验证缺失值处理
- **多类别**：3 个业务类别 × 3 个区域 × 4 个客户，用于验证分组和 Top N
- **订单编号唯一**：每行一个唯一订单编号，用于验证 nunique 去重计数

### 1.2 数据集定义（20 行 × 8 列）

| 行 | 记录日期 | 发货日期 | 业务类别 | 区域 | 客户编号 | 订单编号 | 指标值 | 数量 |
|---|---|---|---|---|---|---|---|---|
| 1 | 2022-03-15 | 2022-03-20 | 类别A | 华东 | C001 | ORD-001 | 100.0 | 5 |
| 2 | 2022-06-10 | 2022-06-15 | 类别B | 华南 | C002 | ORD-002 | 200.0 | 3 |
| 3 | 2022-09-05 | 2022-09-10 | 类别A | 华北 | C001 | ORD-003 | 150.0 | 4 |
| 4 | 2022-12-20 | 2022-12-25 | 类别C | 华东 | C003 | ORD-004 | NaN | 2 |
| 5 | 2023-01-15 | 2023-01-20 | 类别A | 华南 | C002 | ORD-005 | 300.0 | 6 |
| 6 | 2023-03-10 | 2023-03-15 | 类别B | 华东 | C001 | ORD-006 | 250.0 | 3 |
| 7 | 2023-06-05 | 2023-06-10 | 类别C | 华北 | C004 | ORD-007 | NaN | 4 |
| 8 | 2023-09-20 | 2023-09-25 | 类别A | 华东 | C003 | ORD-008 | 180.0 | 5 |
| 9 | 2023-12-15 | 2023-12-20 | 类别B | 华南 | C002 | ORD-009 | 220.0 | 2 |
| 10 | 2023-12-28 | 2024-02-05 | 类别C | 华北 | C004 | ORD-010 | 350.0 | 7 |
| 11 | 2023-11-10 | 2023-11-15 | 类别A | 华东 | C001 | ORD-011 | 280.0 | 4 |
| 12 | 2023-08-22 | 2023-08-27 | 类别B | 华南 | C003 | ORD-012 | NaN | 3 |
| 13 | 2022-04-01 | 2022-04-06 | 类别B | 华北 | C004 | ORD-013 | 170.0 | 5 |
| 14 | 2023-02-14 | 2023-02-19 | 类别A | 华南 | C002 | ORD-014 | 190.0 | 2 |
| 15 | 2023-07-07 | 2023-07-12 | 类别C | 华东 | C001 | ORD-015 | 310.0 | 6 |
| 16 | 2023-10-30 | 2024-01-15 | 类别A | 华北 | C003 | ORD-016 | 260.0 | 3 |
| 17 | 2023-05-18 | 2023-05-23 | 类别C | 华南 | C004 | ORD-017 | NaN | 4 |
| 18 | 2022-11-11 | 2022-11-16 | 类别C | 华南 | C002 | ORD-018 | 140.0 | 2 |
| 19 | 2023-10-03 | 2023-10-08 | 类别B | 华东 | C001 | ORD-019 | 230.0 | 5 |
| 20 | 2023-09-15 | 2023-09-20 | 类别B | 华北 | C003 | ORD-020 | 290.0 | 3 |

### 1.3 关键数据特征

| 特征 | 值 | 用途 |
|---|---|---|
| 记录日期范围 | 2022-03-15 ~ 2023-12-28 | 年份 2022-2023 |
| 发货日期范围 | 2022-03-20 ~ 2024-02-05 | 年份 2022-2024 |
| 日期并集范围 | 2022 ~ 2024 | 粗筛通过 2024，精筛按字段拦截 |
| 指标值非空数 | 16（4 个 NaN） | 缺失值处理 |
| 指标值总和 | 3620.0 | 基础聚合验证 |
| 数量总和 | 78 | 整数列聚合验证 |
| 业务类别分布 | A:7行 B:6行 C:7行 | 分组验证 |
| 客户编号分布 | C001:6 C002:5 C003:5 C004:4 | Top N 验证 |

### 1.4 预期结果速查表

**按业务类别 — 指标值 sum：**

| 类别 | 预期值 |
|---|---|
| 类别A | 1460.0 |
| 类别B | 1360.0 |
| 类别C | 800.0（4 个 NaN 行被跳过） |

**按区域 — 指标值 sum：**

| 区域 | 预期值 |
|---|---|
| 华东 | 1350.0 |
| 华南 | 1050.0 |
| 华北 | 1220.0 |

**按年（记录日期）— 指标值 sum：**

| 年份 | 预期值 |
|---|---|
| 2022 | 760.0 |
| 2023 | 2860.0 |

**客户订单数 Top N（nunique 订单编号）：**

| 排名 | 客户 | 订单数 |
|---|---|---|
| 1 | C001 | 6 |
| 2 | C002 | 5 |
| 3 | C003 | 5 |
| 4 | C004 | 4 |

---

## 2. 测试矩阵

### 2.1 能力分类与场景总览

| 能力 | 场景数 | 测试方式 | 已有覆盖 |
|---|---|---|---|
| 1. 基础聚合 | 5 | 真实 execute_plan | 部分（test_cross_dataset_e2e 有 sum） |
| 2. 多字段分组 | 4 | 真实 execute_plan | 部分（test_cross_dataset_e2e 有单字段） |
| 3. 排序 | 4 | 真实 execute_plan | 部分（test_core_fixes 有 date/nunique 排序） |
| 4. Top N | 3 | 真实 execute_plan | 是（test_core_fixes） |
| 5. 多条件筛选 | 5 | 真实 execute_plan | 是（test_filters） |
| 6. 日期范围筛选和分组 | 7 | Mock LLM + 真实 execute_plan | 部分（test_year_out_of_range + test_plan_year_range） |
| 7. 缺失值处理 | 5 | 真实 execute_plan | 部分（test_filters 有 NaN） |
| 8. 字段画像衔接 | 5 | Mock LLM | 部分（test_cross_dataset_e2e 有 1 个） |
| 9. 追问异常处理 | 8 | Mock LLM | 部分（test_agent_integration） |
| 10. 多轮对话 | 3 | Mock LLM | 部分（test_core_fixes 有 display 测试） |
| **合计** | **49** | | |

### 2.2 测试方式说明

| 方式 | 说明 | 适用场景 |
|---|---|---|
| 真实 execute_plan | 直接构造 ValidatedPlan，调用 execute_plan | 不涉及 LLM 的纯执行能力 |
| Mock LLM | Mock get_llm + rewrite_question 返回值，走完整 ask_data_agent 链路 | 涉及 agent 编排、字段画像、错误处理 |
| 真实 DeepSeek API | 调用真实 API | **不可用**（沙箱网络阻断） |

---

## 3. 场景详细设计

### 3.1 基础聚合（AC-01 ~ AC-05）

| ID | 场景 | 操作 | params | 预期结果 | 验证模块 | 已有覆盖 |
|---|---|---|---|---|---|---|
| AC-01 | 全表 sum | aggregate | {agg:"sum", column:"指标值"} | 3620.0 | whitelist._aggregate | test_cross_dataset_e2e（sum） |
| AC-02 | 全表 mean | aggregate | {agg:"mean", column:"指标值"} | 226.25 | whitelist._aggregate | 无 |
| AC-03 | 全表 count | aggregate | {agg:"count", column:"指标值"} | 16 | whitelist._aggregate | 无 |
| AC-04 | 全表 max/min | aggregate | {agg:"max", column:"指标值"} | 350.0 | whitelist._aggregate | 无 |
| AC-05 | median/std | aggregate | {agg:"median", column:"指标值"} | 215.0 | whitelist._aggregate | 无 |

**覆盖缺口**：mean、count、max、min、median、std 在中性数据集上未验证。现有测试仅在 Superstore 结构上验证 sum。

### 3.2 多字段分组（AC-06 ~ AC-09）

| ID | 场景 | 操作 | params | 预期结果 | 验证模块 | 已有覆盖 |
|---|---|---|---|---|---|---|
| AC-06 | 单字段分组 sum | groupby_agg | {group_by:["业务类别"], agg:"sum", column:"指标值"} | A:1460, B:1360, C:800 | whitelist._groupby_agg | test_cross_dataset_e2e |
| AC-07 | 双字段分组 sum | groupby_agg | {group_by:["业务类别","区域"], agg:"sum", column:"指标值"} | 9 组 | whitelist._groupby_agg | 无 |
| AC-08 | 三字段分组（上限） | groupby_agg | {group_by:["业务类别","区域","客户编号"], agg:"sum", column:"指标值"} | 多组 | whitelist._groupby_agg + validators L3 | 无 |
| AC-09 | 分组 count | groupby_agg | {group_by:["业务类别"], agg:"count", column:"指标值"} | A:7, B:6, C:7 | whitelist._groupby_agg | 无 |

**覆盖缺口**：双字段、三字段分组在中性数据集上未验证。三字段分组需验证 validators L3 的 `group_by` 长度上限和重复字段检查。

### 3.3 排序（AC-10 ~ AC-13）⚠️ 关键验证

| ID | 场景 | 操作 | 预期排序行为 | 验证模块 | 已有覆盖 |
|---|---|---|---|---|---|
| AC-10 | groupby_agg 排序 | groupby_agg | 支持 `sort` 参数：按分组字段 / 聚合列 / 结果列排序，asc/desc 可控 | whitelist._groupby_agg | test_groupby_same_column |
| AC-11 | date_groupby_agg 排序 | date_groupby_agg | 按时间粒度升序 | whitelist._date_groupby_agg | test_core_fixes |
| AC-12 | nunique_topn 排序 | groupby_nunique_topn | 按计数降序 | whitelist._groupby_nunique_topn | test_core_fixes |
| AC-13 | groupby_agg 按聚合结果排序 | groupby_agg | **已实现**：schema 含 `sort`（by/order），支持"从高到低" | validators.GROUPBY_AGG_SCHEMA | test_groupby_same_column |

**关键发现**：
- `_groupby_agg`（whitelist.py:101-107）**支持 `sort` 参数**：按指定字段（分组字段/聚合列/结果列）排序，`ascending=(order=="asc")`
- `_date_groupby_agg`（whitelist.py:119）显式 `sort_values(granularity)` 升序
- `_groupby_nunique_topn`（whitelist.py:139）显式 `sort_values(count_col_name, ascending=False)` 降序
- `GROUPBY_AGG_SCHEMA`（validators.py:101）**含 `sort` 参数**（by/order），支持"按类别统计指标值从高到低"

**AC-10 验证要点**：构造 groupby_agg 计划，执行后断言结果按 group_by 列（而非聚合结果列）排序。这记录了当前行为，为未来添加 sort 参数提供基线。

**AC-13 验证要点**：尝试在 params 中添加 sort 参数 → 验证 validators L2 拒绝（additionalProperties: false）。

### 3.4 Top N（AC-14 ~ AC-16）

| ID | 场景 | 操作 | params | 预期结果 | 验证模块 | 已有覆盖 |
|---|---|---|---|---|---|---|
| AC-14 | 客户订单数 Top 10 | groupby_nunique_topn | {group_by:["客户编号"], count_column:"订单编号", top_n:10} | C001:6, C002:5, C003:5, C004:4 | whitelist._groupby_nunique_topn | test_core_fixes |
| AC-15 | Top 2 截断 | groupby_nunique_topn | {group_by:["客户编号"], count_column:"订单编号", top_n:2} | 仅 2 行 | whitelist._groupby_nunique_topn | test_core_fixes |
| AC-16 | 带筛选的 Top N | groupby_nunique_topn | {group_by:["客户编号"], count_column:"订单编号", top_n:10, filters:[...]} | 筛选后计数 | whitelist._groupby_nunique_topn + _apply_filters | 无 |

**覆盖缺口**：带 filters 的 Top N 在中性数据集上未验证。

### 3.5 多条件筛选（AC-17 ~ AC-21）

| ID | 场景 | 操作符组合 | 预期结果 | 验证模块 | 已有覆盖 |
|---|---|---|---|---|---|
| AC-17 | 日期 between + 类别 eq | between + eq | 2023年类别A 的指标值 sum | whitelist._apply_filters | test_filters |
| AC-18 | 日期 + 类别 + 区域 | between + eq + eq | 三条件 AND | whitelist._apply_filters | 无 |
| AC-19 | in 操作符 | in | 类别 in [A,B] | whitelist._apply_filters | test_filters |
| AC-20 | ne 操作符 | ne | 类别 != A | whitelist._apply_filters | test_filters |
| AC-21 | 数值范围 gt/lt | gt + lt | 指标值 > 200 且 < 300 | whitelist._apply_filters | test_filters |

**覆盖缺口**：三条件 AND 组合在中性数据集上未验证。现有 test_filters 在 Superstore 结构上验证。

### 3.6 日期范围筛选和分组（AC-22 ~ AC-28）

| ID | 场景 | 操作 | 预期结果 | 验证模块 | 已有覆盖 |
|---|---|---|---|---|---|
| AC-22 | 年份 between 筛选 | aggregate + filter | 2023年 sum = 2860.0 | whitelist + agent._check_year_filter_completeness | test_cross_dataset_e2e |
| AC-23 | 按年分组 | date_groupby_agg year | 2022:760, 2023:2860 | whitelist._date_groupby_agg | test_cross_dataset_e2e |
| AC-24 | 按月分组 | date_groupby_agg month | 多月 | whitelist._date_groupby_agg | test_core_fixes |
| AC-25 | 按季度分组 | date_groupby_agg quarter | 多季度 | whitelist._date_groupby_agg | 无 |
| AC-26 | 年份超范围（粗筛） | — | 查 2025年 → status="ask" | agent._check_year_out_of_range | test_year_out_of_range |
| AC-27 | 年份超范围（精筛，多日期） | — | 查 2024年，计划筛 记录日期 → 拦截 | agent._check_year_out_of_range_for_plan | test_plan_year_range |
| AC-28 | 年份筛选完整性 | — | 问 2023年但计划无 filter → 拦截 | agent._check_year_filter_completeness | test_year_filter_check |

**AC-27 关键验证**：查询 2024年，粗筛通过（并集 2022-2024），但计划中 filter 指定 `记录日期` between 2024-01-01 ~ 2024-12-31，精筛拦截（记录日期 max 2023）。这是多日期字段的核心场景。

### 3.7 缺失值处理（AC-29 ~ AC-33）

| ID | 场景 | 操作 | 预期结果 | 验证模块 | 已有覆盖 |
|---|---|---|---|---|---|
| AC-29 | sum 跳过 NaN | aggregate sum | 3620.0（NaN 被跳过） | whitelist._aggregate | 无 |
| AC-30 | 全 NaN 列 sum | aggregate sum | NaN | whitelist._aggregate:63-64 | 无 |
| AC-31 | 分组中全 NaN 组 sum | groupby_agg sum | 该组返回 NaN（mask） | whitelist._groupby_agg:85-86 | 无 |
| AC-32 | NaN 分组键保留 | groupby_agg | dropna=False，NaN 键成组 | whitelist._groupby_agg:74 | 无 |
| AC-33 | count vs sum on NaN | groupby_agg | count=0 但 sum=NaN | whitelist._groupby_agg | 无 |

**覆盖缺口**：缺失值处理在中性数据集上系统性验证缺失。AC-30 需构造全 NaN 列；AC-31 需构造某组全 NaN；AC-32 需在分组键中引入 NaN。

### 3.8 字段画像衔接（AC-34 ~ AC-38）

| ID | 场景 | 验证点 | 预期结果 | 验证模块 | 已有覆盖 |
|---|---|---|---|---|---|
| AC-34 | 画像含所有列名 | 画像文本 | 包含全部 8 个字段名 | field_profile.generate_field_profile | test_cross_dataset_e2e |
| AC-35 | 日期列含日期范围 | 画像文本 | "日期范围：2022-03-15 ~ 2023-12-28" | field_profile._profile_column | 无 |
| AC-36 | 数值列含数值范围 | 画像文本 | "数值范围：100.0 ~ 350.0" | field_profile._profile_column | 无 |
| AC-37 | 敏感字段脱敏 | 画像文本 | 客户编号 → "[已脱敏，不展示样例值]" | field_profile._is_sensitive | 无 |
| AC-38 | 画像传入 plan_generator | agent 链路 | field_profile 非空且被使用 | agent.ask_data_agent → generate_with_retry | test_cross_dataset_e2e |

**AC-37 关键验证**：`客户编号` 含 "客户" 关键词 → field_profile._is_sensitive 返回 True → 样例值脱敏。

### 3.9 追问异常处理（AC-39 ~ AC-46）

| ID | 场景 | 触发条件 | 预期 status | 预期 message | 验证模块 | 已有覆盖 |
|---|---|---|---|---|---|---|
| AC-39 | LLM 返回 ask | plan type="ask" | "ask" | LLM 追问消息 | plan_generator + agent | test_agent_integration |
| AC-40 | 问题改写失败 | rewrite_question 异常 | "internal_error" | "问题改写失败，请稍后重试。" | agent.rewrite_question | 无 |
| AC-41 | LLM 调用失败 | llm.invoke 异常 | "llm_error" | "AI 服务暂时不可用" | plan_generator.LLMInvocationError | 无 |
| AC-42 | L2 Schema 校验失败 | JSON 格式错误 | "validation_error" | "校验失败" | validators L1/L2 | test_validation |
| AC-43 | L4 字段不存在 | filter field 不存在 | "validation_error" | "字段不存在" | validators L4 | test_validation |
| AC-44 | 年份超范围 | 查 2025年 | "ask" | "超出日期范围" | agent._check_year_out_of_range | test_year_out_of_range |
| AC-45 | 空结果 | filter 无匹配 | "success" | data="未查询到匹配数据" | agent:550-551 | 无 |
| AC-46 | NaN 结果 | 全 NaN 聚合 | "success" | data="没有有效数值" | agent:552-553 | 无 |

**AC-40 关键验证**：mock rewrite_question 抛异常 → 验证 status="internal_error" + error_detail 保留。**注意：当前无降级回退**（P1-3 问题）。

### 3.10 多轮对话（AC-47 ~ AC-49）

| ID | 场景 | 验证点 | 预期结果 | 验证模块 | 已有覆盖 |
|---|---|---|---|---|---|
| AC-47 | history 传入 rewrite | history 非空 | rewrite_question prompt 含历史 | agent.rewrite_question | 无 |
| AC-48 | 历史补全实体 | "那华南区呢" + 历史 | 重写为含"华南"完整问句 | agent.rewrite_question | 无 |
| AC-49 | history 文本构建 | DataFrame → str | history.assistant 为字符串 | app.py:281-286 | test_core_fixes |

**AC-48 关键验证**：mock LLM 捕获 rewrite_question 的 prompt，验证历史上下文被注入。注意：实际补全效果依赖 LLM，测试仅验证 prompt 含历史文本。

---

## 4. 覆盖缺口分析

### 4.1 按能力分类

| 能力 | 已有场景 | 本方案新增 | 主要缺口 |
|---|---|---|---|
| 基础聚合 | 1（sum） | +4 | mean/count/max/min/median/std 未验证 |
| 多字段分组 | 1（单字段） | +3 | 双字段、三字段、count 分组未验证 |
| 排序 | 2（date/nunique） | +2 | **groupby_agg 排序行为未记录**；**按聚合结果排序能力缺失** |
| Top N | 3 | +1 | 带 filters 的 Top N 未验证 |
| 多条件筛选 | 5（Superstore） | +2 | 三条件 AND 在中性数据集未验证 |
| 日期范围 | 5 | +2 | 按季度分组、多日期精筛在中性数据集未验证 |
| 缺失值 | 1 | +4 | 全 NaN 列、全 NaN 组、NaN 键、count vs sum 未验证 |
| 字段画像 | 1 | +4 | 日期范围、数值范围、脱敏、传入验证缺失 |
| 追问异常 | 4 | +4 | 改写失败、LLM 失败、空结果、NaN 结果未验证 |
| 多轮对话 | 1 | +2 | history 传入、实体补全未验证 |

### 4.2 按严重程度

**P1 — 功能性缺口（影响正确性）**
- AC-13：groupby_agg 无法按聚合结果排序（schema 无 sort 参数）
- AC-40：问题改写失败无降级回退（P1-3）
- AC-27：多日期字段精筛在中性数据集未验证

**P2 — 覆盖性缺口（影响信心）**
- AC-02~AC-05：基础聚合函数仅验证 sum
- AC-07~AC-08：多字段分组仅验证单字段
- AC-30~AC-33：缺失值边界场景未验证
- AC-35~AC-37：字段画像细节未验证

**P3 — 补充性缺口（完善度）**
- AC-48~AC-49：多轮对话仅验证 display，未验证 history 传入

---

## 5. 建议执行顺序

### 5.1 第一批：纯执行验证（无 LLM 依赖，可立即执行）

```
AC-01 ~ AC-05  （基础聚合）
AC-06 ~ AC-09  （多字段分组）
AC-10 ~ AC-13  （排序）
AC-14 ~ AC-16  （Top N）
AC-17 ~ AC-21  （多条件筛选）
AC-22 ~ AC-25  （日期分组）
AC-29 ~ AC-33  （缺失值）
```

**理由**：直接构造 ValidatedPlan + 调用 execute_plan，不依赖 LLM，执行快、确定性高。共 29 个场景。

### 5.2 第二批：Agent 链路验证（Mock LLM）

```
AC-26 ~ AC-28  （年份检查，需走 agent 链路）
AC-34 ~ AC-38  （字段画像）
AC-39 ~ AC-46  （追问异常）
AC-47 ~ AC-49  （多轮对话）
```

**理由**：需 Mock get_llm 和 rewrite_question，走完整 ask_data_agent 链路。共 20 个场景。

### 5.3 第三批：真实 API 验证（网络恢复后）

```
LLM 真实调用 → 验证 DeepSeek API 返回的 JSON 能通过校验链路
```

**理由**：当前沙箱阻断 api.deepseek.com:443，无法执行。网络恢复后补充。

---

## 6. 自动化 / 手动分类

| 分类 | 场景 | 说明 |
|---|---|---|
| 全自动 pytest | AC-01 ~ AC-49（除 AC-13 外） | 可在 CI 中自动执行 |
| 文档记录型 | AC-10 | 记录当前排序行为，断言按 group_by 列排序 |
| 缺口标记型 | AC-13 | 标记 schema 缺 sort 参数，测试验证 additionalProperties 拒绝 |
| 手动验证 | 真实 API 场景 | 网络恢复后手动执行 |

---

## 7. 配套文件

| 文件 | 说明 |
|---|---|
| `docs/acceptance_test_plan.md` | 本文档 |
| `tests/test_acceptance_skeleton.py` | pytest 测试函数骨架（仅框架，不填充实现） |

骨架文件结构：
- 共享 fixture `df_acceptance`（上述 20 行数据集）
- 辅助函数 `_make_plan()` / `_make_mock_llm()` / `_run_agent()`
- 49 个测试函数，按 `Test基础聚合` / `Test多字段分组` / ... / `Test多轮对话` 分组
- 每个函数含 docstring 描述场景、assert 占位（`# TODO: 填充断言`）