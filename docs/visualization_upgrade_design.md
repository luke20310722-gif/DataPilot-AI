# DataPilot 可视化升级最终设计方案（v3）

> 版本：v3.2（任务 15-VIS-I3 修订版）
> 基线：v2（任务 15-VIS-B 初版方案）
> 日期：2026-11-20
> 约束：本文件为只读设计产出，不包含代码变更
> 修订历史：v3（15-VIS-C）→ v3.1（15-VIS-I2）→ v3.2（15-VIS-I3，本轮）

---

## 目录

1. [KPI 字段分类及选择规则](#1-kpi-字段分类及选择规则)
2. [六种算子展示规范](#2-六种算子展示规范)
3. [模块职责划分](#3-模块职责划分)
4. [修订后的六阶段实施方案](#4-修订后的六阶段实施方案)
5. [完整测试清单和验收标准](#5-完整测试清单和验收标准)
6. [最终文件修改清单](#6-最终文件修改清单)
7. [回归风险及规避措施](#7-回归风险及规避措施)
8. [与 v2 方案的差异表](#8-与-v2-方案的差异表)

---

## 1. KPI 字段分类及选择规则

### 1.1 问题背景

v2 方案仅依据"数值类型 + 唯一值比例"选择 KPI 字段，会对年龄、利润率、编号等不应求和的字段错误地展示 `sum`，产生无业务意义的 KPI（如"年龄总计 485,230"）。v3 引入字段语义分类，按字段实际语义选择合适的统计方式。

### 1.2 五类字段语义定义

| 类型 | 标识符 | 判定特征 | 合适的统计方式 | 不合适的统计方式 |
|------|--------|----------|---------------|-----------------|
| **指标型** `metric` | 可求和的业务量度 | 数值类型；非负或业务允许负值（如利润）；列名匹配 `sum/total/amount/revenue/sales/profit/cost/price/qty/quantity/count/volume` 等 | `sum`, `mean`, `min`, `max` | — |
| **比例型** `ratio` | 百分比/比率 | 数值类型；值域 ∈ [0, 1] 或 [0, 100]；列名匹配 `rate/ratio/percent/proportion/margin/pct/fraction` 等 | `mean`, `median`, `min`, `max` | `sum`（求和无业务意义） |
| **标识型** `identifier` | ID/编号 | 整数类型；唯一值比例 > 50%；列名匹配 `id/code/no/number/seq/index/uid/key` 等 | `count`, `nunique` | `sum`, `mean`（对编号求和/求均值无意义） |
| **日期时间型** `datetime` | 日期/时间戳 | `datetime64` dtype；或可被 `pd.to_datetime` 解析的字符串/整数列 | `min`（最早）, `max`（最晚）, 范围跨度 | `sum`, `mean` |
| **无法判断型** `unknown` | 语义不明确 | 数值类型但不匹配上述任何模式 | `mean`, `median`, `std` | `sum`（保守起见不求和） |

### 1.3 关键词匹配方式

**英文关键词**：采用下划线分词后完整 token 匹配，禁止不受约束的子字符串匹配。

```python
def _match_tokens(col_name: str, keywords: tuple) -> bool:
    """将列名按下划线分词，检查是否有任一 token 完整匹配关键词。"""
    col_lower = str(col_name).lower()
    tokens = set(col_lower.split("_"))
    return any(kw in tokens for kw in keywords)
```

**中文关键词**：采用子字符串匹配（中文不分词，下划线分词不适用）。

```python
def _match_chinese(col_name: str, keywords: tuple) -> bool:
    col_lower = str(col_name).lower()
    return any(kw in col_lower for kw in keywords)
```

**组合匹配**：

```python
def _match_field_name(col_name: str, keywords: tuple) -> bool:
    return _match_tokens(col_name, keywords) or _match_chinese(col_name, keywords)
```

**关键词定义**：

| 类别 | 英文关键词（token 匹配） | 中文关键词（子串匹配） |
|------|------------------------|----------------------|
| metric | sum, total, amount, revenue, sales, profit, cost, price, qty, quantity, count, volume | 金额, 数量, 总计, 总额 |
| ratio | rate, ratio, percent, proportion, margin, pct, fraction | 率 |
| identifier | id, code, number, seq, index, uid, key | 编号 |
| identifier 后缀 | _no, _no. | — |

**匹配示例（P1 核心验证）**：

| 字段名 | 分词 tokens | "count" 匹配？ | "rate" 匹配？ | 说明 |
|--------|------------|--------------|--------------|------|
| Order_Count | {order, count} | ✅ | ❌ | "count" 是完整 token |
| Account_Balance | {account, balance} | ❌ | ❌ | "count" 不是 token，不误判 |
| Discount_Rate | {discount, rate} | ❌ | ✅ | "rate" 是完整 token |
| no_show_rate | {no, show, rate} | ❌ | ✅ | "rate" 是完整 token；"no" 在首部，后缀 _no 不匹配 |
| Completion_Percent | {completion, percent} | ❌ | ✅ | "percent" 是完整 token |

### 1.4 KPI 分类算法：classify_field_for_kpi()

**优先级**（metric 提前到 identifier 之前，防止整数型指标误判为标识符）：

```python
def classify_field_for_kpi(series, col_name):
    """返回: metric / ratio / identifier / datetime / unknown / excluded"""
    # 1. 排除：全缺失、布尔列、敏感字段
    if series.dropna().empty:
        return "excluded"
    if is_bool_dtype(series):
        return "excluded"
    if _is_sensitive(col_name):
        return "excluded"

    # 2. 日期时间型
    if is_datetime64_any_dtype(series):
        return "datetime"
    if series.dtype == object:
        parsed = pd.to_datetime(series, errors="coerce")
        if len(series) > 0 and parsed.notna().sum() / len(series) > 0.8:
            return "datetime"

    # 3. 非数值列 → KPI 不处理
    if not is_numeric_dtype(series):
        return "excluded"

    clean = series.dropna()
    clean = clean[np.isfinite(clean)]
    if clean.empty:
        return "excluded"

    nunique_ratio = clean.nunique() / len(clean) if len(clean) > 0 else 0
    min_val, max_val = clean.min(), clean.max()

    # 4. 指标型（提前于 identifier，防止 Quantity/Revenue 误判）
    if _match_field_name(col_name, _METRIC_KEYWORDS):
        return "metric"

    # 5. 比例型
    if min_val >= 0 and max_val <= 1 and _match_field_name(col_name, _RATIO_KEYWORDS):
        return "ratio"
    if min_val >= 0 and max_val <= 100 and _match_field_name(col_name, _RATIO_KEYWORDS):
        return "ratio"

    # 6. 标识型
    _ID_NO_SUFFIXES = ("_no", "_no.")
    if nunique_ratio > 0.5 and (
        _match_tokens(col_name, _IDENTIFIER_KEYWORDS)
        or any(str(col_name).lower().endswith(s) for s in _ID_NO_SUFFIXES)
    ):
        return "identifier"
    if nunique_ratio > 0.9 and pd.api.types.is_integer_dtype(series):
        return "identifier"

    # 7. 无法判断型
    return "unknown"
```

**字段名仅作语义线索，不能在缺乏数值依据时武断判断**。例如 "Discount_Rate" 必须同时满足值域 ∈ [0,1] 且 token 匹配 "rate" 才判定为 ratio；若列名含 "rate" 但值域为 [-100, 500]，则不满足比例型条件，降级为 unknown。

**优先级冲突处理（P1 核心验证）**：

| 字段名 | 数值特征 | 命中关键词 | 分类 | 说明 |
|--------|---------|-----------|------|------|
| Quantity | 整数，唯一值 >0.9 | metric(quantity) | **metric** | 量度关键词优先于 identifier 规则 6b |
| Revenue | 浮点，唯一值 >0.9 | metric(revenue) | **metric** | 量度关键词匹配 |
| Order_Count | 整数，唯一值 >0.9 | metric(count) | **metric** | "count" 是完整 token |
| Account_Balance | 浮点 | 无匹配 | **unknown** | "count" 不是 token，不误判 |
| Order_ID | 整数，唯一值 >0.9 | identifier(id) | **identifier** | 无 metric 关键词匹配 |
| Employee_ID | 整数，唯一值 >0.9 | identifier(id) | **identifier** | 同上 |
| Discount_Rate | 浮点 [0,1] | ratio(rate) | **ratio** | "rate" 是完整 token |
| no_show_rate | 浮点 [0,1] | ratio(rate) | **ratio** | "no" 在首部，后缀 _no 不匹配 |
| Completion_Percent | 浮点 [0,100] | ratio(percent) | **ratio** | "percent" 是完整 token |
| Sales_Amount | 浮点大值 | metric(amount) | **metric** | 量度关键词匹配 |

### 1.5 字段分布分类算法：classify_field_for_distribution()

```python
def classify_field_for_distribution(series, col_name):
    """返回: numeric / categorical / datetime / excluded"""
    # 1. 排除：全缺失、敏感字段
    if series.dropna().empty:
        return "excluded"
    if _is_sensitive(col_name):
        return "excluded"

    # 2. 日期时间型
    if is_datetime64_any_dtype(series):
        return "datetime"
    if series.dtype == object:
        parsed = pd.to_datetime(series, errors="coerce")
        if len(series) > 0 and parsed.notna().sum() / len(series) > 0.8:
            return "datetime"

    # 3. 数值列（非布尔）
    if is_numeric_dtype(series) and not is_bool_dtype(series):
        return "numeric"

    # 4. 分类列（object/category/bool）
    return "categorical"
```

**与 KPI 分类的关键差异**：

| 场景 | KPI 分类 | 分布分类 | 原因 |
|------|---------|---------|------|
| "Category"（字符串） | excluded | **categorical** | KPI 不处理分类列，分布需展示 |
| "Is_Active"（布尔） | excluded | **categorical** | 布尔列作为分类分布展示 |
| "Order_ID"（高唯一值整数） | identifier | **numeric** | 分布展示数值分布 |
| "Sales"（浮点指标） | metric | **numeric** | 两者均处理 |

**两套分类独立运作，不得合并为一个分类函数。**

### 1.6 KPI 选择规则

从分类后的字段中按以下优先级选择 KPI（最多 4 个卡片）：

1. **指标型字段**：展示 `sum` 和 `mean`，每个字段占 1 个卡片。优先选择列名匹配度高的字段。
2. **比例型字段**：展示 `mean`（加权平均或简单平均），每个字段占 1 个卡片。
3. **标识型字段**：展示 `count`（非空数）和 `nunique`（唯一值数），合并为 1 个卡片。
4. **日期时间型字段**：展示最早值和最晚值，合并为 1 个卡片。
5. **无法判断型字段**：展示 `mean` 和 `median`，每个字段占 1 个卡片。
6. **通用 KPI**（始终展示）：记录数（行数）。

**卡片上限**：4 个。如果指标型字段超过 3 个，只取前 3 个（按列名匹配度排序），第 4 个卡片固定为"记录数"。

**格式化规则**：
- 指标型：根据数值范围自动选择 `$` 前缀或无前缀，千分位分隔
- 比例型：百分比格式 `{value:.1%}` 或 `{value:.1f}%`
- 标识型：整数格式 `{value:,}`
- 日期时间型：`YYYY-MM-DD` 格式
- 无法判断型：保留 2 位小数

### 1.5 与 v2 的关键差异

| 维度 | v2 | v3 |
|------|----|----|
| 分类依据 | 数值类型 + 唯一值比例 | 五类语义分类（指标/比例/标识/日期/未知） |
| 求和适用性 | 所有数值列均求和 | 仅指标型求和；比例型/标识型/日期型/未知型不求和 |
| 硬编码 | 排除 `postal/zip/code/id` 关键词 | 通过语义分类自动识别，不硬编码字段名 |
| 敏感字段 | 复用 `_is_sensitive()` | 复用 `_is_sensitive()`（不变） |
| 降级策略 | 无 Sales/Profit 时降级为通用统计 | 无指标型字段时用比例型/标识型/日期型/未知型填充 |

---

## 2. 六种算子展示规范

### 2.1 算子展示总表

| 算子 | 返回类型 | 图表类型 | 展示位置 | 图表函数 | 备注 |
|------|---------|---------|---------|---------|------|
| `aggregate` | 标量（number） | 无 Figure | `app.py` 用 `st.metric` | — | 标量结果无需 Figure |
| `groupby_agg` | DataFrame | 柱状图 | `st.pyplot(figure)` | `_fig_groupby_agg()` | **新增** |
| `date_groupby_agg` | DataFrame | 折线图 | `st.pyplot(figure)` | `_fig_date_groupby_agg()` | 从 agent.py 提取，修复 size bug |
| `groupby_nunique_topn` | DataFrame | 水平条形图 | `st.pyplot(figure)` | `_fig_groupby_nunique_topn()` | **新增** |
| `period_comparison` | DataFrame | 柱状图 + 基期线 | `st.pyplot(figure)` | `_fig_period_comparison()` | 从 agent.py 提取 |
| `anomaly_detection` | DataFrame | 异常趋势图 | `st.pyplot(figure)` | `_fig_anomaly_detection()` | 从 agent.py 提取 |

### 2.2 各算子图表详细规范

#### 2.2.1 aggregate（标量结果）

- **无 Figure**。标量结果由 `app.py` 用 `st.metric` 展示。
- 展示内容：聚合函数名 + 列名 + 结果值。例如 `st.metric("Sales 总和", "$1,234,567.89")`。
- 格式化：复用 KPI 格式化规则（§1.4）。

#### 2.2.2 groupby_agg（分组聚合）

- **图表类型**：柱状图（垂直）。
- X 轴：分组列（`group_by`），如有多个分组列则用 `-` 连接。
- Y 轴：聚合结果列（`get_agg_result_name()` 返回值）。
- 分组数 > 15 时：取 top 15，并在图表右上角标注"还有 N 个分组未展示"。
- 分组标签过长（> 20 字符）时：X 轴标签旋转 45°。
- size 聚合时：Y 轴标签为"记录数"。
- **sort 参数影响**：whitelist.py `_groupby_agg`（行101-108）支持 `params["sort"]`，按 `sort["by"]` + `sort["order"]` 排序结果 DataFrame。图表应尊重结果 DataFrame 的既有排序，不二次排序。若用户指定按聚合结果降序，柱状图从左到右降序展示；若按分组列排序，柱状图按分组顺序展示；若无 sort 参数，按 groupby 自然顺序展示。
- 空结果/全 NaN 时：返回 `None`，由 `app.py` 展示文字提示。

#### 2.2.3 date_groupby_agg（日期分组聚合）

- **图表类型**：折线图（带标记点）。
- X 轴：日期粒度列（`granularity`）。
- Y 轴：聚合结果列。
- **修复 size bug**：当 `params["column"]` 为空（size 聚合）时，使用 `get_agg_result_name("size", "", group_by)` 返回的"记录数"作为 Y 轴列名，而非直接使用 `params["column"]`。
- **不支持多分组**：whitelist.py `_date_groupby_agg`（行113-148）仅有 `date_column` + `granularity` 参数，无 `group_by`。单序列折线图，无需分组截断。

#### 2.2.4 groupby_nunique_topn（分组唯一值计数 TopN）

- **图表类型**：水平条形图（`barh`）。
- Y 轴：分组列。
- X 轴：唯一值计数（列名为 `{count_col}_nunique`，由 whitelist.py 行164 `count_col_name = f"{count_col}_nunique"` 决定）。
- 按计数降序排列。
- TopN > 20 时：取 top 20，标注"仅展示前 20 个分组"。

#### 2.2.5 period_comparison（同比/环比分析）

- **图表类型**：柱状图 + 基期折线。
- 从 agent.py 提取，逻辑不变。
- 无分组时：柱状图为当前值，折线为基期值，标注变化率百分比。
- 有分组时：取 top 5 分组，折线展示当前值和基期值。

#### 2.2.6 anomaly_detection（异常检测）

- **图表类型**：异常趋势图。
- 从 agent.py 提取，逻辑不变。
- 包含正常值时：灰色折线 + 红色突增标记 + 蓝色突降标记。
- 仅异常值时：红色三角突增 + 蓝色倒三角突降 + 变化率标注。

---

## 3. 模块职责划分

### 3.1 职责矩阵

| 职责 | `src/visualization.py` | `src/dashboard.py` | `app.py` | `src/agent.py` |
|------|:----------------------:|:------------------:|:--------:|:--------------:|
| 六种算子结果图表生成 | **主** | — | 调用 | 调用 |
| 首页动态 KPI | — | **主** | 调用 | — |
| 首页字段分布 | — | **主** | 调用 | — |
| 首页数据预览 | — | **主** | 调用 | — |
| 标量结果展示 | — | — | **主**（`st.metric`） | — |
| 数据表格展示 | — | — | **主**（`st.dataframe`） | — |
| 数据质量报告 | — | — | **主**（保留现有） | — |
| 调用 visualization 生成 Figure | — | — | — | **主** |

### 3.2 各模块接口定义

#### `src/visualization.py`

```python
"""分析结果图表生成模块。

只负责将 DataFrame 分析结果转换为 matplotlib Figure。
不负责首页 KPI、字段分布、数据预览。
不依赖 Streamlit。
"""

from typing import Optional
import pandas as pd
from matplotlib.figure import Figure


def create_figure(operation: str, result_data, params: dict) -> Optional[Figure]:
    """统一入口：根据算子类型生成对应图表。

    Args:
        operation: 算子类型（aggregate/groupby_agg/date_groupby_agg/
                   groupby_nunique_topn/period_comparison/anomaly_detection）
        result_data: 算子返回的数据（DataFrame 或标量）
        params: 算子参数

    Returns:
        matplotlib Figure 对象，无法生成时返回 None
    """
    ...


# 各算子独立函数
def _fig_groupby_agg(result_data: pd.DataFrame, params: dict) -> Optional[Figure]: ...
def _fig_date_groupby_agg(result_data: pd.DataFrame, params: dict) -> Optional[Figure]: ...
def _fig_groupby_nunique_topn(result_data: pd.DataFrame, params: dict) -> Optional[Figure]: ...
def _fig_period_comparison(result_data: pd.DataFrame, params: dict) -> Optional[Figure]: ...
def _fig_anomaly_detection(result_data: pd.DataFrame, params: dict) -> Optional[Figure]: ...
```

**约束**：
- `aggregate` 在 `create_figure` 中直接返回 `None`（标量结果无需 Figure）
- 所有函数捕获异常后返回 `None`，不抛出
- 成功路径返回的 Figure 由调用方负责展示和生命周期管理

#### `src/dashboard.py`

```python
"""首页仪表盘模块。

负责首页数据概览：动态 KPI、字段分布、数据预览。
不负责分析结果图表（由 visualization.py 负责）。
不反向依赖 agent.py 或 visualization.py。
依赖 field_profile._is_sensitive() 复用敏感字段判定。
"""

from dataclasses import dataclass
from typing import Optional
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure

from src.field_profile import _is_sensitive  # 复用敏感字段判定


# ---------- 数据结构 ----------

@dataclass
class KPI:
    label: str
    value: str
    delta: Optional[str] = None


# ---------- 分类函数（纯函数，无副作用） ----------

def classify_field_for_kpi(series: pd.Series, col_name: str) -> str:
    """KPI 字段语义分类。

    Args:
        series: DataFrame 列
        col_name: 列名

    Returns:
        "metric" / "ratio" / "identifier" / "datetime" / "unknown" / "excluded"

    Raises:
        永不抛出异常，所有边界情况返回 "excluded"
    """
    ...


def classify_field_for_distribution(series: pd.Series, col_name: str) -> str:
    """字段分布分类。

    Args:
        series: DataFrame 列
        col_name: 列名

    Returns:
        "numeric" / "categorical" / "datetime" / "excluded"

    Raises:
        永不抛出异常，所有边界情况返回 "excluded"
    """
    ...


# ---------- KPI 生成（纯数据，不调用 Streamlit） ----------

def generate_dynamic_kpis(df: pd.DataFrame, max_kpis: int = 4) -> list[KPI]:
    """根据字段语义分类生成动态 KPI 列表。

    Args:
        df: 输入 DataFrame
        max_kpis: 最大 KPI 卡片数（默认 4）

    Returns:
        KPI dataclass 列表，每项含 label + value + Optional[delta]
        空 DataFrame 返回 [KPI("记录数", "0")]
        全敏感列返回 [KPI("记录数", str(len(df)))]

    Raises:
        永不抛出异常，异常时返回 [KPI("记录数", str(len(df)))]
    """
    ...


# ---------- Streamlit 渲染函数 ----------

def render_dynamic_kpis(df: pd.DataFrame) -> None:
    """渲染动态 KPI 卡片到 Streamlit。

    Args:
        df: 输入 DataFrame

    Returns:
        None（直接调用 st.metric 渲染）

    内部调用 generate_dynamic_kpis() 获取数据，再用 st.columns + st.metric 展示。
    """
    ...


def render_field_distribution(df: pd.DataFrame, max_fields: int = 5) -> None:
    """渲染字段分布区域。

    Args:
        df: 输入 DataFrame
        max_fields: selectbox 默认展示前 N 个非敏感字段

    Returns:
        None（直接调用 Streamlit 渲染）

    行为:
        - 使用 classify_field_for_distribution() 分类
        - numeric + 非 identifier: 直方图
        - numeric + identifier（KPI 分类）: 展示唯一值数量等统计信息，不画直方图
        - categorical: Top 15 条形图
        - datetime: 日期范围分布图
        - excluded: 不出现在 selectbox 中
        - 敏感字段不出现在 selectbox 中
    """
    ...


def render_data_preview(df: pd.DataFrame, view_mode: str) -> None:
    """渲染数据预览。

    Args:
        df: 输入 DataFrame（不修改原始 DataFrame）
        view_mode: "表格视图" 或 "图表视图"

    Returns:
        None（直接调用 Streamlit 渲染）

    行为:
        - 表格视图: st.dataframe(df.head(10))，展示前 10 行
        - 图表视图:
            - 获取所有数值列（非布尔、非全缺失）
            - 无数值列: st.info("当前数据无数值列，请切换至表格视图。")
            - 有数值列: st.selectbox 选择单一字段 + st.line_chart(df[field].head(50))
            - 横轴为记录顺序（行索引），不是日期
            - 纵轴为字段值
            - 标题明确为"数据预览"，不得称为时间趋势分析
    """
    ...
```

**约束**：
- `classify_field_for_kpi` 和 `classify_field_for_distribution` 是纯函数，不调用 Streamlit
- `generate_dynamic_kpis` 是纯数据函数，不调用 Streamlit，返回 `list[KPI]`
- `render_dynamic_kpis` / `render_field_distribution` / `render_data_preview` 是 Streamlit 渲染函数
- `render_data_preview` 不修改原始 DataFrame（不调用 df.copy() 也不原地修改）
- dashboard.py 不反向依赖 agent.py 或 visualization.py
- 所有函数捕获异常后安全降级，不抛出

#### `app.py`（修改部分）

- 新增导入：`from src.dashboard import render_dynamic_kpis, render_field_distribution, render_data_preview`
- 移除硬编码 KPI 逻辑（256-294 行），改为调用 `render_dynamic_kpis(df)`
- 移除数据预览逻辑（298-306 行），改为调用 `render_data_preview(df, view_mode)`
- 新增字段分布区域（在数据预览之后、数据质量报告之前），调用 `render_field_distribution(df)`
- `aggregate` 标量结果用 `st.metric` 展示，不调用 `create_figure`
- 数据质量报告保留现有 `st.expander` 实现（app.py:323，无需修改）

#### `src/agent.py`（修改部分）

- 移除内嵌图表代码（877-1125 行，约 270 行）
- 改为调用 `visualization.create_figure(operation, result_data, params)`
- 保留 `figure` 变量传入 response

---

## 4. 修订后的六阶段实施方案

### 阶段一：现有图表测试基线建立与缺陷标记

**目标**：为现有三种图表（date_groupby_agg、anomaly_detection、period_comparison）建立测试基线，标记已知缺陷。

**测试分类**：

| 类别 | 说明 | 预期结果 | 标记方式 |
|------|------|---------|---------|
| **基线测试** | 验证现有图表正确行为 | 全部通过 | 无特殊标记 |
| **缺陷测试** | 复现已知 Bug | 预期失败 | `@pytest.mark.xfail(reason="...")` |
| **回归测试** | Bug 修复后验证 | 阶段三通过 | 阶段一不编写 |

**已知缺陷清单**：

| 缺陷 ID | 描述 | 位置 | 缺陷测试 |
|---------|------|------|---------|
| DEF-01 | `date_groupby_agg` + `size` 聚合时 `params["column"]` 为空，导致 `value_col in result_data.columns` 为 False，图表被跳过 | `agent.py:885-886` | `test_date_groupby_size_figure_xfail` |

**阶段一验收标准**：
- 基线测试：100% 通过
- 缺陷测试：100% 预期失败（xfail 验证通过）
- 如果有缺陷测试意外通过（xfail 失败），说明 Bug 已被修复，需将标记改为回归测试

**交付物**：
- `tests/test_visualization.py`：基线测试 + 缺陷测试（xfail 标记）

---

### 阶段二：提取独立可视化模块

**目标**：将 agent.py 中约 270 行图表代码提取到 `src/visualization.py`，保持行为不变。

**步骤**：
1. 创建 `src/visualization.py`
2. 将 `_fig_date_groupby_agg`、`_fig_anomaly_detection`、`_fig_period_comparison` 从 agent.py 提取
3. 实现 `create_figure()` 统一入口
4. agent.py 改为调用 `create_figure()`
5. 运行阶段一基线测试，确认全部通过（行为不变）

**验收标准**：
- 阶段一基线测试：100% 通过
- 阶段一缺陷测试：100% 预期失败（行为不变）
- agent.py 减少约 270 行
- 无新增 import 错误

**交付物**：
- `src/visualization.py`（新建）
- `src/agent.py`（修改：移除内嵌图表，改为调用）

---

### 阶段三：补齐缺失图表并修复缺陷

**目标**：为 `groupby_agg` 和 `groupby_nunique_topn` 新增图表，修复 DEF-01。

**步骤**：
1. 实现 `_fig_groupby_agg()`：柱状图
2. 实现 `_fig_groupby_nunique_topn()`：水平条形图
3. 修复 `_fig_date_groupby_agg()` 的 size 聚合 bug：使用 `get_agg_result_name()` 获取正确的 Y 轴列名
4. 将阶段一的缺陷测试从 xfail 改为正常测试（回归测试）
5. 新增图表的测试

**验收标准**：
- 阶段一基线测试：100% 通过
- 原 DEF-01 缺陷测试：转为回归测试后 100% 通过
- 新增图表测试：100% 通过
- `groupby_agg` 结果现在附带 Figure
- `groupby_nunique_topn` 结果现在附带 Figure
- `date_groupby_agg` + size 聚合现在正确生成图表

**交付物**：
- `src/visualization.py`（修改：新增两个函数 + 修复 size bug）
- `tests/test_visualization.py`（修改：移除 xfail + 新增测试）

---

### 阶段四：首页动态仪表盘升级

**目标**：替换硬编码 KPI，实现动态 KPI + 字段分布 + 数据预览优化。

**步骤**：
1. 创建 `src/dashboard.py`
2. 实现关键词匹配函数 `_match_tokens()` / `_match_chinese()` / `_match_field_name()`（§1.3）
3. 实现 `classify_field_for_kpi()`（§1.4）和 `classify_field_for_distribution()`（§1.5）
4. 实现 `generate_dynamic_kpis()`：纯数据函数，返回 `list[KPI]`
5. 实现 `render_dynamic_kpis()`：调用 `generate_dynamic_kpis()` + `st.columns` + `st.metric`
6. 实现 `render_field_distribution()`：
   - 使用 `classify_field_for_distribution()` 分类
   - numeric + 非 identifier：直方图
   - numeric + identifier（KPI 分类为 identifier）：展示唯一值数量等统计信息，不画直方图
   - categorical：Top 15 条形图
   - datetime：日期范围分布图
   - 默认前 5 个非敏感字段，selectbox 切换
7. 实现 `render_data_preview()`：
   - 表格视图：`st.dataframe(df.head(10))`
   - 图表视图：selectbox 选择单一数值字段 + `st.line_chart(df[field].head(50))`
   - 横轴为记录顺序，不是日期；标题为"数据预览"
   - 不修改原始 DataFrame
8. 修改 `app.py`：
   - 新增导入 `from src.dashboard import render_dynamic_kpis, render_field_distribution, render_data_preview`
   - 移除硬编码 KPI（256-294 行），改为 `render_dynamic_kpis(df)`
   - 移除数据预览（298-306 行），改为 `render_data_preview(df, view_mode)`
   - 新增字段分布区域（数据预览之后、数据质量报告之前）
9. 编写 `tests/test_dashboard.py`（单元测试）
10. 重写 `tests/test_kpi_runtime.py`（断言更新）
11. 编写 `tests/test_dashboard_integration.py`（首页集成测试）

**首页最终布局**：

| 顺序 | 区域 | 渲染来源 | 图表数 | 交互 |
|------|------|---------|--------|------|
| 1 | 标题 + 文件信息 | app.py:248-254（保留） | 0 | 无 |
| 2 | 文件上传 + 视图模式选择 | app.py:32-167（保留） | 0 | selectbox |
| 3 | KPI 卡片（动态，≤4） | `render_dynamic_kpis(df)` | 0 | 无 |
| 4 | 数据预览 | `render_data_preview(df, view_mode)` | 0-1 | 表格/图表切换 + 字段 selectbox |
| 5 | 字段分布（可折叠） | `render_field_distribution(df)` | 1 | selectbox 切换字段 |
| 6 | 数据质量报告（可折叠） | app.py:323-348（保留现有 expander） | 0 | expander |
| 7 | 对话区 | app.py:351-474（保留） | 0 | chat |

- **首页图表总数 ≤ 2**（数据预览图 0-1 + 字段分布图 1）
- 数据预览图表与字段分布图职责正交：预览图展示行顺序趋势（前 50 行），分布图展示统计分布（全量数据）

**验收标准**：
- `tests/test_dashboard.py`：100% 通过
- `tests/test_kpi_runtime.py`：100% 通过（重写后）
- `tests/test_dashboard_integration.py`：100% 通过
- 首页不再硬编码 "Sales" / "Profit" 字段名
- 上传不含 Sales/Profit 的数据集时，KPI 卡片仍能展示有意义的统计值
- 上传含 ID/编号列的数据集时，不对 ID 列求和
- 上传含比例列的数据集时，对比例列展示均值而非求和
- 字段分布默认展示 5 个字段，可通过 selectbox 切换
- 数值型标识符不画直方图，展示唯一值数量等统计信息
- 敏感字段不出现在字段分布 selectbox 中
- 数据预览图表模式选择单一字段，不将多列绘制在同一坐标轴
- 首页图表总数 ≤ 2
- app.py 实际调用 dashboard.py（集成测试验证）
- 多对话切换时 KPI 正确隔离

**交付物**：
- `src/dashboard.py`（新建）
- `app.py`（修改：KPI + 数据预览 + 字段分布）
- `tests/test_dashboard.py`（新建）
- `tests/test_kpi_runtime.py`（重写）
- `tests/test_dashboard_integration.py`（新建）

---

### 阶段五：分析结果展示优化

**目标**：优化分析结果的展示布局，表格与图表并排展示。

**步骤**：
1. 修改 `app.py` 结果展示区域（423-460 行）：
   - DataFrame 结果：`st.dataframe(result)` + `st.pyplot(figure)` 并排展示（`st.columns([2, 3])`）
   - 标量结果（aggregate）：用 `st.metric` 展示，不生成 Figure
   - Figure 结果：`st.pyplot(figure)` 全宽展示
2. 保留解释展示（`render_explanation`）和知识参考展开

**验收标准**：
- 现有测试全部通过
- DataFrame + Figure 并排展示
- 标量结果用 `st.metric` 展示
- 无 Figure 时不展示空白区域

**交付物**：
- `app.py`（修改：结果展示布局）

---

### 阶段六：全量回归与真实运行验收

**目标**：全量测试 + 真实数据集运行验收。

**步骤**：
1. 运行全量测试套件（`pytest tests/ -v`）
2. 确认测试结果：835+ passed + 6 skipped（API Key 相关）
3. 真实运行验收：
   - 启动 Streamlit 应用
   - 上传 Superstore 数据集，验证 KPI + 字段分布 + 分析结果图表
   - 上传不含 Sales/Profit 的数据集，验证动态 KPI
   - 执行六种算子，验证图表展示
4. 检查 warnings 数量无显著增加

**验收标准**：
- 全量测试：835+ passed + 6 skipped，0 failed
- 新增测试全部通过
- warnings 数量 ≤ 1016 + 新增测试产生的预期 warnings
- 真实运行无异常
- 六种算子图表正确展示

**交付物**：
- 全量测试报告
- 真实运行验收记录

---

## 5. 完整测试清单和验收标准

### 5.1 测试文件规划

| 文件 | 阶段 | 测试类别 | 准确测试数 |
|------|------|---------|-----------|
| `tests/test_visualization.py` | 一→三 | 基线15 + 缺陷1 + 回归1 + 新增图表15 + 异常处理5 + 统一入口5 | 40 |
| `tests/test_dashboard.py` | 四 | KPI 分类17 + 分布分类6 + KPI 生成8 + 字段分布4 + 日期分布6 + 数据预览3 | 44 |
| `tests/test_visualization_edge.py` | 三 | 10 类边界场景 × 3 算子 | 30 |
| `tests/test_kpi_runtime.py` | 四 | 重写（AppTest.from_string 调用 dashboard） | 6 |
| `tests/test_dashboard_integration.py` | 四 | AppTest.from_file("app.py") 首页集成 | 8 |
| **合计** | | | **128** |

### 5.2 `tests/test_visualization.py` 详细清单（40 个）

#### 基线测试（阶段一，预期通过，15 个）

| # | 测试名 | 覆盖算子 | 验证内容 |
|---|--------|---------|---------|
| 1 | `test_date_groupby_agg_line_chart` | date_groupby_agg | 折线图正确生成，类型为 Figure |
| 2 | `test_date_groupby_agg_title_and_labels` | date_groupby_agg | 标题为"按{granularity}趋势图"，X/Y 轴标签正确 |
| 3 | `test_date_groupby_agg_markers` | date_groupby_agg | 折线带 marker="o" 标记点 |
| 4 | `test_anomaly_detection_with_normal` | anomaly_detection | 含正常值：灰色折线 + 红色突增 + 蓝色突降 |
| 5 | `test_anomaly_detection_only_anomaly` | anomaly_detection | 仅异常值：红色三角突增 + 蓝色倒三角突降 |
| 6 | `test_anomaly_detection_multi_group` | anomaly_detection | 多分组时 top 5 + 隐藏标注 |
| 7 | `test_anomaly_detection_annotations` | anomaly_detection | 变化率百分比标注正确 |
| 8 | `test_anomaly_detection_hidden_count` | anomaly_detection | 隐藏分组数标注文本正确 |
| 9 | `test_period_comparison_no_group` | period_comparison | 无分组：柱状图 + 基期线 + 变化率 |
| 10 | `test_period_comparison_with_group` | period_comparison | 有分组：top 5 折线 |
| 11 | `test_period_comparison_change_rate` | period_comparison | 变化率标注颜色（正红负绿） |
| 12 | `test_period_comparison_base_line` | period_comparison | 基期值折线正确展示 |
| 13 | `test_create_figure_aggregate_returns_none` | aggregate | 标量结果返回 None |
| 14 | `test_create_figure_empty_df_returns_none` | 所有 | **统一入口测试**：`create_figure()` 对空 DataFrame 的分派逻辑，验证无论 operation 为何值，空 DataFrame 都返回 None（测试统一入口的分派行为，非具体函数内部处理） |
| 15 | `test_create_figure_unknown_operation` | — | 未知算子返回 None |

#### 缺陷测试（阶段一，预期 xfail，1 个）

| # | 测试名 | 缺陷 ID | 验证内容 |
|---|--------|---------|---------|
| 16 | `test_date_groupby_size_figure_xfail` | DEF-01 | size 聚合时图表应生成但当前跳过 |

#### 回归测试（阶段三，预期通过，1 个）

| # | 测试名 | 原缺陷 ID | 验证内容 |
|---|--------|----------|---------|
| 17 | `test_date_groupby_size_figure` | DEF-01 | size 聚合时正确生成折线图，Y 轴为"记录数" |

#### 新增图表测试（阶段三，预期通过，15 个）

| # | 测试名 | 覆盖算子 | 验证内容 |
|---|--------|---------|---------|
| 18 | `test_groupby_agg_bar_chart` | groupby_agg | 柱状图正确生成，类型为 Figure |
| 19 | `test_groupby_agg_title_and_labels` | groupby_agg | 标题和 X/Y 轴标签正确 |
| 20 | `test_groupby_agg_multi_group_label` | groupby_agg | 多分组列用 `-` 连接为 X 轴标签 |
| 21 | `test_groupby_agg_size_label` | groupby_agg | size 聚合 Y 轴为"记录数" |
| 22 | `test_groupby_agg_top15_truncation` | groupby_agg | 分组 > 15 时截断 + "还有 N 个分组未展示"标注 |
| 23 | `test_groupby_agg_long_label_rotation` | groupby_agg | 标签 > 20 字符时 X 轴旋转 45° |
| 24 | `test_groupby_agg_sorted_by_result` | groupby_agg | sort by 聚合结果降序时柱状图从左到右降序 |
| 25 | `test_groupby_agg_sorted_by_group` | groupby_agg | sort by 分组列时柱状图按分组顺序 |
| 26 | `test_groupby_agg_no_sort_default` | groupby_agg | 无 sort 参数时按 groupby 自然顺序 |
| 27 | `test_groupby_nunique_topn_barh` | groupby_nunique_topn | 水平条形图正确生成 |
| 28 | `test_groupby_nunique_topn_sorted` | groupby_nunique_topn | 按计数降序排列 |
| 29 | `test_groupby_nunique_topn_top20_truncation` | groupby_nunique_topn | TopN > 20 时截断 + 标注 |
| 30 | `test_groupby_nunique_topn_column_name` | groupby_nunique_topn | X 轴列名为 `{count_col}_nunique`（与 whitelist.py 行164 一致） |

#### 统一入口测试（阶段三，预期通过，5 个）

| # | 测试名 | 验证内容 |
|---|--------|---------|
| 31 | `test_create_figure_dispatch` | `create_figure()` 正确分派到各 `_fig_xxx()` 函数 |
| 32 | `test_create_figure_none_on_exception` | 内部函数抛异常时 `create_figure()` 返回 None 不抛出 |
| 33 | `test_create_figure_period_comparison` | period_comparison 通过统一入口正确生成 |
| 34 | `test_create_figure_anomaly_detection` | anomaly_detection 通过统一入口正确生成 |
| 35 | `test_create_figure_date_groupby_agg` | date_groupby_agg 通过统一入口正确生成 |

#### 异常处理测试（阶段三，预期通过，5 个）

| # | 测试名 | 覆盖算子 | 验证内容 |
|---|--------|---------|---------|
| 36 | `test_fig_groupby_agg_empty_result` | groupby_agg | 空结果 DataFrame 返回 None |
| 37 | `test_fig_date_groupby_agg_missing_column` | date_groupby_agg | 结果缺失 granularity 列时返回 None |
| 38 | `test_fig_period_comparison_missing_column` | period_comparison | 结果缺失 period/current_value 列时返回 None |
| 39 | `test_fig_anomaly_detection_no_anomaly` | anomaly_detection | 无异常时图表仍正确生成（灰色折线） |
| 40 | `test_fig_groupby_nunique_topn_empty_result` | groupby_nunique_topn | 空结果 DataFrame 返回 None |

#### 空 DataFrame 测试目标区分说明

| 测试 | 位置 | 测试目标 |
|------|------|---------|
| `test_create_figure_empty_df_returns_none`（#14） | test_visualization.py | 测试 **`create_figure()` 统一入口**对空 DataFrame 的分派逻辑：无论 operation 为何值，空 DataFrame 都应返回 None |
| `test_empty_df_groupby_agg`（§5.4 #1） | test_visualization_edge.py | 测试 **`_fig_groupby_agg()` 具体函数**对空 DataFrame 的内部处理：不抛出异常且返回 None |

两者测试层级不同（统一入口 vs 具体函数），不构成重复。

### 5.3 `tests/test_dashboard.py` 详细清单（38 个）

#### 5.3.1 KPI 字段分类测试 — classify_field_for_kpi()（17 个）

**正例（7 个）**：

| # | 测试名 | 输入 | 预期输出 | 核心断言 |
|---|--------|------|---------|---------|
| 1 | `test_kpi_classify_metric_sales` | "Sales", float [100,200,300] | metric | `== "metric"` |
| 2 | `test_kpi_classify_metric_profit_negative` | "Profit", float [10,-5,20] | metric | `== "metric"` |
| 3 | `test_kpi_classify_metric_quantity_int` | "Quantity", int [1,2,3,...,100] 唯一值>0.9 | metric | `== "metric"`（非 identifier） |
| 4 | `test_kpi_classify_ratio_rate_0_1` | "Discount_Rate", float [0.1,0.2,0.15] | ratio | `== "ratio"` |
| 5 | `test_kpi_classify_ratio_percent_0_100` | "Completion_Percent", float [85,90,95] | ratio | `== "ratio"` |
| 6 | `test_kpi_classify_identifier_order_id` | "Order_ID", int [1001,...,1100] 唯一值>0.5 含 "id" | identifier | `== "identifier"` |
| 7 | `test_kpi_classify_datetime_column` | "Order_Date", datetime64 | datetime | `== "datetime"` |

**反例/误判防护（6 个，P1 核心）**：

| # | 测试名 | 输入 | 预期输出 | 核心断言 | 防护目标 |
|---|--------|------|---------|---------|---------|
| 8 | `test_kpi_classify_metric_high_nunique_not_identifier` | "Revenue", float 100 个唯一值 | metric | `== "metric"` | 防止高唯一值指标误判为 identifier |
| 9 | `test_kpi_classify_metric_int_high_nunique_not_identifier` | "Order_Count", int 100 个唯一值含 "count" token | metric | `== "metric"` | 防止整数指标误判为 identifier |
| 10 | `test_kpi_classify_identifier_employee_id` | "Employee_ID", int 100 个唯一值含 "id" token | identifier | `== "identifier"` | 员工编号正确识别 |
| 11 | `test_kpi_classify_no_show_rate_not_identifier` | "no_show_rate", float [0,1] 含 "rate" token | ratio | `== "ratio"` | "no" 后缀匹配不误判 |
| 12 | `test_kpi_classify_percent_not_metric` | "Completion_Percent", float [0,100] 含 "percent" token | ratio | `== "ratio"` | 百分比不误判为 metric |
| 13 | `test_kpi_classify_amount_not_ratio` | "Sales_Amount", float 大值含 "amount" token | metric | `== "metric"` | 金额不误判为 ratio |

**边界（4 个）**：

| # | 测试名 | 输入 | 预期输出 | 核心断言 |
|---|--------|------|---------|---------|
| 14 | `test_kpi_classify_excluded_all_missing` | "Col", 全 NaN | excluded | `== "excluded"` |
| 15 | `test_kpi_classify_excluded_bool` | "Flag", bool | excluded | `== "excluded"` |
| 16 | `test_kpi_classify_excluded_sensitive` | "Customer_Phone", int | excluded | `== "excluded"`（`_is_sensitive` 匹配 "phone"） |
| 17 | `test_kpi_classify_unknown_plain_numeric` | "温度", float 无关键词 | unknown | `== "unknown"` |

#### 5.3.2 字段分布分类测试 — classify_field_for_distribution()（6 个）

| # | 测试名 | 输入 | 预期输出 | 核心断言 |
|---|--------|------|---------|---------|
| 18 | `test_dist_classify_numeric` | "Sales", float | numeric | `== "numeric"` |
| 19 | `test_dist_classify_categorical_string` | "Category", str | categorical | `== "categorical"` |
| 20 | `test_dist_classify_categorical_bool` | "Is_Active", bool | categorical | `== "categorical"` |
| 21 | `test_dist_classify_datetime` | "Date", datetime64 | datetime | `== "datetime"` |
| 22 | `test_dist_classify_excluded_sensitive` | "Customer_Name", str | excluded | `== "excluded"` |
| 23 | `test_dist_classify_excluded_all_missing` | "Col", 全 NaN | excluded | `== "excluded"` |

#### 5.3.3 KPI 生成测试 — generate_dynamic_kpis()（8 个）

| # | 测试名 | 输入 | 预期输出 | 核心断言 |
|---|--------|------|---------|---------|
| 24 | `test_kpi_superstore` | Sales + Profit + Category | KPI 列表含 sum/mean 指标 + 记录数 | `len(kpis) <= 4`，含 "记录数" |
| 25 | `test_kpi_no_metric_fields` | 仅分类列 + 标识列 | 标识 count/nunique + 记录数 | 不含 sum 类标签 |
| 26 | `test_kpi_ratio_only` | 仅比例列 | ratio mean + 记录数 | 含百分比格式值 |
| 27 | `test_kpi_datetime_field` | 含日期列 | 日期范围 + 记录数 | 含 YYYY-MM-DD 格式值 |
| 28 | `test_kpi_max_four_cards` | 5+ 指标字段 | 仅 4 卡片 | `len(kpis) == 4` |
| 29 | `test_kpi_empty_df` | 空 DataFrame | [KPI("记录数", "0")] | 不崩溃，`len(kpis) >= 1` |
| 30 | `test_kpi_all_excluded` | 全敏感/布尔列 | 仅记录数卡片 | `len(kpis) == 1` |
| 31 | `test_kpi_format_ratio_percent` | 比例值 0.15 | "15.0%" 格式 | `"%" in kpis[i].value` |

#### 5.3.4 字段分布测试 — render_field_distribution()（4 个，P3）

| # | 测试名 | 输入 | 预期输出 | 核心断言 |
|---|--------|------|---------|---------|
| 32 | `test_field_dist_numeric_histogram` | 数值列（非 identifier） | 直方图 | Figure 含 bars |
| 33 | `test_field_dist_categorical_bar` | 分类列 | Top 15 条形图 | Figure 含 bars，`len(bars) <= 15` |
| 34 | `test_field_dist_identifier_no_histogram` | 数值型标识符（KPI 分类为 identifier） | 展示唯一值数量，不画直方图 | 不含 histogram bars，含 nunique 文本 |
| 35 | `test_field_dist_sensitive_excluded` | 含敏感字段 | 敏感字段不在 selectbox 中 | selectbox options 不含敏感字段名 |

#### 5.3.4b 日期分布专项测试 — render_field_distribution() datetime 分支（6 个，P4）

| # | 测试名 | 输入 | 预期输出 | 核心断言 |
|---|--------|------|---------|---------|
| 39 | `test_field_dist_datetime64` | "Order_Date", pd.to_datetime(["2023-01-01","2023-06-15","2023-12-31"]) | 日期范围分布图 | Figure 含日期轴，展示 min/max 范围 |
| 40 | `test_field_dist_datetime_string` | "Date", str ["2023-01-01","2023-06-15","2023-12-31"] | 解析为日期后绘制分布图 | Figure 含日期轴，解析成功率 >80% |
| 41 | `test_field_dist_datetime_with_missing` | "Date", datetime + NaN 混合 | 缺失值过滤后绘制分布图 | Figure 不含 NaN，不崩溃 |
| 42 | `test_field_dist_datetime_format_error` | "Date", str ["2023-01-01","not_a_date","2023-12-31"] | 可解析部分绘制，异常值过滤 | 解析成功率 66% <80% → 降级为 categorical |
| 43 | `test_field_dist_single_datetime` | "Date", 单一日期值 ["2023-01-01"] | 不崩溃，展示单一值 | Figure 或文本展示，无异常 |
| 44 | `test_field_dist_datetime_all_empty` | "Date", 全 NaT | excluded，不出现在 selectbox | selectbox options 不含该字段 |

#### 5.3.5 数据预览测试 — render_data_preview()（3 个，P2）

| # | 测试名 | 输入 | 预期输出 | 核心断言 |
|---|--------|------|---------|---------|
| 36 | `test_preview_table_ten_rows` | df 20 行，view_mode="表格视图" | 展示 10 行 | dataframe 行数 == 10 |
| 37 | `test_preview_chart_single_field` | df 含 Sales/Profit，view_mode="图表视图" | selectbox 选单一字段 + 折线图 50 行 | line_chart 数据 <= 50 行，标题含"数据预览" |
| 38 | `test_preview_no_numeric_info` | df 仅含字符串列，view_mode="图表视图" | st.info 提示 | 含 "无数值列" 提示文本 |

### 5.3.6 `tests/test_dashboard_integration.py` 详细清单（8 个，P5）

**区分两种测试**：DataFrame 注入测试（验证 KPI 更新）和真实 CSV 上传集成测试（验证完整流程）。

| # | 测试名 | 类型 | 输入 | 预期输出 | 核心断言 |
|---|--------|------|------|---------|---------|
| 1 | `test_app_calls_dashboard_kpi` | 注入 | df={Sales:[100,200]} | app.py 渲染的 metric 与 generate_dynamic_kpis 一致 | `at.metric` labels ⊇ expected labels |
| 2 | `test_app_kpi_updates_on_new_df` | 注入 | df1={Sales:[100]}, df2={工时:[8]} | 切换后 KPI 变化 | df1 metrics ≠ df2 metrics |
| 3 | `test_app_multi_conversation_isolation` | 注入 | conv1=df1, conv2=df2 | 切换对话 KPI 随之变化 | conv1 metrics ≠ conv2 metrics |
| 4 | `test_app_no_date_dataset` | 注入 | df 无日期列 | 正常渲染 | `at.exception == []` |
| 5 | `test_app_only_categorical` | 注入 | df 仅含字符串列 | KPI 展示"记录数" | 含 "记录数" metric |
| 6 | `test_app_all_empty_dataset` | 注入 | df 全 NaN | 不崩溃 | `at.exception == []` |
| 7 | `test_app_csv_upload_kpi_refresh` | 上传 | 上传 CSV bytes | 解析 + KPI 刷新 | `at.metric` 非空，值与 CSV 数据一致 |
| 8 | `test_app_upload_failure_safe` | 上传 | 上传无效 CSV bytes | 显示错误，原有数据安全 | `at.error` 非空，不崩溃 |

**集成测试技术方案**：
- 使用 `AppTest.from_file("app.py", default_timeout=30)`
- monkeypatch `src.agent.ask_data_agent` 避免 LLM 调用
- 通过 `at.session_state["conversations"]` 注入测试 DataFrame（结构：`{conv_id: {"name": str, "messages": [], "file_content": bytes, "file_name": str, "df_signature": str}}`）
- CSV 上传测试：使用 `at.session_state[f"uploader_{conv_id}"]` 模拟文件上传

### 5.3.7 `tests/test_kpi_runtime.py` 重写清单（6 个）

| # | 测试名 | 修改内容 | 核心断言变化 |
|---|--------|---------|------------|
| 1 | `test_kpi_superstore_style` | `_KPI_SCRIPT` 改为调用 `render_dynamic_kpis` | 验证 Sales sum/mean 卡片存在，非"总销售额" |
| 2 | `test_kpi_employee_hours` | 同上 | 验证"记录数" + "工时" metric 卡片 |
| 3 | `test_kpi_inventory_data` | 同上 | 验证"记录数" + "库存量" metric 卡片 |
| 4 | `test_kpi_single_business_field` | 同上 | 验证"记录数" + "温度" unknown 卡片 |
| 5 | `test_kpi_empty_dataframe` | 同上 | 保留"记录数=0"，移除"字段数"断言 |
| 6 | `test_kpi_no_numeric_columns` | 同上 | 验证仅"记录数"卡片 |

### 5.4 `tests/test_visualization_edge.py` 异常数据边界测试

**10 类边界场景，每类 3 个测试，共 30 个**（修订项 4 + 5 + 6）：

| 类别 | 测试名 | 验证内容 |
|------|--------|---------|
| **空 DataFrame** | `test_empty_df_groupby_agg` | `_fig_groupby_agg()` 内部对空 DataFrame 返回 None |
| | `test_empty_df_date_groupby_agg` | `_fig_date_groupby_agg()` 内部对空 DataFrame 返回 None |
| | `test_empty_df_anomaly_detection` | `_fig_anomaly_detection()` 内部对空 DataFrame 返回 None |
| **全空值** | `test_all_nan_groupby_agg` | 全 NaN 返回 None |
| | `test_all_nan_date_groupby_agg` | 全 NaN 返回 None |
| | `test_all_nan_period_comparison` | 全 NaN 返回 None |
| **单行数据** | `test_single_row_groupby_agg` | 单行数据正确生成图表 |
| | `test_single_row_date_groupby_agg` | 单行数据正确生成图表 |
| | `test_single_row_groupby_nunique` | 单行数据正确生成图表 |
| **负数数据** | `test_negative_groupby_agg` | 含负数正确生成图表 |
| | `test_negative_period_comparison` | 含负数正确生成图表 |
| | `test_negative_anomaly_detection` | 含负数正确生成图表 |
| **空分组** | `test_empty_group_groupby_agg` | 某些组无数据时正确处理 |
| | `test_empty_group_date_groupby_agg` | 某些组无数据时正确处理 |
| | `test_empty_group_period_comparison` | 某些组无数据时正确处理 |
| **长标签** | `test_long_label_groupby_agg` | 标签 > 50 字符时旋转/截断 |
| | `test_long_label_groupby_nunique` | 标签 > 50 字符时旋转/截断 |
| | `test_long_label_period_comparison` | 标签 > 50 字符时旋转/截断 |
| **极端数值** | `test_extreme_value_groupby_agg` | 1e15/-1e15 正确处理 |
| | `test_extreme_value_anomaly_detection` | 极端值正确处理 |
| | `test_extreme_value_period_comparison` | 极端值正确处理 |
| **大量分类** | `test_many_categories_groupby_agg` | > 100 分类时截断 + 标注 |
| | `test_many_categories_groupby_nunique` | > 100 分类时截断 + 标注 |
| | `test_many_categories_anomaly_detection` | > 100 分组时截断 + 标注 |
| **Inf/NaN 混合** | `test_inf_nan_groupby_agg` | 含 `np.inf`/`-np.inf`/`np.nan` 混合的数值列正确生成图表，不崩溃 |
| | `test_inf_nan_date_groupby_agg` | 含 Inf/NaN 混合的折线图正确处理（过滤或标注） |
| | `test_inf_nan_anomaly_detection` | 含 Inf/NaN 混合的异常检测图表不崩溃 |
| **多字节标签** | `test_unicode_label_groupby_agg` | 中文分组标签（如"华东地区"）正确展示，旋转时不溢出 |
| | `test_unicode_label_groupby_nunique` | 日文分组标签（如"東京支店"）正确展示 |
| | `test_unicode_label_period_comparison` | 中日文混合标签在 top 5 截断时正确展示 |

### 5.5 验收标准汇总

| 阶段 | 测试文件 | 基线通过率 | 缺陷 xfail | 回归通过率 | 新增通过率 |
|------|---------|-----------|-----------|-----------|-----------|
| 一 | test_visualization.py | 100% | 100% | N/A | N/A |
| 二 | test_visualization.py | 100% | 100% | N/A | N/A |
| 三 | test_visualization.py + test_visualization_edge.py | 100% | 0%（移除 xfail） | 100% | 100% |
| 四 | test_dashboard.py + test_kpi_runtime.py + test_dashboard_integration.py | N/A | N/A | N/A | 100% |
| 五 | 现有测试 | 100% | N/A | N/A | N/A |
| 六 | 全量 | 100% | 0% | 100% | 100% |

---

## 6. 最终文件修改清单

### 6.1 新增文件

| 文件 | 阶段 | 行数估算 | 说明 |
|------|------|---------|------|
| `src/visualization.py` | 二→三 | ~300 | 图表生成模块（6 个函数 + 统一入口） |
| `src/dashboard.py` | 四 | ~280 | 仪表盘模块（2 分类函数 + KPI 生成 + 3 渲染函数 + 关键词匹配） |
| `tests/test_visualization.py` | 一→三 | ~500 | 图表测试（基线15 + 缺陷1 + 回归1 + 新增15 + 统一入口5 + 异常处理5 = 40） |
| `tests/test_dashboard.py` | 四 | ~500 | 仪表盘单元测试（KPI分类17 + 分布分类6 + KPI生成8 + 字段分布4 + 日期分布6 + 数据预览3 = 44） |
| `tests/test_visualization_edge.py` | 三 | ~300 | 异常数据边界测试（10 类 × 3 = 30） |
| `tests/test_dashboard_integration.py` | 四 | ~250 | 首页集成测试（AppTest.from_file 8 个） |

### 6.2 修改文件

| 文件 | 阶段 | 修改范围 | 说明 |
|------|------|---------|------|
| `src/agent.py` | 二 | 877-1125 行 | 移约 270 行内嵌图表代码，改为调用 `visualization.create_figure()` |
| `app.py` | 四→五 | 256-306 行 + 423-460 行 | KPI 动态化 + 数据预览优化 + 字段分布新增 + 结果展示并排 |
| `tests/test_period_comparison_figure.py` | 二 | import/调用方式 | 图表代码提取到 visualization.py 后，更新测试中图表调用路径和 mock 目标 |
| `tests/test_kpi_runtime.py` | 四 | 重写 _KPI_SCRIPT + 断言更新 | `_KPI_SCRIPT` 改为调用 `render_dynamic_kpis`，6 个测试断言适配动态 KPI |
| `tests/test_cross_dataset_e2e.py` | 四 | KPI 断言更新 | 动态 KPI 后端到端测试可能需要更新 KPI 相关断言 |

### 6.3 不修改的文件

| 文件 | 原因 |
|------|------|
| `src/whitelist.py` | 六种算子实现不变 |
| `src/validators.py` | 验证逻辑不变，复用 `get_agg_result_name()` |
| `src/result_explainer.py` | 解释逻辑不变 |
| `src/field_profile.py` | 字段画像不变，`_is_sensitive()` 被 dashboard.py 复用 |
| `src/rag.py` | RAG 不变 |
| `src/plan_generator.py` | 计划生成不变 |
| `docs/architecture.md` | 架构文档不变（实施完成后可选更新） |
| `docs/innovation.md` | 创新文档不变 |
| `README.md` | 用户文档不变（实施完成后可选更新） |

---

## 7. 回归风险及规避措施

| 风险 ID | 风险描述 | 影响范围 | 概率 | 规避措施 |
|---------|---------|---------|------|---------|
| R-01 | 提取图表代码到 visualization.py 时遗漏边界条件 | date_groupby_agg / anomaly_detection / period_comparison 图表 | 中 | 阶段一基线测试在阶段二全部通过后才进入阶段三 |
| R-02 | 修复 size 聚合 bug 时影响非 size 聚合的图表 | date_groupby_agg 图表 | 低 | 回归测试覆盖 size 和非 size 两种场景 |
| R-03 | 动态 KPI 分类误判字段类型 | 首页 KPI 展示 | 中 | 17 个分类测试（含 6 个误判防护反例）覆盖五类字段 + token 匹配防子串误判 |
| R-04 | 移除硬编码 KPI 后 Superstore 数据集 KPI 变化 | 首页 KPI 展示 | 低 | Superstore 的 Sales/Profit 列名 token 匹配指标型关键词，分类结果不变 |
| R-05 | 字段分布图增加首页加载时间 | 首页性能 | 低 | 默认只展示 5 个字段，字段分布区域可折叠 |
| R-06 | 新增图表在异常数据下崩溃 | groupby_agg / groupby_nunique_topn 图表 | 中 | 24 个边界测试覆盖 8 类异常场景 |
| R-07 | agent.py 调用 visualization.py 引入循环依赖 | 全局 | 低 | visualization.py 不依赖 agent.py，单向依赖 |
| R-08 | matplotlib Figure 生命周期管理不当导致内存泄漏 | 长时间运行 | 低 | 每次创建新 Figure，session_state 保留最新 Figure，旧 Figure 由 Python GC 回收 |
| R-09 | app.py 结果展示并排布局在窄屏幕下变形 | UI 布局 | 低 | 使用 `st.columns([2, 3])` 比例布局，Streamlit 自动响应 |
| R-10 | 全量测试中已有测试因 import 路径变化失败 | 全量测试 | 低 | visualization.py 使用绝对导入 `from src.visualization import ...`，阶段二全量测试验证 |
| R-11 | 多对话 Figure 隔离破坏 | 多对话功能 | 低 | 每对话独立 messages 列表，`plt.subplots()` 每次创建独立 Figure 对象不跨对话共享，session_state 按对话 ID 隔离。阶段六真实运行验证多对话切换无图表串扰 |
| R-12 | 通用 CSV 列名兼容性 | 任意 CSV 上传 | 低 | `classify_field_for_kpi()` token 匹配对含空格/特殊符号的列名降级为 unknown（展示 mean/median），不崩溃。阶段六用非英文列名 CSV 验证 |
| R-13 | 现有测试 test_period_comparison_figure.py 因图表提取失败 | period_comparison 图表测试 | 中 | 阶段二提取后同步更新该测试文件的 import 和 mock 目标，阶段二全量测试验证 |
| R-14 | test_kpi_runtime.py `_KPI_SCRIPT` 副本与新逻辑不匹配 | KPI 运行时测试 | 中 | 重写 `_KPI_SCRIPT` 调用 `render_dynamic_kpis`，6 个测试断言更新 |
| R-15 | AppTest.from_file("app.py") 依赖 superstore_clean.csv | 集成测试环境 | 中 | session_state 注入测试 df 绕过文件加载，monkeypatch ask_data_agent |
| R-16 | 数值型标识符被错误绘制为直方图 | 字段分布展示 | 中 | `render_field_distribution` 内部调用 `classify_field_for_kpi` 判断 identifier，展示 nunique 而非直方图，测试 #34 覆盖 |
| R-17 | 敏感字段泄露到字段分布 selectbox | 隐私泄露 | 中 | `classify_field_for_distribution` 调用 `_is_sensitive()`，测试 #35 覆盖 |
| R-18 | 日期解析异常导致分布图崩溃 | 字段分布展示 | 低 | 6 个日期分布专项测试覆盖异常格式/缺失/全空/单一值 |
| R-19 | dashboard.py 反向依赖 agent.py/visualization.py | 模块耦合 | 低 | dashboard.py 仅依赖 field_profile._is_sensitive()，接口约束明确禁止反向依赖 |

---

## 8. 与 v2 方案的差异表

| 维度 | v2（15-VIS-B） | v3（15-VIS-C） | 修订原因 |
|------|---------------|---------------|---------|
| **KPI 字段分类** | 数值类型 + 唯值比例二分法 | 五类语义分类（指标/比例/标识/日期/未知） | 避免对年龄、利润率、编号等不合理求和 |
| **KPI 求和适用性** | 所有数值列均 sum | 仅指标型 sum；比例型/标识型/日期型/未知型用各自合适统计 | 修正项 1 |
| **KPI 硬编码** | 排除 `postal/zip/code/id` 关键词 | 通过语义分类自动识别，不硬编码字段名 | 修正项 1 |
| **KPI 降级策略** | 无 Sales/Profit 时降级为通用统计 | 无指标型时用比例型/标识型/日期型/未知型按优先级填充 | 修正项 1 |
| **阶段一测试标准** | 所有测试应通过 | 区分基线/缺陷/回归，缺陷测试用 xfail 标记 | 修正项 2 |
| **DEF-01 处理** | 阶段一即修复 | 阶段一标记 xfail，阶段三修复后转回归测试 | 修正项 2 |
| **模块职责** | 未明确 visualization.py vs dashboard.py 边界 | 明确：visualization.py 只管分析结果图表；dashboard.py 只管首页概览 | 修正项 3 |
| **aggregate 展示** | 未明确标量结果如何展示 | 明确用 `st.metric`，不强制生成 Figure | 修正项 3 |
| **KPI 关键词匹配** | 不受约束子串匹配 | 下划线分词 token 匹配 + 中文子串匹配 | P1：防止 Account_Balance 误匹配 "count" |
| **KPI 分类优先级** | identifier 在 metric 之前 | metric 在 identifier 之前 | P1：防止 Quantity/Revenue 误判为 identifier |
| **分类函数数量** | 单一 classify_field() | classify_field_for_kpi() + classify_field_for_distribution() | P3：KPI 与分布分类独立 |
| **数据预览图表** | st.line_chart(所有数值列) | selectbox 选单一字段 + head(50) 折线图 | P2：避免不同量纲多列同图 |
| **数据预览标题** | 未明确 | 明确为"数据预览"，非时间趋势 | P2：横轴为记录顺序非日期 |
| **数值型标识符分布** | 未区分 | identifier 不画直方图，展示 nunique | P3：防止 ID 列直方图无意义 |
| **日期分布测试** | 未包含 | 6 个日期分布专项测试 | P4：覆盖 datetime64/字符串/缺失/异常/单一/全空 |
| **首页集成测试** | 未包含 | 8 个 AppTest.from_file("app.py") 测试 | P5：验证 app.py 实际调用 dashboard.py |
| **dashboard.py 接口** | 4 个函数 | 6 个函数（拆分分类 + 新增 render_dynamic_kpis） | P6：职责分离 |
| **异常数据测试** | 未包含 | 新增 8 类 × 3 = 24 个边界测试 | 修正项 4 |
| **首页图表数量** | 未限制 | 首页图表 ≤ 2（字段分布 + 可选预览图） | 修正项 5 |
| **字段分布默认数** | 未指定 | 默认 5 个非敏感字段，selectbox 切换 | 修正项 5 |
| **数据预览行数** | `head(5)` | `head(10)` | 修正项 5 |
| **数据表格预览** | 未明确保留 | 明确保留 | 修正项 5 |
| **数据质量报告** | 未明确保留 | 明确保留（已在 expander 中） | 修正项 5 |
| **实施阶段数** | 6 阶段 | 6 阶段（不变） | — |
| **阶段顺序** | 测试→提取→补齐→仪表盘→展示→回归 | 基线→提取→补齐+修复→仪表盘→展示→回归 | 修正项 2 |
| **新增文件** | visualization.py + dashboard.py + 2 测试文件 | visualization.py + dashboard.py + 4 测试文件（新增 edge + integration） | 修正项 4 + P5 |
| **预估总测试数** | ~60 | 128（40+44+30+6+8） | 修正项 4 + P1/P4/P5 |

---

## 附录 A：现有代码位置参考

| 代码位置 | 行号 | 内容 | 涉及阶段 |
|---------|------|------|---------|
| `app.py` | 137-145 | session_state.conversations 初始化 + current_conversation_id | 四（集成测试注入参考） |
| `app.py` | 165-169 | view_mode selectbox 定义 | 四（保留） |
| `app.py` | 214-230 | CSV 上传 + file_content/file_name/df_signature 存储 | 四（集成测试注入参考） |
| `app.py` | 231-247 | 无上传时从 conversation 恢复 file_content + 默认 superstore | 四（集成测试注入参考） |
| `app.py` | 256-294 | 硬编码 KPI（Sales/Profit） | 四（删除） |
| `app.py` | 298-306 | 数据预览（表格/图表） | 四（删除） |
| `app.py` | 308-348 | 数据质量报告（已在 expander 中） | 四（保留） |
| `app.py` | 423-460 | 分析结果展示 | 五 |
| `src/agent.py` | 877-901 | date_groupby_agg 图表 | 二 |
| `src/agent.py` | 903-1017 | anomaly_detection 图表 | 二 |
| `src/agent.py` | 1019-1125 | period_comparison 图表 | 二 |
| `src/agent.py` | 885-886 | DEF-01 size 聚合 bug | 三 |
| `src/validators.py` | 213-224 | `get_agg_result_name()` | 三（复用） |
| `src/field_profile.py` | 11-15 | `_SENSITIVE_KEYWORDS` 关键词列表 | 四（复用） |
| `src/field_profile.py` | 21-23 | `_is_sensitive()` 敏感字段判定 | 四（复用） |

### 附录 A.1：app.py session_state 结构（集成测试注入依据）

```python
st.session_state.conversations = {
    conv_id: {
        "name": str,              # 对话名称
        "messages": list,         # 消息列表
        "file_content": bytes,    # 上传文件原始内容（可选）
        "file_name": str,         # 上传文件名（可选）
        "df_signature": str,      # 文件 hash 签名（可选）
        "dq_report": dict,        # 数据质量报告缓存（可选）
        "dq_signature": str,      # 数据质量报告签名（可选）
    }
}
st.session_state.current_conversation_id = str  # 当前对话 ID
st.session_state.messages = list               # 当前对话消息引用
```

**集成测试注入方式**：
- 通过 `at.session_state["conversations"]` 注入测试 DataFrame 的 `file_content`
- 或直接 mock `_parse_csv` 返回测试 df
- monkeypatch `src.agent.ask_data_agent` 避免 LLM 调用
- 文件上传 key 格式：`f"uploader_{conv_id}"`

---

## 附录 B：KPI 格式化规则

| 字段类型 | 统计方式 | 格式化 | 示例 |
|---------|---------|--------|------|
| 指标型 | sum | `{value:,.2f}`（含货币符号判断） | `$1,234,567.89` |
| 指标型 | mean | `{value:,.2f}` | `$256.33` |
| 比例型 | mean | `{value:.1%}`（值域 [0,1]）或 `{value:.1f}%`（值域 [0,100]） | `15.3%` |
| 标识型 | count | `{value:,}` | `9,994` |
| 标识型 | nunique | `{value:,}` | `3` |
| 日期时间型 | min/max | `%Y-%m-%d` | `2023-01-01` |
| 无法判断型 | mean/median | `{value:,.2f}` | `42.50` |
| 通用 | 记录数 | `{value:,}` | `9,994` |

---

*文档结束*