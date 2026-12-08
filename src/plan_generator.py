import time
import os

from src.llm import get_llm
from src.validators import (
    validate_response,
    ValidatedPlan,
    AskResult,

)


_PERF_ENABLED = os.environ.get("DATAPILOT_PERF") == "1"


def _perf_log(stage, duration_s, **extra):
    if not _PERF_ENABLED:
        return
    parts = ["[PERF] {}: {:.3f}s".format(stage, duration_s)]
    for k, v in extra.items():
        parts.append("{}={}".format(k, v))
    print(" ".join(parts))


class LLMInvocationError(Exception):
    """LLM API 调用异常，与校验错误区分。"""
    pass


_METADATA_WHITELIST = ("model_name", "finish_reason")
_USAGE_WHITELIST = ("input_tokens", "output_tokens", "total_tokens")


def _extract_response_metadata(response, record):
    """从 LangChain 响应对象提取白名单元数据。不推断，不整体复制。"""
    try:
        meta = getattr(response, "response_metadata", None)
        if isinstance(meta, dict) and meta:
            filtered = {k: meta[k] for k in _METADATA_WHITELIST if k in meta}
            if filtered:
                record["response_metadata"] = filtered
    except Exception:
        pass
    try:
        usage = getattr(response, "usage_metadata", None)
        if isinstance(usage, dict) and usage:
            filtered = {k: usage[k] for k in _USAGE_WHITELIST if k in usage}
            if filtered:
                record["usage_metadata"] = filtered
    except Exception:
        pass
    try:
        rid = getattr(response, "id", None)
        if isinstance(rid, str) and rid:
            record["response_id"] = rid
    except Exception:
        pass


def _clean_response(response_str):
    response_str = response_str.strip()
    if response_str.startswith("```"):
        lines = response_str.split("\n")
        if len(lines) > 1:
            response_str = "\n".join(lines[1:])
        else:
            response_str = ""
    if response_str.endswith("```"):
        response_str = response_str[:-3].rstrip()
    return response_str


def _build_prompt(question, columns_info, context, field_profile=""):
    return f"""你是一个数据分析助手。你需要根据用户问题生成一个 JSON 响应，而不是 Python 代码。

数据列名：{columns_info}
字段说明与知识：{context}
字段画像：{field_profile}

你的输出必须是以下两种 JSON 之一：

类型一（问题模糊时追问）：
{{"type": "ask", "message": "追问内容"}}

类型二（生成分析计划）：
{{"type": "plan", "operation": "操作名", "params": {{...}}, "output": {{"type": "...", "format": "..."}}}}

可用操作及其 output 对应关系：
- aggregate: 全表聚合。output.type 为 number，output.format 为 json。
  params: {{"agg": "sum|mean|max|min|count|median|std", "column": "列名"}}
- groupby_agg: 分组聚合。output.type 为 table，output.format 为 dataframe 或 json。
  params: {{"group_by": ["列名1", "列名2", ...], "agg": "sum|mean|max|min|count|size|median|std", "column": "列名"}}
  group_by 最多 3 个列，不允许重复字段。
  agg 语义：
    - size: 每组全部记录数（不依赖任何字段是否为空，结果列名为"记录数"）。用户未指定具体统计指标时默认使用 size。
    - count: 指定字段的非空值数量（排除 NaN，结果列名为"字段名_count"）。
    - sum/mean/max/min/median/std: 对指定字段做数值聚合，结果列名为字段原名。
  可选 sort 参数：{{"sort": {{"by": "排序列名", "order": "asc|desc"}}}}
  sort.by 必须是 group_by 中的分组字段、column 聚合列或结果列名。order 为 asc（升序）或 desc（降序）。
  用户明确要求"从高到低""降序"时 order 设为 desc，"从低到高""升序"时设为 asc。未明确要求排序时不生成 sort。
- date_groupby_agg: 按日期粒度分组聚合。output.type 为 table，output.format 为 dataframe。
  params: {{"date_column": "日期列名", "granularity": "year|month|quarter", "agg": "sum|mean|max|min|count|size|median|std", "column": "聚合列名"}}
  date_column 必须是当前数据集中实际存在且属于日期类型（datetime64）的字段，字段名必须来自上方数据列名或字段画像。按年/月/季度分组聚合，结果按时间升序排列，同时生成趋势折线图。
  agg 语义同 groupby_agg：size 为每组全部记录数，count 为指定字段非空值数量。
- groupby_nunique_topn: 分组去重计数并取 Top N。output.type 为 table，output.format 为 dataframe。
  params: {{"group_by": ["列名1", "列名2", ...], "count_column": "去重计数的列名", "top_n": 10}}
  对 count_column 做 nunique 去重计数（如一个 Order ID 含多行明细只算一次），按计数降序取前 top_n 名。group_by 最多 3 个列。
- period_comparison: 同比/环比分析。output.type 为 table，output.format 为 dataframe。
  params: {{"date_column": "日期列名", "granularity": "year|month|quarter", "agg": "sum|mean|max|min|count|median|std", "column": "聚合列名", "comparison_type": "yoy|mom", "group_by": ["列名1", ...]}}
  date_column 必须是实际存在的 datetime64 日期字段。comparison_type 为 yoy（同比，与去年同期对比）或 mom（环比，与上一期对比）。
  粒度与比较类型约束：year 粒度仅支持 yoy（不支持 mom）；month 和 quarter 粒度同时支持 yoy 和 mom。
  group_by 可选（最多 3 列），不传时计算全表同比/环比；传则按分组分别计算。
  filters 中对 date_column 的筛选仅限定输出中的本期周期范围，不影响基期数据获取（系统自动保留基期数据）。
  输出字段：period（本期周期）、current_value（本期聚合值）、current_row_count（本期记录数）、base_period（基期周期）、base_value（基期聚合值）、base_row_count（基期记录数）、change（变化量）、change_rate（变化率%）、base_status（基期状态）。
  base_status 取值：normal（基期存在且大于 0，计算 change 和 change_rate）、zero（基期为 0，计算 change 但 change_rate 为 null）、negative（基期为负，计算 change 但 change_rate 为 null）、missing（基期无数据）、empty（基期有记录但聚合值为空）。
  示例：查询某年指标同比增长 → operation: period_comparison, date_column: "日期列", granularity: "year", agg: "sum", column: "数值列", comparison_type: "yoy", filters: [{{"field": "日期列", "operator": "between", "value": ["2024-01-01", "2024-12-31"]}}]
  示例：各分组月度指标环比 → operation: period_comparison, date_column: "日期列", granularity: "month", agg: "sum", column: "数值列", comparison_type: "mom", group_by: ["分组列"]
- anomaly_detection: 异常检测。output.type 为 table，output.format 为 dataframe。
  params: {{"date_column": "日期列名", "granularity": "year|month|quarter", "agg": "sum|mean|max|min|count|median|std", "column": "聚合列名", "comparison_type": "yoy|mom", "group_by": ["列名1", ...], "rate_threshold": 50.0, "z_threshold": 2.0, "include_normal": true}}
  date_column 必须是实际存在的 datetime64 日期字段。comparison_type 为 yoy（同比）或 mom（环比）。
  粒度与比较类型约束：year 粒度仅支持 yoy；month 和 quarter 粒度同时支持 yoy 和 mom。
  group_by 可选（最多 3 列，不允许与输出字段重名），不传或空数组时全表检测；传则按分组独立检测。
  rate_threshold 为变化率阈值（默认 50，范围 0-1000），变化率绝对值超过此值判定为异常。
  z_threshold 为 Z 分数阈值（默认 2.0，范围 0-10），使用逐期留一法计算 Z 分数，绝对值超过此值判定为异常。
  include_normal 为 true 时输出完整周期序列（含正常周期），为 false 时仅输出异常周期。
  异常类型：spike（突增，变化率为正）和 drop（突降，变化率为负）。
  输出字段：period、current_value、current_row_count、base_period、base_value、base_row_count、change、change_rate、base_status、is_anomaly、anomaly_type、anomaly_direction、anomaly_score、anomaly_severity、anomaly_reason、detection_method。
  示例：检测月度指标异常波动 → operation: anomaly_detection, date_column: "日期列", granularity: "month", agg: "sum", column: "数值列", comparison_type: "mom"
  示例：各分组月度指标异常检测 → operation: anomaly_detection, date_column: "日期列", granularity: "month", agg: "sum", column: "数值列", comparison_type: "mom", group_by: ["分组列"]

筛选条件（所有操作均支持可选的 filters 参数）：
在 params 中添加 "filters" 数组，在计算前筛选数据。每个 filter 格式：
  {{"field": "字段名", "operator": "操作符", "value": 筛选值}}
支持的操作符（不得使用其他名称）：
- eq: 等于 | ne: 不等于 | gt: 大于 | lt: 小于 | ge: 大于等于 | le: 小于等于
- in: 属于集合（value 为数组） | between: 在范围内（value 为 [下界, 上界]，含两端）
多个 filter 之间为 AND 逻辑（全部满足）。

筛选示例：
- 查询某年的总指标 → operation: aggregate, agg: sum, column: 数值列, filters: [{{"field": "日期列", "operator": "between", "value": ["2014-01-01", "2014-12-31"]}}]
- 查询某年某类别的指标 → operation: aggregate, agg: sum, column: 数值列, filters: [{{"field": "日期列", "operator": "between", "value": ["2014-01-01", "2014-12-31"]}}, {{"field": "分类列", "operator": "eq", "value": "类别值"}}]
- 查询某分区的指标 → operation: aggregate, agg: sum, column: 数值列, filters: [{{"field": "分区列", "operator": "eq", "value": "分区值"}}]

规则：
1. 严格使用上方给出的真实列名，禁止编造、翻译或猜测列名和枚举值。
2. 对数值列才能执行 sum/mean/max/min/median/std，文本列只能用 count 或 size。
3. agg 语义区分：
   - size: 每组全部记录数（不依赖任何字段是否为空），结果列名为"记录数"。用户未明确指定统计指标时默认使用 size。column 可省略（size 不依赖 column）。
   - count: 用户明确指定某字段的非空值计数（排除 NaN），结果列名为"字段名_count"。
   - sum/mean/max/min/median/std: 对指定字段做数值聚合，结果列名为字段原名。
4. 不得将记录数（size）解释为员工人数、商品数量、订单数量等特定业务实体数量。size 是通用记录数统计。
5. 如果用户问题过于模糊，输出 ask 类型追问。
6. 只输出 JSON，不要任何解释文字、不要 markdown 代码块标记。
7. 【最重要】用户问题中明确提出的筛选条件（年份、日期、地区、类别、产品、数值范围等），必须全部转换为对应的 filter，绝不能遗漏。遗漏筛选条件会导致返回全表错误结果。
8. 日期分组（date_groupby_agg 的 granularity）不能替代日期筛选。如果用户问"2014年销售额"，必须用 filters 筛选 2014 年，而不是用 date_groupby_agg 按年分组返回所有年份。
9. filters 中的字段名必须与上方给出的真实列名一致，不得编造。
10. filters 中的值必须符合字段类型：数值列用数值，字符串列用字符串，日期列用 "YYYY-MM-DD" 格式字符串。
11. between 必须提供两个有效边界，下界不大于上界。
12. 如果用户没有提出任何筛选条件，可以不生成 filters 或 filters 为空数组。
13. 不确定字段或筛选条件时，不得擅自生成无筛选的全表聚合计划，应输出 ask 类型追问。
14. 【比率指标】当用户询问"利润率""占比""比例""百分比""利润比""profit margin""proportion""percentage of"等派生比率指标时，这些指标需要两个字段相除计算（如利润率=利润/销售额），当前系统不支持跨字段比率计算。应输出 ask 类型追问，告知用户系统暂不支持比率/占比类指标的计算，请改为直接询问分子或分母字段的聚合值。
15. 【比率词恰为列名】如果"利润率""占比"等词恰好是上方数据列名中实际存在的列名，则将其视为普通字段，按常规聚合规则处理，不触发规则 14。但"变化率""增长率""同比增长""环比增长""同比变化""环比变化""增速"等描述时间变化率的词不在此列，它们属于同比/环比分析范畴，应使用 period_comparison 操作。

用户问题：{question}
"""


def _build_reflect_prompt(question, original_response, error, columns_info, context, field_profile=""):
    return f"""你之前为以下用户问题生成的 JSON 响应在校验时失败了。

用户问题：{question}
数据列名：{columns_info}
字段说明与知识：{context}
字段画像：{field_profile}

失败层级：{error.layer}
错误信息：{error.message}
上一次响应：{original_response}

请根据错误信息修正 JSON 响应。要求：
1. 只修正导致校验失败的错误，不改变原始分析意图。
2. 严格使用上方给出的真实列名。
3. 只输出 JSON，不要任何解释文字。
"""


def _invoke_and_validate(llm, prompt, df, _call_record=None):
    _t0 = time.perf_counter()
    try:
        response = llm.invoke(prompt)
        raw = response.content.strip()
    except Exception as e:
        if _call_record is not None:
            _call_record["status"] = "failed"
            _call_record["duration_s"] = round(time.perf_counter() - _t0, 3)
            _call_record["error_type"] = type(e).__name__
        raise LLMInvocationError(f"LLM API 调用失败: {e}") from e
    if _call_record is not None:
        _call_record["status"] = "success"
        _call_record["duration_s"] = round(time.perf_counter() - _t0, 3)
        _extract_response_metadata(response, _call_record)
    _perf_log("plan_generator.llm_invoke", time.perf_counter() - _t0)
    response_str = _clean_response(raw)
    result = validate_response(response_str, df)
    if _call_record is not None:
        if isinstance(result, ValidatedPlan):
            _call_record["validation_result"] = "ValidatedPlan"
        elif isinstance(result, AskResult):
            _call_record["validation_result"] = "AskResult"
        else:
            _call_record["validation_result"] = "ValidationError"
    return result, response_str


def generate_response(question, df, context="", llm=None, field_profile=""):
    if llm is None:
        llm = get_llm()
    columns_info = list(df.columns)
    prompt = _build_prompt(question, columns_info, context, field_profile)
    result, _ = _invoke_and_validate(llm, prompt, df)
    return result


def generate_with_retry(question, df, context="", max_retries=2, llm=None, field_profile="", _evidence=None):
    if llm is None:
        llm = get_llm()
    columns_info = list(df.columns)
    prompt = _build_prompt(question, columns_info, context, field_profile)

    _initial_call = {}
    result, response_str = _invoke_and_validate(llm, prompt, df, _call_record=_initial_call)
    if isinstance(result, (ValidatedPlan, AskResult)):
        if _evidence is not None:
            _evidence["status"] = "success"
            _evidence["initial_call"] = _initial_call
            _evidence["reflect_calls"] = []
            _evidence["total_llm_calls"] = 1
            _evidence["retry_count"] = 0
        return result

    last_error = result
    last_response = response_str
    _reflect_calls = []
    _retry_count = 0
    for _ in range(max_retries):
        _retry_count += 1
        _reflect_call = {}
        reflect_prompt = _build_reflect_prompt(
            question, last_response, last_error, columns_info, context, field_profile
        )
        result, response_str = _invoke_and_validate(llm, reflect_prompt, df, _call_record=_reflect_call)
        _reflect_calls.append(_reflect_call)
        if isinstance(result, (ValidatedPlan, AskResult)):
            if _evidence is not None:
                _evidence["status"] = "success"
                _evidence["initial_call"] = _initial_call
                _evidence["reflect_calls"] = _reflect_calls
                _evidence["total_llm_calls"] = 1 + _retry_count
                _evidence["retry_count"] = _retry_count
            return result
        last_error = result
        last_response = response_str

    if _evidence is not None:
        _evidence["status"] = "validation_failed"
        _evidence["initial_call"] = _initial_call
        _evidence["reflect_calls"] = _reflect_calls
        _evidence["total_llm_calls"] = 1 + _retry_count
        _evidence["retry_count"] = _retry_count
    return last_error