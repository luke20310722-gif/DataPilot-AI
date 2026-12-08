import re
import os
import time
import inspect
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

from src.llm import get_llm
from src.rag import retrieve_context
from src.plan_generator import generate_with_retry, LLMInvocationError
from src.validators import ValidatedPlan, AskResult, ValidationError
from src.whitelist import execute_plan, ResultLimitError, PlanValidationError
from src.field_profile import generate_field_profile
from src.visualization import create_figure


_PERF_ENABLED = os.environ.get("DATAPILOT_PERF") == "1"


def _perf_log(stage, duration_s, **extra):
    if not _PERF_ENABLED:
        return
    parts = ["[PERF] {}: {:.3f}s".format(stage, duration_s)]
    for k, v in extra.items():
        parts.append("{}={}".format(k, v))
    print(" ".join(parts))


_AGENT_METADATA_WHITELIST = ("model_name", "finish_reason")
_AGENT_USAGE_WHITELIST = ("input_tokens", "output_tokens", "total_tokens")


def _accepts_kwarg(func, kwarg_name):
    """检查 func 是否接受 kwarg_name 关键字参数。用于兼容 monkeypatch。"""
    try:
        sig = inspect.signature(func)
        return kwarg_name in sig.parameters or any(
            p.kind == p.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (ValueError, TypeError):
        return False


def _extract_agent_metadata(response, record):
    """从 LangChain 响应对象提取白名单元数据。不推断，不整体复制。"""
    try:
        meta = getattr(response, "response_metadata", None)
        if isinstance(meta, dict) and meta:
            filtered = {k: meta[k] for k in _AGENT_METADATA_WHITELIST if k in meta}
            if filtered:
                record["response_metadata"] = filtered
    except Exception:
        pass
    try:
        usage = getattr(response, "usage_metadata", None)
        if isinstance(usage, dict) and usage:
            filtered = {k: usage[k] for k in _AGENT_USAGE_WHITELIST if k in usage}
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


_COMPARISON_KEYWORDS = ("对比", "比较", "趋势", "每年", "各年", "逐年", "不同年")

_RATIO_METRIC_KEYWORDS = (
    "利润率", "占比", "比例", "百分比", "利润比",
    "profit margin", "proportion", "percentage of",
)

_RATIO_TIME_KEYWORDS = (
    "变化率", "增长率", "同比增长", "环比增长",
    "同比变化", "环比变化", "增速",
)

_DATE_NAME_KEYWORDS_EN = ("date", "time")
_DATE_NAME_KEYWORDS_CN = ("日期", "时间")


def _has_date_keyword(col_name):
    """判断字段名是否包含日期/时间关键词。

    英文关键词按独立单词匹配（以非字母数字字符分隔），
    中文关键词按子串匹配。
    """
    col_lower = str(col_name).lower()
    tokens = [t for t in re.split(r'[^a-z0-9]+', col_lower) if t]
    if any(kw in tokens for kw in _DATE_NAME_KEYWORDS_EN):
        return True
    if any(kw in col_lower for kw in _DATE_NAME_KEYWORDS_CN):
        return True
    return False


def _is_likely_date_column(col_name, series):
    """判断列是否可能是日期类型，结合字段名特征和数据样本。"""
    if pd.api.types.is_datetime64_any_dtype(series):
        return False
    if not pd.api.types.is_object_dtype(series) and not pd.api.types.is_string_dtype(series):
        return False

    has_date_keyword = _has_date_keyword(col_name)

    sample = series.dropna()
    if len(sample) == 0:
        return False
    sample = sample.head(50)

    parsed = pd.to_datetime(sample, errors="coerce")
    valid_ratio = parsed.notna().sum() / len(sample)
    if valid_ratio == 0:
        return False

    years = parsed.dt.year.dropna()
    if len(years) == 0:
        return False
    if not ((years >= 1900) & (years <= 2100)).all():
        return False

    if has_date_keyword:
        return bool(valid_ratio >= 0.5)
    else:
        all_numeric_str = sample.astype(str).str.match(r'^\d+$').all()
        if all_numeric_str:
            return False
        return bool(valid_ratio >= 0.95)


def _extract_years(text):
    """从文本中提取所有 20XX年 格式的年份整数。"""
    return set(int(y) for y in re.findall(r'(20\d{2})年', text))


def _filter_covers_year(f, target_year, date_columns):
    """判断单个 filter 是否覆盖目标年份的完整范围。

    保守判断：仅当 filter 为日期字段的 between 操作，
    且起始日期恰好为目标年份的 1 月 1 日、结束日期恰好为 12 月 31 日时，
    才认为该 filter 完整覆盖目标年份。
    其他所有操作符均不能单独证明完整年份覆盖。
    """
    field = f.get("field", "")
    if field not in date_columns:
        return False

    op = f.get("operator", "")
    if op != "between":
        return False

    value = f.get("value")
    if not isinstance(value, list) or len(value) != 2:
        return False

    try:
        lower = pd.to_datetime(value[0])
        upper = pd.to_datetime(value[1])
    except (ValueError, TypeError):
        return False

    if pd.isna(lower) or pd.isna(upper):
        return False

    return (
        lower.year == target_year
        and lower.month == 1
        and lower.day == 1
        and upper.year == target_year
        and upper.month == 12
        and upper.day == 31
    )


def _check_year_filter_completeness(question, rewritten_question, plan, df):
    """检查年份筛选条件完整性。

    返回缺失描述字符串（表示应阻止执行）或 None（表示检查通过）。
    """
    combined_text = question + rewritten_question
    for kw in _COMPARISON_KEYWORDS:
        if kw in combined_text:
            return None

    years_in_question = _extract_years(question)
    years_in_rewritten = _extract_years(rewritten_question)

    if years_in_question:
        target_year = next(iter(years_in_question))
    elif years_in_rewritten:
        target_year = next(iter(years_in_rewritten))
    else:
        return None

    all_years = years_in_question | years_in_rewritten
    if len(all_years) > 1:
        return None

    filters = plan.params.get("filters")
    if not filters:
        return (
            f"用户问题中明确提到了 {target_year}年 的查询条件，"
            f"但系统未能生成包含该年份筛选条件的分析计划，未执行统计。"
            f"请尝试用更具体的描述重新提问。"
        )

    date_columns = {
        col for col in df.columns
        if pd.api.types.is_datetime64_any_dtype(df[col])
    }

    has_full_year_between = False
    for f in filters:
        if _filter_covers_year(f, target_year, date_columns):
            has_full_year_between = True
            break

    if not has_full_year_between:
        return (
            f"用户问题中明确提到了 {target_year}年 的查询条件，"
            f"但生成的分析计划中的筛选条件未包含该年份的日期筛选，未执行统计。"
            f"请尝试用更具体的描述重新提问。"
        )

    date_filter_count = 0
    for f in filters:
        field = f.get("field", "")
        if field in date_columns:
            date_filter_count += 1

    if date_filter_count > 1:
        return (
            f"用户问题中明确提到了 {target_year}年 的查询条件，"
            f"但生成的分析计划中存在额外的日期筛选条件，"
            f"可能缩小查询范围，未执行统计。"
            f"请尝试用更具体的描述重新提问。"
        )

    return None


def _compute_date_range(df):
    """计算数据集中所有日期字段的合并日期范围。

    返回 (min_date, max_date) 或 None（无有效日期数据）。
    """
    date_cols = [
        col for col in df.columns
        if pd.api.types.is_datetime64_any_dtype(df[col])
    ]
    if not date_cols:
        return None

    min_dates = []
    max_dates = []
    for col in date_cols:
        valid = df[col].dropna()
        if len(valid) == 0:
            continue
        min_dates.append(valid.min())
        max_dates.append(valid.max())

    if not min_dates:
        return None

    return min(min_dates), max(max_dates)


def _check_year_out_of_range(question, rewritten_question, df):
    """检查用户查询的年份是否完全超出数据集日期范围。

    返回超范围提示字符串（表示应阻止执行）或 None（表示检查通过或无法判断）。
    """
    years_in_question = _extract_years(question)
    years_in_rewritten = _extract_years(rewritten_question)
    all_years = years_in_question | years_in_rewritten

    if not all_years:
        return None

    if len(all_years) > 1:
        return None

    date_range = _compute_date_range(df)
    if date_range is None:
        return None

    min_date, max_date = date_range
    min_year = min_date.year
    max_year = max_date.year

    target_year = next(iter(all_years))
    if target_year < min_year or target_year > max_year:
        return (
            f"您查询的 {target_year}年 超出了当前数据集的日期范围。"
            f"当前数据集的日期范围为 {min_year}年 至 {max_year}年，"
            f"请在此范围内选择年份重新查询。"
        )

    return None


def _check_year_out_of_range_for_plan(question, rewritten_question, plan, df):
    """计划级精确日期范围检查。

    根据计划中实际承担年份筛选的日期字段，判断目标年份是否超出该字段自身范围。
    返回超范围提示字符串或 None。
    """
    years_in_question = _extract_years(question)
    years_in_rewritten = _extract_years(rewritten_question)
    all_years = years_in_question | years_in_rewritten

    if not all_years:
        return None

    if len(all_years) > 1:
        return None

    target_year = next(iter(all_years))

    filters = plan.params.get("filters")
    if not filters:
        return None

    date_columns = {
        col for col in df.columns
        if pd.api.types.is_datetime64_any_dtype(df[col])
    }

    year_filter_field = None
    for f in filters:
        if _filter_covers_year(f, target_year, date_columns):
            year_filter_field = f.get("field")
            break

    if year_filter_field is None:
        return None

    valid_dates = df[year_filter_field].dropna()
    if len(valid_dates) == 0:
        return None

    min_year = valid_dates.min().year
    max_year = valid_dates.max().year

    if target_year < min_year or target_year > max_year:
        return (
            f"您查询的 {target_year}年 超出了字段「{year_filter_field}」的日期范围。"
            f"该字段的日期范围为 {min_year}年 至 {max_year}年，"
            f"请在此范围内选择年份重新查询。"
        )

    return None


def _extract_plan_used_fields(plan):
    """提取计划中实际使用的字段名（小写集合）。"""
    fields = set()
    params = plan.params or {}

    for key in ("column", "count_column", "date_column"):
        val = params.get(key)
        if isinstance(val, str) and val:
            fields.add(val.lower())

    group_by = params.get("group_by")
    if isinstance(group_by, list):
        for g in group_by:
            if isinstance(g, str) and g:
                fields.add(g.lower())

    filters = params.get("filters")
    if isinstance(filters, list):
        for f in filters:
            if isinstance(f, dict):
                field = f.get("field")
                if isinstance(field, str) and field:
                    fields.add(field.lower())

    return fields


def _extract_plan_metric_fields(plan):
    """提取计划中实际作为聚合指标的字段名（小写集合）。

    与 _extract_plan_used_fields 的区别：本函数只提取真正作为
    聚合指标的字段（aggregate/groupby_agg/date_groupby_agg/
    period_comparison/anomaly_detection 的 column，以及
    groupby_nunique_topn 的 count_column），不包含 group_by、
    filters、date_column 等非指标字段。

    这样可以避免比率关键词出现在分组或过滤字段中时被误判为
    "已作为指标使用"而放行。
    """
    fields = set()
    params = plan.params or {}

    column = params.get("column")
    if isinstance(column, str) and column:
        fields.add(column.lower())

    count_column = params.get("count_column")
    if isinstance(count_column, str) and count_column:
        fields.add(count_column.lower())

    return fields


def _check_ratio_metric_mismatch(question, rewritten_question, plan, df):
    """检查比率指标语义不匹配。

    当用户询问"利润率""占比"等派生比率指标，但生成的计划为单字段聚合时，
    返回追问消息字符串（表示应阻止执行）或 None（表示检查通过）。

    判断逻辑：
    1. 若问题不含任何比率关键词，直接放行（正常的时间变化率分析
       如"销售额同比增长"不会被误拦截，因为"销售额"不在比率关键词表中）。
    2. 若含比率关键词，则检查该关键词是否同时满足：
       (a) 是数据集中的真实列名；
       (b) 是当前计划实际聚合的指标字段（column 或 count_column）。
       两个条件都满足才放行，否则拦截。
    3. 时间变化率关键词（"同比增长""增长率"等）不再无条件放行，
       避免出现"利润率同比增长"但数据集无利润率字段时被绕过。
    """
    combined_text = (question + rewritten_question).lower()

    matched_ratio_kws = [kw for kw in _RATIO_METRIC_KEYWORDS if kw in combined_text]
    if not matched_ratio_kws:
        return None

    df_columns_lower = {str(c).lower() for c in df.columns}
    plan_metric_fields = _extract_plan_metric_fields(plan)
    for kw in matched_ratio_kws:
        if kw in df_columns_lower and kw in plan_metric_fields:
            return None

    return (
        "您询问的指标属于比率/占比类指标（如利润率=利润/销售额），"
        "需要两个字段相除计算，当前系统暂不支持此类跨字段比率计算。"
        "请改为直接询问分子或分母字段的聚合值（如总利润、总销售额）。"
    )


def rewrite_question(question: str, llm, history: list = None, _evidence: dict = None) -> str:
    """结合多轮历史，将口语化/残缺问题重写为包含完整实体的独立问句"""
    history_text = ""
    if history:
        history_parts = []
        for h in history:
            user_q = h.get("user", "")
            assistant_a = h.get("assistant", "")
            history_parts.append(f"用户：{user_q}\n助手：{assistant_a}")
        history_text = "\n".join(history_parts)

    prompt = f"""
你是一个数据分析问题改写助手。请结合多轮对话历史，把用户当前可能残缺、口语化的问题重写为一个包含完整实体的独立问句。
要求：
1. 只输出重写后的句子，不要任何解释。
2. 结合历史对话补全当前问题中省略的实体（如时间、地区、字段等）。例如：用户先问"9月销售额"，接着问"那华东区呢？"，应重写为"查询9月份华东区的销售额"。
3. 如果当前问题本身已完整，无需补全，直接输出其规范形式即可。
4. 如果用户使用了模糊时间词（如"去年""上个月"），不要自行推断年份，保留原意。
5. 保留用户问题的核心意图。
6. 不得补充用户未提及的统计对象、聚合指标或字段名。如果用户只说"按某字段分组统计"而未指定统计什么，保留原样输出"按某字段分组统计"，不要自行补充"员工数量""商品数量""订单数量"等业务实体。
7. 不得将通用统计意图改写为特定业务实体的计数。例如"按城市分组统计"不得改写为"按城市分组统计员工数量"。

以下是之前的对话历史：
{history_text}

用户当前问题：{question}
"""
    _t0 = time.perf_counter()
    try:
        response = llm.invoke(prompt)
        result_str = response.content.strip()
    except Exception:
        if _evidence is not None:
            _evidence["status"] = "failed"
            _evidence["duration_s"] = round(time.perf_counter() - _t0, 3)
        raise
    if _evidence is not None:
        _evidence["status"] = "success"
        _evidence["duration_s"] = round(time.perf_counter() - _t0, 3)
        _extract_agent_metadata(response, _evidence)
    _perf_log("agent.rewrite_question", time.perf_counter() - _t0)
    return result_str


def _ask_data_agent_impl(question: str, df: pd.DataFrame, history: list = None):
    df_work = df.copy()

    _total_t0 = time.perf_counter() if _PERF_ENABLED else 0.0

    _ev_rewrite = {"status": "not_reached", "duration_s": None}
    _ev_plan = {"status": "not_reached", "duration_s": None}
    _ev_rag = {"context_len": 0, "sources_count": 0, "sources": [], "entered_prompt": False}
    _ev_exec = {"status": "not_reached", "duration_s": None}
    _ev_explain = {"attempted": False, "status": "not_reached", "duration_s": None}
    _plan = None

    date_conversion_warnings = []
    try:
        for col in df_work.columns:
            if _is_likely_date_column(col, df_work[col]):
                original_non_null = df_work[col].notna().sum()
                df_work[col] = pd.to_datetime(df_work[col], errors="coerce")
                converted_non_null = df_work[col].notna().sum()
                if original_non_null > converted_non_null:
                    date_conversion_warnings.append(
                        {"column": col, "failed_count": int(original_non_null - converted_non_null)}
                    )
    except Exception as e:
        return {
            "status": "internal_error",
            "rewritten_question": question,
            "context": "",
            "context_sources": [],
            "data": None,
            "figure": None,
            "message": "日期预处理失败，请检查数据格式。",
            "error_detail": {"exception_type": type(e).__name__, "message": str(e)},
            "explanation": None,
            "_plan": None,
            "_evidence": {},
        }

    try:
        _t0 = time.perf_counter() if _PERF_ENABLED else 0.0
        llm = get_llm()
        if _PERF_ENABLED:
            _perf_log("agent.get_llm", time.perf_counter() - _t0)
    except Exception as e:
        return {
            "status": "internal_error",
            "rewritten_question": question,
            "context": "",
            "context_sources": [],
            "data": None,
            "figure": None,
            "message": "系统初始化失败，请稍后重试。",
            "error_detail": {"exception_type": type(e).__name__, "message": str(e)},
            "explanation": None,
            "_plan": None,
            "_evidence": {},
        }

    try:
        rewritten_question = rewrite_question(question, llm, history, _evidence=_ev_rewrite)
    except Exception as e:
        return {
            "status": "internal_error",
            "rewritten_question": question,
            "context": "",
            "context_sources": [],
            "data": None,
            "figure": None,
            "message": "问题改写失败，请稍后重试。",
            "error_detail": {"exception_type": type(e).__name__, "message": str(e)},
            "explanation": None,
            "_plan": None,
            "_evidence": {"rewrite": _ev_rewrite},
        }

    year_range_issue = _check_year_out_of_range(question, rewritten_question, df_work)
    if year_range_issue is not None:
        return {
            "status": "ask",
            "rewritten_question": rewritten_question,
            "context": "",
            "context_sources": [],
            "data": None,
            "figure": None,
            "message": year_range_issue,
            "error_detail": None,
            "explanation": None,
            "_plan": None,
            "_evidence": {"rewrite": _ev_rewrite},
        }

    context = ""
    context_sources = []
    _rag_t0 = time.perf_counter() if _PERF_ENABLED else 0.0
    try:
        context, context_sources = retrieve_context(rewritten_question, df_work)
    except Exception:
        context = ""
        context_sources = []
    if _PERF_ENABLED:
        _perf_log("agent.retrieve_context", time.perf_counter() - _rag_t0)

    _ev_rag = {
        "context_len": len(context) if context else 0,
        "sources_count": len(context_sources),
        "sources": [
            {"file": s.get("file", ""), "type": s.get("type", "")}
            for s in context_sources
        ],
        "entered_prompt": bool(context),
    }

    _fp_t0 = time.perf_counter() if _PERF_ENABLED else 0.0
    try:
        field_profile = generate_field_profile(df_work)
    except Exception:
        field_profile = ""
    if _PERF_ENABLED:
        _perf_log("agent.generate_field_profile", time.perf_counter() - _fp_t0)

    _plan_gen_t0 = time.perf_counter()
    _plan_kwargs = {"_evidence": _ev_plan} if _accepts_kwarg(generate_with_retry, "_evidence") else {}
    try:
        plan_result = generate_with_retry(
            rewritten_question, df_work, context=context, llm=llm,
            field_profile=field_profile, **_plan_kwargs
        )
        _ev_plan["duration_s"] = round(time.perf_counter() - _plan_gen_t0, 3)
        if _PERF_ENABLED:
            _perf_log("agent.plan_generation", time.perf_counter() - _plan_gen_t0,
                      retries=_ev_plan.get("retry_count", 0),
                      llm_calls=_ev_plan.get("total_llm_calls", 1))
    except LLMInvocationError as e:
        _ev_plan["duration_s"] = round(time.perf_counter() - _plan_gen_t0, 3)
        return {
            "status": "llm_error",
            "rewritten_question": rewritten_question,
            "context": context,
            "context_sources": context_sources,
            "data": None,
            "figure": None,
            "message": "AI 服务暂时不可用，请稍后重试。",
            "error_detail": {
                "cause": str(e.__cause__) if e.__cause__ else str(e)
            },
            "explanation": None,
            "_plan": None,
            "_evidence": {"rewrite": _ev_rewrite, "plan_generation": _ev_plan, "rag": _ev_rag},
        }
    except Exception as e:
        _ev_plan["duration_s"] = round(time.perf_counter() - _plan_gen_t0, 3)
        return {
            "status": "internal_error",
            "rewritten_question": rewritten_question,
            "context": context,
            "context_sources": context_sources,
            "data": None,
            "figure": None,
            "message": "系统内部错误，请稍后重试或更换问题。",
            "error_detail": {
                "exception_type": type(e).__name__,
                "message": str(e),
            },
            "explanation": None,
            "_plan": None,
            "_evidence": {"rewrite": _ev_rewrite, "plan_generation": _ev_plan, "rag": _ev_rag},
        }

    if isinstance(plan_result, AskResult):
        return {
            "status": "ask",
            "rewritten_question": rewritten_question,
            "context": context,
            "context_sources": context_sources,
            "data": None,
            "figure": None,
            "message": plan_result.message,
            "error_detail": None,
            "explanation": None,
            "_plan": None,
            "_evidence": {"rewrite": _ev_rewrite, "plan_generation": _ev_plan, "rag": _ev_rag},
        }

    if isinstance(plan_result, ValidationError):
        return {
            "status": "validation_error",
            "rewritten_question": rewritten_question,
            "context": context,
            "context_sources": context_sources,
            "data": None,
            "figure": None,
            "message": "生成的分析计划校验失败，请尝试用更具体的描述重新提问。",
            "error_detail": {
                "layer": plan_result.layer,
                "message": plan_result.message,
            },
            "explanation": None,
            "_plan": None,
            "_evidence": {"rewrite": _ev_rewrite, "plan_generation": _ev_plan, "rag": _ev_rag},
        }

    if isinstance(plan_result, ValidatedPlan):
        _plan = {
            "plan_id": plan_result.plan_id,
            "operation": plan_result.operation,
            "params": plan_result.params,
            "output_type": plan_result.output_type,
            "output_format": plan_result.output_format,
        }
        _ev_base = {"rewrite": _ev_rewrite, "plan_generation": _ev_plan, "rag": _ev_rag}

        year_range_issue = _check_year_out_of_range_for_plan(
            question, rewritten_question, plan_result, df_work
        )
        if year_range_issue is not None:
            return {
                "status": "ask",
                "rewritten_question": rewritten_question,
                "context": context,
                "context_sources": context_sources,
                "data": None,
                "figure": None,
                "message": year_range_issue,
                "error_detail": None,
                "explanation": None,
                "_plan": _plan,
                "_evidence": _ev_base,
            }

        year_issue = _check_year_filter_completeness(
            question, rewritten_question, plan_result, df_work
        )
        if year_issue is not None:
            return {
                "status": "ask",
                "rewritten_question": rewritten_question,
                "context": context,
                "context_sources": context_sources,
                "data": None,
                "figure": None,
                "message": year_issue,
                "error_detail": None,
                "explanation": None,
                "_plan": _plan,
                "_evidence": _ev_base,
            }

        ratio_issue = _check_ratio_metric_mismatch(
            question, rewritten_question, plan_result, df_work
        )
        if ratio_issue is not None:
            return {
                "status": "ask",
                "rewritten_question": rewritten_question,
                "context": context,
                "context_sources": context_sources,
                "data": None,
                "figure": None,
                "message": ratio_issue,
                "error_detail": None,
                "explanation": None,
                "_plan": _plan,
                "_evidence": _ev_base,
            }

        _exec_t0 = time.perf_counter()
        try:
            exec_result = execute_plan(plan_result, df_work)
            _ev_exec = {"status": "success", "duration_s": round(time.perf_counter() - _exec_t0, 3)}
            _perf_log("agent.execute_plan", _ev_exec["duration_s"])
        except ResultLimitError as e:
            _ev_exec = {"status": "failed", "duration_s": round(time.perf_counter() - _exec_t0, 3), "error_type": "ResultLimitError"}
            return {
                "status": "resource_limit",
                "rewritten_question": rewritten_question,
                "context": context,
                "context_sources": context_sources,
                "data": None,
                "figure": None,
                "message": "查询结果数据量过大，请尝试缩小范围或减少分组维度。",
                "error_detail": {"limit_type": "resource_limit", "detail": str(e)},
                "explanation": None,
                "_plan": _plan,
                "_evidence": {**_ev_base, "execution": _ev_exec},
            }
        except PlanValidationError as e:
            _ev_exec = {"status": "failed", "duration_s": round(time.perf_counter() - _exec_t0, 3), "error_type": "PlanValidationError"}
            return {
                "status": "validation_error",
                "rewritten_question": rewritten_question,
                "context": context,
                "context_sources": context_sources,
                "data": None,
                "figure": None,
                "message": "执行前校验失败，请尝试用更具体的描述重新提问。",
                "error_detail": {
                    "layer": "execute_pre_check",
                    "message": str(e),
                },
                "explanation": None,
                "_plan": _plan,
                "_evidence": {**_ev_base, "execution": _ev_exec},
            }
        except ValueError as e:
            _ev_exec = {"status": "failed", "duration_s": round(time.perf_counter() - _exec_t0, 3), "error_type": "ValueError"}
            return {
                "status": "execution_error",
                "rewritten_question": rewritten_question,
                "context": context,
                "context_sources": context_sources,
                "data": None,
                "figure": None,
                "message": "分析执行过程中出错，请稍后重试或更换问题。",
                "error_detail": {
                    "exception_type": "ValueError",
                    "message": str(e),
                },
                "explanation": None,
                "_plan": _plan,
                "_evidence": {**_ev_base, "execution": _ev_exec},
            }
        except TypeError as e:
            _ev_exec = {"status": "failed", "duration_s": round(time.perf_counter() - _exec_t0, 3), "error_type": "TypeError"}
            return {
                "status": "internal_error",
                "rewritten_question": rewritten_question,
                "context": context,
                "context_sources": context_sources,
                "data": None,
                "figure": None,
                "message": "系统内部错误，请稍后重试。",
                "error_detail": {
                    "exception_type": "TypeError",
                    "message": str(e),
                },
                "explanation": None,
                "_plan": _plan,
                "_evidence": {**_ev_base, "execution": _ev_exec},
            }
        except Exception as e:
            _ev_exec = {"status": "failed", "duration_s": round(time.perf_counter() - _exec_t0, 3), "error_type": type(e).__name__}
            return {
                "status": "internal_error",
                "rewritten_question": rewritten_question,
                "context": context,
                "context_sources": context_sources,
                "data": None,
                "figure": None,
                "message": "系统内部错误，请稍后重试。",
                "error_detail": {
                    "exception_type": type(e).__name__,
                    "message": str(e),
                },
                "explanation": None,
                "_plan": _plan,
                "_evidence": {**_ev_base, "execution": _ev_exec},
            }

        result_data = exec_result["data"]

        _empty = False
        _nan_only = False
        if result_data is None:
            _empty = True
        elif isinstance(result_data, pd.DataFrame):
            _empty = result_data.empty
        elif isinstance(result_data, pd.Series):
            _empty = result_data.empty
        elif pd.api.types.is_scalar(result_data) and not isinstance(result_data, str):
            try:
                if bool(pd.isna(result_data)):
                    _nan_only = True
            except (TypeError, ValueError):
                pass

        if _empty:
            result_data = "未查询到匹配数据，请检查筛选条件（如字段名、枚举值是否与数据一致）。"
        elif _nan_only:
            result_data = "匹配到数据，但所选字段没有有效数值，无法完成聚合。"

        figure = None
        if not _empty and not _nan_only:
            figure = create_figure(plan_result.operation, result_data, plan_result.params)

        date_warning_msg = None
        if date_conversion_warnings:
            parts = "；".join(
                f"字段「{w['column']}」中有 {w['failed_count']} 个非空值无法解析为日期"
                for w in date_conversion_warnings
            )
            date_warning_msg = f"注意：{parts}，已按空值处理，可能影响分析结果，请检查日期格式。"

        explanation = None
        _ev_explain = {"attempted": False, "status": "skipped", "duration_s": None}
        if not _empty and not _nan_only:
            try:
                from src.result_explainer import (
                    extract_key_findings, generate_explanation, validate_and_assemble
                )
                available_columns = list(df_work.columns)
                key_findings = extract_key_findings(
                    plan_result.operation, plan_result.params, result_data
                )
                if key_findings["extraction_succeeded"]:
                    _ev_explain["attempted"] = True
                    _ev_explain_inner = {}
                    llm_output = generate_explanation(
                        rewritten_question, plan_result.operation,
                        plan_result.params, key_findings, available_columns, llm,
                        _evidence=_ev_explain_inner
                    )
                    _ev_explain["llm_call_status"] = _ev_explain_inner.get("llm_call_status", "unknown")
                    if "duration_s" in _ev_explain_inner:
                        _ev_explain["duration_s"] = _ev_explain_inner["duration_s"]
                        _perf_log("agent.explanation_llm", _ev_explain_inner["duration_s"])
                    if "response_metadata" in _ev_explain_inner:
                        _ev_explain["response_metadata"] = _ev_explain_inner["response_metadata"]
                    if "usage_metadata" in _ev_explain_inner:
                        _ev_explain["usage_metadata"] = _ev_explain_inner["usage_metadata"]
                    if "response_id" in _ev_explain_inner:
                        _ev_explain["response_id"] = _ev_explain_inner["response_id"]
                    if llm_output is not None:
                        _ev_explain["validation_status"] = "attempted"
                        explanation = validate_and_assemble(
                            llm_output, key_findings, available_columns
                        )
                        if explanation is not None:
                            _ev_explain["status"] = "success"
                            _ev_explain["validation_status"] = "success"
                        else:
                            _ev_explain["status"] = "validation_failed"
                            _ev_explain["validation_status"] = "failed"
                    else:
                        explanation = None
                        if _ev_explain_inner.get("llm_call_status") == "failed":
                            _ev_explain["status"] = "llm_failed"
                        else:
                            _ev_explain["status"] = "llm_returned_invalid"
                        _ev_explain["validation_status"] = "not_reached"
                else:
                    _ev_explain = {"attempted": False, "status": "skipped", "duration_s": None,
                                   "reason": "extraction_failed"}
            except Exception:
                explanation = None
                _ev_explain = {"attempted": True, "status": "exception", "duration_s": None,
                               "error_type": "Exception"}

        _result_type = "unknown"
        if result_data is None:
            _result_type = "none"
        elif isinstance(result_data, pd.DataFrame):
            _result_type = "DataFrame"
        elif isinstance(result_data, pd.Series):
            _result_type = "Series"
        elif pd.api.types.is_scalar(result_data):
            _result_type = "scalar"
        _ev_exec["result_type"] = _result_type

        if _PERF_ENABLED:
            _perf_log("agent.ask_data_agent_total", time.perf_counter() - _total_t0)

        return {
            "status": "success",
            "rewritten_question": rewritten_question,
            "context": context,
            "context_sources": context_sources,
            "data": result_data,
            "figure": figure,
            "message": date_warning_msg,
            "error_detail": None,
            "explanation": explanation,
            "_plan": _plan,
            "_evidence": {**_ev_base, "execution": _ev_exec, "explanation": _ev_explain},
        }

    return {
        "status": "internal_error",
        "rewritten_question": rewritten_question,
        "context": context,
        "context_sources": context_sources,
        "data": None,
        "figure": None,
        "message": "系统内部错误：未知的计划类型。",
        "error_detail": {
            "exception_type": type(plan_result).__name__,
            "message": "非预期的返回类型",
        },
        "explanation": None,
        "_plan": None,
        "_evidence": {"rewrite": _ev_rewrite, "plan_generation": _ev_plan, "rag": _ev_rag},
    }

def ask_data_agent(question: str, df: pd.DataFrame, history: list = None, _evidence: dict = None):
    result = _ask_data_agent_impl(question, df, history)
    if _evidence is None:
        result.pop("_plan", None)
        result.pop("_evidence", None)
    else:
        _ev = result.get("_evidence", {})
        _evidence.clear()
        _evidence.update(_ev)
    return result