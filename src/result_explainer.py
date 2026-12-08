"""智能解释与业务建议模块。

三层流水线：
1. extract_key_findings — 纯 Python 确定性提取关键发现
2. generate_explanation — LLM 生成结构化决策（仅 ID 和建议方向）
3. validate_and_assemble — Python 校验并组装完整 Explanation
"""

import json
import os
import time
import numpy as np
import pandas as pd

from src.validators import get_agg_result_name


_PERF_ENABLED = os.environ.get("DATAPILOT_PERF") == "1"


def _perf_log(stage, duration_s, **extra):
    if not _PERF_ENABLED:
        return
    parts = ["[PERF] {}: {:.3f}s".format(stage, duration_s)]
    for k, v in extra.items():
        parts.append("{}={}".format(k, v))
    print(" ".join(parts))


# ── direction_hint 枚举 ──

DIRECTION_HINTS = {
    "data_supported": {"view_details", "split_data", "compare_groups"},
    "hypothesis_to_verify": {"check_sample_size", "check_data_quality", "verify_hypothesis"},
}

ANOMALY_TYPES_FOR_VERIFY = {"spike_list", "drop_list", "anomaly_count", "abnormal_base_count"}
DATA_SUPPORTED_TYPES = {"top_group", "bottom_group", "max_increase", "max_decrease", "single_value", "total"}

SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}

P0_ALLOWED_OPERATIONS = {"aggregate", "groupby_agg", "period_comparison", "anomaly_detection", "date_groupby_agg", "groupby_nunique_topn"}


# ── 数值工具 ──

def _to_number(value):
    """将值转换为 Python int 或 float，保留大整数精度。"""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        v = float(value)
        if not np.isfinite(v):
            return None
        return v
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not np.isfinite(value):
            return None
        return value
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    try:
        v = float(value)
        if not np.isfinite(v):
            return None
        return v
    except (TypeError, ValueError):
        return None


def _format_value(value):
    """格式化数值用于 description。int 用 str，float 用 .2f。"""
    if value is None:
        return "未知"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def _get_group_name(row, group_by):
    if not group_by:
        return "all"
    parts = []
    for g in group_by:
        if g in row.index:
            parts.append(str(row[g]))
        else:
            parts.append("unknown")
    return "-".join(parts)


def _empty_result(operation, metric_name):
    return {
        "operation": operation,
        "metric_name": metric_name,
        "findings": [],
        "extraction_succeeded": False,
    }


# ── extract_key_findings ──

def extract_key_findings(operation, params, result_data):
    """提取关键发现。纯 Python 确定性。"""
    if operation not in P0_ALLOWED_OPERATIONS:
        return _empty_result(operation, "")
    try:
        if operation == "aggregate":
            return _extract_aggregate(params, result_data)
        elif operation == "groupby_agg":
            return _extract_groupby_agg(params, result_data)
        elif operation == "period_comparison":
            return _extract_period_comparison(params, result_data)
        elif operation == "anomaly_detection":
            return _extract_anomaly_detection(params, result_data)
        elif operation == "date_groupby_agg":
            return _extract_date_groupby_agg(params, result_data)
        elif operation == "groupby_nunique_topn":
            return _extract_groupby_nunique_topn(params, result_data)
        else:
            return _empty_result(operation, "")
    except Exception:
        return _empty_result(operation, "")


def _extract_aggregate(params, result_data):
    col = params.get("column", "")
    agg = params.get("agg", "")
    metric_name = col

    if result_data is None or isinstance(result_data, str):
        return _empty_result("aggregate", metric_name)

    value = _to_number(result_data)
    if value is None:
        return _empty_result("aggregate", metric_name)

    finding = {
        "finding_id": "f1",
        "type": "single_value",
        "metric": col,
        "period": None,
        "value": value,
        "unit": col,
        "direction": None,
        "source": "aggregate:result",
        "description": f"{col} 的 {agg} 为 {_format_value(value)}",
    }
    return {
        "operation": "aggregate",
        "metric_name": metric_name,
        "findings": [finding],
        "extraction_succeeded": True,
    }


def _metric_label(agg, col):
    """生成聚合指标的语义化描述标签。"""
    if agg == "size":
        return "记录数"
    if agg == "count":
        return f"{col}的非空值数量"
    return col


def _extract_groupby_agg(params, result_data):
    col = params.get("column", "")
    agg = params.get("agg", "")
    group_by = params.get("group_by", [])
    result_col = get_agg_result_name(agg, col, group_by)
    metric_label = _metric_label(agg, col)
    metric_name = result_col

    if not isinstance(result_data, pd.DataFrame) or result_data.empty:
        return _empty_result("groupby_agg", metric_name)
    if result_col not in result_data.columns:
        return _empty_result("groupby_agg", metric_name)

    findings = []
    sorted_df = result_data.sort_values(result_col, ascending=False)

    top_row = sorted_df.iloc[0]
    top_value = _to_number(top_row[result_col])
    if top_value is not None:
        gname = _get_group_name(top_row, group_by)
        glabel = group_by[0] if group_by else "group"
        findings.append({
            "finding_id": "f1",
            "type": "top_group",
            "metric": metric_label,
            "period": None,
            "value": top_value,
            "unit": metric_label,
            "direction": None,
            "source": f"groupby_agg:group={gname}",
            "description": f"{glabel}={gname} 的 {metric_label} 最高，为 {_format_value(top_value)}",
        })

    bottom_row = sorted_df.iloc[-1]
    bottom_value = _to_number(bottom_row[result_col])
    if bottom_value is not None:
        gname = _get_group_name(bottom_row, group_by)
        glabel = group_by[0] if group_by else "group"
        findings.append({
            "finding_id": f"f{len(findings) + 1}",
            "type": "bottom_group",
            "metric": metric_label,
            "period": None,
            "value": bottom_value,
            "unit": metric_label,
            "direction": None,
            "source": f"groupby_agg:group={gname}",
            "description": f"{glabel}={gname} 的 {metric_label} 最低，为 {_format_value(bottom_value)}",
        })

    n_groups = len(result_data)
    findings.append({
        "finding_id": f"f{len(findings) + 1}",
        "type": "group_count",
        "metric": None,
        "period": None,
        "value": int(n_groups),
        "unit": None,
        "direction": None,
        "source": "groupby_agg:group_count",
        "description": f"共 {n_groups} 个分组",
    })

    if agg == "sum":
        total = result_data[result_col].sum()
        total_value = _to_number(total)
        if total_value is not None:
            has_filters = bool(params.get("filters"))
            suffix = "（已按筛选条件过滤）" if has_filters else ""
            findings.append({
                "finding_id": f"f{len(findings) + 1}",
                "type": "total",
                "metric": metric_label,
                "period": None,
                "value": total_value,
                "unit": metric_label,
                "direction": None,
                "source": "groupby_agg:total",
                "description": f"所有分组 {metric_label} 合计为 {_format_value(total_value)}{suffix}",
            })

    findings = findings[:5]
    return {
        "operation": "groupby_agg",
        "metric_name": metric_name,
        "findings": findings,
        "extraction_succeeded": len(findings) > 0,
    }


def _extract_period_comparison(params, result_data):
    col = params.get("column", "")
    comparison_type = params.get("comparison_type", "")
    metric_name = col

    if not isinstance(result_data, pd.DataFrame) or result_data.empty:
        return _empty_result("period_comparison", metric_name)

    for c in ("period", "change_rate", "base_status"):
        if c not in result_data.columns:
            return _empty_result("period_comparison", metric_name)

    findings = []
    normal_mask = result_data["base_status"] == "normal"
    normal_df = result_data[normal_mask].copy()
    cr_numeric = pd.to_numeric(normal_df["change_rate"], errors="coerce")
    finite_mask = cr_numeric.notna() & np.isfinite(cr_numeric)
    normal_df = normal_df[finite_mask]
    cr_numeric = cr_numeric[finite_mask]

    if len(normal_df) > 0:
        pos_mask = cr_numeric > 0
        neg_mask = cr_numeric < 0

        if pos_mask.any():
            pos_idx = cr_numeric[pos_mask].idxmax()
            pos_row = normal_df.loc[pos_idx]
            pos_val = _to_number(cr_numeric[pos_idx])
            pos_period = str(pos_row["period"])
            findings.append({
                "finding_id": f"f{len(findings) + 1}",
                "type": "max_increase",
                "metric": col,
                "period": pos_period,
                "value": pos_val,
                "unit": "%",
                "direction": "up",
                "source": f"period_comparison:row={pos_period}:field=change_rate",
                "description": f"{pos_period} 的 {comparison_type} 变化率最高，为 {_format_value(pos_val)}%",
            })

        if neg_mask.any():
            neg_idx = cr_numeric[neg_mask].idxmin()
            neg_row = normal_df.loc[neg_idx]
            neg_val = _to_number(cr_numeric[neg_idx])
            neg_period = str(neg_row["period"])
            findings.append({
                "finding_id": f"f{len(findings) + 1}",
                "type": "max_decrease",
                "metric": col,
                "period": neg_period,
                "value": neg_val,
                "unit": "%",
                "direction": "down",
                "source": f"period_comparison:row={neg_period}:field=change_rate",
                "description": f"{neg_period} 的 {comparison_type} 变化率最低，为 {_format_value(neg_val)}%",
            })

        avg_rate = cr_numeric.mean()
        avg_val = _to_number(avg_rate)
        if avg_val is not None:
            avg_dir = "up" if avg_val > 0 else ("down" if avg_val < 0 else "flat")
            findings.append({
                "finding_id": f"f{len(findings) + 1}",
                "type": "average_change_rate",
                "metric": col,
                "period": None,
                "value": avg_val,
                "unit": "%",
                "direction": avg_dir,
                "source": "period_comparison:normal_rows_average",
                "description": f"所有正常周期的平均变化率为 {_format_value(avg_val)}%",
            })

    abnormal_mask = result_data["base_status"] != "normal"
    abnormal_count = int(abnormal_mask.sum())
    if abnormal_count > 0:
        status_counts = result_data.loc[abnormal_mask, "base_status"].value_counts().to_dict()
        parts = [f"{k}的 {v} 个" for k, v in sorted(status_counts.items())]
        findings.append({
            "finding_id": f"f{len(findings) + 1}",
            "type": "abnormal_base_count",
            "metric": None,
            "period": None,
            "value": abnormal_count,
            "unit": None,
            "direction": None,
            "source": "period_comparison:non_normal_rows",
            "description": f"有 {abnormal_count} 个周期因基期数据异常无法计算变化率：{', '.join(parts)}",
        })

    findings = findings[:5]
    return {
        "operation": "period_comparison",
        "metric_name": metric_name,
        "findings": findings,
        "extraction_succeeded": len(findings) > 0,
    }


def _extract_anomaly_detection(params, result_data):
    col = params.get("column", "")
    metric_name = col

    if not isinstance(result_data, pd.DataFrame) or result_data.empty:
        return _empty_result("anomaly_detection", metric_name)
    if "is_anomaly" not in result_data.columns:
        return _empty_result("anomaly_detection", metric_name)

    anomaly_df = result_data[result_data["is_anomaly"] == True].copy()
    n_anomalies = len(anomaly_df)

    if n_anomalies == 0:
        return {
            "operation": "anomaly_detection",
            "metric_name": metric_name,
            "findings": [{
                "finding_id": "f1",
                "type": "no_anomaly",
                "metric": col,
                "period": None,
                "value": 0,
                "unit": None,
                "direction": None,
                "source": "anomaly_detection:no_anomaly",
                "description": "未检测到异常",
            }],
            "extraction_succeeded": True,
        }

    findings = [{
        "finding_id": "f1",
        "type": "anomaly_count",
        "metric": col,
        "period": None,
        "value": int(n_anomalies),
        "unit": None,
        "direction": None,
        "source": "anomaly_detection:anomaly_count",
        "description": f"共检测到 {n_anomalies} 个异常周期",
    }]

    if "anomaly_severity" in anomaly_df.columns:
        anomaly_df["_severity_rank"] = anomaly_df["anomaly_severity"].map(SEVERITY_ORDER).fillna(3)
    else:
        anomaly_df["_severity_rank"] = 3

    sort_cols = ["_severity_rank"]
    sort_asc = [True]
    if "anomaly_score" in anomaly_df.columns:
        sort_cols.append("anomaly_score")
        sort_asc.append(False)
    if "period" in anomaly_df.columns:
        sort_cols.append("period")
        sort_asc.append(True)

    anomaly_df = anomaly_df.sort_values(sort_cols, ascending=sort_asc)
    top_3 = anomaly_df.head(3)

    for _, row in top_3.iterrows():
        atype = row.get("anomaly_type", "")
        period = str(row.get("period", ""))
        cr_val = _to_number(row["change_rate"]) if "change_rate" in row.index else None
        direction = "up" if atype == "spike" else "down"
        ftype = "spike_list" if atype == "spike" else "drop_list"
        verb = "突增" if atype == "spike" else "突降"
        findings.append({
            "finding_id": f"f{len(findings) + 1}",
            "type": ftype,
            "metric": col,
            "period": period,
            "value": cr_val,
            "unit": "%",
            "direction": direction,
            "source": f"anomaly_detection:{atype}:period={period}",
            "description": f"{period} {verb} {_format_value(cr_val)}%",
        })

    if "anomaly_severity" in anomaly_df.columns:
        sc = anomaly_df["anomaly_severity"].value_counts().to_dict()
        high = int(sc.get("high", 0))
        medium = int(sc.get("medium", 0))
        low = int(sc.get("low", 0))
        findings.append({
            "finding_id": f"f{len(findings) + 1}",
            "type": "severity_summary",
            "metric": None,
            "period": None,
            "value": None,
            "unit": None,
            "direction": None,
            "source": "anomaly_detection:severity_counts",
            "description": f"高风险 {high} 个，中风险 {medium} 个，低风险 {low} 个",
        })

    findings = findings[:5]
    return {
        "operation": "anomaly_detection",
        "metric_name": metric_name,
        "findings": findings,
        "extraction_succeeded": True,
    }


def _extract_date_groupby_agg(params, result_data):
    col = params.get("column", "")
    agg = params.get("agg", "")
    granularity = params.get("granularity", "")
    result_col = get_agg_result_name(agg, col, [])
    metric_label = _metric_label(agg, col)
    metric_name = result_col

    if not isinstance(result_data, pd.DataFrame) or result_data.empty:
        return _empty_result("date_groupby_agg", metric_name)
    if granularity not in result_data.columns or result_col not in result_data.columns:
        return _empty_result("date_groupby_agg", metric_name)

    findings = []
    sorted_df = result_data.sort_values(granularity)

    first_row = sorted_df.iloc[0]
    last_row = sorted_df.iloc[-1]
    fp = str(first_row[granularity])
    lp = str(last_row[granularity])
    fv = _to_number(first_row[result_col])
    lv = _to_number(last_row[result_col])

    if fv is not None and lv is not None:
        diff = lv - fv
        direction = "up" if diff > 0 else ("down" if diff < 0 else "flat")
        findings.append({
            "finding_id": "f1",
            "type": "first_last_change",
            "metric": metric_label,
            "period": f"{fp}→{lp}",
            "value": diff,
            "unit": metric_label,
            "direction": direction,
            "source": f"date_groupby_agg:first={fp}:last={lp}",
            "description": f"从 {fp} 到 {lp}，{metric_label} 从 {_format_value(fv)} 变为 {_format_value(lv)}",
        })

    max_idx = result_data[result_col].idxmax()
    max_row = result_data.loc[max_idx]
    max_val = _to_number(max_row[result_col])
    max_period = str(max_row[granularity])
    if max_val is not None:
        findings.append({
            "finding_id": f"f{len(findings) + 1}",
            "type": "peak_period",
            "metric": metric_label,
            "period": max_period,
            "value": max_val,
            "unit": metric_label,
            "direction": None,
            "source": f"date_groupby_agg:peak={max_period}",
            "description": f"{max_period} 的 {metric_label} 最高，为 {_format_value(max_val)}",
        })

    min_idx = result_data[result_col].idxmin()
    min_row = result_data.loc[min_idx]
    min_val = _to_number(min_row[result_col])
    min_period = str(min_row[granularity])
    if min_val is not None:
        findings.append({
            "finding_id": f"f{len(findings) + 1}",

            "type": "trough_period",
            "metric": metric_label,
            "period": min_period,
            "value": min_val,
            "unit": metric_label,
            "direction": None,
            "source": f"date_groupby_agg:trough={min_period}",
            "description": f"{min_period} 的 {metric_label} 最低，为 {_format_value(min_val)}",
        })

    avg = result_data[result_col].mean()
    avg_val = _to_number(avg)
    if avg_val is not None:
        findings.append({
            "finding_id": f"f{len(findings) + 1}",
            "type": "average",
            "metric": metric_label,
            "period": None,
            "value": avg_val,
            "unit": metric_label,
            "direction": None,
            "source": "date_groupby_agg:mean",
            "description": f"所有周期的 {metric_label} 平均值为 {_format_value(avg_val)}",
        })

    std = result_data[result_col].std()
    std_val = _to_number(std)
    if std_val is not None:
        findings.append({
            "finding_id": f"f{len(findings) + 1}",
            "type": "volatility",
            "metric": metric_label,
            "period": None,
            "value": std_val,
            "unit": metric_label,
            "direction": None,
            "source": "date_groupby_agg:std",
            "description": f"所有周期的 {metric_label} 标准差为 {_format_value(std_val)}",
        })

    findings = findings[:5]
    return {
        "operation": "date_groupby_agg",
        "metric_name": metric_name,
        "findings": findings,
        "extraction_succeeded": len(findings) > 0,
    }


def _extract_groupby_nunique_topn(params, result_data):
    count_col = params.get("count_column", "")
    group_by = params.get("group_by", [])
    metric_name = count_col

    if not isinstance(result_data, pd.DataFrame) or result_data.empty:
        return _empty_result("groupby_nunique_topn", metric_name)

    count_col_name = f"{count_col}_nunique"
    if count_col_name not in result_data.columns:
        return _empty_result("groupby_nunique_topn", metric_name)

    findings = []
    glabel = group_by[0] if group_by else "group"

    top_row = result_data.iloc[0]
    top_val = _to_number(top_row[count_col_name])
    top_group = _get_group_name(top_row, group_by)
    if top_val is not None:
        findings.append({
            "finding_id": "f1",
            "type": "top_group",
            "metric": count_col,
            "period": None,
            "value": top_val,
            "unit": count_col_name,
            "direction": None,
            "source": f"groupby_nunique_topn:group={top_group}",
            "description": f"{glabel}={top_group} 的 {count_col} 去重计数最高，为 {_format_value(top_val)}",
        })

    bottom_row = result_data.iloc[-1]
    bottom_val = _to_number(bottom_row[count_col_name])
    bottom_group = _get_group_name(bottom_row, group_by)
    if bottom_val is not None:
        findings.append({
            "finding_id": f"f{len(findings) + 1}",
            "type": "bottom_ranked",
            "metric": count_col,
            "period": None,
            "value": bottom_val,
            "unit": count_col_name,
            "direction": None,
            "source": f"groupby_nunique_topn:group={bottom_group}",
            "description": f"{glabel}={bottom_group} 的 {count_col} 去重计数最低，为 {_format_value(bottom_val)}",
        })

    n_ranked = len(result_data)
    findings.append({
        "finding_id": f"f{len(findings) + 1}",
        "type": "rank_count",
        "metric": None,
        "period": None,
        "value": int(n_ranked),
        "unit": None,
        "direction": None,
        "source": "groupby_nunique_topn:rank_count",
        "description": f"共 {n_ranked} 个排名",
    })

    findings = findings[:5]
    return {
        "operation": "groupby_nunique_topn",
        "metric_name": metric_name,
        "findings": findings,
        "extraction_succeeded": len(findings) > 0,
    }


# ── generate_explanation（LLM 调用） ──

_EXPL_METADATA_WHITELIST = ("model_name", "finish_reason")
_EXPL_USAGE_WHITELIST = ("input_tokens", "output_tokens", "total_tokens")


def _extract_explanation_metadata(response, record):
    """从 LangChain 响应对象提取白名单元数据。"""
    try:
        meta = getattr(response, "response_metadata", None)
        if isinstance(meta, dict) and meta:
            filtered = {k: meta[k] for k in _EXPL_METADATA_WHITELIST if k in meta}
            if filtered:
                record["response_metadata"] = filtered
    except Exception:
        pass
    try:
        usage = getattr(response, "usage_metadata", None)
        if isinstance(usage, dict) and usage:
            filtered = {k: usage[k] for k in _EXPL_USAGE_WHITELIST if k in usage}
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


def generate_explanation(rewritten_question, operation, params, key_findings, available_columns, llm, _evidence=None):
    """调用 LLM 生成结构化决策。返回 LLMOutput 或 None。"""
    prompt = _build_prompt(rewritten_question, operation, params, key_findings, available_columns)
    _t0 = time.perf_counter()
    try:
        response = llm.invoke(prompt)
        raw = response.content.strip()
    except Exception:
        if _evidence is not None:
            _evidence["llm_call_status"] = "failed"
            _evidence["duration_s"] = round(time.perf_counter() - _t0, 3)
        return None
    if _evidence is not None:
        _evidence["llm_call_status"] = "success"
        _evidence["duration_s"] = round(time.perf_counter() - _t0, 3)
        _extract_explanation_metadata(response, _evidence)
    _perf_log("result_explainer.llm_invoke", time.perf_counter() - _t0)
    try:
        cleaned = _clean_json_response(raw)
        llm_output = json.loads(cleaned)
    except (json.JSONDecodeError, Exception):
        if _evidence is not None:
            _evidence["json_parse"] = "failed"
        return None
    if _evidence is not None:
        _evidence["json_parse"] = "success"
    return llm_output


def _clean_json_response(raw):
    cleaned = raw.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    if cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    return cleaned.strip()


def _build_prompt(rewritten_question, operation, params, key_findings, available_columns):
    metric_name = key_findings.get("metric_name", "")
    agg = params.get("agg", "")

    findings_for_prompt = [
        {"id": f["finding_id"], "type": f["type"], "fact": f["description"]}
        for f in key_findings["findings"]
    ]
    findings_json = json.dumps(findings_for_prompt, ensure_ascii=False, indent=2)
    columns_str = ", ".join(available_columns) if available_columns else "无"

    return f"""你是一个数据分析解释助手。根据已确定的分析结果，选择要引用的关键发现并生成结构化建议。

## 严格规则
1. 你只能引用下方"关键发现"中列出的 finding_id。
2. 不得编造任何未列出的数值、指标或关系。
3. 不得将相关性描述为因果关系。
4. anomaly_severity 是异常严重程度，不是统计置信度。
5. 只输出 JSON，不要任何解释文字。

## 输出格式
{{
  "key_findings_ref": ["f1", "f2"],
  "recommendations": [
    {{
      "type": "data_supported 或 hypothesis_to_verify",
      "basis": ["f1"],
      "direction_hint": "view_details/split_data/compare_groups/check_sample_size/check_data_quality/verify_hypothesis",
      "referenced_columns": ["字段名"]
    }}
  ]
}}

## 用户问题
{rewritten_question}

## 分析类型
操作：{operation}
指标：{metric_name}
聚合方式：{agg}

## 可用字段
{columns_str}

## 关键发现
{findings_json}

## direction_hint 与 type 匹配规则
- data_supported: view_details, split_data, compare_groups
- hypothesis_to_verify: check_sample_size, check_data_quality, verify_hypothesis

## 建议生成约束
1. 建议中不得引用未在"可用字段"中列出的字段。
2. split_data 和 compare_groups 必须提供 referenced_columns。
3. verify_hypothesis 的 basis 必须引用异常型 Finding（spike_list/drop_list/anomaly_count/abnormal_base_count）。
4. data_supported 的 basis 必须引用数值对比型 Finding（top_group/bottom_group/max_increase/max_decrease/single_value/total）。
5. 无可靠依据时 recommendations 为空数组。
"""


# ── validate_and_assemble ──

def validate_and_assemble(llm_output, key_findings, available_columns):
    """校验 LLMOutput 并组装完整 Explanation。返回 Explanation 或 None。"""
    if not isinstance(llm_output, dict):
        return None
    if "key_findings_ref" not in llm_output or "recommendations" not in llm_output:
        return None

    key_findings_ref = llm_output["key_findings_ref"]
    recommendations = llm_output["recommendations"]

    if not isinstance(key_findings_ref, list) or not isinstance(recommendations, list):
        return None
    if len(key_findings_ref) == 0:
        return None
    if len(set(key_findings_ref)) != len(key_findings_ref):
        return None

    finding_map = {f["finding_id"]: f for f in key_findings["findings"]}
    valid_ids = set(finding_map.keys())

    for fid in key_findings_ref:
        if fid not in valid_ids:
            return None

    finding_refs = []
    for fid in key_findings_ref:
        f = finding_map[fid]
        finding_refs.append({
            "finding_id": f["finding_id"],
            "metric": f["metric"],
            "period": f["period"],
            "value": f["value"],
            "unit": f["unit"],
            "direction": f["direction"],
            "source": f["source"],
        })

    if len(recommendations) > 3:
        recommendations = recommendations[:3]

    validated_recs = []
    for rec in recommendations:
        validated = _validate_recommendation(rec, key_findings_ref, finding_map, available_columns)
        if validated is None:
            return None
        validated_recs.append(validated)

    conclusion = _generate_conclusion(finding_refs, finding_map)
    data_interpretation = _generate_data_interpretation(finding_refs, finding_map)
    limitations = _generate_limitations(key_findings, validated_recs)

    return {
        "conclusion": conclusion,
        "key_findings_ref": finding_refs,
        "data_interpretation": data_interpretation,
        "recommendations": validated_recs,
        "limitations": limitations,
    }


def _validate_recommendation(rec, key_findings_ref, finding_map, available_columns):
    if not isinstance(rec, dict):
        return None

    rec_type = rec.get("type")
    basis = rec.get("basis")
    direction_hint = rec.get("direction_hint")
    referenced_columns = rec.get("referenced_columns", [])

    if rec_type not in DIRECTION_HINTS:
        return None
    if not isinstance(basis, list) or len(basis) == 0:
        return None
    for fid in basis:
        if fid not in finding_map or fid not in key_findings_ref:
            return None
    if direction_hint not in DIRECTION_HINTS[rec_type]:
        return None
    if not isinstance(referenced_columns, list):
        return None
    for c in referenced_columns:
        if c not in available_columns:
            return None

    if direction_hint in ("split_data", "compare_groups") and len(referenced_columns) == 0:
        return None

    if rec_type == "data_supported":
        effective_basis = [fid for fid in basis if finding_map[fid]["type"] in DATA_SUPPORTED_TYPES]
    elif rec_type == "hypothesis_to_verify" and direction_hint == "verify_hypothesis":
        effective_basis = [fid for fid in basis if finding_map[fid]["type"] in ANOMALY_TYPES_FOR_VERIFY]
    else:
        effective_basis = list(basis)

    if len(effective_basis) == 0:
        return None

    content = _generate_recommendation_content(rec_type, direction_hint, effective_basis, finding_map, referenced_columns)
    if content is None:
        return None

    return {
        "type": rec_type,
        "content": content,
        "basis": basis,
        "referenced_columns": referenced_columns,
    }


def _generate_recommendation_content(rec_type, direction_hint, basis, finding_map, referenced_columns):
    first_f = finding_map[basis[0]]
    desc = first_f["description"]

    if (rec_type, direction_hint) == ("data_supported", "view_details"):
        return f"{desc}，建议查看相关明细记录"
    if (rec_type, direction_hint) == ("data_supported", "split_data"):
        col = referenced_columns[0] if referenced_columns else "维度"
        return f"{desc}，建议按 {col} 进一步拆分数据进行分析"
    if (rec_type, direction_hint) == ("data_supported", "compare_groups"):
        col = referenced_columns[0] if referenced_columns else "分组"
        return f"{desc}，建议对比各 {col} 分组差异"
    if (rec_type, direction_hint) == ("hypothesis_to_verify", "check_sample_size"):
        return f"{desc}，建议核对样本数量是否合理"
    if (rec_type, direction_hint) == ("hypothesis_to_verify", "check_data_quality"):
        return f"{desc}，建议检查数据质量"
    if (rec_type, direction_hint) == ("hypothesis_to_verify", "verify_hypothesis"):
        ft = first_f["type"]
        period = first_f.get("period", "")
        if ft in ("spike_list", "drop_list"):
            return f"{desc}，建议核查 {period} 的原始记录"
        if ft == "anomaly_count":
            return f"{desc}，建议查看异常记录明细"
        if ft == "abnormal_base_count":
            return f"{desc}，建议核查基期数据"
        return None
    return None


def _generate_conclusion(finding_refs, finding_map):
    descs = []
    for ref in finding_refs[:2]:
        f = finding_map[ref["finding_id"]]
        descs.append(f["description"])
    return "；".join(descs) if descs else ""


def _generate_data_interpretation(finding_refs, finding_map):
    descs = []
    for ref in finding_refs:
        f = finding_map[ref["finding_id"]]
        descs.append(f["description"])
    return "；".join(descs) if descs else ""


def _generate_limitations(key_findings, recommendations):
    parts = []
    findings = key_findings.get("findings", [])

    for f in findings:
        if f["type"] == "abnormal_base_count":
            parts.append(f["description"])
        if f["type"] == "no_anomaly":
            parts.append("未检测到异常")

    if len(recommendations) == 0:
        parts.append("当前数据不足以生成具体建议")

    return "；".join(parts) if parts else "本次分析基于当前数据，结果仅供参考"