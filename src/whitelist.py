import numpy as np
import pandas as pd

from src.validators import ValidatedPlan, validate_plan_content, get_agg_result_name

MAX_INPUT_ROWS = 100_000
MAX_GROUPBY_GROUPS = 10_000
MAX_RESULT_ROWS = 10_000


class ResultLimitError(Exception):
    pass


class PlanValidationError(ValueError):
    """计划内容校验失败，区别于执行时 Pandas 抛出的 ValueError。"""
    pass


def _apply_filters(df, filters):
    if not filters:
        return df

    mask = pd.Series(True, index=df.index)
    for f in filters:
        field = f["field"]
        op = f["operator"]
        value = f["value"]
        col = df[field]

        is_dt = pd.api.types.is_datetime64_any_dtype(col)

        if is_dt:
            if op == "between":
                value = [pd.to_datetime(value[0]), pd.to_datetime(value[1])]
            elif op == "in":
                value = [pd.to_datetime(v) for v in value]
            else:
                value = pd.to_datetime(value)

        if op == "eq":
            mask &= (col == value)
        elif op == "ne":
            mask &= (col != value)
        elif op == "gt":
            mask &= (col > value)
        elif op == "lt":
            mask &= (col < value)
        elif op == "ge":
            mask &= (col >= value)
        elif op == "le":
            mask &= (col <= value)
        elif op == "in":
            mask &= col.isin(value)
        elif op == "between":
            mask &= (col >= value[0]) & (col <= value[1])

    return df[mask]


def _aggregate(params, df):
    df = _apply_filters(df, params.get("filters"))
    agg = params["agg"]
    col = params["column"]
    if len(df) == 0:
        return None
    if agg == "count":
        return df[col].count()
    if agg == "sum" and df[col].isna().all():
        return float("nan")
    return getattr(df[col], agg)()


def _groupby_agg(params, df):
    df = _apply_filters(df, params.get("filters"))
    group_cols = params["group_by"]
    agg = params["agg"]
    col = params.get("column", "")

    grouped = df.groupby(group_cols, dropna=False)
    if grouped.ngroups > MAX_GROUPBY_GROUPS:
        raise ResultLimitError(
            f"分组组合数为 {grouped.ngroups}，超过上限 {MAX_GROUPBY_GROUPS}。"
            f"请减少分组维度或添加筛选条件。"
        )

    if agg == "size":
        result = grouped.size()
    elif agg == "count":
        result = grouped[col].count()
    else:
        result = getattr(grouped[col], agg)()
        if agg == "sum":
            result = result.mask(grouped[col].count().eq(0))

    _agg_result_name = get_agg_result_name(agg, col, group_cols)
    if result.name != _agg_result_name:
        result.name = _agg_result_name
    result = result.reset_index()

    sort = params.get("sort")
    if sort is not None:
        sort_by = sort["by"]
        if sort_by == col and sort_by != _agg_result_name:
            sort_by = _agg_result_name
        result = result.sort_values(
            sort_by, ascending=(sort["order"] == "asc")
        ).reset_index(drop=True)

    return result


def _date_groupby_agg(params, df):
    df = _apply_filters(df, params.get("filters"))
    date_col = params["date_column"]
    granularity = params["granularity"]
    agg = params["agg"]
    col = params.get("column", "")

    if granularity == "year":
        group_key = df[date_col].dt.year
    elif granularity == "month":
        group_key = df[date_col].dt.to_period("M").astype(str)
    elif granularity == "quarter":
        group_key = df[date_col].dt.to_period("Q").astype(str)

    df_temp = df.assign(_grp_key=group_key)
    grouped = df_temp.groupby("_grp_key", dropna=False)
    if grouped.ngroups > MAX_GROUPBY_GROUPS:
        raise ResultLimitError(
            f"分组组合数为 {grouped.ngroups}，超过上限 {MAX_GROUPBY_GROUPS}。"
        )

    if agg == "size":
        result = grouped.size()
    elif agg == "count":
        result = grouped[col].count()
    else:
        result = getattr(grouped[col], agg)()
        if agg == "sum":
            result = result.mask(grouped[col].count().eq(0))
    _agg_result_name = get_agg_result_name(agg, col, [])
    if result.name != _agg_result_name:
        result.name = _agg_result_name
    result = result.reset_index()
    result = result.rename(columns={"_grp_key": granularity})
    result = result.sort_values(granularity).reset_index(drop=True)
    return result


def _groupby_nunique_topn(params, df):
    df = _apply_filters(df, params.get("filters"))
    group_cols = params["group_by"]
    count_col = params["count_column"]
    top_n = params["top_n"]

    grouped = df.groupby(group_cols, dropna=False)
    if grouped.ngroups > MAX_GROUPBY_GROUPS:
        raise ResultLimitError(
            f"分组组合数为 {grouped.ngroups}，超过上限 {MAX_GROUPBY_GROUPS}。"
        )

    result = grouped[count_col].nunique()
    count_col_name = f"{count_col}_nunique"
    if count_col in group_cols:
        result.name = count_col_name
    result = result.reset_index()
    if count_col_name not in result.columns:
        result = result.rename(columns={count_col: count_col_name})
    result = result.sort_values(count_col_name, ascending=False).reset_index(drop=True)
    result = result.head(top_n)
    return result


_PERIOD_FREQ_MAP = {"year": "Y", "month": "M", "quarter": "Q"}
_PERIOD_OFFSET_MAP = {
    "yoy": {"year": 1, "month": 12, "quarter": 4},
    "mom": {"year": 1, "month": 1, "quarter": 1},
}


def _compute_base_period(current_period_str, granularity, comparison_type):
    freq = _PERIOD_FREQ_MAP[granularity]
    offset = _PERIOD_OFFSET_MAP[comparison_type][granularity]
    return str(pd.Period(current_period_str, freq=freq) - offset)


def _filter_periods_by_date_filters(periods, date_filters, granularity):
    valid_periods = set(periods)
    for f in date_filters:
        op = f["operator"]
        value = f["value"]
        freq = _PERIOD_FREQ_MAP[granularity]
        matched = set()
        for p_str in valid_periods:
            p = pd.Period(p_str, freq=freq)
            if op == "between":
                v0 = pd.to_datetime(value[0])
                v1 = pd.to_datetime(value[1])
                if p.start_time <= v1 and p.end_time >= v0:
                    matched.add(p_str)
            elif op == "eq":
                v = pd.to_datetime(value)
                if p.start_time <= v <= p.end_time:
                    matched.add(p_str)
            elif op == "ne":
                v = pd.to_datetime(value)
                if not (p.start_time <= v <= p.end_time):
                    matched.add(p_str)
            elif op == "gt":
                v = pd.to_datetime(value)
                if p.end_time > v:
                    matched.add(p_str)
            elif op == "lt":
                v = pd.to_datetime(value)
                if p.start_time < v:
                    matched.add(p_str)
            elif op == "ge":
                v = pd.to_datetime(value)
                if p.end_time >= v:
                    matched.add(p_str)
            elif op == "le":
                v = pd.to_datetime(value)
                if p.start_time <= v:
                    matched.add(p_str)
            elif op == "in":
                in_matched = False
                for v in value:
                    vdt = pd.to_datetime(v)
                    if p.start_time <= vdt <= p.end_time:
                        in_matched = True
                        break
                if in_matched:
                    matched.add(p_str)
        valid_periods &= matched
    return list(valid_periods)


def _period_comparison(params, df):
    date_col = params["date_column"]
    granularity = params["granularity"]
    agg = params["agg"]
    col = params["column"]
    comparison_type = params["comparison_type"]
    group_by = params.get("group_by", [])
    raw_filters = params.get("filters", [])

    date_filters = [f for f in raw_filters if f["field"] == date_col]
    business_filters = [f for f in raw_filters if f["field"] != date_col]
    df = _apply_filters(df, business_filters)

    freq = _PERIOD_FREQ_MAP[granularity]
    period_series = df[date_col].dt.to_period(freq).astype(str)
    df_temp = df.assign(_period=period_series)

    group_cols = list(group_by) + ["_period"]
    grouped = df_temp.groupby(group_cols, dropna=False)
    if grouped.ngroups > MAX_GROUPBY_GROUPS:
        raise ResultLimitError(
            f"分组组合数为 {grouped.ngroups}，超过上限 {MAX_GROUPBY_GROUPS}。"
            f"请减少分组维度或添加筛选条件。"
        )

    if agg == "count":
        values = grouped[col].count()
    else:
        values = getattr(grouped[col], agg)()
        if agg == "sum":
            values = values.mask(grouped[col].count().eq(0))
    row_counts = grouped.size()

    values = values.reset_index().rename(columns={col: "current_value"})
    row_counts = row_counts.reset_index().rename(columns={0: "current_row_count"})
    values = values.merge(row_counts, on=group_cols)

    values["base_period"] = values["_period"].apply(
        lambda p: _compute_base_period(p, granularity, comparison_type)
    )

    base_lookup = values[list(group_by) + ["_period", "current_value", "current_row_count"]].rename(
        columns={
            "_period": "base_period",
            "current_value": "base_value",
            "current_row_count": "base_row_count",
        }
    )
    result = values.merge(
        base_lookup, on=list(group_by) + ["base_period"], how="left"
    )

    result["base_row_count"] = result["base_row_count"].fillna(0).astype(int)
    base_exists = result["base_row_count"] > 0
    result.loc[~base_exists, "base_value"] = None

    result["change"] = None
    result["change_rate"] = None
    result["base_status"] = "missing"

    mask_empty = base_exists & result["base_value"].isna()
    result.loc[mask_empty, "base_status"] = "empty"

    mask_normal = base_exists & result["base_value"].notna() & (result["base_value"] > 0)
    result.loc[mask_normal, "change"] = result["current_value"] - result["base_value"]
    result.loc[mask_normal, "change_rate"] = (
        (result["current_value"] - result["base_value"]) / result["base_value"] * 100
    )
    result.loc[mask_normal, "base_status"] = "normal"

    mask_zero = base_exists & result["base_value"].notna() & (result["base_value"] == 0)
    result.loc[mask_zero, "change"] = result["current_value"]
    result.loc[mask_zero, "base_status"] = "zero"

    mask_negative = base_exists & result["base_value"].notna() & (result["base_value"] < 0)
    result.loc[mask_negative, "change"] = result["current_value"] - result["base_value"]
    result.loc[mask_negative, "base_status"] = "negative"

    if date_filters:
        allowed_periods = _filter_periods_by_date_filters(
            result["_period"].unique(), date_filters, granularity
        )
        result = result[result["_period"].isin(allowed_periods)]

    result = result.rename(columns={"_period": "period"})
    output_cols = (
        list(group_by)
        + ["period", "current_value", "current_row_count",
           "base_period", "base_value", "base_row_count",
           "change", "change_rate", "base_status"]
    )
    result = result[output_cols].sort_values(
        ["period"] + list(group_by)
    ).reset_index(drop=True)

    return result


_ANOMALY_RESERVED_FIELDS = frozenset({
    "period", "current_value", "current_row_count",
    "base_period", "base_value", "base_row_count",
    "change", "change_rate", "base_status",
    "is_anomaly", "anomaly_type", "anomaly_direction",
    "anomaly_score", "anomaly_severity", "anomaly_reason", "detection_method",
})


def _anomaly_detection(params, df):
    rate_threshold = params.get("rate_threshold", 50.0)
    z_threshold = params.get("z_threshold", 2.0)
    include_normal = params.get("include_normal", True)
    group_by = list(params.get("group_by", []))

    result = _period_comparison(params, df)

    result["is_anomaly"] = False
    result["anomaly_type"] = None
    result["anomaly_direction"] = None
    result["anomaly_score"] = None
    result["anomaly_severity"] = None
    result["anomaly_reason"] = None
    result["detection_method"] = None

    cr_numeric = pd.to_numeric(result["change_rate"], errors="coerce")
    valid_mask = (result["base_status"] == "normal") & cr_numeric.notna() & np.isfinite(cr_numeric)

    if group_by:
        groups = result.groupby(group_by, sort=False)
    else:
        groups = [((), result)]

    for _group_key, group_df in groups:
        group_valid_idx = group_df.index[valid_mask[group_df.index]]
        N = len(group_valid_idx)
        if N == 0:
            continue

        valid_crs = pd.to_numeric(
            result.loc[group_valid_idx, "change_rate"], errors="coerce"
        ).values.astype(float)

        for i in range(N):
            idx = group_valid_idx[i]
            cr_val = valid_crs[i]

            threshold_flag = abs(cr_val) > rate_threshold

            zscore_flag = False
            z_val = None
            if N >= 5:
                ref = np.delete(valid_crs, i)
                ref_mean = np.mean(ref)
                ref_std = np.std(ref, ddof=1)
                if ref_std > 0:
                    z_val = (cr_val - ref_mean) / ref_std
                    zscore_flag = abs(z_val) > z_threshold

            if not (threshold_flag or zscore_flag):
                continue

            if cr_val > 0:
                anomaly_type = "spike"
                direction = "up"
            else:
                anomaly_type = "drop"
                direction = "down"

            if threshold_flag and zscore_flag:
                method = "both"
            elif threshold_flag:
                method = "threshold"
            else:
                method = "z_score"

            if zscore_flag:
                score = abs(z_val)
            elif rate_threshold > 0:
                score = abs(cr_val) / rate_threshold
            else:
                score = abs(cr_val)

            if zscore_flag:
                if abs(z_val) > 3:
                    severity = "high"
                elif abs(z_val) > 2:
                    severity = "medium"
                else:
                    severity = "low"
            else:
                if abs(cr_val) > 100:
                    severity = "high"
                elif abs(cr_val) > 50:
                    severity = "medium"
                else:
                    severity = "low"

            reason = f"变化率 {cr_val:.1f}%"
            if threshold_flag and zscore_flag:
                reason += f"，超过阈值 {rate_threshold}%（阈值法），且 Z 分数 {z_val:.2f} 超过 {z_threshold}（Z-score 法）"
            elif threshold_flag:
                reason += f"，超过阈值 {rate_threshold}%（阈值法）"
            else:
                reason += f"，Z 分数 {z_val:.2f} 超过 {z_threshold}（Z-score 法）"
            reason += f"，判定为{'突增' if anomaly_type == 'spike' else '突降'}"

            row_count = int(result.loc[idx, "current_row_count"])
            if row_count <= 3:
                reason += f"（本期仅 {row_count} 条记录，请谨慎参考）"

            result.loc[idx, "is_anomaly"] = True
            result.loc[idx, "anomaly_type"] = anomaly_type
            result.loc[idx, "anomaly_direction"] = direction
            result.loc[idx, "anomaly_score"] = score
            result.loc[idx, "anomaly_severity"] = severity
            result.loc[idx, "anomaly_reason"] = reason
            result.loc[idx, "detection_method"] = method

    if not include_normal:
        result = result[result["is_anomaly"] == True]

    output_cols = (
        list(group_by)
        + ["period", "current_value", "current_row_count",
           "base_period", "base_value", "base_row_count",
           "change", "change_rate", "base_status",
           "is_anomaly", "anomaly_type", "anomaly_direction",
           "anomaly_score", "anomaly_severity", "anomaly_reason", "detection_method"]
    )
    result = result[output_cols].sort_values(
        ["period"] + list(group_by)
    ).reset_index(drop=True)

    return result


OPERATIONS = {
    "aggregate": {"fn": _aggregate, "output_type": "number"},
    "groupby_agg": {"fn": _groupby_agg, "output_type": "table"},
    "date_groupby_agg": {"fn": _date_groupby_agg, "output_type": "table"},
    "groupby_nunique_topn": {"fn": _groupby_nunique_topn, "output_type": "table"},
    "period_comparison": {"fn": _period_comparison, "output_type": "table"},
    "anomaly_detection": {"fn": _anomaly_detection, "output_type": "table"},
}


def execute_plan(plan: ValidatedPlan, df: pd.DataFrame):
    if not isinstance(plan, ValidatedPlan):
        raise TypeError(
            "execute_plan 只接受 ValidatedPlan 类型，请先调用 validate_response 校验。"
        )

    error = validate_plan_content(plan, df)
    if error is not None:
        raise PlanValidationError(f"计划内容校验失败: {error.layer}: {error.message}")

    if len(df) > MAX_INPUT_ROWS:
        raise ResultLimitError(
            f"输入数据为 {len(df)} 行，超过上限 {MAX_INPUT_ROWS} 行。"
        )

    op_config = OPERATIONS[plan.operation]
    result = op_config["fn"](plan.params, df)

    if isinstance(result, pd.DataFrame) and len(result) > MAX_RESULT_ROWS:
        raise ResultLimitError(
            f"操作结果为 {len(result)} 行，超过上限 {MAX_RESULT_ROWS} 行。"
            f"请增加分组维度或添加筛选条件以减少结果行数。"
        )

    return {
        "plan_id": plan.plan_id,
        "output_type": op_config["output_type"],
        "data": result,
    }