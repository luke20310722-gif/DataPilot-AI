import copy
import json
import uuid
from dataclasses import dataclass
from typing import Union, Optional

import jsonschema
import pandas as pd
from pandas.api.types import is_numeric_dtype, is_bool_dtype

TOP_LEVEL_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "required": ["type"],
    "oneOf": [
        {
            "type": "object",
            "required": ["type", "message"],
            "properties": {
                "type": {"const": "ask"},
                "message": {"type": "string", "minLength": 1, "maxLength": 500},
            },
            "additionalProperties": False,
        },
        {
            "type": "object",
            "required": ["type", "operation", "params", "output"],
            "properties": {
                "type": {"const": "plan"},
                "operation": {"enum": ["aggregate", "groupby_agg", "date_groupby_agg", "groupby_nunique_topn", "period_comparison", "anomaly_detection"]},
                "params": {"type": "object"},
                "output": {
                    "type": "object",
                    "required": ["type", "format"],
                    "properties": {
                        "type": {"enum": ["number", "table", "chart"]},
                        "format": {"enum": ["json", "dataframe", "png_base64"]},
                    },
                    "additionalProperties": False,
                },
            },
            "additionalProperties": False,
        },
    ],
}

FILTER_SCHEMA = {
    "type": "object",
    "required": ["field", "operator", "value"],
    "additionalProperties": False,
    "properties": {
        "field": {"type": "string", "minLength": 1},
        "operator": {"enum": ["eq", "ne", "gt", "lt", "ge", "le", "in", "between"]},
        "value": {
            "oneOf": [
                {"type": "string"},
                {"type": "number"},
                {"type": "boolean"},
                {
                    "type": "array",
                    "items": {"type": ["string", "number", "boolean"]},
                    "minItems": 1,
                    "maxItems": 10,
                },
            ]
        },
    },
}

FILTERS_SCHEMA = {
    "type": "array",
    "items": FILTER_SCHEMA,
    "maxItems": 10,
}

AGGREGATE_SCHEMA = {
    "type": "object",
    "required": ["agg", "column"],
    "additionalProperties": False,
    "properties": {
        "agg": {"enum": ["sum", "mean", "max", "min", "count", "median", "std"]},
        "column": {"type": "string", "minLength": 1},
        "filters": FILTERS_SCHEMA,
    },
}

GROUPBY_AGG_SCHEMA = {
    "type": "object",
    "required": ["group_by", "agg"],
    "additionalProperties": False,
    "properties": {
        "group_by": {
            "type": "array",
            "items": {"type": "string", "minLength": 1},
            "minItems": 1,
            "maxItems": 3,
        },
        "agg": {"enum": ["sum", "mean", "max", "min", "count", "median", "std", "size"]},
        "column": {"type": "string", "minLength": 1},
        "filters": FILTERS_SCHEMA,
        "sort": {
            "type": "object",
            "required": ["by", "order"],
            "additionalProperties": False,
            "properties": {
                "by": {"type": "string", "minLength": 1},
                "order": {"enum": ["asc", "desc"]},
            },
        },
    },
}

DATE_GROUPBY_AGG_SCHEMA = {
    "type": "object",
    "required": ["date_column", "granularity", "agg"],
    "additionalProperties": False,
    "properties": {
        "date_column": {"type": "string", "minLength": 1},
        "granularity": {"enum": ["year", "month", "quarter"]},
        "agg": {"enum": ["sum", "mean", "max", "min", "count", "median", "std", "size"]},
        "column": {"type": "string", "minLength": 1},
        "filters": FILTERS_SCHEMA,
    },
}

GROUPBY_NUNIQUE_TOPN_SCHEMA = {
    "type": "object",
    "required": ["group_by", "count_column", "top_n"],
    "additionalProperties": False,
    "properties": {
        "group_by": {
            "type": "array",
            "items": {"type": "string", "minLength": 1},
            "minItems": 1,
            "maxItems": 3,
        },
        "count_column": {"type": "string", "minLength": 1},
        "top_n": {"type": "integer", "minimum": 1, "maximum": 100},
        "filters": FILTERS_SCHEMA,
    },
}

PERIOD_COMPARISON_SCHEMA = {
    "type": "object",
    "required": ["date_column", "granularity", "agg", "column", "comparison_type"],
    "additionalProperties": False,
    "properties": {
        "date_column": {"type": "string", "minLength": 1},
        "granularity": {"enum": ["year", "month", "quarter"]},
        "agg": {"enum": ["sum", "mean", "max", "min", "count", "median", "std"]},
        "column": {"type": "string", "minLength": 1},
        "comparison_type": {"enum": ["yoy", "mom"]},
        "group_by": {
            "type": "array",
            "items": {"type": "string", "minLength": 1},
            "minItems": 1,
            "maxItems": 3,
        },
        "filters": FILTERS_SCHEMA,
    },
}

ANOMALY_DETECTION_SCHEMA = {
    "type": "object",
    "required": ["date_column", "granularity", "agg", "column", "comparison_type"],
    "additionalProperties": False,
    "properties": {
        "date_column": {"type": "string", "minLength": 1},
        "granularity": {"enum": ["year", "month", "quarter"]},
        "agg": {"enum": ["sum", "mean", "max", "min", "count", "median", "std"]},
        "column": {"type": "string", "minLength": 1},
        "comparison_type": {"enum": ["yoy", "mom"]},
        "group_by": {
            "type": "array",
            "items": {"type": "string", "minLength": 1},
            "minItems": 0,
            "maxItems": 3,
        },
        "rate_threshold": {"type": "number", "minimum": 0, "maximum": 1000},
        "z_threshold": {"type": "number", "minimum": 0, "maximum": 10},
        "include_normal": {"type": "boolean"},
        "filters": FILTERS_SCHEMA,
    },
}

PARAMS_SCHEMAS = {
    "aggregate": AGGREGATE_SCHEMA,
    "groupby_agg": GROUPBY_AGG_SCHEMA,
    "date_groupby_agg": DATE_GROUPBY_AGG_SCHEMA,
    "groupby_nunique_topn": GROUPBY_NUNIQUE_TOPN_SCHEMA,
    "period_comparison": PERIOD_COMPARISON_SCHEMA,
    "anomaly_detection": ANOMALY_DETECTION_SCHEMA,
}

OUTPUT_FORMAT_MAP = {
    "number": {"json"},
    "table": {"dataframe", "json"},
    "chart": {"png_base64"},
}

OPERATION_OUTPUT_TYPE = {
    "aggregate": "number",
    "groupby_agg": "table",
    "date_groupby_agg": "table",
    "groupby_nunique_topn": "table",
    "period_comparison": "table",
    "anomaly_detection": "table",
}

NUMERIC_AGGS = {"sum", "mean", "max", "min", "median", "std"}


def get_agg_result_name(agg, col, group_by):
    """计算聚合结果列名。

    - size: 记录数（每组全部行数，不依赖某字段非空）
    - count 或同名分组: f"{col}_{agg}"（如 岗位名称_count）
    - 其他: 原始列名
    """
    if agg == "size":
        return "记录数"
    if agg == "count" or col in group_by:
        return f"{col}_{agg}"
    return col


@dataclass
class AskResult:
    message: str


@dataclass(frozen=True)
class ValidatedPlan:
    plan_id: str
    operation: str
    params: dict
    output_type: str
    output_format: str


@dataclass
class ValidationError:
    layer: str
    message: str


def _validate_filters(filters, df):
    if not filters:
        return None

    for i, f in enumerate(filters):
        field = f["field"]
        op = f["operator"]
        value = f["value"]

        if field not in df.columns:
            return ValidationError(
                layer="L4",
                message=f"filters[{i}] 字段 '{field}' 不存在于数据中",
            )

        col_series = df[field]
        is_dt = pd.api.types.is_datetime64_any_dtype(col_series)
        is_num = is_numeric_dtype(col_series) and not is_bool_dtype(col_series)
        is_bool = is_bool_dtype(col_series)

        if value is None:
            return ValidationError(
                layer="L4",
                message=f"filters[{i}] value 不能为 null",
            )
        if isinstance(value, float) and pd.isna(value):
            return ValidationError(
                layer="L4",
                message=f"filters[{i}] value 不能为 NaN",
            )
        if isinstance(value, str) and value == "":
            return ValidationError(
                layer="L4",
                message=f"filters[{i}] value 不能为空字符串",
            )

        if op in ("gt", "lt", "ge", "le", "between"):
            if not (is_num or is_dt):
                return ValidationError(
                    layer="L4",
                    message=f"filters[{i}] 操作符 '{op}' 要求数值或日期列，"
                    f"但 '{field}' 为 {col_series.dtype}",
                )
        if is_bool and op not in ("eq", "ne", "in"):
            return ValidationError(
                layer="L4",
                message=f"filters[{i}] bool 列只支持 eq/ne/in，不支持 '{op}'",
            )

        if op == "between":
            if not isinstance(value, list) or len(value) != 2:
                return ValidationError(
                    layer="L4",
                    message=f"filters[{i}] between 要求 value 为恰好 2 元素数组",
                )
        elif op == "in":
            if not isinstance(value, list) or len(value) == 0:
                return ValidationError(
                    layer="L4",
                    message=f"filters[{i}] in 要求 value 为非空数组",
                )

        values_to_check = value if isinstance(value, list) else [value]
        for j, v in enumerate(values_to_check):
            if v is None:
                return ValidationError(
                    layer="L4",
                    message=f"filters[{i}] value[{j}] 不能为 null",
                )
            if isinstance(v, float) and pd.isna(v):
                return ValidationError(
                    layer="L4",
                    message=f"filters[{i}] value[{j}] 不能为 NaN",
                )
            if isinstance(v, str) and v == "":
                return ValidationError(
                    layer="L4",
                    message=f"filters[{i}] value[{j}] 不能为空字符串",
                )

            if is_dt:
                try:
                    pd.to_datetime(v)
                except (ValueError, TypeError):
                    return ValidationError(
                        layer="L4",
                        message=f"filters[{i}] 日期字段 '{field}' 的值 '{v}' 无法解析为日期",
                    )
            elif is_num:
                if not isinstance(v, (int, float)) or isinstance(v, bool):
                    return ValidationError(
                        layer="L4",
                        message=f"filters[{i}] 数值列 '{field}' 要求数值 value，"
                        f"但得到 {type(v).__name__}: {v}",
                    )
            elif is_bool:
                if not isinstance(v, bool):
                    return ValidationError(
                        layer="L4",
                        message=f"filters[{i}] bool 列 '{field}' 要求 bool value，"
                        f"但得到 {type(v).__name__}: {v}",
                    )
            else:
                if not isinstance(v, str):
                    return ValidationError(
                        layer="L4",
                        message=f"filters[{i}] 字符串列 '{field}' 要求字符串 value，"
                        f"但得到 {type(v).__name__}: {v}",
                    )

        if op == "between":
            lower, upper = value[0], value[1]
            if is_dt:
                lower_dt = pd.to_datetime(lower)
                upper_dt = pd.to_datetime(upper)
                if lower_dt > upper_dt:
                    return ValidationError(
                        layer="L4",
                        message=f"filters[{i}] between 下界 {lower} > 上界 {upper}",
                    )
            elif is_num:
                if lower > upper:
                    return ValidationError(
                        layer="L4",
                        message=f"filters[{i}] between 下界 {lower} > 上界 {upper}",
                    )

    return None


def _validate_plan_content(operation, params, output_type, output_format, df):
    if operation not in PARAMS_SCHEMAS:
        return ValidationError(layer="L2", message=f"未知操作: {operation}")

    try:
        jsonschema.validate(instance=params, schema=PARAMS_SCHEMAS[operation])
    except jsonschema.ValidationError as e:
        return ValidationError(
            layer="L2", message=f"params Schema 校验失败: {e.message}"
        )

    if output_format not in OUTPUT_FORMAT_MAP.get(output_type, set()):
        return ValidationError(
            layer="L3",
            message=f"output.type '{output_type}' 与 output.format '{output_format}' 不匹配",
        )

    expected_output_type = OPERATION_OUTPUT_TYPE.get(operation)
    if expected_output_type and output_type != expected_output_type:
        return ValidationError(
            layer="L3",
            message=f"operation '{operation}' 的 output.type 应为 '{expected_output_type}'，实际为 '{output_type}'",
        )

    if operation == "groupby_agg":
        group_by = params["group_by"]
        if len(set(group_by)) != len(group_by):
            return ValidationError(
                layer="L3", message=f"group_by 包含重复字段: {group_by}"
            )

    if operation in ("groupby_agg", "groupby_nunique_topn"):
        group_by = params["group_by"]
        if len(set(group_by)) != len(group_by):
            return ValidationError(
                layer="L3", message=f"group_by 包含重复字段: {group_by}"
            )

    if operation == "date_groupby_agg":
        date_column = params["date_column"]
        if date_column not in df.columns:
            return ValidationError(
                layer="L4", message=f"日期列 '{date_column}' 不存在于数据中"
            )
        if not pd.api.types.is_datetime64_any_dtype(df[date_column]):
            return ValidationError(
                layer="L4",
                message=f"日期列 '{date_column}' 的 dtype 为 {df[date_column].dtype}，不是 datetime 类型",
            )

    agg = params.get("agg")
    column = params.get("column")

    if agg is not None and agg != "size" and column is None:
        return ValidationError(
            layer="L4", message=f"agg '{agg}' 需要指定 column 字段"
        )

    if agg is not None and column is not None:
        if column not in df.columns:
            return ValidationError(
                layer="L4", message=f"列 '{column}' 不存在于数据中"
            )

        if agg in NUMERIC_AGGS:
            if not is_numeric_dtype(df[column]) or is_bool_dtype(df[column]):
                return ValidationError(
                    layer="L4",
                    message=f"agg '{agg}' 要求数值类型列，但列 '{column}' 的 dtype 为 {df[column].dtype}",
                )

    if operation in ("groupby_agg", "groupby_nunique_topn"):
        group_by = params["group_by"]
        for gcol in group_by:
            if gcol not in df.columns:
                return ValidationError(
                    layer="L4", message=f"分组列 '{gcol}' 不存在于数据中"
                )

    if operation == "groupby_agg":
        sort = params.get("sort")
        if sort is not None:
            sort_by = sort["by"]
            result_name = get_agg_result_name(agg, column or "", group_by)
            allowed = set(group_by) | {result_name}
            if column is not None:
                allowed.add(column)
            if sort_by not in allowed:
                return ValidationError(
                    layer="L4",
                    message=f"sort.by '{sort_by}' 必须是分组字段 {group_by}、聚合列 '{column}' 或结果列 '{result_name}' 之一",
                )

    if operation == "groupby_nunique_topn":
        count_column = params["count_column"]
        if count_column not in df.columns:
            return ValidationError(
                layer="L4", message=f"计数列 '{count_column}' 不存在于数据中"
            )

    if operation == "period_comparison":
        pc_date_column = params["date_column"]
        if pc_date_column not in df.columns:
            return ValidationError(
                layer="L4", message=f"日期列 '{pc_date_column}' 不存在于数据中"
            )
        if not pd.api.types.is_datetime64_any_dtype(df[pc_date_column]):
            return ValidationError(
                layer="L4",
                message=f"日期列 '{pc_date_column}' 的 dtype 为 {df[pc_date_column].dtype}，不是 datetime 类型",
            )
        pc_granularity = params["granularity"]
        pc_comparison_type = params["comparison_type"]
        if pc_granularity == "year" and pc_comparison_type == "mom":
            return ValidationError(
                layer="L4",
                message="年度粒度不支持环比（年环比等同年同比），请使用 comparison_type: yoy",
            )
        pc_group_by = params.get("group_by", [])
        if pc_group_by:
            if len(set(pc_group_by)) != len(pc_group_by):
                return ValidationError(
                    layer="L3", message=f"group_by 包含重复字段: {pc_group_by}"
                )
            for gcol in pc_group_by:
                if gcol not in df.columns:
                    return ValidationError(
                        layer="L4", message=f"分组列 '{gcol}' 不存在于数据中"
                    )

    if operation == "anomaly_detection":
        ad_date_column = params["date_column"]
        if ad_date_column not in df.columns:
            return ValidationError(
                layer="L4", message=f"日期列 '{ad_date_column}' 不存在于数据中"
            )
        if not pd.api.types.is_datetime64_any_dtype(df[ad_date_column]):
            return ValidationError(
                layer="L4",
                message=f"日期列 '{ad_date_column}' 的 dtype 为 {df[ad_date_column].dtype}，不是 datetime 类型",
            )
        ad_granularity = params["granularity"]
        ad_comparison_type = params["comparison_type"]
        if ad_granularity == "year" and ad_comparison_type == "mom":
            return ValidationError(
                layer="L4",
                message="年度粒度不支持环比（年环比等同年同比），请使用 comparison_type: yoy",
            )
        ad_group_by = params.get("group_by", [])
        if ad_group_by:
            if len(set(ad_group_by)) != len(ad_group_by):
                return ValidationError(
                    layer="L3", message=f"group_by 包含重复字段: {ad_group_by}"
                )
            for gcol in ad_group_by:
                if gcol not in df.columns:
                    return ValidationError(
                        layer="L4", message=f"分组列 '{gcol}' 不存在于数据中"
                    )
            from src.whitelist import _ANOMALY_RESERVED_FIELDS
            conflicts = set(ad_group_by) & _ANOMALY_RESERVED_FIELDS
            if conflicts:
                return ValidationError(
                    layer="L4",
                    message=f"group_by 字段 {conflicts} 与异常检测输出字段冲突，请使用其他字段名",
                )

    filters_error = _validate_filters(params.get("filters"), df)
    if filters_error is not None:
        return filters_error

    return None


def validate_plan_content(plan: ValidatedPlan, df: pd.DataFrame) -> Optional[ValidationError]:
    return _validate_plan_content(
        plan.operation, plan.params, plan.output_type, plan.output_format, df
    )


def validate_response(
    response_str: str, df: pd.DataFrame
) -> Union[AskResult, ValidatedPlan, ValidationError]:
    try:
        data = json.loads(response_str)
    except (json.JSONDecodeError, TypeError) as e:
        return ValidationError(layer="L1", message=f"JSON 语法错误: {e}")

    try:
        jsonschema.validate(instance=data, schema=TOP_LEVEL_SCHEMA)
    except jsonschema.ValidationError as e:
        return ValidationError(layer="L2", message=f"Schema 校验失败: {e.message}")

    if data["type"] == "ask":
        return AskResult(message=data["message"])

    operation = data["operation"]
    params = data["params"]
    output = data["output"]
    output_type = output["type"]
    output_format = output["format"]

    error = _validate_plan_content(operation, params, output_type, output_format, df)
    if error is not None:
        return error

    plan_id = str(uuid.uuid4())

    return ValidatedPlan(
        plan_id=plan_id,
        operation=operation,
        params=copy.deepcopy(params),
        output_type=output_type,
        output_format=output_format,
    )