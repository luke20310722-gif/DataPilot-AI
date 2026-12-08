"""数据质量检查模块。

输入 Pandas DataFrame，输出结构化质量报告。
不依赖大模型、不访问网络、不修改输入数据。
"""

import re

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype, is_bool_dtype

_DATE_NAME_KEYWORDS_EN = ("date", "time")
_DATE_NAME_KEYWORDS_CN = ("日期", "时间")


def _has_date_keyword(col_name):
    """判断字段名是否包含日期/时间关键词。

    英文关键词按独立单词匹配，中文关键词按子串匹配。
    """
    col_lower = str(col_name).lower()
    tokens = [t for t in re.split(r'[^a-z0-9]+', col_lower) if t]
    if any(kw in tokens for kw in _DATE_NAME_KEYWORDS_EN):
        return True
    if any(kw in col_lower for kw in _DATE_NAME_KEYWORDS_CN):
        return True
    return False


def _is_date_like_column(col_name, series):
    """判断列是否可能是日期类型，用于质量检查范围识别。

    字段名含日期关键词时始终纳入检查（即使解析成功率低）。
    字段名无关键词时，要求样本解析成功率 >= 0.95 才纳入。
    datetime64 列已转换完毕，不纳入字符串解析检查。
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        return False
    if not pd.api.types.is_object_dtype(series) and not pd.api.types.is_string_dtype(series):
        return False

    if _has_date_keyword(col_name):
        return True

    sample = series.dropna()
    if len(sample) == 0:
        return False
    sample = sample.head(50)

    parsed = pd.to_datetime(sample, errors="coerce")
    valid_ratio = parsed.notna().sum() / len(sample)
    if valid_ratio < 0.95:
        return False

    all_numeric_str = sample.astype(str).str.match(r'^\d+$').all()
    if all_numeric_str:
        return False

    return True


def check_data_quality(df: pd.DataFrame) -> dict:
    """对 Pandas DataFrame 执行数据质量检查，返回结构化报告。

    返回结构:
        summary: 行数、字段数、重复记录数等基础概况。
        columns: 各字段的数据类型、缺失数量、缺失率。
        warnings: 业务警告、统计异常提示、重复、日期问题。
        status: "ok" | "empty" | "error"
    """
    if not isinstance(df, pd.DataFrame):
        return {
            "summary": {},
            "columns": [],
            "warnings": [],
            "status": "error",
            "message": "输入不是 Pandas DataFrame",
        }

    summary = _check_summary(df)
    columns = _check_missing(df)
    warnings = []
    warnings.extend(_check_duplicates(df))
    warnings.extend(_check_dates(df))
    warnings.extend(_check_business_rules(df))
    warnings.extend(_check_numeric_outliers(df))

    status = "empty" if len(df) == 0 else "ok"

    return {
        "summary": summary,
        "columns": columns,
        "warnings": warnings,
        "status": status,
    }


def _check_summary(df: pd.DataFrame) -> dict:
    """基础数据概况：行数、字段数、重复记录数。"""
    row_count = len(df)
    column_count = len(df.columns)
    duplicate_row_count = int(df.duplicated().sum()) if row_count > 0 else 0

    row_id_duplicate_count = None
    if "Row ID" in df.columns and row_count > 0:
        row_id_duplicate_count = int(df["Row ID"].duplicated().sum())

    return {
        "row_count": row_count,
        "column_count": column_count,
        "duplicate_row_count": duplicate_row_count,
        "row_id_duplicate_count": row_id_duplicate_count,
    }


def _check_missing(df: pd.DataFrame) -> list:
    """逐字段统计缺失值。"""
    result = []
    row_count = len(df)
    for col in df.columns:
        null_count = int(df[col].isna().sum())
        non_null_count = row_count - null_count
        null_rate = (null_count / row_count) if row_count > 0 else 0.0
        result.append({
            "name": col,
            "dtype": str(df[col].dtype),
            "non_null_count": non_null_count,
            "null_count": null_count,
            "null_rate": round(null_rate, 4),
        })
    return result


def _check_duplicates(df: pd.DataFrame) -> list:
    """检查完全重复记录和 Row ID 重复。"""
    warnings = []
    row_count = len(df)
    if row_count == 0:
        return warnings

    dup_count = int(df.duplicated().sum())
    if dup_count > 0:
        warnings.append({
            "type": "duplicate",
            "level": "warning",
            "field": None,
            "message": f"存在 {dup_count} 条完全重复记录",
            "count": dup_count,
            "rate": round(dup_count / row_count, 4),
        })

    if "Row ID" in df.columns:
        rid_dup = int(df["Row ID"].duplicated().sum())
        if rid_dup > 0:
            warnings.append({
                "type": "duplicate",
                "level": "warning",
                "field": "Row ID",
                "message": f"Row ID 字段存在 {rid_dup} 个重复值",
                "count": rid_dup,
                "rate": round(rid_dup / row_count, 4),
            })

    return warnings


def _check_dates(df: pd.DataFrame) -> list:
    """对动态识别的日期列检查可解析比例。"""
    warnings = []
    row_count = len(df)
    if row_count == 0:
        return warnings

    for col in df.columns:
        if not _is_date_like_column(col, df[col]):
            continue
        original_null = int(df[col].isna().sum())
        parsed = pd.to_datetime(df[col], errors="coerce")
        valid_count = int(parsed.notna().sum())
        invalid_count = row_count - original_null - valid_count
        if invalid_count > 0:
            warnings.append({
                "type": "date",
                "level": "warning",
                "field": col,
                "message": f"{col} 有 {invalid_count} 条非空记录无法解析为日期",
                "count": invalid_count,
                "rate": round(invalid_count / row_count, 4),
            })

    return warnings


def _check_business_rules(df: pd.DataFrame) -> list:
    """业务规则检查：Profit 负值、Postal Code 缺失。"""
    warnings = []
    row_count = len(df)
    if row_count == 0:
        return warnings

    if "Profit" in df.columns and is_numeric_dtype(df["Profit"]) and not is_bool_dtype(df["Profit"]):
        neg_count = int((df["Profit"] < 0).sum())
        if neg_count > 0:
            warnings.append({
                "type": "business",
                "level": "info",
                "field": "Profit",
                "message": f"Profit 存在 {neg_count} 条负利润记录（亏损），属于正常经营现象，非数据错误",
                "count": neg_count,
                "rate": round(neg_count / row_count, 4),
            })

    if "Postal Code" in df.columns:
        missing_count = int(df["Postal Code"].isna().sum())
        if missing_count > 0:
            warnings.append({
                "type": "business",
                "level": "info",
                "field": "Postal Code",
                "message": f"Postal Code 存在 {missing_count} 条缺失，该字段为标识符，不建议填充或作为数值求和",
                "count": missing_count,
                "rate": round(missing_count / row_count, 4),
            })

    return warnings


def _check_numeric_outliers(df: pd.DataFrame) -> list:
    """基于 IQR 的数值异常值提示。

    - 只针对数值列，排除布尔列。
    - 空值不计入，全空列跳过。
    - 全相同值（IQR=0）跳过。
    - 数据量少于 4 条跳过。
    - 仅标记为统计异常提示，不代表数据错误。
    """
    warnings = []
    row_count = len(df)
    if row_count < 4:
        return warnings

    for col in df.columns:
        if not is_numeric_dtype(df[col]) or is_bool_dtype(df[col]):
            continue
        series = df[col].dropna()
        series = series[np.isfinite(series)]
        if len(series) < 4:
            continue
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_count = int(((series < lower) | (series > upper)).sum())
        if outlier_count > 0:
            warnings.append({
                "type": "statistical",
                "level": "info",
                "field": col,
                "message": f"{col} 检测到 {outlier_count} 个统计异常值（IQR 方法），仅为提示，不代表数据错误",
                "count": outlier_count,
                "rate": round(outlier_count / row_count, 4),
            })

    return warnings