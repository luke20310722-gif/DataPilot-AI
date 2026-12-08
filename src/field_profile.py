"""动态字段画像模块。

根据 DataFrame 的实际结构生成字段画像文本，供 LLM Prompt 使用。
不依赖大模型、不访问网络、不修改输入数据。
"""

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype, is_bool_dtype, is_datetime64_any_dtype

_SENSITIVE_KEYWORDS = (
    "name", "phone", "email", "id_card", "bank", "customer",
    "mobile", "tel", "address", "password", "ssn",
    "姓名", "电话", "邮箱", "身份证", "银行卡", "客户", "地址", "密码",
)

_MAX_SAMPLE_COUNT = 3
_MAX_SAMPLE_CHARS = 50


def _is_sensitive(col_name: str) -> bool:
    col_lower = str(col_name).lower()
    return any(kw in col_lower for kw in _SENSITIVE_KEYWORDS)


def _truncate(value) -> str:
    s = str(value)
    if len(s) > _MAX_SAMPLE_CHARS:
        return s[:_MAX_SAMPLE_CHARS - 3] + "..."
    return s


def _format_samples(series, col_name: str) -> str:
    if _is_sensitive(col_name):
        return "[已脱敏，不展示样例值]"
    sample = series.dropna()
    if len(sample) == 0:
        return "无可用样例"
    unique_vals = sample.unique()[:_MAX_SAMPLE_COUNT]
    return ", ".join(_truncate(v) for v in unique_vals)


def _profile_column(df: pd.DataFrame, col: str) -> str:
    series = df[col]
    row_count = len(df)
    null_count = int(series.isna().sum())
    non_null_count = row_count - null_count
    null_rate = (null_count / row_count) if row_count > 0 else 0.0
    nunique = int(series.nunique(dropna=True))

    lines = [
        f"字段名：{col}",
        f"类型：{series.dtype}",
        f"非空数量：{non_null_count}",
        f"缺失数量：{null_count}",
        f"缺失率：{null_rate:.2%}",
        f"唯一值数：{nunique}",
    ]

    if is_bool_dtype(series):
        lines.append("类型标识：bool")
    elif is_datetime64_any_dtype(series):
        clean = series.dropna()
        if len(clean) > 0:
            lines.append(f"日期范围：{clean.min()} ~ {clean.max()}")
        else:
            lines.append("日期范围：无有效日期")
    elif is_numeric_dtype(series):
        clean = series.dropna()
        clean = clean[np.isfinite(clean)]
        if len(clean) > 0:
            lines.append(f"数值范围：{clean.min()} ~ {clean.max()}")
        else:
            lines.append("数值范围：无有效数值")

    lines.append(f"样例：{_format_samples(series, col)}")

    return "\n".join(lines)


def generate_field_profile(df) -> str:
    """根据 DataFrame 生成字段画像文本。

    每个字段输出字段名、类型、缺失统计、唯一值数、样例值。
    数值列额外输出数值范围，日期列额外输出日期范围。
    敏感字段名不输出样例值。

    Args:
        df: Pandas DataFrame

    Returns:
        字段画像文本，适合直接拼入 LLM Prompt。
    """
    if not isinstance(df, pd.DataFrame):
        return "输入不是 Pandas DataFrame，无法生成字段画像。"

    if len(df.columns) == 0:
        return "DataFrame 无列，无法生成字段画像。"

    blocks = [_profile_column(df, col) for col in df.columns]
    return "\n\n".join(blocks)