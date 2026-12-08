import pytest
import pandas as pd
import numpy as np
from src.field_profile import generate_field_profile


def test_empty_dataframe():
    df = pd.DataFrame()
    result = generate_field_profile(df)
    assert "无列" in result


def test_zero_rows_with_columns():
    df = pd.DataFrame({"A": [], "B": []})
    result = generate_field_profile(df)
    assert "字段名：A" in result
    assert "字段名：B" in result
    assert "非空数量：0" in result
    assert "唯一值数：0" in result


def test_numeric_column_range():
    df = pd.DataFrame({"价格": [100, 200, 300]})
    result = generate_field_profile(df)
    assert "数值范围：100 ~ 300" in result
    assert "样例：100, 200, 300" in result


def test_numeric_all_nan():
    df = pd.DataFrame({"空列": [np.nan, np.nan, np.nan]})
    result = generate_field_profile(df)
    assert "数值范围：无有效数值" in result
    assert "缺失率：100.00%" in result


def test_numeric_with_inf():
    df = pd.DataFrame({"含inf": [1.0, np.inf, -np.inf, 5.0]})
    result = generate_field_profile(df)
    assert "数值范围：1.0 ~ 5.0" in result


def test_bool_column():
    df = pd.DataFrame({"是否成交": [True, False, True]})
    result = generate_field_profile(df)
    assert "类型标识：bool" in result
    assert "数值范围" not in result


def test_datetime_column():
    dates = pd.to_datetime(["2023-01-15", "2023-03-10", "2023-02-20"])
    df = pd.DataFrame({"日期": dates})
    result = generate_field_profile(df)
    assert "日期范围" in result
    assert "2023-01-15" in result
    assert "2023-03-10" in result


def test_string_column():
    df = pd.DataFrame({"城市": ["北京", "上海", "广州"]})
    result = generate_field_profile(df)
    assert "样例：北京, 上海, 广州" in result
    assert "数值范围" not in result
    assert "日期范围" not in result


def test_high_cardinality():
    df = pd.DataFrame({"编号": list(range(1000))})
    result = generate_field_profile(df)
    assert "唯一值数：1000" in result
    assert "数值范围：0 ~ 999" in result


def test_sensitive_field_name():
    df = pd.DataFrame({"客户姓名": ["张三", "李四", "王五"]})
    result = generate_field_profile(df)
    assert "已脱敏" in result
    assert "张三" not in result


def test_all_null_column():
    df = pd.DataFrame({"全空": [None, None, None]})
    result = generate_field_profile(df)
    assert "缺失率：100.00%" in result
    assert "无可用样例" in result


def test_dataframe_not_mutated():
    df = pd.DataFrame({"A": [1, 2, 3], "B": ["x", "y", "z"]})
    df_before = df.copy(deep=True)
    generate_field_profile(df)
    pd.testing.assert_frame_equal(df, df_before)


def test_invalid_input():
    result = generate_field_profile("not a dataframe")
    assert "不是 Pandas DataFrame" in result


def test_sample_truncation_49_chars():
    s = "A" * 49
    df = pd.DataFrame({"长文本": [s]})
    result = generate_field_profile(df)
    assert s in result
    assert "..." not in result


def test_sample_truncation_50_chars():
    s = "A" * 50
    df = pd.DataFrame({"长文本": [s]})
    result = generate_field_profile(df)
    assert s in result
    assert "..." not in result


def test_sample_truncation_51_chars():
    s = "B" * 51
    df = pd.DataFrame({"长文本": [s]})
    result = generate_field_profile(df)
    assert "..." in result
    sample_part = result.split("样例：")[1].strip()
    assert len(sample_part) == 50


def test_sample_truncation_100_chars():
    s = "C" * 100
    df = pd.DataFrame({"长文本": [s]})
    result = generate_field_profile(df)
    assert "..." in result
    assert s not in result
    sample_part = result.split("样例：")[1].strip()
    assert len(sample_part) == 50


def test_multiple_columns():
    df = pd.DataFrame({
        "成交日期": pd.to_datetime(["2023-01-15", "2023-02-20"]),
        "金额": [100, 200],
        "城市": ["北京", "上海"],
    })
    result = generate_field_profile(df)
    assert "字段名：成交日期" in result
    assert "字段名：金额" in result
    assert "字段名：城市" in result
    assert result.index("字段名：成交日期") < result.index("字段名：金额")
    assert result.index("字段名：金额") < result.index("字段名：城市")


def test_null_rate_calculation():
    df = pd.DataFrame({"A": [1, None, 3, None, 5]})
    result = generate_field_profile(df)
    assert "缺失数量：2" in result
    assert "缺失率：40.00%" in result