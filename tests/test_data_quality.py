import pytest
import pandas as pd
import numpy as np
from src.data_quality import check_data_quality


def test_basic_summary():
    df = pd.DataFrame({"A": [1, 2, 3], "B": ["x", "y", "z"]})
    report = check_data_quality(df)
    assert report["status"] == "ok"
    assert report["summary"]["row_count"] == 3
    assert report["summary"]["column_count"] == 2
    assert report["summary"]["duplicate_row_count"] == 0


def test_missing_values():
    df = pd.DataFrame({"A": [1, None, 3], "B": [np.nan, 2, 3]})
    report = check_data_quality(df)
    cols = {c["name"]: c for c in report["columns"]}
    assert cols["A"]["null_count"] == 1
    assert cols["A"]["non_null_count"] == 2
    assert cols["A"]["null_rate"] == round(1 / 3, 4)
    assert cols["B"]["null_count"] == 1


def test_no_missing_values():
    df = pd.DataFrame({"A": [1, 2, 3], "B": [4, 5, 6]})
    report = check_data_quality(df)
    for c in report["columns"]:
        assert c["null_count"] == 0
        assert c["null_rate"] == 0.0
        assert c["non_null_count"] == 3


def test_empty_dataframe():
    df = pd.DataFrame()
    report = check_data_quality(df)
    assert report["status"] == "empty"
    assert report["summary"]["row_count"] == 0
    assert report["summary"]["column_count"] == 0
    assert report["summary"]["duplicate_row_count"] == 0
    assert report["columns"] == []


def test_duplicate_rows():
    df = pd.DataFrame({"A": [1, 2, 1], "B": ["x", "y", "x"]})
    report = check_data_quality(df)
    assert report["summary"]["duplicate_row_count"] == 1
    dup_warnings = [w for w in report["warnings"] if w["type"] == "duplicate" and w["field"] is None]
    assert len(dup_warnings) == 1
    assert dup_warnings[0]["count"] == 1


def test_row_id_duplicate():
    df = pd.DataFrame({"Row ID": [1, 2, 1], "B": ["x", "y", "z"]})
    report = check_data_quality(df)
    assert report["summary"]["row_id_duplicate_count"] == 1
    rid_warnings = [w for w in report["warnings"] if w["field"] == "Row ID"]
    assert len(rid_warnings) == 1
    assert rid_warnings[0]["count"] == 1


def test_date_all_parseable():
    df = pd.DataFrame({"Order Date": ["2021-01-01", "2021-02-01", "2021-03-01"]})
    report = check_data_quality(df)
    date_warnings = [w for w in report["warnings"] if w["type"] == "date"]
    assert len(date_warnings) == 0


def test_date_partial_unparseable():
    df = pd.DataFrame({"Order Date": ["2021-01-01", "not-a-date", "2021-03-01"]})
    report = check_data_quality(df)
    date_warnings = [w for w in report["warnings"] if w["type"] == "date"]
    assert len(date_warnings) == 1
    assert date_warnings[0]["count"] == 1
    assert date_warnings[0]["field"] == "Order Date"


def test_profit_negative_warning():
    df = pd.DataFrame({"Profit": [100, -50, 200, -30]})
    report = check_data_quality(df)
    profit_warnings = [w for w in report["warnings"] if w["field"] == "Profit" and w["type"] == "business"]
    assert len(profit_warnings) == 1
    assert profit_warnings[0]["count"] == 2
    assert "亏损" in profit_warnings[0]["message"]
    assert profit_warnings[0]["level"] == "info"


def test_postal_code_missing():
    df = pd.DataFrame({"Postal Code": [10024.0, np.nan, np.nan, 94105.0]})
    report = check_data_quality(df)
    postal_warnings = [w for w in report["warnings"] if w["field"] == "Postal Code"]
    assert len(postal_warnings) == 1
    assert postal_warnings[0]["count"] == 2
    assert "标识符" in postal_warnings[0]["message"]


def test_no_business_fields():
    df = pd.DataFrame({"A": [1, 2, 3], "B": [4, 5, 6]})
    report = check_data_quality(df)
    business_warnings = [w for w in report["warnings"] if w["type"] == "business"]
    assert len(business_warnings) == 0


def test_iqr_outliers():
    df = pd.DataFrame({"A": [1, 2, 3, 4, 100]})
    report = check_data_quality(df)
    stat_warnings = [w for w in report["warnings"] if w["type"] == "statistical"]
    assert len(stat_warnings) == 1
    assert stat_warnings[0]["field"] == "A"
    assert stat_warnings[0]["count"] == 1


def test_dataframe_not_mutated():
    df = pd.DataFrame({
        "Order Date": ["2021-01-01", "not-a-date"],
        "Profit": [100, -50],
        "A": [1, 2],
    })
    df_before = df.copy(deep=True)
    check_data_quality(df)
    pd.testing.assert_frame_equal(df, df_before)
    assert df["Order Date"].dtype == df_before["Order Date"].dtype


def test_bool_not_numeric():
    df = pd.DataFrame({"flag": [True, False, True, False, True, True]})
    report = check_data_quality(df)
    stat_warnings = [w for w in report["warnings"] if w["type"] == "statistical"]
    assert len(stat_warnings) == 0
    cols = {c["name"]: c for c in report["columns"]}
    assert "bool" in cols["flag"]["dtype"]


def test_edge_all_same_values():
    df = pd.DataFrame({"A": [5, 5, 5, 5, 5]})
    report = check_data_quality(df)
    stat_warnings = [w for w in report["warnings"] if w["type"] == "statistical"]
    assert len(stat_warnings) == 0


def test_edge_all_null_column():
    df = pd.DataFrame({"A": [np.nan, np.nan, np.nan, np.nan, np.nan]})
    report = check_data_quality(df)
    stat_warnings = [w for w in report["warnings"] if w["type"] == "statistical"]
    assert len(stat_warnings) == 0
    cols = {c["name"]: c for c in report["columns"]}
    assert cols["A"]["null_count"] == 5
    assert cols["A"]["null_rate"] == 1.0

def test_date_mixed_null_and_unparseable():
    df = pd.DataFrame({"Order Date": ["2021-01-01", None, np.nan, "bad-date", "2021-03-01"]})
    df_before = df.copy(deep=True)
    report = check_data_quality(df)
    date_warnings = [w for w in report["warnings"] if w["type"] == "date"]
    assert len(date_warnings) == 1
    assert date_warnings[0]["count"] == 1
    assert "非空" in date_warnings[0]["message"]
    pd.testing.assert_frame_equal(df, df_before)


def test_date_all_null():
    df = pd.DataFrame({"Order Date": [None, np.nan, None]})
    report = check_data_quality(df)
    date_warnings = [w for w in report["warnings"] if w["type"] == "date"]
    assert len(date_warnings) == 0


def test_date_all_unparseable():
    df = pd.DataFrame({"Order Date": ["bad", "xxx", "nope"]})
    report = check_data_quality(df)
    date_warnings = [w for w in report["warnings"] if w["type"] == "date"]
    assert len(date_warnings) == 1
    assert date_warnings[0]["count"] == 3


def test_iqr_with_infinity():
    df = pd.DataFrame({"A": [1, 2, 3, 4, 5, 100, np.inf, -np.inf]})
    df_before = df.copy(deep=True)
    report = check_data_quality(df)
    stat_warnings = [w for w in report["warnings"] if w["type"] == "statistical"]
    assert len(stat_warnings) == 1
    assert stat_warnings[0]["field"] == "A"
    assert stat_warnings[0]["count"] == 1
    pd.testing.assert_frame_equal(df, df_before)


def test_iqr_inf_filtered_too_few():
    df = pd.DataFrame({"A": [1, 2, np.inf, -np.inf]})
    report = check_data_quality(df)
    stat_warnings = [w for w in report["warnings"] if w["type"] == "statistical"]
    assert len(stat_warnings) == 0


def test_iqr_finite_values_still_detected():
    df = pd.DataFrame({"A": [1, 2, 3, 4, 100, np.inf, -np.inf]})
    report = check_data_quality(df)
    stat_warnings = [w for w in report["warnings"] if w["type"] == "statistical"]
    assert len(stat_warnings) == 1
    assert stat_warnings[0]["count"] == 1

def test_date_non_superstore_field_with_mixed_values():
    """非 Superstore 日期字段（业务日期）含正常日期、错误和空值时正确告警。"""
    df = pd.DataFrame({"业务日期": ["2023-01-15", "bad-date", None, "2023-03-01"]})
    report = check_data_quality(df)
    date_warnings = [w for w in report["warnings"] if w["type"] == "date"]
    assert len(date_warnings) == 1
    assert date_warnings[0]["field"] == "业务日期"
    assert date_warnings[0]["count"] == 1


def test_date_high_failure_rate_still_checked():
    """日期关键词字段大比例解析失败时仍被识别和告警。"""
    df = pd.DataFrame({"签约日期": ["bad", "xxx", "nope", "2023-01-01"]})
    report = check_data_quality(df)
    date_warnings = [w for w in report["warnings"] if w["type"] == "date"]
    assert len(date_warnings) == 1
    assert date_warnings[0]["field"] == "签约日期"
    assert date_warnings[0]["count"] == 3


def test_text_column_not_misidentified_as_date():
    """普通文本列不会被误报为日期列。"""
    df = pd.DataFrame({"备注": ["正常", "异常", "待处理", "已完成"]})
    report = check_data_quality(df)
    date_warnings = [w for w in report["warnings"] if w["type"] == "date"]
    assert len(date_warnings) == 0


def test_datetime64_column_not_reparsed():
    """datetime64 日期列不重复进行字符串解析检查。"""
    df = pd.DataFrame({"Order Date": pd.to_datetime(["2021-01-01", "2021-02-01", "2021-03-01"])})
    report = check_data_quality(df)
    date_warnings = [w for w in report["warnings"] if w["type"] == "date"]
    assert len(date_warnings) == 0


def test_date_null_not_counted_as_invalid():
    """原始空值不计入解析失败数量。"""
    df = pd.DataFrame({"业务日期": ["2023-01-15", None, np.nan, "bad-date", None]})
    report = check_data_quality(df)
    date_warnings = [w for w in report["warnings"] if w["type"] == "date"]
    assert len(date_warnings) == 1
    assert date_warnings[0]["count"] == 1