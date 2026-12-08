import json
import pytest
import pandas as pd
from src.validators import validate_response, ValidatedPlan, ValidationError
from src.whitelist import execute_plan, ResultLimitError


@pytest.fixture
def df():
    d = pd.read_csv("data/superstore_clean.csv", encoding="utf-8-sig")
    for col in ("Order Date", "Ship Date"):
        d[col] = pd.to_datetime(d[col], errors="coerce")
    return d


def _make_plan(operation, params, output_type, output_format, d):
    js = json.dumps({
        "type": "plan",
        "operation": operation,
        "params": params,
        "output": {"type": output_type, "format": output_format},
    })
    r = validate_response(js, d)
    assert isinstance(r, ValidatedPlan), f"Expected ValidatedPlan, got {type(r).__name__}: {r}"
    return r


def _try_plan(operation, params, output_type, output_format, d):
    js = json.dumps({
        "type": "plan",
        "operation": operation,
        "params": params,
        "output": {"type": output_type, "format": output_format},
    })
    return validate_response(js, d)


def test_filter_2014_sales(df):
    plan = _make_plan("aggregate", {
        "agg": "sum", "column": "Sales",
        "filters": [{"field": "Order Date", "operator": "between", "value": ["2014-01-01", "2014-12-31"]}],
    }, "number", "json", df)
    result = execute_plan(plan, df)
    expected = df[df["Order Date"].dt.year == 2014]["Sales"].sum()
    assert result["data"] == pytest.approx(expected, rel=1e-6)
    assert result["data"] == pytest.approx(4299865.87056, rel=1e-6)


def test_filter_2024_no_match(df):
    plan = _make_plan("aggregate", {
        "agg": "sum", "column": "Sales",
        "filters": [{"field": "Order Date", "operator": "between", "value": ["2024-01-01", "2024-12-31"]}],
    }, "number", "json", df)
    result = execute_plan(plan, df)
    assert result["data"] is None
    assert len(df[df["Order Date"].dt.year == 2024]) == 0


def test_filter_2014_furniture(df):
    plan = _make_plan("aggregate", {
        "agg": "sum", "column": "Sales",
        "filters": [
            {"field": "Order Date", "operator": "between", "value": ["2014-01-01", "2014-12-31"]},
            {"field": "Category", "operator": "eq", "value": "Furniture"},
        ],
    }, "number", "json", df)
    result = execute_plan(plan, df)
    expected = df[(df["Order Date"].dt.year == 2014) & (df["Category"] == "Furniture")]["Sales"].sum()
    assert result["data"] == pytest.approx(expected, rel=1e-6)
    assert result["data"] == pytest.approx(1378055.6908, rel=1e-6)


def test_filter_east_region(df):
    plan = _make_plan("aggregate", {
        "agg": "sum", "column": "Sales",
        "filters": [{"field": "Region", "operator": "eq", "value": "East"}],
    }, "number", "json", df)
    result = execute_plan(plan, df)
    expected = df[df["Region"] == "East"]["Sales"].sum()
    assert result["data"] == pytest.approx(expected, rel=1e-6)
    assert result["data"] == pytest.approx(678781.24, rel=1e-6)


def test_filter_multiple_and(df):
    plan = _make_plan("aggregate", {
        "agg": "sum", "column": "Sales",
        "filters": [
            {"field": "Order Date", "operator": "between", "value": ["2014-01-01", "2014-12-31"]},
            {"field": "Region", "operator": "eq", "value": "East"},
            {"field": "Category", "operator": "eq", "value": "Furniture"},
        ],
    }, "number", "json", df)
    result = execute_plan(plan, df)
    mask = (df["Order Date"].dt.year == 2014) & (df["Region"] == "East") & (df["Category"] == "Furniture")
    expected = df[mask]["Sales"].sum()
    assert result["data"] == pytest.approx(expected, rel=1e-6)


def test_between_bounds_reversed(df):
    r = _try_plan("aggregate", {
        "agg": "sum", "column": "Sales",
        "filters": [{"field": "Order Date", "operator": "between", "value": ["2014-12-31", "2014-01-01"]}],
    }, "number", "json", df)
    assert isinstance(r, ValidationError)
    assert r.layer == "L4"
    assert "上界" in r.message or "下界" in r.message


def test_invalid_date_value(df):
    r = _try_plan("aggregate", {
        "agg": "sum", "column": "Sales",
        "filters": [{"field": "Order Date", "operator": "eq", "value": "not-a-date"}],
    }, "number", "json", df)
    assert isinstance(r, ValidationError)
    assert r.layer == "L4"
    assert "日期" in r.message or "解析" in r.message


def test_numeric_col_string_value(df):
    r = _try_plan("aggregate", {
        "agg": "sum", "column": "Sales",
        "filters": [{"field": "Sales", "operator": "gt", "value": "abc"}],
    }, "number", "json", df)
    assert isinstance(r, ValidationError)
    assert r.layer == "L4"


def test_in_mixed_types(df):
    r = _try_plan("aggregate", {
        "agg": "sum", "column": "Sales",
        "filters": [{"field": "Sales", "operator": "in", "value": [100, "abc", 200]}],
    }, "number", "json", df)
    assert isinstance(r, ValidationError)
    assert r.layer == "L4"


def test_bool_col_comparison_restriction():
    d = pd.DataFrame({"flag": [True, False, True], "val": [1.0, 2.0, 3.0]})
    r = _try_plan("aggregate", {
        "agg": "sum", "column": "val",
        "filters": [{"field": "flag", "operator": "gt", "value": 0}],
    }, "number", "json", d)
    assert isinstance(r, ValidationError)
    assert r.layer == "L4"
    assert "bool" in r.message


def test_empty_and_missing_filters_compatible(df):
    plan1 = _make_plan("aggregate", {"agg": "sum", "column": "Sales"}, "number", "json", df)
    result1 = execute_plan(plan1, df)
    plan2 = _make_plan("aggregate", {"agg": "sum", "column": "Sales", "filters": []}, "number", "json", df)
    result2 = execute_plan(plan2, df)
    expected = df["Sales"].sum()
    assert result1["data"] == pytest.approx(expected, rel=1e-6)
    assert result2["data"] == pytest.approx(expected, rel=1e-6)


def test_original_df_not_modified(df):
    df_original = df.copy()
    plan = _make_plan("aggregate", {
        "agg": "sum", "column": "Sales",
        "filters": [{"field": "Region", "operator": "eq", "value": "East"}],
    }, "number", "json", df)
    execute_plan(plan, df)
    pd.testing.assert_frame_equal(df, df_original)


def test_all_four_ops_support_filters(df):
    plan_agg = _make_plan("aggregate", {
        "agg": "sum", "column": "Sales",
        "filters": [{"field": "Region", "operator": "eq", "value": "East"}],
    }, "number", "json", df)
    r_agg = execute_plan(plan_agg, df)
    e_agg = df[df["Region"] == "East"]["Sales"].sum()
    assert r_agg["data"] == pytest.approx(e_agg, rel=1e-6)

    plan_gb = _make_plan("groupby_agg", {
        "group_by": ["Category"], "agg": "sum", "column": "Sales",
        "filters": [{"field": "Order Date", "operator": "between", "value": ["2014-01-01", "2014-12-31"]}],
    }, "table", "dataframe", df)
    r_gb = execute_plan(plan_gb, df)
    df_2014 = df[df["Order Date"].dt.year == 2014]
    e_gb = df_2014.groupby("Category")["Sales"].sum().reset_index()
    pd.testing.assert_frame_equal(
        r_gb["data"].sort_values("Category").reset_index(drop=True),
        e_gb.sort_values("Category").reset_index(drop=True),
    )

    plan_dgb = _make_plan("date_groupby_agg", {
        "date_column": "Order Date", "granularity": "year", "agg": "sum", "column": "Sales",
        "filters": [{"field": "Region", "operator": "eq", "value": "East"}],
    }, "table", "dataframe", df)
    r_dgb = execute_plan(plan_dgb, df)
    df_east = df[df["Region"] == "East"]
    e_dgb = df_east.groupby(df_east["Order Date"].dt.year)["Sales"].sum().reset_index()
    e_dgb = e_dgb.rename(columns={"Order Date": "year"})
    e_dgb = e_dgb.sort_values("year").reset_index(drop=True)
    pd.testing.assert_frame_equal(r_dgb["data"], e_dgb)

    plan_nu = _make_plan("groupby_nunique_topn", {
        "group_by": ["Region"], "count_column": "Order ID", "top_n": 5,
        "filters": [{"field": "Order Date", "operator": "between", "value": ["2014-01-01", "2014-12-31"]}],
    }, "table", "dataframe", df)
    r_nu = execute_plan(plan_nu, df)
    e_nu = df_2014.groupby("Region")["Order ID"].nunique().reset_index()
    e_nu.columns = ["Region", "Order ID_nunique"]
    e_nu = e_nu.sort_values("Order ID_nunique", ascending=False).head(5).reset_index(drop=True)
    pd.testing.assert_frame_equal(r_nu["data"], e_nu)


def test_groupby_sum_all_nan_group_returns_nan():
    """某分组全 NaN 时 sum 返回 NaN 而非 0.0。"""
    d = pd.DataFrame({"Cat": ["A", "A", "B", "B"], "Val": [1.0, 2.0, float("nan"), float("nan")]})
    plan = _make_plan("groupby_agg", {
        "group_by": ["Cat"], "agg": "sum", "column": "Val",
    }, "table", "dataframe", d)
    result = execute_plan(plan, d)
    row_b = result["data"][result["data"]["Cat"] == "B"].iloc[0]
    assert pd.isna(row_b["Val"])


def test_groupby_sum_partial_nan_sums_valid():
    """某分组部分 NaN 时 sum 跳过 NaN 正常求和。"""
    d = pd.DataFrame({"Cat": ["A", "A", "A"], "Val": [1.0, float("nan"), 2.0]})
    plan = _make_plan("groupby_agg", {
        "group_by": ["Cat"], "agg": "sum", "column": "Val",
    }, "table", "dataframe", d)
    result = execute_plan(plan, d)
    assert result["data"].iloc[0]["Val"] == 3.0


def test_groupby_sum_real_zero_stays_zero():
    """真实零值分组的 sum 仍为 0.0。"""
    d = pd.DataFrame({"Cat": ["A", "A"], "Val": [0.0, 0.0]})
    plan = _make_plan("groupby_agg", {
        "group_by": ["Cat"], "agg": "sum", "column": "Val",
    }, "table", "dataframe", d)
    result = execute_plan(plan, d)
    assert result["data"].iloc[0]["Val"] == 0.0


def test_groupby_sum_cancel_out_stays_zero():
    """正负数抵消的分组 sum 仍为 0.0。"""
    d = pd.DataFrame({"Cat": ["A", "A"], "Val": [1.0, -1.0]})
    plan = _make_plan("groupby_agg", {
        "group_by": ["Cat"], "agg": "sum", "column": "Val",
    }, "table", "dataframe", d)
    result = execute_plan(plan, d)
    assert result["data"].iloc[0]["Val"] == 0.0


def test_groupby_multi_key_all_nan_group_returns_nan():
    """多个分组字段时全 NaN 分组也能正确识别。"""
    d = pd.DataFrame({
        "Cat": ["A", "A", "B", "B"],
        "Region": ["East", "East", "West", "West"],
        "Val": [1.0, 2.0, float("nan"), float("nan")],
    })
    plan = _make_plan("groupby_agg", {
        "group_by": ["Cat", "Region"], "agg": "sum", "column": "Val",
    }, "table", "dataframe", d)
    result = execute_plan(plan, d)
    row_bw = result["data"][(result["data"]["Cat"] == "B") & (result["data"]["Region"] == "West")].iloc[0]
    assert pd.isna(row_bw["Val"])


def test_date_groupby_sum_all_nan_year_returns_nan():
    """某年份全 NaN 时 date_groupby sum 返回 NaN 而非 0.0。"""
    d = pd.DataFrame({
        "Date": pd.to_datetime(["2011-01-01", "2011-02-01", "2012-01-01", "2012-02-01"]),
        "Val": [1.0, 2.0, float("nan"), float("nan")],
    })
    plan = _make_plan("date_groupby_agg", {
        "date_column": "Date", "granularity": "year", "agg": "sum", "column": "Val",
    }, "table", "dataframe", d)
    result = execute_plan(plan, d)
    row_2012 = result["data"][result["data"]["year"] == 2012].iloc[0]
    assert pd.isna(row_2012["Val"])


def test_date_groupby_sum_partial_nan_sums_valid():
    """部分 NaN 年份仍正确跳过 NaN 求和。"""
    d = pd.DataFrame({
        "Date": pd.to_datetime(["2011-01-01", "2011-02-01", "2011-03-01"]),
        "Val": [1.0, float("nan"), 2.0],
    })
    plan = _make_plan("date_groupby_agg", {
        "date_column": "Date", "granularity": "year", "agg": "sum", "column": "Val",
    }, "table", "dataframe", d)
    result = execute_plan(plan, d)
    assert result["data"].iloc[0]["Val"] == 3.0


def test_date_groupby_sum_real_zero_stays_zero():
    """真实零值年份的 sum 仍为 0.0。"""
    d = pd.DataFrame({
        "Date": pd.to_datetime(["2011-01-01", "2011-02-01"]),
        "Val": [0.0, 0.0],
    })
    plan = _make_plan("date_groupby_agg", {
        "date_column": "Date", "granularity": "year", "agg": "sum", "column": "Val",
    }, "table", "dataframe", d)
    result = execute_plan(plan, d)
    assert result["data"].iloc[0]["Val"] == 0.0


def test_filter_error_no_fallback(df):
    r = _try_plan("aggregate", {
        "agg": "sum", "column": "Sales",
        "filters": [{"field": "NonExistent", "operator": "eq", "value": "x"}],
    }, "number", "json", df)
    assert isinstance(r, ValidationError)
    assert r.layer == "L4"
    assert "不存在" in r.message


def test_empty_filter_aggregate_not_zero(df):
    plan_sum = _make_plan("aggregate", {
        "agg": "sum", "column": "Sales",
        "filters": [{"field": "Order Date", "operator": "between", "value": ["2099-01-01", "2099-12-31"]}],
    }, "number", "json", df)
    r_sum = execute_plan(plan_sum, df)
    assert r_sum["data"] is None

    plan_count = _make_plan("aggregate", {
        "agg": "count", "column": "Sales",
        "filters": [{"field": "Order Date", "operator": "between", "value": ["2099-01-01", "2099-12-31"]}],
    }, "number", "json", df)
    r_count = execute_plan(plan_count, df)
    assert r_count["data"] is None


def test_legitimate_zero_result():
    d = pd.DataFrame({"Category": ["A", "B"], "Value": [1.0, -1.0]})
    plan = _make_plan("aggregate", {
        "agg": "sum", "column": "Value", "filters": [],
    }, "number", "json", d)
    result = execute_plan(plan, d)
    assert result["data"] == 0.0

    plan2 = _make_plan("aggregate", {
        "agg": "sum", "column": "Value",
        "filters": [{"field": "Category", "operator": "in", "value": ["A", "B"]}],
    }, "number", "json", d)
    result2 = execute_plan(plan2, d)
    assert result2["data"] == 0.0


def test_sum_all_nan_returns_nan():
    """全 NaN 列 sum 返回 NaN 而非 0.0。"""
    d = pd.DataFrame({"Category": ["A", "B"], "Value": [float("nan"), float("nan")]})
    plan = _make_plan("aggregate", {
        "agg": "sum", "column": "Value", "filters": [],
    }, "number", "json", d)
    result = execute_plan(plan, d)
    assert pd.isna(result["data"])


def test_sum_partial_nan_sums_valid_only():
    """部分 NaN 列 sum 跳过 NaN，正常计算有效数值。"""
    d = pd.DataFrame({"Category": ["A", "B", "C"], "Value": [1.0, float("nan"), 2.0]})
    plan = _make_plan("aggregate", {
        "agg": "sum", "column": "Value", "filters": [],
    }, "number", "json", d)
    result = execute_plan(plan, d)
    assert result["data"] == 3.0


def test_sum_all_zero_returns_zero():
    """有效数值全为零时 sum 返回 0.0。"""
    d = pd.DataFrame({"Category": ["A", "B"], "Value": [0.0, 0.0]})
    plan = _make_plan("aggregate", {
        "agg": "sum", "column": "Value", "filters": [],
    }, "number", "json", d)
    result = execute_plan(plan, d)
    assert result["data"] == 0.0


def test_count_all_nan_returns_zero():
    """全 NaN 列 count 返回 0（非空值计数）。"""
    d = pd.DataFrame({"Category": ["A", "B"], "Value": [float("nan"), float("nan")]})
    plan = _make_plan("aggregate", {
        "agg": "count", "column": "Value", "filters": [],
    }, "number", "json", d)
    result = execute_plan(plan, d)
    assert result["data"] == 0


def test_string_col_eq_int_rejected(df):
    """Region + eq + 整数值：拒绝。"""
    r = _try_plan("aggregate", {
        "agg": "sum", "column": "Sales",
        "filters": [{"field": "Region", "operator": "eq", "value": 123}],
    }, "number", "json", df)
    assert isinstance(r, ValidationError)
    assert r.layer == "L4"
    assert "字符串" in r.message


def test_string_col_ne_int_rejected(df):
    """Region + ne + 整数值：拒绝。"""
    r = _try_plan("aggregate", {
        "agg": "sum", "column": "Sales",
        "filters": [{"field": "Region", "operator": "ne", "value": 123}],
    }, "number", "json", df)
    assert isinstance(r, ValidationError)
    assert r.layer == "L4"
    assert "字符串" in r.message


def test_string_col_eq_bool_rejected(df):
    """Region + eq + 布尔值：拒绝。"""
    r = _try_plan("aggregate", {
        "agg": "sum", "column": "Sales",
        "filters": [{"field": "Region", "operator": "eq", "value": True}],
    }, "number", "json", df)
    assert isinstance(r, ValidationError)
    assert r.layer == "L4"
    assert "字符串" in r.message


def test_string_col_ne_float_rejected(df):
    """Region + ne + 浮点值：拒绝。"""
    r = _try_plan("aggregate", {
        "agg": "sum", "column": "Sales",
        "filters": [{"field": "Region", "operator": "ne", "value": 1.5}],
    }, "number", "json", df)
    assert isinstance(r, ValidationError)
    assert r.layer == "L4"
    assert "字符串" in r.message


def test_string_col_in_mixed_int_rejected(df):
    """Region + in + 混合字符串和整数：拒绝。"""
    r = _try_plan("aggregate", {
        "agg": "sum", "column": "Sales",
        "filters": [{"field": "Region", "operator": "in", "value": ["East", 123]}],
    }, "number", "json", df)
    assert isinstance(r, ValidationError)
    assert r.layer == "L4"
    assert "字符串" in r.message


def test_string_col_in_mixed_bool_rejected(df):
    """Region + in + 混合字符串和布尔值：拒绝。"""
    r = _try_plan("aggregate", {
        "agg": "sum", "column": "Sales",
        "filters": [{"field": "Region", "operator": "in", "value": ["East", True]}],
    }, "number", "json", df)
    assert isinstance(r, ValidationError)
    assert r.layer == "L4"
    assert "字符串" in r.message


def test_string_col_in_all_strings_pass(df):
    """Region + in + 全部字符串：通过。"""
    plan = _make_plan("aggregate", {
        "agg": "sum", "column": "Sales",
        "filters": [{"field": "Region", "operator": "in", "value": ["East", "West", "Central"]}],
    }, "number", "json", df)
    result = execute_plan(plan, df)
    expected = df[df["Region"].isin(["East", "West", "Central"])]["Sales"].sum()
    assert result["data"] == pytest.approx(expected, rel=1e-6)


def test_string_col_eq_valid_string_pass(df):
    """Region + eq + 合法字符串：通过。"""
    plan = _make_plan("aggregate", {
        "agg": "sum", "column": "Sales",
        "filters": [{"field": "Region", "operator": "eq", "value": "East"}],
    }, "number", "json", df)
    result = execute_plan(plan, df)
    expected = df[df["Region"] == "East"]["Sales"].sum()
    assert result["data"] == pytest.approx(expected, rel=1e-6)


def test_string_col_ne_valid_string_pass(df):
    """Region + ne + 合法字符串：通过。"""
    plan = _make_plan("aggregate", {
        "agg": "sum", "column": "Sales",
        "filters": [{"field": "Region", "operator": "ne", "value": "East"}],
    }, "number", "json", df)
    result = execute_plan(plan, df)
    expected = df[df["Region"] != "East"]["Sales"].sum()
    assert result["data"] == pytest.approx(expected, rel=1e-6)