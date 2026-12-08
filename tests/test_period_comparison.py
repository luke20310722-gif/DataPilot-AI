"""period_comparison 操作测试。

所有测试直接调用生产代码：
- src.whitelist._period_comparison（核心执行函数）
- src.validators.validate_response（四层校验）
- src.whitelist.execute_plan（完整执行链）
不使用 AppTest.from_string 或等价逻辑脚本。
"""

import json

import numpy as np
import pandas as pd
import pytest

from src.validators import (
    validate_response,
    ValidatedPlan,
    ValidationError,
    AskResult,
)
from src.whitelist import (
    _period_comparison,
    execute_plan,
    ResultLimitError,
)


# ============================================================
# 测试数据构造
# ============================================================


def _make_yearly_df():
    """2022-2024 年销售额数据，每年 2 条记录。"""
    return pd.DataFrame({
        "Order Date": pd.to_datetime([
            "2022-01-15", "2022-07-15",
            "2023-01-15", "2023-07-15",
            "2024-01-15", "2024-07-15",
        ]),
        "Sales": [100, 200, 150, 250, 180, 320],
        "Region": ["East", "West", "East", "West", "East", "West"],
        "Category": ["Furniture", "Office", "Furniture", "Office", "Furniture", "Office"],
    })


def _make_monthly_df():
    """2024-01 到 2024-04 月度数据。"""
    return pd.DataFrame({
        "Order Date": pd.to_datetime([
            "2024-01-10", "2024-02-10", "2024-03-10", "2024-04-10",
        ]),
        "Sales": [100, 120, 150, 130],
    })


def _make_quarterly_df():
    """2023Q1 到 2024Q2 季度数据。"""
    return pd.DataFrame({
        "Order Date": pd.to_datetime([
            "2023-02-15", "2023-05-15", "2023-08-15", "2023-11-15",
            "2024-02-15", "2024-05-15",
        ]),
        "Profit": [10, 20, 15, 25, 30, -10],
    })


def _make_non_superstore_df():
    """非销售数据集：员工工时。"""
    return pd.DataFrame({
        "WorkDate": pd.to_datetime([
            "2023-01-15", "2023-07-15",
            "2024-01-15", "2024-07-15",
        ]),
        "Hours": [160, 168, 172, 180],
        "Dept": ["A", "B", "A", "B"],
    })


def _make_monthly_filter_df():
    """2024-01 到 2024-08 月度数据，每月 10 号一条记录。"""
    return pd.DataFrame({
        "Order Date": pd.to_datetime([f"2024-{m:02d}-10" for m in range(1, 9)]),
        "Sales": [100, 120, 150, 130, 110, 140, 160, 170],
    })


def _build_plan(params, operation="period_comparison"):
    """构造 ValidatedPlan 用于 execute_plan。"""
    return ValidatedPlan(
        plan_id="test-plan",
        operation=operation,
        params=params,
        output_type="table",
        output_format="dataframe",
    )


# ============================================================
# 正常计算测试
# ============================================================


def test_yoy_year_normal():
    """年度同比正常计算。2024 vs 2023。"""
    df = _make_yearly_df()
    result = _period_comparison({
        "date_column": "Order Date",
        "granularity": "year",
        "agg": "sum",
        "column": "Sales",
        "comparison_type": "yoy",
    }, df)

    assert len(result) == 3
    row_2024 = result[result["period"] == "2024"].iloc[0]
    assert row_2024["current_value"] == 500
    assert row_2024["base_period"] == "2023"
    assert row_2024["base_value"] == 400
    assert row_2024["change"] == 100
    assert row_2024["change_rate"] == pytest.approx(25.0)
    assert row_2024["base_status"] == "normal"
    assert row_2024["current_row_count"] == 2
    assert row_2024["base_row_count"] == 2


def test_yoy_month_normal():
    """月度同比正常计算。2024-03 vs 2023-03。"""
    df = pd.DataFrame({
        "Order Date": pd.to_datetime([
            "2023-03-10", "2024-03-10",
        ]),
        "Sales": [100, 150],
    })
    result = _period_comparison({
        "date_column": "Order Date",
        "granularity": "month",
        "agg": "sum",
        "column": "Sales",
        "comparison_type": "yoy",
    }, df)

    row = result[result["period"] == "2024-03"].iloc[0]
    assert row["current_value"] == 150
    assert row["base_period"] == "2023-03"
    assert row["base_value"] == 100
    assert row["change_rate"] == pytest.approx(50.0)
    assert row["base_status"] == "normal"


def test_mom_month_normal():
    """月度环比正常计算。"""
    df = _make_monthly_df()
    result = _period_comparison({
        "date_column": "Order Date",
        "granularity": "month",
        "agg": "sum",
        "column": "Sales",
        "comparison_type": "mom",
    }, df)

    row_feb = result[result["period"] == "2024-02"].iloc[0]
    assert row_feb["current_value"] == 120
    assert row_feb["base_period"] == "2024-01"
    assert row_feb["base_value"] == 100
    assert row_feb["change_rate"] == pytest.approx(20.0)
    assert row_feb["base_status"] == "normal"


def test_yoy_quarter_normal():
    """季度同比正常计算。2024Q1 vs 2023Q1。"""
    df = _make_quarterly_df()
    result = _period_comparison({
        "date_column": "Order Date",
        "granularity": "quarter",
        "agg": "sum",
        "column": "Profit",
        "comparison_type": "yoy",
    }, df)

    row = result[result["period"] == "2024Q1"].iloc[0]
    assert row["current_value"] == 30
    assert row["base_period"] == "2023Q1"
    assert row["base_value"] == 10
    assert row["change_rate"] == pytest.approx(200.0)
    assert row["base_status"] == "normal"


def test_mom_quarter_normal():
    """季度环比正常计算。2024Q2 vs 2024Q1。"""
    df = _make_quarterly_df()
    result = _period_comparison({
        "date_column": "Order Date",
        "granularity": "quarter",
        "agg": "sum",
        "column": "Profit",
        "comparison_type": "mom",
    }, df)

    row = result[result["period"] == "2024Q2"].iloc[0]
    assert row["current_value"] == -10
    assert row["base_period"] == "2024Q1"
    assert row["base_value"] == 30
    assert row["change"] == pytest.approx(-40)
    assert row["change_rate"] == pytest.approx(-133.333333, rel=1e-4)
    assert row["base_status"] == "normal"


# ============================================================
# 分组测试
# ============================================================


def test_yoy_with_single_groupby():
    """单分组同比：按 Region 分组。"""
    df = _make_yearly_df()
    result = _period_comparison({
        "date_column": "Order Date",
        "granularity": "year",
        "agg": "sum",
        "column": "Sales",
        "comparison_type": "yoy",
        "group_by": ["Region"],
    }, df)

    east_2024 = result[(result["period"] == "2024") & (result["Region"] == "East")].iloc[0]
    assert east_2024["current_value"] == 180
    assert east_2024["base_value"] == 150
    assert east_2024["change_rate"] == pytest.approx(20.0)

    west_2024 = result[(result["period"] == "2024") & (result["Region"] == "West")].iloc[0]
    assert west_2024["current_value"] == 320
    assert west_2024["base_value"] == 250
    assert west_2024["change_rate"] == pytest.approx(28.0)


def test_yoy_with_multi_groupby():
    """多分组同比：按 Region + Category 交叉分组。"""
    df = _make_yearly_df()
    result = _period_comparison({
        "date_column": "Order Date",
        "granularity": "year",
        "agg": "sum",
        "column": "Sales",
        "comparison_type": "yoy",
        "group_by": ["Region", "Category"],
    }, df)

    assert "Region" in result.columns
    assert "Category" in result.columns
    row = result[
        (result["period"] == "2024")
        & (result["Region"] == "East")
        & (result["Category"] == "Furniture")
    ].iloc[0]
    assert row["current_value"] == 180
    assert row["base_value"] == 150


def test_empty_groupby_full_table():
    """空 group_by 全表聚合。"""
    df = _make_yearly_df()
    result = _period_comparison({
        "date_column": "Order Date",
        "granularity": "year",
        "agg": "sum",
        "column": "Sales",
        "comparison_type": "yoy",
    }, df)

    assert "Region" not in result.columns
    assert len(result) == 3
    assert set(result["period"]) == {"2022", "2023", "2024"}


def test_groupby_with_nan():
    """group_by 含空值时保留 NaN 分组。"""
    df = pd.DataFrame({
        "Order Date": pd.to_datetime(["2023-01-15", "2024-01-15", "2023-07-15", "2024-07-15"]),
        "Sales": [100, 200, 150, 300],
        "Region": ["East", "East", None, None],
    })
    result = _period_comparison({
        "date_column": "Order Date",
        "granularity": "year",
        "agg": "sum",
        "column": "Sales",
        "comparison_type": "yoy",
        "group_by": ["Region"],
    }, df)

    nan_rows = result[result["Region"].isna()].sort_values("period").reset_index(drop=True)
    assert len(nan_rows) == 2
    assert nan_rows.iloc[0]["period"] == "2023"
    assert nan_rows.iloc[0]["base_status"] == "missing"
    assert nan_rows.iloc[1]["period"] == "2024"
    assert nan_rows.iloc[1]["base_value"] == 150
    assert nan_rows.iloc[1]["change"] == 150


# ============================================================
# 边界条件测试
# ============================================================


def test_base_missing():
    """基期缺失：2022 年无基期 2021。"""
    df = _make_yearly_df()
    result = _period_comparison({
        "date_column": "Order Date",
        "granularity": "year",
        "agg": "sum",
        "column": "Sales",
        "comparison_type": "yoy",
    }, df)

    row_2022 = result[result["period"] == "2022"].iloc[0]
    assert row_2022["base_status"] == "missing"
    assert pd.isna(row_2022["base_value"])
    assert pd.isna(row_2022["change"])
    assert pd.isna(row_2022["change_rate"])
    assert row_2022["base_row_count"] == 0


def test_base_zero():
    """基期为零。"""
    df = pd.DataFrame({
        "Order Date": pd.to_datetime(["2023-01-15", "2024-01-15"]),
        "Sales": [0, 100],
    })
    result = _period_comparison({
        "date_column": "Order Date",
        "granularity": "year",
        "agg": "sum",
        "column": "Sales",
        "comparison_type": "yoy",
    }, df)

    row = result[result["period"] == "2024"].iloc[0]
    assert row["base_value"] == 0
    assert row["base_status"] == "zero"
    assert row["change"] == 100
    assert pd.isna(row["change_rate"])


def test_base_negative():
    """基期为负数：change_rate=None, base_status=negative。"""
    df = pd.DataFrame({
        "Order Date": pd.to_datetime(["2023-01-15", "2024-01-15"]),
        "Profit": [-100, 50],
    })
    result = _period_comparison({
        "date_column": "Order Date",
        "granularity": "year",
        "agg": "sum",
        "column": "Profit",
        "comparison_type": "yoy",
    }, df)

    row = result[result["period"] == "2024"].iloc[0]
    assert row["base_value"] == -100
    assert row["base_status"] == "negative"
    assert row["change"] == 150
    assert pd.isna(row["change_rate"])


def test_base_agg_empty():
    """基期有记录但聚合值为空（sum 全 NaN）。"""
    df = pd.DataFrame({
        "Order Date": pd.to_datetime([
            "2023-01-15", "2023-07-15",
            "2024-01-15", "2024-07-15",
        ]),
        "Sales": [np.nan, np.nan, 100, 200],
    })
    result = _period_comparison({
        "date_column": "Order Date",
        "granularity": "year",
        "agg": "sum",
        "column": "Sales",
        "comparison_type": "yoy",
    }, df)

    row = result[result["period"] == "2024"].iloc[0]
    assert row["base_row_count"] == 2
    assert pd.isna(row["base_value"])
    assert row["base_status"] == "empty"
    assert pd.isna(row["change"])
    assert pd.isna(row["change_rate"])


def test_current_agg_empty():
    """本期聚合值为空。"""
    df = pd.DataFrame({
        "Order Date": pd.to_datetime([
            "2023-01-15", "2024-01-15",
        ]),
        "Sales": [100, np.nan],
    })
    result = _period_comparison({
        "date_column": "Order Date",
        "granularity": "year",
        "agg": "sum",
        "column": "Sales",
        "comparison_type": "yoy",
    }, df)

    row = result[result["period"] == "2024"].iloc[0]
    assert pd.isna(row["current_value"])
    assert row["base_value"] == 100
    assert row["base_status"] == "normal"


def test_count_text_column():
    """count 聚合支持文本列。"""
    df = pd.DataFrame({
        "Order Date": pd.to_datetime(["2023-01-15", "2023-07-15", "2024-01-15"]),
        "Category": ["A", "B", "A"],
    })
    result = _period_comparison({
        "date_column": "Order Date",
        "granularity": "year",
        "agg": "count",
        "column": "Category",
        "comparison_type": "yoy",
    }, df)

    row = result[result["period"] == "2024"].iloc[0]
    assert row["current_value"] == 1
    assert row["base_value"] == 2


# ============================================================
# 筛选测试
# ============================================================


def test_date_filter_preserves_base():
    """日期筛选保留基期数据。filters 限定 2024 年，但 2023 基期仍参与计算。"""
    df = _make_yearly_df()
    result = _period_comparison({
        "date_column": "Order Date",
        "granularity": "year",
        "agg": "sum",
        "column": "Sales",
        "comparison_type": "yoy",
        "filters": [{"field": "Order Date", "operator": "between", "value": ["2024-01-01", "2024-12-31"]}],
    }, df)

    assert len(result) == 1
    row = result.iloc[0]
    assert row["period"] == "2024"
    assert row["base_value"] == 400
    assert row["base_status"] == "normal"
    assert row["change_rate"] == pytest.approx(25.0)


def test_business_filter_applied():
    """业务筛选（非日期字段）正常应用。"""
    df = _make_yearly_df()
    result = _period_comparison({
        "date_column": "Order Date",
        "granularity": "year",
        "agg": "sum",
        "column": "Sales",
        "comparison_type": "yoy",
        "filters": [{"field": "Region", "operator": "eq", "value": "East"}],
    }, df)

    row = result[result["period"] == "2024"].iloc[0]
    assert row["current_value"] == 180
    assert row["base_value"] == 150


def test_combined_date_and_business_filter():
    """日期筛选 + 业务筛选组合。"""
    df = _make_yearly_df()
    result = _period_comparison({
        "date_column": "Order Date",
        "granularity": "year",
        "agg": "sum",
        "column": "Sales",
        "comparison_type": "yoy",
        "group_by": ["Region"],
        "filters": [
            {"field": "Order Date", "operator": "between", "value": ["2024-01-01", "2024-12-31"]},
            {"field": "Region", "operator": "eq", "value": "East"},
        ],
    }, df)

    assert len(result) == 1
    row = result.iloc[0]
    assert row["period"] == "2024"
    assert row["Region"] == "East"
    assert row["current_value"] == 180
    assert row["base_value"] == 150


# ============================================================
# 日期筛选操作符专项测试
# ============================================================


def test_date_filter_eq_month():
    """月粒度 eq：保留包含指定日期的周期。"""
    df = _make_monthly_filter_df()
    result = _period_comparison({
        "date_column": "Order Date",
        "granularity": "month",
        "agg": "sum",
        "column": "Sales",
        "comparison_type": "mom",
        "filters": [{"field": "Order Date", "operator": "eq", "value": "2024-06-15"}],
    }, df)
    assert set(result["period"]) == {"2024-06"}
    assert result.iloc[0]["base_value"] == 110


def test_date_filter_ne_month():
    """月粒度 ne：排除包含指定日期的周期。"""
    df = _make_monthly_filter_df()
    result = _period_comparison({
        "date_column": "Order Date",
        "granularity": "month",
        "agg": "sum",
        "column": "Sales",
        "comparison_type": "mom",
        "filters": [{"field": "Order Date", "operator": "ne", "value": "2024-06-15"}],
    }, df)
    assert "2024-06" not in set(result["period"])
    assert len(result) == 7


def test_date_filter_gt_month():
    """月粒度 gt：周期结束时间严格晚于指定日期时保留。"""
    df = _make_monthly_filter_df()
    result = _period_comparison({
        "date_column": "Order Date",
        "granularity": "month",
        "agg": "sum",
        "column": "Sales",
        "comparison_type": "mom",
        "filters": [{"field": "Order Date", "operator": "gt", "value": "2024-06-15"}],
    }, df)
    assert set(result["period"]) == {"2024-06", "2024-07", "2024-08"}


def test_date_filter_ge_month():
    """月粒度 ge：周期结束时间大于或等于指定日期时保留。"""
    df = _make_monthly_filter_df()
    result = _period_comparison({
        "date_column": "Order Date",
        "granularity": "month",
        "agg": "sum",
        "column": "Sales",
        "comparison_type": "mom",
        "filters": [{"field": "Order Date", "operator": "ge", "value": "2024-06-30"}],
    }, df)
    assert set(result["period"]) == {"2024-06", "2024-07", "2024-08"}


def test_date_filter_lt_month():
    """月粒度 lt：周期开始时间严格早于指定日期时保留。"""
    df = _make_monthly_filter_df()
    result = _period_comparison({
        "date_column": "Order Date",
        "granularity": "month",
        "agg": "sum",
        "column": "Sales",
        "comparison_type": "mom",
        "filters": [{"field": "Order Date", "operator": "lt", "value": "2024-06-15"}],
    }, df)
    assert set(result["period"]) == {"2024-01", "2024-02", "2024-03", "2024-04", "2024-05", "2024-06"}


def test_date_filter_le_month():
    """月粒度 le：周期开始时间早于或等于指定日期时保留。"""
    df = _make_monthly_filter_df()
    result = _period_comparison({
        "date_column": "Order Date",
        "granularity": "month",
        "agg": "sum",
        "column": "Sales",
        "comparison_type": "mom",
        "filters": [{"field": "Order Date", "operator": "le", "value": "2024-06-01"}],
    }, df)
    assert set(result["period"]) == {"2024-01", "2024-02", "2024-03", "2024-04", "2024-05", "2024-06"}


def test_date_filter_between_month():
    """月粒度 between：周期区间与指定闭区间存在交集时保留。"""
    df = _make_monthly_filter_df()
    result = _period_comparison({
        "date_column": "Order Date",
        "granularity": "month",
        "agg": "sum",
        "column": "Sales",
        "comparison_type": "mom",
        "filters": [{"field": "Order Date", "operator": "between", "value": ["2024-01-01", "2024-12-31"]}],
    }, df)
    assert len(result) == 8


def test_date_filter_in_month():
    """月粒度 in：保留包含任意一个指定日期的周期。"""
    df = _make_monthly_filter_df()
    result = _period_comparison({
        "date_column": "Order Date",
        "granularity": "month",
        "agg": "sum",
        "column": "Sales",
        "comparison_type": "mom",
        "filters": [{"field": "Order Date", "operator": "in", "value": ["2024-03-15", "2024-06-15"]}],
    }, df)
    assert set(result["period"]) == {"2024-03", "2024-06"}


def test_date_filter_between_non_aligned():
    """非周期对齐区间 between 2024-06-15 至 2024-08-15：相交语义保留 6/7/8 月。"""
    df = _make_monthly_filter_df()
    result = _period_comparison({
        "date_column": "Order Date",
        "granularity": "month",
        "agg": "sum",
        "column": "Sales",
        "comparison_type": "mom",
        "filters": [{"field": "Order Date", "operator": "between", "value": ["2024-06-15", "2024-08-15"]}],
    }, df)
    assert set(result["period"]) == {"2024-06", "2024-07", "2024-08"}


def test_date_filter_boundary_period_start():
    """边界日期恰好等于周期开始时间：lt 排除、le 保留。"""
    df = _make_monthly_filter_df()
    result_lt = _period_comparison({
        "date_column": "Order Date",
        "granularity": "month",
        "agg": "sum",
        "column": "Sales",
        "comparison_type": "mom",
        "filters": [{"field": "Order Date", "operator": "lt", "value": "2024-06-01"}],
    }, df)
    assert "2024-06" not in set(result_lt["period"])

    result_le = _period_comparison({
        "date_column": "Order Date",
        "granularity": "month",
        "agg": "sum",
        "column": "Sales",
        "comparison_type": "mom",
        "filters": [{"field": "Order Date", "operator": "le", "value": "2024-06-01"}],
    }, df)
    assert "2024-06" in set(result_le["period"])


def test_date_filter_boundary_period_end():
    """边界日期恰好等于周期结束日期：gt 保留、eq 保留。"""
    df = _make_monthly_filter_df()
    result_gt = _period_comparison({
        "date_column": "Order Date",
        "granularity": "month",
        "agg": "sum",
        "column": "Sales",
        "comparison_type": "mom",
        "filters": [{"field": "Order Date", "operator": "gt", "value": "2024-06-30"}],
    }, df)
    assert "2024-06" in set(result_gt["period"])

    result_eq = _period_comparison({
        "date_column": "Order Date",
        "granularity": "month",
        "agg": "sum",
        "column": "Sales",
        "comparison_type": "mom",
        "filters": [{"field": "Order Date", "operator": "eq", "value": "2024-06-30"}],
    }, df)
    assert set(result_eq["period"]) == {"2024-06"}


def test_date_filter_preserves_base_month():
    """月粒度日期筛选后基期仍然正确保留。"""
    df = _make_monthly_filter_df()
    result = _period_comparison({
        "date_column": "Order Date",
        "granularity": "month",
        "agg": "sum",
        "column": "Sales",
        "comparison_type": "mom",
        "filters": [{"field": "Order Date", "operator": "eq", "value": "2024-06-15"}],
    }, df)
    row = result[result["period"] == "2024-06"].iloc[0]
    assert row["base_period"] == "2024-05"
    assert row["base_value"] == 110
    assert row["current_value"] == 140
    assert row["change"] == 30


def test_date_filter_multiple_combined():
    """多个日期筛选条件组合（AND 逻辑）。"""
    df = _make_monthly_filter_df()
    result = _period_comparison({
        "date_column": "Order Date",
        "granularity": "month",
        "agg": "sum",
        "column": "Sales",
        "comparison_type": "mom",
        "filters": [
            {"field": "Order Date", "operator": "between", "value": ["2024-03-01", "2024-07-31"]},
            {"field": "Order Date", "operator": "ne", "value": "2024-05-15"},
        ],
    }, df)
    assert set(result["period"]) == {"2024-03", "2024-04", "2024-06", "2024-07"}


def test_date_filter_between_quarter():
    """季度粒度 between：保留与区间相交的季度。"""
    df = _make_quarterly_df()
    result = _period_comparison({
        "date_column": "Order Date",
        "granularity": "quarter",
        "agg": "sum",
        "column": "Profit",
        "comparison_type": "yoy",
        "filters": [{"field": "Order Date", "operator": "between", "value": ["2024-01-01", "2024-06-30"]}],
    }, df)
    assert set(result["period"]) == {"2024Q1", "2024Q2"}


def test_date_filter_lt_quarter():
    """季度粒度 lt：周期开始时间严格早于指定日期时保留。"""
    df = _make_quarterly_df()
    result = _period_comparison({
        "date_column": "Order Date",
        "granularity": "quarter",
        "agg": "sum",
        "column": "Profit",
        "comparison_type": "yoy",
        "filters": [{"field": "Order Date", "operator": "lt", "value": "2024-04-01"}],
    }, df)
    assert set(result["period"]) == {"2023Q1", "2023Q2", "2023Q3", "2023Q4", "2024Q1"}


def test_date_filter_gt_quarter():
    """季度粒度 gt：周期结束时间严格晚于指定日期时保留。"""
    df = _make_quarterly_df()
    result = _period_comparison({
        "date_column": "Order Date",
        "granularity": "quarter",
        "agg": "sum",
        "column": "Profit",
        "comparison_type": "yoy",
        "filters": [{"field": "Order Date", "operator": "gt", "value": "2024-03-31"}],
    }, df)
    assert set(result["period"]) == {"2024Q1", "2024Q2"}


# ============================================================
# 校验拒绝测试
# ============================================================


def test_year_mom_rejected_l4():
    """year + mom 被 L4 拒绝。"""
    df = _make_yearly_df()
    plan_json = json.dumps({
        "type": "plan",
        "operation": "period_comparison",
        "params": {
            "date_column": "Order Date",
            "granularity": "year",
            "agg": "sum",
            "column": "Sales",
            "comparison_type": "mom",
        },
        "output": {"type": "table", "format": "dataframe"},
    })
    result = validate_response(plan_json, df)
    assert isinstance(result, ValidationError)
    assert result.layer == "L4"


def test_non_date_column_rejected_l4():
    """非日期字段被 L4 拒绝。"""
    df = _make_yearly_df()
    plan_json = json.dumps({
        "type": "plan",
        "operation": "period_comparison",
        "params": {
            "date_column": "Sales",
            "granularity": "year",
            "agg": "sum",
            "column": "Sales",
            "comparison_type": "yoy",
        },
        "output": {"type": "table", "format": "dataframe"},
    })
    result = validate_response(plan_json, df)
    assert isinstance(result, ValidationError)
    assert result.layer == "L4"


def test_nonexistent_date_column_rejected_l4():
    """不存在的日期列被 L4 拒绝。"""
    df = _make_yearly_df()
    plan_json = json.dumps({
        "type": "plan",
        "operation": "period_comparison",
        "params": {
            "date_column": "NonExistent",
            "granularity": "year",
            "agg": "sum",
            "column": "Sales",
            "comparison_type": "yoy",
        },
        "output": {"type": "table", "format": "dataframe"},
    })
    result = validate_response(plan_json, df)
    assert isinstance(result, ValidationError)
    assert result.layer == "L4"


def test_invalid_granularity_rejected_l2():
    """非法粒度被 L2 Schema 拒绝。"""
    df = _make_yearly_df()
    plan_json = json.dumps({
        "type": "plan",
        "operation": "period_comparison",
        "params": {
            "date_column": "Order Date",
            "granularity": "week",
            "agg": "sum",
            "column": "Sales",
            "comparison_type": "yoy",
        },
        "output": {"type": "table", "format": "dataframe"},
    })
    result = validate_response(plan_json, df)
    assert isinstance(result, ValidationError)
    assert result.layer == "L2"


def test_invalid_comparison_type_rejected_l2():
    """非法 comparison_type 被 L2 Schema 拒绝。"""
    df = _make_yearly_df()
    plan_json = json.dumps({
        "type": "plan",
        "operation": "period_comparison",
        "params": {
            "date_column": "Order Date",
            "granularity": "year",
            "agg": "sum",
            "column": "Sales",
            "comparison_type": "wow",
        },
        "output": {"type": "table", "format": "dataframe"},
    })
    result = validate_response(plan_json, df)
    assert isinstance(result, ValidationError)
    assert result.layer == "L2"


def test_duplicate_groupby_rejected_l3():
    """重复 group_by 被 L3 拒绝。"""
    df = _make_yearly_df()
    plan_json = json.dumps({
        "type": "plan",
        "operation": "period_comparison",
        "params": {
            "date_column": "Order Date",
            "granularity": "year",
            "agg": "sum",
            "column": "Sales",
            "comparison_type": "yoy",
            "group_by": ["Region", "Region"],
        },
        "output": {"type": "table", "format": "dataframe"},
    })
    result = validate_response(plan_json, df)
    assert isinstance(result, ValidationError)
    assert result.layer == "L3"


def test_too_many_groupby_rejected_l2():
    """超过 3 列 group_by 被 L2 Schema 拒绝。"""
    df = pd.DataFrame({
        "Order Date": pd.to_datetime(["2023-01-15", "2024-01-15"]),
        "Sales": [100, 200],
        "A": ["x", "y"],
        "B": ["x", "y"],
        "C": ["x", "y"],
        "D": ["x", "y"],
    })
    plan_json = json.dumps({
        "type": "plan",
        "operation": "period_comparison",
        "params": {
            "date_column": "Order Date",
            "granularity": "year",
            "agg": "sum",
            "column": "Sales",
            "comparison_type": "yoy",
            "group_by": ["A", "B", "C", "D"],
        },
        "output": {"type": "table", "format": "dataframe"},
    })
    result = validate_response(plan_json, df)
    assert isinstance(result, ValidationError)
    assert result.layer == "L2"


def test_text_column_sum_rejected_l4():
    """文本列 sum 被 L4 拒绝。"""
    df = _make_yearly_df()
    plan_json = json.dumps({
        "type": "plan",
        "operation": "period_comparison",
        "params": {
            "date_column": "Order Date",
            "granularity": "year",
            "agg": "sum",
            "column": "Region",
            "comparison_type": "yoy",
        },
        "output": {"type": "table", "format": "dataframe"},
    })
    result = validate_response(plan_json, df)
    assert isinstance(result, ValidationError)
    assert result.layer == "L4"


def test_extra_param_rejected_l2():
    """额外未定义参数被 L2 Schema 拒绝。"""
    df = _make_yearly_df()
    plan_json = json.dumps({
        "type": "plan",
        "operation": "period_comparison",
        "params": {
            "date_column": "Order Date",
            "granularity": "year",
            "agg": "sum",
            "column": "Sales",
            "comparison_type": "yoy",
            "extra_field": "bad",
        },
        "output": {"type": "table", "format": "dataframe"},
    })
    result = validate_response(plan_json, df)
    assert isinstance(result, ValidationError)
    assert result.layer == "L2"


def test_nonexistent_groupby_col_rejected_l4():
    """group_by 中不存在的列被 L4 拒绝。"""
    df = _make_yearly_df()
    plan_json = json.dumps({
        "type": "plan",
        "operation": "period_comparison",
        "params": {
            "date_column": "Order Date",
            "granularity": "year",
            "agg": "sum",
            "column": "Sales",
            "comparison_type": "yoy",
            "group_by": ["NonExistent"],
        },
        "output": {"type": "table", "format": "dataframe"},
    })
    result = validate_response(plan_json, df)
    assert isinstance(result, ValidationError)
    assert result.layer == "L4"


# ============================================================
# 通用性测试
# ============================================================


def test_non_superstore_dataset():
    """非 Superstore 数据集通用性。"""
    df = _make_non_superstore_df()
    result = _period_comparison({
        "date_column": "WorkDate",
        "granularity": "year",
        "agg": "sum",
        "column": "Hours",
        "comparison_type": "yoy",
    }, df)

    row = result[result["period"] == "2024"].iloc[0]
    assert row["current_value"] == 352
    assert row["base_value"] == 328
    assert row["change_rate"] == pytest.approx((352 - 328) / 328 * 100)


def test_period_sorting():
    """结果按 period 升序排列。"""
    df = _make_yearly_df()
    result = _period_comparison({
        "date_column": "Order Date",
        "granularity": "year",
        "agg": "sum",
        "column": "Sales",
        "comparison_type": "yoy",
    }, df)

    periods = result["period"].tolist()
    assert periods == sorted(periods)


# ============================================================
# execute_plan 集成测试
# ============================================================


def test_execute_plan_integration():
    """通过 ValidatedPlan → execute_plan 完整执行。"""
    df = _make_yearly_df()
    plan_json = json.dumps({
        "type": "plan",
        "operation": "period_comparison",
        "params": {
            "date_column": "Order Date",
            "granularity": "year",
            "agg": "sum",
            "column": "Sales",
            "comparison_type": "yoy",
        },
        "output": {"type": "table", "format": "dataframe"},
    })
    validated = validate_response(plan_json, df)
    assert isinstance(validated, ValidatedPlan)

    exec_result = execute_plan(validated, df)
    assert exec_result["output_type"] == "table"
    result_df = exec_result["data"]
    assert isinstance(result_df, pd.DataFrame)
    assert len(result_df) == 3
    assert "change_rate" in result_df.columns
    assert "base_status" in result_df.columns
    row_2024 = result_df[result_df["period"] == "2024"].iloc[0]
    assert row_2024["current_value"] == 500
    assert row_2024["base_value"] == 400
    assert row_2024["change"] == 100
    assert row_2024["change_rate"] == pytest.approx(25.0)


def test_execute_plan_with_groupby_integration():
    """通过 execute_plan 执行分组同比。"""
    df = _make_yearly_df()
    plan_json = json.dumps({
        "type": "plan",
        "operation": "period_comparison",
        "params": {
            "date_column": "Order Date",
            "granularity": "year",
            "agg": "sum",
            "column": "Sales",
            "comparison_type": "yoy",
            "group_by": ["Region"],
        },
        "output": {"type": "table", "format": "dataframe"},
    })
    validated = validate_response(plan_json, df)
    assert isinstance(validated, ValidatedPlan)

    exec_result = execute_plan(validated, df)
    result_df = exec_result["data"]
    assert "Region" in result_df.columns
    assert len(result_df) == 6
    east_2024 = result_df[(result_df["period"] == "2024") & (result_df["Region"] == "East")].iloc[0]
    assert east_2024["current_value"] == 180
    assert east_2024["base_value"] == 150
    assert east_2024["change_rate"] == pytest.approx(20.0)
    west_2024 = result_df[(result_df["period"] == "2024") & (result_df["Region"] == "West")].iloc[0]
    assert west_2024["current_value"] == 320
    assert west_2024["base_value"] == 250
    assert west_2024["change_rate"] == pytest.approx(28.0)


def test_execute_plan_with_date_filter_integration():
    """通过 execute_plan 执行带日期筛选的同比。"""
    df = _make_yearly_df()
    plan_json = json.dumps({
        "type": "plan",
        "operation": "period_comparison",
        "params": {
            "date_column": "Order Date",
            "granularity": "year",
            "agg": "sum",
            "column": "Sales",
            "comparison_type": "yoy",
            "filters": [{"field": "Order Date", "operator": "between", "value": ["2024-01-01", "2024-12-31"]}],
        },
        "output": {"type": "table", "format": "dataframe"},
    })
    validated = validate_response(plan_json, df)
    assert isinstance(validated, ValidatedPlan)

    exec_result = execute_plan(validated, df)
    result_df = exec_result["data"]
    assert len(result_df) == 1
    assert result_df.iloc[0]["period"] == "2024"
    assert result_df.iloc[0]["base_value"] == 400


def test_execute_plan_year_mom_rejected():
    """execute_plan 拒绝 year+mom（L4 校验在 execute_plan 内二次校验）。"""
    df = _make_yearly_df()
    plan = _build_plan({
        "date_column": "Order Date",
        "granularity": "year",
        "agg": "sum",
        "column": "Sales",
        "comparison_type": "mom",
    })
    with pytest.raises(ValueError, match="年度粒度不支持环比"):
        execute_plan(plan, df)


def test_execute_plan_group_limit():
    """分组组合数超过 MAX_GROUPBY_GROUPS 触发 ResultLimitError。"""
    n_cats = 5001
    cats = [f"c{i}" for i in range(n_cats)]
    dates = pd.to_datetime(["2020-01-15"] * n_cats + ["2021-01-15"] * n_cats)
    df = pd.DataFrame({
        "Order Date": dates,
        "Sales": range(n_cats * 2),
        "Cat": cats * 2,
    })
    plan = _build_plan({
        "date_column": "Order Date",
        "granularity": "month",
        "agg": "sum",
        "column": "Sales",
        "comparison_type": "yoy",
        "group_by": ["Cat"],
    })
    with pytest.raises(ResultLimitError):
        execute_plan(plan, df)