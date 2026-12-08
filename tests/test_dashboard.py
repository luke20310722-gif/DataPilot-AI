"""dashboard.py 单元测试。

测试 classify_field_for_kpi、classify_field_for_distribution、generate_dynamic_kpis
纯函数，以及 render_field_distribution、render_data_preview 的 Streamlit 渲染行为。
"""
import pytest
import pandas as pd
import numpy as np
from streamlit.testing.v1 import AppTest

from src.dashboard import (
    classify_field_for_kpi,
    classify_field_for_distribution,
    generate_dynamic_kpis,
    KPI,
)


# ==================== KPI 字段分类测试 ====================

class TestClassifyFieldForKpi:
    """classify_field_for_kpi 的 17 个测试。"""

    # --- 正例（7 个）---

    def test_kpi_classify_metric_sales(self):
        s = pd.Series([100.0, 200.0, 300.0])
        assert classify_field_for_kpi(s, "Sales") == "metric"

    def test_kpi_classify_metric_profit_negative(self):
        s = pd.Series([10.0, -5.0, 20.0])
        assert classify_field_for_kpi(s, "Profit") == "metric"

    def test_kpi_classify_metric_quantity_int(self):
        s = pd.Series(range(1, 101))
        assert classify_field_for_kpi(s, "Quantity") == "metric"

    def test_kpi_classify_ratio_rate_0_1(self):
        s = pd.Series([0.1, 0.2, 0.15])
        assert classify_field_for_kpi(s, "Discount_Rate") == "ratio"

    def test_kpi_classify_ratio_percent_0_100(self):
        s = pd.Series([85.0, 90.0, 95.0])
        assert classify_field_for_kpi(s, "Completion_Percent") == "ratio"

    def test_kpi_classify_identifier_order_id(self):
        s = pd.Series(range(1001, 1101))
        assert classify_field_for_kpi(s, "Order_ID") == "identifier"

    def test_kpi_classify_datetime_column(self):
        s = pd.to_datetime(["2023-01-01", "2023-06-15", "2023-12-31"])
        assert classify_field_for_kpi(s, "Order_Date") == "datetime"

    # --- 反例/误判防护（6 个）---

    def test_kpi_classify_metric_high_nunique_not_identifier(self):
        s = pd.Series(np.random.RandomState(42).randn(100) * 10000)
        assert classify_field_for_kpi(s, "Revenue") == "metric"

    def test_kpi_classify_metric_int_high_nunique_not_identifier(self):
        s = pd.Series(range(1, 101))
        assert classify_field_for_kpi(s, "Order_Count") == "metric"

    def test_kpi_classify_identifier_employee_id(self):
        s = pd.Series(range(2001, 2101))
        assert classify_field_for_kpi(s, "Employee_ID") == "identifier"

    def test_kpi_classify_no_show_rate_not_identifier(self):
        s = pd.Series([0.1, 0.05, 0.2, 0.0])
        assert classify_field_for_kpi(s, "no_show_rate") == "ratio"

    def test_kpi_classify_percent_not_metric(self):
        s = pd.Series([85.0, 90.0, 95.0])
        assert classify_field_for_kpi(s, "Completion_Percent") == "ratio"

    def test_kpi_classify_amount_not_ratio(self):
        s = pd.Series([1500.0, 3000.0, 750.0])
        assert classify_field_for_kpi(s, "Sales_Amount") == "metric"

    # --- 边界（4 个）---

    def test_kpi_classify_excluded_all_missing(self):
        s = pd.Series([np.nan, np.nan, np.nan])
        assert classify_field_for_kpi(s, "Col") == "excluded"

    def test_kpi_classify_excluded_bool(self):
        s = pd.Series([True, False, True])
        assert classify_field_for_kpi(s, "Flag") == "excluded"

    def test_kpi_classify_excluded_sensitive(self):
        s = pd.Series([13800138000, 13900139000])
        assert classify_field_for_kpi(s, "Customer_Phone") == "excluded"

    def test_kpi_classify_unknown_plain_numeric(self):
        s = pd.Series([23.5, 24.1, 22.8, 25.0, 21.3])
        assert classify_field_for_kpi(s, "温度") == "unknown"


# ==================== ratio/metric 优先级专项测试 ====================

class TestRatioMetricPriority:
    """ratio 优先于 metric 的定点测试（15-VIS-J3）。"""

    def test_ratio_profit_margin_0_1(self):
        s = pd.Series([0.15, 0.20])
        assert classify_field_for_kpi(s, "Profit_Margin") == "ratio"

    def test_ratio_sales_rate_0_1(self):
        s = pd.Series([0.12, 0.18])
        assert classify_field_for_kpi(s, "Sales_Rate") == "ratio"

    def test_ratio_discount_rate_0_1(self):
        s = pd.Series([0.10, 0.25])
        assert classify_field_for_kpi(s, "Discount_Rate") == "ratio"

    def test_ratio_completion_percent_0_100(self):
        s = pd.Series([65.0, 80.0])
        assert classify_field_for_kpi(s, "Completion_Percent") == "ratio"

    def test_metric_sales_amount_large_value(self):
        s = pd.Series([1000.0, 2000.0])
        assert classify_field_for_kpi(s, "Sales_Amount") == "metric"

    def test_metric_quantity_small_int(self):
        s = pd.Series([10, 20])
        assert classify_field_for_kpi(s, "Quantity") == "metric"

    def test_metric_order_count(self):
        s = pd.Series([100, 200])
        assert classify_field_for_kpi(s, "Order_Count") == "metric"

    def test_metric_revenue_large_value(self):
        s = pd.Series([1000.0, 2000.0])
        assert classify_field_for_kpi(s, "Revenue") == "metric"

    def test_identifier_order_id(self):
        s = pd.Series([10001, 10002])
        assert classify_field_for_kpi(s, "Order_ID") == "identifier"

    def test_rate_out_of_range_not_ratio(self):
        s = pd.Series([-100, 500])
        result = classify_field_for_kpi(s, "Rate")
        assert result != "ratio", f"Rate[-100,500] 不应判为 ratio，实际={result}"


# ==================== KPI 百分比展示验证 ====================

class TestKpiRatioPercentDisplay:
    """验证 ratio 字段生成的 KPI 使用百分比格式。"""

    def test_kpi_profit_margin_percent_display(self):
        df = pd.DataFrame({"Profit_Margin": [0.15, 0.20, 0.10]})
        kpis = generate_dynamic_kpis(df)
        ratio_kpi = [k for k in kpis if "Profit_Margin" in k.label]
        assert len(ratio_kpi) == 1
        assert "%" in ratio_kpi[0].value, f"应含百分号，实际={ratio_kpi[0].value!r}"

    def test_kpi_sales_rate_percent_display(self):
        df = pd.DataFrame({"Sales_Rate": [0.12, 0.18]})
        kpis = generate_dynamic_kpis(df)
        ratio_kpi = [k for k in kpis if "Sales_Rate" in k.label]
        assert len(ratio_kpi) == 1
        assert "%" in ratio_kpi[0].value

    def test_kpi_completion_percent_display(self):
        df = pd.DataFrame({"Completion_Percent": [65.0, 80.0, 90.0]})
        kpis = generate_dynamic_kpis(df)
        ratio_kpi = [k for k in kpis if "Completion_Percent" in k.label]
        assert len(ratio_kpi) == 1
        assert "%" in ratio_kpi[0].value

    def test_kpi_sales_amount_no_percent(self):
        df = pd.DataFrame({"Sales_Amount": [1000.0, 2000.0]})
        kpis = generate_dynamic_kpis(df)
        metric_kpi = [k for k in kpis if "Sales_Amount" in k.label]
        assert len(metric_kpi) == 1
        assert "%" not in metric_kpi[0].value, f"metric 不应含百分号，实际={metric_kpi[0].value!r}"


# ==================== 字段分布分类测试 ====================

class TestClassifyFieldForDistribution:
    """classify_field_for_distribution 的 6 个测试。"""

    def test_dist_classify_numeric(self):
        s = pd.Series([100.0, 200.0, 300.0])
        assert classify_field_for_distribution(s, "Sales") == "numeric"

    def test_dist_classify_categorical_string(self):
        s = pd.Series(["A", "B", "A", "C"])
        assert classify_field_for_distribution(s, "Category") == "categorical"

    def test_dist_classify_categorical_bool(self):
        s = pd.Series([True, False, True])
        assert classify_field_for_distribution(s, "Is_Active") == "categorical"

    def test_dist_classify_datetime(self):
        s = pd.to_datetime(["2023-01-01", "2023-06-15", "2023-12-31"])
        assert classify_field_for_distribution(s, "Date") == "datetime"

    def test_dist_classify_excluded_sensitive(self):
        s = pd.Series(["张三", "李四", "王五"])
        assert classify_field_for_distribution(s, "Customer_Name") == "excluded"

    def test_dist_classify_excluded_all_missing(self):
        s = pd.Series([np.nan, np.nan])
        assert classify_field_for_distribution(s, "Col") == "excluded"


# ==================== KPI 生成测试 ====================

class TestGenerateDynamicKpis:
    """generate_dynamic_kpis 的 8 个测试。"""

    def test_kpi_superstore(self):
        df = pd.DataFrame({
            "Sales": [100.0, 200.0, 300.0],
            "Profit": [10.0, -5.0, 20.0],
            "Category": ["A", "B", "A"],
        })
        kpis = generate_dynamic_kpis(df)
        assert len(kpis) <= 4
        labels = [k.label for k in kpis]
        assert any("记录数" in l for l in labels)
        assert any("Sales" in l for l in labels)

    def test_kpi_no_metric_fields(self):
        df = pd.DataFrame({
            "Order_ID": range(1001, 1005),
            "Category": ["A", "B", "A", "C"],
        })
        kpis = generate_dynamic_kpis(df)
        labels = [k.label for k in kpis]
        assert any("记录数" in l for l in labels)
        assert not any("总和" in l for l in labels)

    def test_kpi_ratio_only(self):
        df = pd.DataFrame({
            "Discount_Rate": [0.1, 0.2, 0.15],
            "Category": ["A", "B", "A"],
        })
        kpis = generate_dynamic_kpis(df)
        values = [k.value for k in kpis]
        assert any("%" in v for v in values)

    def test_kpi_datetime_field(self):
        df = pd.DataFrame({
            "Order_Date": pd.to_datetime(["2023-01-01", "2023-06-15", "2023-12-31"]),
            "Sales": [100.0, 200.0, 300.0],
        })
        kpis = generate_dynamic_kpis(df)
        labels = [k.label for k in kpis]
        assert any("范围" in l or "Date" in l for l in labels)

    def test_kpi_max_four_cards(self):
        df = pd.DataFrame({
            "Sales": [100.0, 200.0],
            "Profit": [10.0, 20.0],
            "Cost": [50.0, 60.0],
            "Revenue": [200.0, 300.0],
            "Amount": [300.0, 400.0],
        })
        kpis = generate_dynamic_kpis(df)
        assert len(kpis) == 4

    def test_kpi_empty_df(self):
        df = pd.DataFrame()
        kpis = generate_dynamic_kpis(df)
        assert len(kpis) >= 1
        assert any("记录数" in k.label for k in kpis)

    def test_kpi_all_excluded(self):
        df = pd.DataFrame({
            "Customer_Name": ["张三", "李四"],
            "Customer_Phone": ["13800001111", "13900002222"],
        })
        kpis = generate_dynamic_kpis(df)
        assert len(kpis) == 1
        assert "记录数" in kpis[0].label

    def test_kpi_format_ratio_percent(self):
        df = pd.DataFrame({
            "Discount_Rate": [0.15, 0.10, 0.20],
        })
        kpis = generate_dynamic_kpis(df)
        values = [k.value for k in kpis]
        assert any("15.0%" in v or "%" in v for v in values)


# ==================== 字段分布渲染测试 ====================

_DIST_SCRIPT_TEMPLATE = """
import streamlit as st
import pandas as pd
import numpy as np
from src.dashboard import render_field_distribution

df = st.session_state["test_df"]
render_field_distribution(df)
"""


def _run_dist_render(df):
    at = AppTest.from_string(_DIST_SCRIPT_TEMPLATE, default_timeout=30)
    at.session_state["test_df"] = df
    at.run()
    return at


class TestRenderFieldDistribution:
    """render_field_distribution 的 4 个测试。"""

    def test_field_dist_numeric_histogram(self):
        df = pd.DataFrame({"Sales": [100.0, 200.0, 300.0, 150.0, 250.0]})
        at = _run_dist_render(df)
        assert at.exception == []

    def test_field_dist_categorical_bar(self):
        df = pd.DataFrame({"Category": ["A", "B", "A", "C", "B", "A"]})
        at = _run_dist_render(df)
        assert at.exception == []

    def test_field_dist_identifier_no_histogram(self):
        df = pd.DataFrame({"Order_ID": range(1001, 1051)})
        at = _run_dist_render(df)
        assert at.exception == []

    def test_field_dist_sensitive_excluded(self):
        df = pd.DataFrame({
            "Customer_Name": ["张三", "李四", "王五"],
            "Sales": [100.0, 200.0, 300.0],
        })
        at = _run_dist_render(df)
        assert at.exception == []
        selectbox_options = [str(o) for o in at.selectbox[0].options]
        assert "Customer_Name" not in selectbox_options


# ==================== 日期分布专项测试 ====================

class TestDateDistribution:
    """日期分布的 6 个专项测试。"""

    def test_field_dist_datetime64(self):
        df = pd.DataFrame({
            "Order_Date": pd.to_datetime(["2023-01-01", "2023-06-15", "2023-12-31"]),
        })
        at = _run_dist_render(df)
        assert at.exception == []

    def test_field_dist_datetime_string(self):
        df = pd.DataFrame({
            "Date": ["2023-01-01", "2023-06-15", "2023-12-31"],
        })
        at = _run_dist_render(df)
        assert at.exception == []

    def test_field_dist_datetime_with_missing(self):
        df = pd.DataFrame({
            "Date": pd.to_datetime(["2023-01-01", None, "2023-12-31"]),
        })
        at = _run_dist_render(df)
        assert at.exception == []

    def test_field_dist_datetime_format_error(self):
        df = pd.DataFrame({
            "Date": ["2023-01-01", "not_a_date", "2023-12-31"],
        })
        at = _run_dist_render(df)
        assert at.exception == []

    def test_field_dist_single_datetime(self):
        df = pd.DataFrame({
            "Date": pd.to_datetime(["2023-01-01"]),
        })
        at = _run_dist_render(df)
        assert at.exception == []

    def test_field_dist_datetime_all_empty(self):
        df = pd.DataFrame({
            "Date": pd.to_datetime([None, None]),
            "Sales": [100.0, 200.0],
        })
        at = _run_dist_render(df)
        assert at.exception == []


# ==================== 数据预览测试 ====================

_PREVIEW_SCRIPT_TEMPLATE = """
import streamlit as st
import pandas as pd
import numpy as np
from src.dashboard import render_data_preview

df = st.session_state["test_df"]
view_mode = st.session_state["view_mode"]
render_data_preview(df, view_mode)
"""


def _run_preview_render(df, view_mode="表格视图"):
    at = AppTest.from_string(_PREVIEW_SCRIPT_TEMPLATE, default_timeout=30)
    at.session_state["test_df"] = df
    at.session_state["view_mode"] = view_mode
    at.run()
    return at


class TestRenderDataPreview:
    """render_data_preview 的 3 个测试。"""

    def test_preview_table_ten_rows(self):
        df = pd.DataFrame({"Col": range(20)})
        at = _run_preview_render(df, "表格视图")
        assert at.exception == []
        assert len(at.dataframe) == 1

    def test_preview_chart_single_field(self):
        df = pd.DataFrame({
            "Sales": [100.0 + i for i in range(60)],
            "Profit": [10.0 + i for i in range(60)],
        })
        at = _run_preview_render(df, "图表视图")
        assert at.exception == []
        assert len(at.selectbox) == 1

    def test_preview_no_numeric_info(self):
        df = pd.DataFrame({
            "Name": ["张三", "李四", "王五"],
            "City": ["北京", "上海", "广州"],
        })
        at = _run_preview_render(df, "图表视图")
        assert at.exception == []
        assert len(at.info) >= 1