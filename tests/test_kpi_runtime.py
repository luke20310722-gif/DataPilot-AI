"""KPI 看板通用性运行时测试。

使用 Streamlit AppTest.from_string 执行 dashboard.render_dynamic_kpis 逻辑，
通过 session_state 注入不同结构的 DataFrame，验证动态 KPI 计算和展示。

断言基于 generate_dynamic_kpis 的真实输出（label 与格式化数值），
校验具体数值与格式，而非仅存在性判断。
"""
import pytest
import pandas as pd
import numpy as np
from streamlit.testing.v1 import AppTest

_KPI_SCRIPT = """
import streamlit as st
import pandas as pd
from src.dashboard import render_dynamic_kpis

df = st.session_state["test_df"]
st.markdown("### 📈 核心指标看板")
render_dynamic_kpis(df)
"""


def _run_kpi(df):
    at = AppTest.from_string(_KPI_SCRIPT, default_timeout=30)
    at.session_state["test_df"] = df
    at.run()
    assert at.exception == [], f"不应有异常: {at.exception}"
    return {m.label: m.value for m in at.metric}


def test_kpi_superstore_style():
    """Superstore 风格（Sales、Profit）：货币格式总和 + 记录数。"""
    df = pd.DataFrame({
        "Sales": [100.0, 200.0, 300.0],
        "Profit": [10.0, -5.0, 20.0],
        "Category": ["A", "B", "A"],
    })
    metrics = _run_kpi(df)
    assert metrics["Sales 总和"] == "$600.00"
    assert metrics["Profit 总和"] == "$25.00"
    assert metrics["记录数"] == "3"
    assert len(metrics) == 3


def test_kpi_employee_hours():
    """员工工时（无 Sales、Profit）：工时走 unknown 兜底，两位小数均值。"""
    df = pd.DataFrame({
        "员工编号": ["E001", "E002", "E001", "E003"],
        "项目编号": ["P100", "P100", "P200", "P100"],
        "部门": ["研发", "市场", "研发", "财务"],
        "工时": [8.0, 6.0, 7.0, 5.0],
    })
    metrics = _run_kpi(df)
    assert metrics["工时 均值"] == "6.50"
    assert metrics["记录数"] == "4"
    assert len(metrics) == 2


def test_kpi_inventory_data():
    """库存数据：NaN 剔除后均值 75.00，记录数仍按原始行数 3。"""
    df = pd.DataFrame({
        "产品ID": ["P001", "P002", "P003"],
        "库存量": [100, 50, np.nan],
        "仓库": ["北京", "上海", "广州"],
    })
    metrics = _run_kpi(df)
    assert metrics["库存量 均值"] == "75.00"
    assert metrics["记录数"] == "3"
    assert len(metrics) == 2


def test_kpi_single_business_field():
    """仅含一个业务字段：均值 23.34，记录数 5。"""
    df = pd.DataFrame({
        "温度": [23.5, 24.1, 22.8, 25.0, 21.3],
    })
    metrics = _run_kpi(df)
    assert metrics["温度 均值"] == "23.34"
    assert metrics["记录数"] == "5"
    assert len(metrics) == 2


def test_kpi_empty_dataframe():
    """空 DataFrame：仅记录数 0，不崩溃。"""
    df = pd.DataFrame()
    metrics = _run_kpi(df)
    assert metrics == {"记录数": "0"}


def test_kpi_no_numeric_columns():
    """无数值列（姓名/部门/状态）：仅记录数 3，不输出其余 KPI。"""
    df = pd.DataFrame({
        "姓名": ["张三", "李四", "王五"],
        "部门": ["研发", "市场", "财务"],
        "状态": ["在职", "在职", "离职"],
    })
    metrics = _run_kpi(df)
    assert metrics == {"记录数": "3"}