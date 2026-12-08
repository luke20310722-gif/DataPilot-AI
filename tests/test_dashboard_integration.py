"""首页真实集成测试。

通过 AppTest.from_file("app.py") 验证 app.py 实际调用 dashboard.py 并正确渲染。
使用 session_state 注入 file_content 测试数据恢复路径（app.py:231-241）。
mock ask_data_agent 避免 LLM 调用。
"""
import pytest
import pandas as pd
import numpy as np
import io
import uuid
import os
from streamlit.testing.v1 import AppTest

_APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")


def _df_to_csv_bytes(df):
    buf = io.BytesIO()
    df.to_csv(buf, index=False, encoding="utf-8-sig")
    return buf.getvalue()


def _make_app_with_df(df):
    """创建 AppTest 实例，注入 DataFrame 到 session_state 的 file_content 中。"""
    at = AppTest.from_file(_APP_PATH, default_timeout=60)
    conv_id = str(uuid.uuid4())
    csv_bytes = _df_to_csv_bytes(df)
    at.session_state["conversations"] = {
        conv_id: {
            "name": "测试对话",
            "messages": [],
            "file_content": csv_bytes,
            "file_name": "test.csv",
        }
    }
    at.session_state["current_conversation_id"] = conv_id
    return at


def _make_app_default():
    """创建 AppTest 实例，使用默认数据（superstore_clean.csv）。"""
    at = AppTest.from_file(_APP_PATH, default_timeout=60)
    return at


def test_app_calls_dashboard_kpi():
    """app.py 实际调用 dashboard.py 渲染动态 KPI。"""
    df = pd.DataFrame({
        "Sales": [100.0, 200.0, 300.0],
        "Profit": [10.0, -5.0, 20.0],
        "Category": ["A", "B", "A"],
    })
    at = _make_app_with_df(df)
    at.run()
    assert at.exception == [], f"不应有异常: {at.exception}"
    metric_labels = [m.label for m in at.metric]
    assert any("记录数" in l for l in metric_labels)
    assert any("Sales" in l for l in metric_labels)


def test_app_kpi_updates_on_new_df():
    """上传不同 CSV 后 KPI 正确更新。"""
    df1 = pd.DataFrame({"Sales": [100.0, 200.0, 300.0], "Category": ["A", "B", "A"]})
    at1 = _make_app_with_df(df1)
    at1.run()
    assert at1.exception == []
    metrics1 = {m.label: m.value for m in at1.metric}

    df2 = pd.DataFrame({"工时": [8.0, 6.0, 7.0], "部门": ["研发", "市场", "研发"]})
    at2 = _make_app_with_df(df2)
    at2.run()
    assert at2.exception == []
    metrics2 = {m.label: m.value for m in at2.metric}

    assert metrics1 != metrics2


def test_app_multi_conversation_isolation():
    """多对话切换时 KPI 正确隔离。"""
    df1 = pd.DataFrame({"Sales": [100.0, 200.0]})
    df2 = pd.DataFrame({"工时": [8.0, 6.0]})

    conv1_id = str(uuid.uuid4())
    conv2_id = str(uuid.uuid4())

    at = AppTest.from_file(_APP_PATH, default_timeout=60)
    at.session_state["conversations"] = {
        conv1_id: {
            "name": "对话1",
            "messages": [],
            "file_content": _df_to_csv_bytes(df1),
            "file_name": "sales.csv",
        },
        conv2_id: {
            "name": "对话2",
            "messages": [],
            "file_content": _df_to_csv_bytes(df2),
            "file_name": "hours.csv",
        },
    }
    at.session_state["current_conversation_id"] = conv1_id
    at.run()
    assert at.exception == []
    metrics1 = {m.label: m.value for m in at.metric}

    at2 = AppTest.from_file(_APP_PATH, default_timeout=60)
    at2.session_state["conversations"] = at.session_state["conversations"]
    at2.session_state["current_conversation_id"] = conv2_id
    at2.run()
    assert at2.exception == []
    metrics2 = {m.label: m.value for m in at2.metric}

    assert metrics1 != metrics2


def test_app_no_date_dataset():
    """无日期数据集正常显示。"""
    df = pd.DataFrame({
        "Sales": [100.0, 200.0, 300.0],
        "Category": ["A", "B", "C"],
        "Region": ["东", "西", "南"],
    })
    at = _make_app_with_df(df)
    at.run()
    assert at.exception == []


def test_app_only_categorical():
    """纯分类字段数据集正常显示。"""
    df = pd.DataFrame({
        "姓名": ["张三", "李四", "王五"],
        "部门": ["研发", "市场", "财务"],
        "状态": ["在职", "在职", "离职"],
    })
    at = _make_app_with_df(df)
    at.run()
    assert at.exception == []
    metric_labels = [m.label for m in at.metric]
    assert any("记录数" in l for l in metric_labels)


def test_app_all_empty_dataset():
    """全缺失数据集安全显示。"""
    df = pd.DataFrame({
        "Col_A": [np.nan, np.nan, np.nan],
        "Col_B": [np.nan, np.nan, np.nan],
    })
    at = _make_app_with_df(df)
    at.run()
    assert at.exception == []


def test_app_default_superstore():
    """默认 Superstore 数据集正常加载和渲染。"""
    at = _make_app_default()
    at.run()
    assert at.exception == []
    metric_labels = [m.label for m in at.metric]
    assert any("记录数" in l for l in metric_labels)


def test_app_kpi_max_four_cards():
    """KPI 卡片不超过 4 个。"""
    df = pd.DataFrame({
        "Sales": [100.0, 200.0],
        "Profit": [10.0, 20.0],
        "Cost": [50.0, 60.0],
        "Revenue": [200.0, 300.0],
        "Amount": [300.0, 400.0],
        "Category": ["A", "B"],
    })
    at = _make_app_with_df(df)
    at.run()
    assert at.exception == []
    kpi_metrics = [m for m in at.metric if m.label != "数据行数"
                   and m.label != "字段数量" and m.label != "完全重复记录"
                   and "Row ID" not in m.label]
    assert len(kpi_metrics) <= 4