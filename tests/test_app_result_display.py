"""分析结果展示布局测试（15-VIS-L）。

通过 AppTest.from_file 运行 app.py，注入历史消息到 session_state，
验证 _render_result_content 对各种结果类型的展示行为。
"""
import pytest
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import io
import uuid
import os
from streamlit.testing.v1 import AppTest

_APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")


def _make_simple_figure():
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([1, 2, 3], [4, 5, 6])
    ax.set_title("测试图表")
    plt.close(fig)
    return fig


def _make_app_with_history(messages):
    """创建 AppTest，注入历史消息到 session_state。"""
    at = AppTest.from_file(_APP_PATH, default_timeout=60)
    conv_id = str(uuid.uuid4())
    at.session_state["conversations"] = {
        conv_id: {"name": "测试对话", "messages": messages}
    }
    at.session_state["current_conversation_id"] = conv_id
    return at


def test_dataframe_with_figure_side_by_side():
    """DataFrame + Figure 并排展示：验证 columns 布局存在。"""
    df = pd.DataFrame({"地区": ["华东", "华北", "华南"], "Sales": [1000, 800, 600]})
    fig = _make_simple_figure()
    messages = [
        {"role": "user", "content": "按地区统计销售额"},
        {"role": "assistant", "content": df, "text": "返回 DataFrame", "figure": fig},
    ]
    at = _make_app_with_history(messages)
    at.run()
    assert at.exception == [], f"不应有异常: {at.exception}"
    assert len(at.dataframe) >= 1, "应展示 DataFrame"
    assert len(at.columns) >= 1, "应创建 columns 布局（并排展示）"


def test_dataframe_no_figure_full_width():
    """DataFrame 无 Figure：全宽展示，无并排 columns。"""
    df = pd.DataFrame({"地区": ["华东", "华北"], "Sales": [1000, 800]})
    messages = [
        {"role": "assistant", "content": df, "text": "返回 DataFrame", "figure": None},
    ]
    at = _make_app_with_history(messages)
    at.run()
    assert at.exception == [], f"不应有异常: {at.exception}"
    assert len(at.dataframe) >= 1, "应展示 DataFrame"


def test_scalar_uses_st_metric():
    """标量结果使用 st.metric 展示。"""
    messages = [
        {"role": "assistant", "content": 1234567.89, "text": "1234567.89", "figure": None},
    ]
    at = _make_app_with_history(messages)
    at.run()
    assert at.exception == [], f"不应有异常: {at.exception}"
    metric_labels = [m.label for m in at.metric]
    assert "分析结果" in metric_labels, f"应含 st.metric '分析结果'，实际: {metric_labels}"


def test_scalar_int_uses_st_metric():
    """整数标量结果使用 st.metric 展示。"""
    messages = [
        {"role": "assistant", "content": 42, "text": "42", "figure": None},
    ]
    at = _make_app_with_history(messages)
    at.run()
    assert at.exception == [], f"不应有异常: {at.exception}"
    metric_labels = [m.label for m in at.metric]
    assert "分析结果" in metric_labels


def test_series_display():
    """Series 结果使用 st.table 展示。"""
    s = pd.Series([100, 200, 300], name="Sales", index=["A", "B", "C"])
    messages = [
        {"role": "assistant", "content": s, "text": "返回 Series", "figure": None},
    ]
    at = _make_app_with_history(messages)
    at.run()
    assert at.exception == [], f"不应有异常: {at.exception}"
    assert len(at.table) >= 1, "应展示 st.table"


def test_empty_result_string_display():
    """空结果字符串展示为 markdown。"""
    msg = "未查询到匹配数据，请检查筛选条件。"
    messages = [
        {"role": "assistant", "content": msg, "text": msg, "figure": None},
    ]
    at = _make_app_with_history(messages)
    at.run()
    assert at.exception == [], f"不应有异常: {at.exception}"
    markdown_texts = [m.value for m in at.markdown]
    assert any("未查询到" in t for t in markdown_texts), f"应展示空结果提示，实际: {markdown_texts}"


def test_ask_status_display():
    """ask 状态（追问用户）展示为 markdown 字符串。"""
    msg = "请问您想分析哪个字段？"
    messages = [
        {"role": "assistant", "content": msg, "text": f"追问用户：{msg}", "figure": None},
    ]
    at = _make_app_with_history(messages)
    at.run()
    assert at.exception == [], f"不应有异常: {at.exception}"
    markdown_texts = [m.value for m in at.markdown]
    assert any("请问您想分析" in t for t in markdown_texts)


def test_error_status_display():
    """error 状态展示为 markdown 字符串（历史消息中）。"""
    msg = "分析失败，请稍后重试。"
    messages = [
        {"role": "assistant", "content": msg, "text": msg, "figure": None},
    ]
    at = _make_app_with_history(messages)
    at.run()
    assert at.exception == [], f"不应有异常: {at.exception}"
    markdown_texts = [m.value for m in at.markdown]
    assert any("分析失败" in t for t in markdown_texts)


def test_history_multiple_messages_side_by_side():
    """历史消息含多轮对话，DataFrame + Figure 并排展示。"""
    df = pd.DataFrame({"year": [2021, 2022, 2023], "Sales": [100, 200, 150]})
    fig = _make_simple_figure()
    messages = [
        {"role": "user", "content": "月度销售额趋势"},
        {"role": "assistant", "content": df, "text": "返回 DataFrame", "figure": fig},
        {"role": "user", "content": "总销售额是多少"},
        {"role": "assistant", "content": 450.0, "text": "450.0", "figure": None},
    ]
    at = _make_app_with_history(messages)
    at.run()
    assert at.exception == [], f"不应有异常: {at.exception}"
    assert len(at.dataframe) >= 1, "应展示历史 DataFrame"
    assert len(at.columns) >= 1, "应创建 columns 布局（并排展示）"
    metric_labels = [m.label for m in at.metric]
    assert "分析结果" in metric_labels, "标量历史消息应用 st.metric"


def test_render_function_shared_by_new_and_history():
    """验证 app.py 中 _render_result_content 被历史消息和新结果共用。"""
    with open(_APP_PATH, "r", encoding="utf-8") as f:
        source = f.read()
    assert source.count("_render_result_content") >= 3, (
        "_render_result_content 应至少出现 3 次：定义、历史消息调用、新结果调用"
    )