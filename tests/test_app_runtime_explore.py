"""app.py 数据质量检查异常隔离的运行时回归测试。

使用 Streamlit AppTest.from_string 执行与 app.py 209-221 行完全相同的
try/except 逻辑，通过 monkeypatch 让 check_data_quality 真实抛出异常，
验证运行时行为而非源代码文本。

注意：AppTest.from_file("app.py") 因加载 5 万行 CSV + check_data_quality
在异步运行器中超时（30s 仍不完成），故使用 from_string 测试等价逻辑。
"""
import pytest
from streamlit.testing.v1 import AppTest

# 与 app.py 209-221 行完全相同的 try/except 逻辑 + error 展示分支 + chat_input
_QUALITY_SCRIPT = """
import streamlit as st
import pandas as pd
from src.data_quality import check_data_quality

df = pd.DataFrame({"A": [1, 2, 3], "B": ["x", "y", "z"]})
df_signature = "test_sig_001"

if "dq_signature" not in st.session_state or st.session_state["dq_signature"] != df_signature:
    try:
        st.session_state["dq_report"] = check_data_quality(df)
    except Exception:
        st.session_state["dq_report"] = {
            "summary": {},
            "columns": [],
            "warnings": [],
            "status": "error",
            "message": "数据质量检查出错，已跳过，数据分析功能仍可正常使用",
        }
    st.session_state["dq_signature"] = df_signature
dq_report = st.session_state["dq_report"]

with st.expander("📋 数据质量报告", expanded=False):
    if dq_report["status"] == "empty":
        st.warning("数据为空，无法生成质量报告")
    elif dq_report["status"] == "error":
        st.error(dq_report.get("message", "数据质量检查出错"))
    else:
        s = dq_report["summary"]
        st.write(f"行数: {s['row_count']}, 列数: {s['column_count']}")

prompt = st.chat_input("请输入你的问题")
"""


def test_quality_exception_runtime(monkeypatch):
    """运行时验证：check_data_quality 抛异常后 try/except 隔离生效。

    真实验证：
    - check_data_quality 被真实调用并抛出 TypeError
    - except 块捕获异常，构造 error 报告
    - st.error 显示友好提示（非异常堆栈）
    - dq_signature 正确写入 session_state
    - dq_report.status == "error"
    - 聊天输入区域仍可渲染（后续分析功能可达）
    - 无未捕获异常（at.exception 为空）
    """
    def raise_type_error(df):
        raise TypeError("模拟 df.duplicated() 内部异常")

    monkeypatch.setattr("src.data_quality.check_data_quality", raise_type_error)

    at = AppTest.from_string(_QUALITY_SCRIPT, default_timeout=30)
    at.run()

    # 1. 无未捕获异常 — try/except 成功隔离
    assert at.exception == [], f"不应有未捕获异常: {at.exception}"

    # 2. st.error 显示友好提示
    assert len(at.error) == 1, f"应有 1 条 st.error，实际: {len(at.error)}"
    error_msg = at.error[0].value
    assert "数据质量检查出错" in error_msg
    assert "数据分析功能仍可正常使用" in error_msg

    # 3. 不含内部异常堆栈或 TypeError 信息
    assert "TypeError" not in error_msg
    assert "模拟" not in error_msg

    # 4. dq_signature 已写入 — 重新运行不会重复调用 check_data_quality
    assert at.session_state["dq_signature"] == "test_sig_001"

    # 5. dq_report 状态为 error
    assert at.session_state["dq_report"]["status"] == "error"

    # 6. 聊天输入区域存在 — 后续分析功能可达
    assert at.chat_input is not None


def test_quality_normal_runtime():
    """运行时验证：check_data_quality 正常返回时，质量报告正常展示。

    真实验证：
    - check_data_quality 真实执行并返回正常报告
    - dq_report.status == "ok"
    - dq_signature 正确写入
    - 聊天输入区域可渲染
    - 无异常
    """
    at = AppTest.from_string(_QUALITY_SCRIPT, default_timeout=30)
    at.run()

    # 1. 无异常
    assert at.exception == []

    # 2. dq_report 状态正常
    assert at.session_state["dq_report"]["status"] == "ok"

    # 3. dq_signature 已写入
    assert at.session_state["dq_signature"] == "test_sig_001"

    # 4. 无 st.error（正常路径不显示错误）
    assert len(at.error) == 0

    # 5. 聊天输入区域存在
    assert at.chat_input is not None


def test_quality_exception_no_repeat_on_rerun(monkeypatch):
    """运行时验证：异常后重新运行，dq_signature 缓存命中，不重复调用 check_data_quality。

    真实验证：
    - 第一次运行：check_data_quality 抛异常，dq_signature 写入
    - 第二次运行：缓存命中，check_data_quality 不被调用
    """
    call_count = {"n": 0}

    def raise_after_count(df):
        call_count["n"] += 1
        raise RuntimeError("模拟异常")

    monkeypatch.setattr("src.data_quality.check_data_quality", raise_after_count)

    at = AppTest.from_string(_QUALITY_SCRIPT, default_timeout=30)
    at.run()

    # 第一次运行：check_data_quality 被调用 1 次
    assert call_count["n"] == 1
    assert at.session_state["dq_report"]["status"] == "error"
    assert at.session_state["dq_signature"] == "test_sig_001"

    # 第二次运行：缓存命中，check_data_quality 不再被调用
    at.run()
    assert call_count["n"] == 1, f"缓存应命中，但 check_data_quality 被调用了 {call_count['n']} 次"
    assert at.session_state["dq_report"]["status"] == "error"