"""阶段 B：每个对话独立管理文件——真实集成测试。

使用 AppTest.from_file("app.py") 直接运行真实生产代码，
验证对话级文件状态隔离、DQ 报告隔离、pending_prompt 清除等行为。

AppTest 限制：st.rerun() 后 file_uploader 控件丢失上传值，
无法完整模拟"上传 → 切换 → 切回 → 控件恢复"场景。
但可验证对话级 session_state（file_content/file_name/dq_report）的保持和隔离。
"""
import os

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

_APP_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app.py"))


def _click_by_key(at, key):
    for btn in at.button:
        if btn.key == key:
            btn.click()
            return True
    return False


def _run():
    at = AppTest.from_file(_APP_PATH, default_timeout=60)
    at.run()
    assert at.exception == [], f"不应有异常: {at.exception}"
    return at


def _make_csv(df, name="test.csv"):
    return name, df.to_csv(index=False).encode("utf-8")


def test_initial_conversation_no_file():
    at = _run()
    conv_id = at.session_state["current_conversation_id"]
    conv = at.session_state["conversations"][conv_id]
    assert conv.get("file_content") is None, "初始对话不应有 file_content"
    assert conv.get("file_name") is None, "初始对话不应有 file_name"


def test_upload_stores_file_in_conversation():
    at = _run()
    conv_id = at.session_state["current_conversation_id"]
    df_a = pd.DataFrame({"X": [1, 2, 3], "Y": ["a", "b", "c"]})
    name, content = _make_csv(df_a, "A.csv")
    at.file_uploader[0].upload(name, content).run()
    assert at.exception == [], f"上传异常: {at.exception}"
    conv = at.session_state["conversations"][conv_id]
    assert conv["file_content"] == content, "file_content 应保存上传的 bytes"
    assert conv["file_name"] == "A.csv", "file_name 应保存上传的文件名"
    assert "df_signature" in conv, "df_signature 应被设置"


def test_new_conversation_no_file_inheritance():
    at = _run()
    conv_a = at.session_state["current_conversation_id"]
    df_a = pd.DataFrame({"X": [1, 2, 3]})
    name, content = _make_csv(df_a, "A.csv")
    at.file_uploader[0].upload(name, content).run()
    assert at.session_state["conversations"][conv_a]["file_content"] == content

    _click_by_key(at, "new_conv_btn")
    at.run()
    conv_b = at.session_state["current_conversation_id"]
    assert conv_b != conv_a
    conv_b_data = at.session_state["conversations"][conv_b]
    assert conv_b_data.get("file_content") is None, "新对话不应继承文件"
    assert conv_b_data.get("file_name") is None, "新对话不应继承文件名"


def test_default_data_when_no_file():
    at = _run()
    conv_id = at.session_state["current_conversation_id"]
    conv = at.session_state["conversations"][conv_id]
    assert conv.get("file_content") is None
    assert len(at.session_state["messages"]) == 0


def test_switch_restores_file_from_conversation_state():
    at = _run()
    conv_a = at.session_state["current_conversation_id"]
    df_a = pd.DataFrame({"X": [1, 2, 3]})
    name, content = _make_csv(df_a, "A.csv")
    at.file_uploader[0].upload(name, content).run()
    assert at.session_state["conversations"][conv_a]["file_content"] == content

    _click_by_key(at, "new_conv_btn")
    at.run()
    conv_b = at.session_state["current_conversation_id"]

    _click_by_key(at, f"switch_{conv_a}")
    at.run()
    assert at.session_state["current_conversation_id"] == conv_a
    conv_a_data = at.session_state["conversations"][conv_a]
    assert conv_a_data["file_content"] == content, "切回 A 后 file_content 应保持"
    assert conv_a_data["file_name"] == "A.csv", "切回 A 后 file_name 应保持"


def test_dq_report_isolation_between_conversations():
    at = _run()
    conv_a = at.session_state["current_conversation_id"]
    df_a = pd.DataFrame({"X": [1, 2, 3]})
    name, content = _make_csv(df_a, "A.csv")
    at.file_uploader[0].upload(name, content).run()
    dq_a = at.session_state["conversations"][conv_a].get("dq_report")
    assert dq_a is not None, "A 应有 DQ 报告"
    sig_a = at.session_state["conversations"][conv_a]["dq_signature"]

    _click_by_key(at, "new_conv_btn")
    at.run()
    conv_b = at.session_state["current_conversation_id"]
    dq_b = at.session_state["conversations"][conv_b].get("dq_report")
    assert dq_b is not None, "B 应有 DQ 报告"
    sig_b = at.session_state["conversations"][conv_b]["dq_signature"]
    assert sig_a != sig_b, "B 的 DQ 签名应不同于 A"
    assert dq_a is not dq_b, "A 和 B 的 DQ 报告对象应不同"


def test_dq_report_refresh_on_file_change():
    at = _run()
    conv_id = at.session_state["current_conversation_id"]
    df_a = pd.DataFrame({"X": [1, 2, 3]})
    name_a, content_a = _make_csv(df_a, "A.csv")
    at.file_uploader[0].upload(name_a, content_a).run()
    sig_a = at.session_state["conversations"][conv_id]["dq_signature"]

    df_b = pd.DataFrame({"P": [10, 20], "Q": ["x", "y"]})
    name_b, content_b = _make_csv(df_b, "B.csv")
    at.file_uploader[0].upload(name_b, content_b).run()
    sig_b = at.session_state["conversations"][conv_id]["dq_signature"]
    assert sig_a != sig_b, "文件变化后 DQ 签名应更新"


def test_pending_prompt_cleared_on_switch():
    at = _run()
    at.session_state["pending_prompt"] = "测试问题"
    _click_by_key(at, "new_conv_btn")
    at.run()
    assert at.exception == [], f"不应有异常: {at.exception}"
    assert "pending_prompt" not in at.session_state, "切换对话后 pending_prompt 应被清除"


def test_pending_prompt_cleared_on_delete():
    at = _run()
    _click_by_key(at, "new_conv_btn")
    at.run()
    conv_b = at.session_state["current_conversation_id"]
    at.session_state["pending_prompt"] = "另一个问题"
    _click_by_key(at, f"delete_{conv_b}")
    at.run()
    assert at.exception == [], f"不应有异常: {at.exception}"
    assert "pending_prompt" not in at.session_state, "删除对话后 pending_prompt 应被清除"


def test_rerun_preserves_file_content():
    at = _run()
    conv_id = at.session_state["current_conversation_id"]
    df_a = pd.DataFrame({"X": [1, 2, 3]})
    name, content = _make_csv(df_a, "A.csv")
    at.file_uploader[0].upload(name, content).run()
    assert at.session_state["conversations"][conv_id]["file_content"] == content

    at.run()
    assert at.exception == [], f"rerun 异常: {at.exception}"
    assert at.session_state["conversations"][conv_id]["file_content"] == content, \
        "rerun 后 file_content 应保持"


def test_old_file_not_associated_to_new_conversation():
    at = _run()
    conv_a = at.session_state["current_conversation_id"]
    df_a = pd.DataFrame({"X": [1, 2, 3]})
    name, content = _make_csv(df_a, "A.csv")
    at.file_uploader[0].upload(name, content).run()

    _click_by_key(at, "new_conv_btn")
    at.run()
    conv_b = at.session_state["current_conversation_id"]
    conv_b_data = at.session_state["conversations"][conv_b]
    assert conv_b_data.get("file_content") is None, \
        "新对话不应关联旧对话的文件"
    assert conv_b_data.get("file_name") is None, \
        "新对话不应关联旧对话的文件名"
    assert conv_b_data.get("df_signature") is None, \
        "新对话不应有旧对话的签名"