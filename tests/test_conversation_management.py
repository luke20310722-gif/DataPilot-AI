"""多对话管理真实行为测试。

使用 Streamlit AppTest.from_string 执行与 app.py 对话管理完全相同的逻辑，
通过按钮点击和 chat_input 验证真实状态行为：
- 新建对话产生独立空历史
- 两个对话的聊天记录互不污染
- 切换对话能够恢复对应历史
- 删除对话后状态正确
- 删除当前对话后当前指针正确
- 删除最后一个对话后仍有有效当前对话
- 普通 rerun 不会重复创建对话
"""
import pytest
from streamlit.testing.v1 import AppTest

_CONVERSATION_SCRIPT = """
import uuid
import streamlit as st

if "conversations" not in st.session_state:
    _init_conv_id = str(uuid.uuid4())
    st.session_state.conversations = {
        _init_conv_id: {"name": "对话 1", "messages": []}
    }
    st.session_state.current_conversation_id = _init_conv_id

_current_conv_id = st.session_state.current_conversation_id
st.session_state.messages = st.session_state.conversations[_current_conv_id]["messages"]

_new_btn = st.button("new", key="new_conv_btn")
if _new_btn:
    _new_conv_id = str(uuid.uuid4())
    _new_name = f"对话 {len(st.session_state.conversations) + 1}"
    st.session_state.conversations[_new_conv_id] = {
        "name": _new_name,
        "messages": []
    }
    st.session_state.current_conversation_id = _new_conv_id
    st.rerun()

for _conv_id, _conv_data in list(st.session_state.conversations.items()):
    _is_current = _conv_id == st.session_state.current_conversation_id
    if st.button(f"switch_{_conv_data['name']}", key=f"switch_{_conv_id}"):
        if not _is_current:
            st.session_state.current_conversation_id = _conv_id
            st.rerun()
    if st.button("del", key=f"delete_{_conv_id}"):
        del st.session_state.conversations[_conv_id]
        if not st.session_state.conversations:
            _fallback_id = str(uuid.uuid4())
            st.session_state.conversations[_fallback_id] = {
                "name": "对话 1",
                "messages": []
            }
            st.session_state.current_conversation_id = _fallback_id
        elif _is_current:
            st.session_state.current_conversation_id = next(
                iter(st.session_state.conversations)
            )
        st.rerun()

_prompt = st.chat_input("input")
if _prompt:
    st.session_state.messages.append({"role": "user", "content": _prompt})
    st.session_state.messages.append({"role": "assistant", "content": f"回复: {_prompt}"})
"""


def _click_by_key(at, key):
    for btn in at.button:
        if btn.key == key:
            btn.click()
            return True
    return False


def _run():
    at = AppTest.from_string(_CONVERSATION_SCRIPT, default_timeout=30)
    at.run()
    assert at.exception == [], f"不应有异常: {at.exception}"
    return at


def test_initial_state_has_one_empty_conversation():
    at = _run()
    assert len(at.session_state["conversations"]) == 1
    assert at.session_state["current_conversation_id"] is not None
    assert len(at.session_state["messages"]) == 0
    _cid = at.session_state["current_conversation_id"]
    assert at.session_state["conversations"][_cid]["messages"] == []


def test_new_conversation_has_empty_history():
    at = _run()
    _click_by_key(at, "new_conv_btn")
    at.run()
    assert at.exception == [], f"不应有异常: {at.exception}"
    assert len(at.session_state["conversations"]) == 2
    assert len(at.session_state["messages"]) == 0
    _cid = at.session_state["current_conversation_id"]
    assert at.session_state["conversations"][_cid]["messages"] == []


def test_two_conversations_messages_isolated():
    at = _run()
    _click_by_key(at, "new_conv_btn")
    at.run()
    _conv_ids = list(at.session_state["conversations"].keys())
    _second_cid = at.session_state["current_conversation_id"]
    _first_cid = [c for c in _conv_ids if c != _second_cid][0]

    at.chat_input[0].set_value("你好").run()
    assert at.exception == [], f"不应有异常: {at.exception}"
    assert len(at.session_state["messages"]) == 2
    assert len(at.session_state["conversations"][_second_cid]["messages"]) == 2
    assert len(at.session_state["conversations"][_first_cid]["messages"]) == 0

    _click_by_key(at, f"switch_{_first_cid}")
    at.run()
    assert at.exception == [], f"不应有异常: {at.exception}"
    assert at.session_state["current_conversation_id"] == _first_cid
    assert len(at.session_state["messages"]) == 0


def test_switch_restores_history():
    at = _run()
    _first_cid = at.session_state["current_conversation_id"]

    at.chat_input[0].set_value("问题A").run()
    assert at.exception == [], f"不应有异常: {at.exception}"
    assert len(at.session_state["messages"]) == 2
    assert at.session_state["messages"][0]["content"] == "问题A"

    _click_by_key(at, "new_conv_btn")
    at.run()
    _second_cid = at.session_state["current_conversation_id"]
    assert len(at.session_state["messages"]) == 0

    at.chat_input[0].set_value("问题B").run()
    assert at.exception == [], f"不应有异常: {at.exception}"
    assert at.session_state["messages"][0]["content"] == "问题B"

    _click_by_key(at, f"switch_{_first_cid}")
    at.run()
    assert at.exception == [], f"不应有异常: {at.exception}"
    assert at.session_state["current_conversation_id"] == _first_cid
    assert len(at.session_state["messages"]) == 2
    assert at.session_state["messages"][0]["content"] == "问题A"


def test_delete_non_current_conversation():
    at = _run()
    _first_cid = at.session_state["current_conversation_id"]

    _click_by_key(at, "new_conv_btn")
    at.run()
    _second_cid = at.session_state["current_conversation_id"]
    assert len(at.session_state["conversations"]) == 2

    _click_by_key(at, f"delete_{_first_cid}")
    at.run()
    assert at.exception == [], f"不应有异常: {at.exception}"
    assert len(at.session_state["conversations"]) == 1
    assert _second_cid in at.session_state["conversations"]
    assert at.session_state["current_conversation_id"] == _second_cid


def test_delete_current_conversation_switches_pointer():
    at = _run()
    _first_cid = at.session_state["current_conversation_id"]

    _click_by_key(at, "new_conv_btn")
    at.run()
    _second_cid = at.session_state["current_conversation_id"]
    assert len(at.session_state["conversations"]) == 2

    _click_by_key(at, f"delete_{_second_cid}")
    at.run()
    assert at.exception == [], f"不应有异常: {at.exception}"
    assert len(at.session_state["conversations"]) == 1
    assert _first_cid in at.session_state["conversations"]
    assert at.session_state["current_conversation_id"] == _first_cid


def test_delete_last_conversation_creates_fallback():
    at = _run()
    _first_cid = at.session_state["current_conversation_id"]
    assert len(at.session_state["conversations"]) == 1

    _click_by_key(at, f"delete_{_first_cid}")
    at.run()
    assert at.exception == [], f"不应有异常: {at.exception}"
    assert len(at.session_state["conversations"]) == 1
    assert at.session_state["current_conversation_id"] is not None
    _new_cid = at.session_state["current_conversation_id"]
    assert _new_cid != _first_cid
    assert at.session_state["conversations"][_new_cid]["messages"] == []


def test_rerun_does_not_duplicate_conversations():
    at = _run()
    _initial_count = len(at.session_state["conversations"])
    _initial_cid = at.session_state["current_conversation_id"]

    at.run()
    assert at.exception == [], f"不应有异常: {at.exception}"
    assert len(at.session_state["conversations"]) == _initial_count
    assert at.session_state["current_conversation_id"] == _initial_cid

    at.run()
    assert at.exception == [], f"不应有异常: {at.exception}"
    assert len(at.session_state["conversations"]) == _initial_count
    assert at.session_state["current_conversation_id"] == _initial_cid


def test_messages_reference_synced_with_conversation():
    at = _run()
    _cid = at.session_state["current_conversation_id"]

    at.chat_input[0].set_value("测试消息").run()
    assert at.exception == [], f"不应有异常: {at.exception}"
    assert len(at.session_state["messages"]) == 2
    assert len(at.session_state["conversations"][_cid]["messages"]) == 2
    assert at.session_state["messages"][0]["content"] == "测试消息"
    assert (
        at.session_state["conversations"][_cid]["messages"][0]["content"]
        == "测试消息"
    )