"""多轮对话历史构建与问题改写机制测试。

本文件包含两类测试：
1. 运行时测试：直接调用 src/agent.py 的 rewrite_question() 生产函数，mock LLM 捕获实际 prompt，
   验证当前问题不出现在"历史"区域。
2. 静态检查：读取 app.py 源码，确认 history 构建使用 messages[:-1] 排除当前问题。
   （app.py 是 Streamlit 脚本，history 构建逻辑内联在脚本中，无法直接导入单元测试，
   故采用静态检查方式，此处明确标注。）
"""

import re
from unittest.mock import MagicMock

from src.agent import rewrite_question


def _capture_rewrite_prompt(question, history):
    """调用生产函数 rewrite_question，返回 LLM 实际收到的 prompt 文本。"""
    captured = {}

    mock_response = MagicMock()
    mock_response.content = "改写后的占位结果"

    def fake_invoke(prompt):
        captured["prompt"] = prompt
        return mock_response

    mock_llm = MagicMock()
    mock_llm.invoke = fake_invoke

    rewrite_question(question, mock_llm, history)
    return captured["prompt"]


def _split_prompt(prompt):
    """将 rewrite_question 的 prompt 拆分为 (history_section, current_section)。

    history_section: "以下是之前的对话历史：" 到 "用户当前问题：" 之间的文本
    current_section: "用户当前问题：" 之后的文本
    """
    marker = "用户当前问题："
    idx = prompt.find(marker)
    assert idx != -1, "prompt 中未找到 '用户当前问题：' 标记"

    before_marker = prompt[:idx]
    current_section = prompt[idx + len(marker):]

    hist_marker = "以下是之前的对话历史："
    hist_idx = before_marker.find(hist_marker)
    if hist_idx != -1:
        history_section = before_marker[hist_idx + len(hist_marker):]
    else:
        history_section = ""

    return history_section.strip(), current_section.strip()


# ============================================================
# 运行时测试：直接测试 rewrite_question() 生产函数
# ============================================================


def test_rewrite_first_turn_empty_history():
    """首轮提问：history 为空，prompt 中"历史"区域为空，当前问题仅在"当前问题"区域。"""
    question = "按地区统计销售额"
    history = []

    prompt = _capture_rewrite_prompt(question, history)
    history_section, current_section = _split_prompt(prompt)

    assert history_section == "", f"首轮 history 应为空，实际历史区域：{history_section!r}"
    assert question in current_section, f"当前问题应出现在'当前问题'区域：{current_section!r}"
    assert question not in history_section, "当前问题不应出现在'历史'区域"


def test_rewrite_followup_current_question_not_in_history_section():
    """连续追问：history 含上一轮（已配对 assistant），当前问题不出现在"历史"区域。"""
    question = "那华东区呢？"
    history = [
        {"user": "9月销售额", "assistant": "返回 DataFrame，3 行 × 2 列"},
    ]

    prompt = _capture_rewrite_prompt(question, history)
    history_section, current_section = _split_prompt(prompt)

    assert "9月销售额" in history_section, "上一轮用户问题应在'历史'区域"
    assert "返回 DataFrame，3 行 × 2 列" in history_section, "上一轮 assistant 摘要应在'历史'区域"
    assert question not in history_section, f"当前问题不应出现在'历史'区域：{history_section!r}"
    assert question in current_section, "当前问题应在'当前问题'区域"


def test_rewrite_unrelated_new_question_not_in_history_section():
    """无关新问题：history 含之前完整对话，当前问题不出现在"历史"区域。"""
    question = "查询库存最多的产品"
    history = [
        {"user": "按地区统计销售额", "assistant": "返回 DataFrame，17 行 × 2 列"},
    ]

    prompt = _capture_rewrite_prompt(question, history)
    history_section, current_section = _split_prompt(prompt)

    assert "按地区统计销售额" in history_section, "之前轮次应在'历史'区域"
    assert "返回 DataFrame，17 行 × 2 列" in history_section, "之前 assistant 摘要应在'历史'区域"
    assert question not in history_section, f"当前问题不应出现在'历史'区域：{history_section!r}"
    assert question in current_section, "当前问题应在'当前问题'区域"


def test_rewrite_multi_turn_history_all_previous_not_current():
    """多轮对话：history 含多轮历史，当前问题不出现在"历史"区域，所有历史轮次都在。"""
    question = "那 10 月呢？"
    history = [
        {"user": "9月销售额", "assistant": "返回 DataFrame，3 行 × 2 列"},
        {"user": "那华东区呢？", "assistant": "返回 DataFrame，1 行 × 2 列"},
    ]

    prompt = _capture_rewrite_prompt(question, history)
    history_section, current_section = _split_prompt(prompt)

    assert "9月销售额" in history_section
    assert "那华东区呢？" in history_section
    assert question not in history_section, f"当前问题不应出现在'历史'区域：{history_section!r}"
    assert question in current_section


def test_rewrite_history_with_empty_assistant():
    """history 中某轮 assistant 为空字符串时，当前问题仍不出现在"历史"区域。"""
    question = "那利润呢？"
    history = [
        {"user": "按地区统计销售额", "assistant": ""},
    ]

    prompt = _capture_rewrite_prompt(question, history)
    history_section, current_section = _split_prompt(prompt)

    assert "按地区统计销售额" in history_section
    assert question not in history_section, f"当前问题不应出现在'历史'区域：{history_section!r}"
    assert question in current_section


# ============================================================
# 静态检查：验证 app.py 中 history 构建排除最后一条消息
# （app.py 是 Streamlit 脚本，history 构建内联在脚本中，
#  无法直接导入单元测试，故采用静态源码检查。）
# ============================================================


def test_app_history_loop_excludes_last_message_static():
    """【静态检查】app.py 中 history 构建遍历应使用 messages[:-1] 排除当前问题。

    确认 app.py 不再使用 `for msg in st.session_state.messages:` 遍历全部消息，
    而是使用 `for msg in st.session_state.messages[:-1]:` 排除最后一条（当前问题）。
    """
    with open("app.py", "r", encoding="utf-8") as f:
        source = f.read()

    assert "for msg in st.session_state.messages[:-1]:" in source, (
        "app.py 应使用 'for msg in st.session_state.messages[:-1]:' 排除当前问题"
    )

    bare_loop_pattern = r"for\s+msg\s+in\s+st\.session_state\.messages\s*:"
    bare_matches = re.findall(bare_loop_pattern, source)
    assert len(bare_matches) == 0, (
        f"app.py 不应存在不带切片的 'for msg in st.session_state.messages:'，"
        f"找到 {bare_matches} 处"
    )