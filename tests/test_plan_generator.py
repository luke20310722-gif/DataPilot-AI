import pytest
import pandas as pd
from unittest.mock import MagicMock

from src.plan_generator import (
    _build_prompt,
    _build_reflect_prompt,
    generate_response,
    generate_with_retry,
    LLMInvocationError,
)
from src.validators import ValidatedPlan, AskResult, ValidationError


@pytest.fixture(scope="session")
def df():
    return pd.read_csv("data/superstore_clean.csv", encoding="utf-8-sig")


def _make_mock_llm(responses):
    llm = MagicMock()
    if isinstance(responses, str):
        llm.invoke.return_value.content = responses
    else:
        llm.invoke.side_effect = [MagicMock(content=r) for r in responses]
    return llm


def test_build_prompt_no_chart(df):
    columns_info = list(df.columns)
    prompt = _build_prompt("总销售额是多少", columns_info, "")
    assert "chart" not in prompt
    assert "png_base64" not in prompt


def test_build_prompt_contains_columns(df):
    columns_info = list(df.columns)
    context = "Sales: 销售额"
    question = "总销售额是多少"
    prompt = _build_prompt(question, columns_info, context)
    assert question in prompt
    assert "Sales" in prompt
    assert context in prompt


def test_build_reflect_prompt_contains_all(df):
    columns_info = list(df.columns)
    context = "Sales: 销售额"
    question = "总销售额是多少"
    error = ValidationError(layer="L4", message="列 'hacked' 不存在于数据中")
    original_response = '{"type":"plan","operation":"aggregate","params":{"agg":"sum","column":"hacked"},"output":{"type":"number","format":"json"}}'
    prompt = _build_reflect_prompt(
        question, original_response, error, columns_info, context
    )
    assert question in prompt
    assert "hacked" in prompt
    assert original_response in prompt
    assert "L4" in prompt
    assert "Sales" in prompt
    assert context in prompt


def test_llm_exception_raises_invocation_error(df):
    original_error = RuntimeError("API connection failed")
    llm = MagicMock()
    llm.invoke.side_effect = original_error

    with pytest.raises(LLMInvocationError):
        generate_with_retry("总销售额是多少", df, llm=llm)

    assert llm.invoke.call_count == 1


def test_llm_exception_preserves_cause(df):
    original_error = ConnectionError("network timeout")
    llm = MagicMock()
    llm.invoke.side_effect = original_error

    with pytest.raises(LLMInvocationError) as exc_info:
        generate_response("总销售额是多少", df, llm=llm)

    assert exc_info.value.__cause__ is original_error


def test_generate_response_returns_validated_plan(df):
    valid_json = '{"type":"plan","operation":"aggregate","params":{"agg":"sum","column":"Sales"},"output":{"type":"number","format":"json"}}'
    llm = _make_mock_llm(valid_json)

    result = generate_response("总销售额是多少", df, llm=llm)

    assert isinstance(result, ValidatedPlan)
    assert result.operation == "aggregate"
    assert llm.invoke.call_count == 1


def test_generate_response_returns_ask_result(df):
    ask_json = '{"type":"ask","message":"请问您想分析哪个字段？"}'
    llm = _make_mock_llm(ask_json)

    result = generate_response("帮我分析一下", df, llm=llm)

    assert isinstance(result, AskResult)
    assert result.message == "请问您想分析哪个字段？"
    assert llm.invoke.call_count == 1


def test_retry_success_after_failure(df):
    invalid_json = '{"type":"plan","operation":"aggregate","params":{"agg":"sum","column":"hacked"},"output":{"type":"number","format":"json"}}'
    valid_json = '{"type":"plan","operation":"aggregate","params":{"agg":"sum","column":"Sales"},"output":{"type":"number","format":"json"}}'
    llm = _make_mock_llm([invalid_json, valid_json])

    result = generate_with_retry("总销售额是多少", df, llm=llm)

    assert isinstance(result, ValidatedPlan)
    assert result.operation == "aggregate"
    assert llm.invoke.call_count == 2

def test_prompt_contains_filters_format(df):
    columns_info = list(df.columns)
    prompt = _build_prompt("查询2014年的总销售额", columns_info, "")
    assert "filters" in prompt
    assert '"field"' in prompt or "field" in prompt
    assert '"operator"' in prompt or "operator" in prompt
    assert '"value"' in prompt or "value" in prompt


def test_prompt_contains_all_operators(df):
    columns_info = list(df.columns)
    prompt = _build_prompt("查询总销售额", columns_info, "")
    for op in ("eq", "ne", "gt", "lt", "ge", "le", "in", "between"):
        assert op in prompt, f"操作符 '{op}' 未出现在 prompt 中"


def test_prompt_contains_and_logic(df):
    columns_info = list(df.columns)
    prompt = _build_prompt("查询总销售额", columns_info, "")
    assert "AND" in prompt


def test_prompt_must_not_omit_filters(df):
    columns_info = list(df.columns)
    prompt = _build_prompt("查询2014年的总销售额", columns_info, "")
    assert "不能遗漏" in prompt or "绝不能遗漏" in prompt or "必须全部转换" in prompt


def test_prompt_date_groupby_not_replace_filter(df):
    columns_info = list(df.columns)
    prompt = _build_prompt("查询2014年的总销售额", columns_info, "")
    assert "不能替代" in prompt
    assert "日期筛选" in prompt or "日期分组" in prompt


def test_prompt_no_filter_question_still_valid(df):
    columns_info = list(df.columns)
    prompt = _build_prompt("查询总销售额", columns_info, "")
    assert "没有提出任何筛选条件" in prompt or "filters 为空" in prompt


def test_prompt_contains_filter_examples(df):
    columns_info = list(df.columns)
    prompt = _build_prompt("查询2014年的总销售额", columns_info, "")
    assert "between" in prompt
    assert "2014-01-01" in prompt
    assert "2014-12-31" in prompt
    assert "日期列" in prompt
    assert "分类列" in prompt
    assert "类别值" in prompt
    assert "分区列" in prompt
    assert "分区值" in prompt


def test_prompt_date_column_not_hardcoded(df):
    """date_column 指令不应硬编码 Order Date 或 Ship Date。"""
    columns_info = list(df.columns)
    prompt = _build_prompt("查询2014年的总销售额", columns_info, "")
    assert "必须是 Order Date 或 Ship Date" not in prompt
    assert "日期类型" in prompt or "datetime64" in prompt


def test_prompt_date_column_instruction_for_non_superstore():
    """非 Superstore 数据集的 Prompt 不应包含 Order Date/Ship Date 硬编码限制。"""
    columns_info = ["成交日期", "金额", "区域"]
    prompt = _build_prompt("查询2023年的总金额", columns_info, "")
    assert "必须是 Order Date 或 Ship Date" not in prompt
    assert "日期类型" in prompt or "datetime64" in prompt
    assert "成交日期" in prompt

def test_build_prompt_contains_field_profile(df):
    columns_info = list(df.columns)
    profile = "Sales: float64, 范围 [1.0, 1000.0]"
    prompt = _build_prompt("查询总销售额", columns_info, "", field_profile=profile)
    assert "字段画像" in prompt
    assert profile in prompt


def test_build_reflect_prompt_contains_field_profile(df):
    columns_info = list(df.columns)
    profile = "Sales: float64, 范围 [1.0, 1000.0]"
    error = ValidationError(layer="L4", message="测试错误")
    prompt = _build_reflect_prompt(
        "查询总销售额", '{"type": "plan"}', error, columns_info, "",
        field_profile=profile
    )
    assert "字段画像" in prompt
    assert profile in prompt


def test_build_prompt_without_field_profile_backward_compatible(df):
    columns_info = list(df.columns)
    prompt = _build_prompt("查询总销售额", columns_info, "")
    assert "字段画像" in prompt


def test_generate_with_retry_passes_field_profile(df):
    profile = "Sales: float64, 范围 [1.0, 1000.0]"
    mock_llm = _make_mock_llm('{"type": "ask", "message": "测试追问"}')
    result = generate_with_retry(
        "查询总销售额", df, context="", llm=mock_llm, field_profile=profile
    )
    assert isinstance(result, AskResult)
    invoked_prompt = mock_llm.invoke.call_args_list[0][0][0]
    assert "字段画像" in invoked_prompt
    assert profile in invoked_prompt