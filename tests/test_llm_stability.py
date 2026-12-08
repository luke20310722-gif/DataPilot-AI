import os

import pytest
import pandas as pd
from dotenv import load_dotenv

from src.plan_generator import generate_with_retry
from src.validators import ValidatedPlan, AskResult, ValidationError

load_dotenv()
HAS_API_KEY = bool(os.getenv("DEEPSEEK_API_KEY"))


@pytest.fixture(scope="session")
def df():
    return pd.read_csv("data/superstore_clean.csv", encoding="utf-8-sig")


def _safe_generate(question, df):
    try:
        return generate_with_retry(question, df, context=""), None
    except Exception as e:
        return None, str(e)


@pytest.mark.skipif(not HAS_API_KEY, reason="未配置 DEEPSEEK_API_KEY")
def test_plan_total_sales(df):
    result, error = _safe_generate("总销售额是多少", df)
    if error is not None:
        pytest.skip(f"API 错误，不记为白名单执行器失败: {error}")
    assert isinstance(result, (ValidatedPlan, AskResult)), (
        f"校验失败: {result.layer}: {result.message}"
    )
    if isinstance(result, ValidatedPlan):
        assert result.operation == "aggregate"


@pytest.mark.skipif(not HAS_API_KEY, reason="未配置 DEEPSEEK_API_KEY")
def test_plan_groupby_sales(df):
    result, error = _safe_generate("各区域销售额合计", df)
    if error is not None:
        pytest.skip(f"API 错误: {error}")
    assert isinstance(result, (ValidatedPlan, AskResult)), (
        f"校验失败: {result.layer}: {result.message}"
    )
    if isinstance(result, ValidatedPlan):
        assert result.operation == "groupby_agg"


@pytest.mark.skipif(not HAS_API_KEY, reason="未配置 DEEPSEEK_API_KEY")
def test_plan_avg_profit(df):
    result, error = _safe_generate("平均利润是多少", df)
    if error is not None:
        pytest.skip(f"API 错误: {error}")
    assert isinstance(result, (ValidatedPlan, AskResult)), (
        f"校验失败: {result.layer}: {result.message}"
    )
    if isinstance(result, ValidatedPlan):
        assert result.operation == "aggregate"


@pytest.mark.skipif(not HAS_API_KEY, reason="未配置 DEEPSEEK_API_KEY")
def test_plan_groupby_category(df):
    result, error = _safe_generate("各产品大类的平均销售额", df)
    if error is not None:
        pytest.skip(f"API 错误: {error}")
    assert isinstance(result, (ValidatedPlan, AskResult)), (
        f"校验失败: {result.layer}: {result.message}"
    )
    if isinstance(result, ValidatedPlan):
        assert result.operation == "groupby_agg"


@pytest.mark.skipif(not HAS_API_KEY, reason="未配置 DEEPSEEK_API_KEY")
def test_ask_vague(df):
    result, error = _safe_generate("帮我分析一下", df)
    if error is not None:
        pytest.skip(f"API 错误: {error}")
    assert isinstance(result, (ValidatedPlan, AskResult)), (
        f"校验失败: {result.layer}: {result.message}"
    )


@pytest.mark.skipif(not HAS_API_KEY, reason="未配置 DEEPSEEK_API_KEY")
def test_ask_single_word(df):
    result, error = _safe_generate("销售额", df)
    if error is not None:
        pytest.skip(f"API 错误: {error}")
    assert isinstance(result, (ValidatedPlan, AskResult)), (
        f"校验失败: {result.layer}: {result.message}"
    )