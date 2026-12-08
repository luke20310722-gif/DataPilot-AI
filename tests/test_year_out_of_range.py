"""专项测试：查询年份超出数据集日期范围时的明确提示。"""
import json
import pandas as pd
import pytest
from unittest.mock import MagicMock, patch

from src.agent import (
    ask_data_agent,
    _compute_date_range,
    _check_year_out_of_range,
)


def _make_llm_mock(rewritten_question, plan_json):
    llm = MagicMock()
    resp1 = MagicMock()
    resp1.content = rewritten_question
    resp2 = MagicMock()
    resp2.content = plan_json
    llm.invoke.side_effect = [resp1, resp2]
    return llm


def _plan_json(operation, params, output_type="number", output_format="json"):
    return json.dumps({
        "type": "plan",
        "operation": operation,
        "params": params,
        "output": {"type": output_type, "format": output_format},
    }, ensure_ascii=False)


def _run_agent(question, rewritten, plan_json, df, exec_return=None):
    if exec_return is None:
        exec_return = {"plan_id": "test", "output_type": "number", "data": 42.0}
    llm = _make_llm_mock(rewritten, plan_json)
    exec_mock = MagicMock(return_value=exec_return)
    with patch("src.agent.get_llm", return_value=llm), \
         patch("src.agent.retrieve_context", return_value=("", [])), \
         patch("src.agent.execute_plan", exec_mock):
        result = ask_data_agent(question, df)
    return result, exec_mock


class TestComputeDateRange:
    """_compute_date_range 单元测试。"""

    def test_01_single_date_column(self):
        df = pd.DataFrame({
            "日期": pd.to_datetime(["2011-01-01", "2014-12-31", "2012-06-15"]),
        })
        result = _compute_date_range(df)
        assert result is not None
        min_d, max_d = result
        assert min_d.year == 2011
        assert max_d.year == 2014

    def test_02_multiple_date_columns_union(self):
        df = pd.DataFrame({
            "Order Date": pd.to_datetime(["2011-01-01", "2014-12-31"]),
            "Ship Date": pd.to_datetime(["2012-01-01", "2015-06-30"]),
        })
        result = _compute_date_range(df)
        assert result is not None
        min_d, max_d = result
        assert min_d.year == 2011
        assert max_d.year == 2015

    def test_03_no_date_columns(self):
        df = pd.DataFrame({
            "Sales": [100.0, 200.0],
            "Region": ["East", "West"],
        })
        assert _compute_date_range(df) is None

    def test_04_all_null_dates(self):
        df = pd.DataFrame({
            "日期": pd.to_datetime([None, None]),
        })
        assert _compute_date_range(df) is None

    def test_05_null_values_ignored(self):
        df = pd.DataFrame({
            "日期": pd.to_datetime(["2011-01-01", None, "2014-12-31", None]),
        })
        result = _compute_date_range(df)
        assert result is not None
        min_d, max_d = result
        assert min_d.year == 2011
        assert max_d.year == 2014

    def test_06_one_column_all_null_other_valid(self):
        df = pd.DataFrame({
            "日期A": pd.to_datetime([None, None]),
            "日期B": pd.to_datetime(["2020-01-01", "2023-12-31"]),
        })
        result = _compute_date_range(df)
        assert result is not None
        min_d, max_d = result
        assert min_d.year == 2020
        assert max_d.year == 2023


class TestCheckYearOutOfRange:
    """_check_year_out_of_range 单元测试。"""

    def test_01_year_in_range_returns_none(self):
        df = pd.DataFrame({
            "日期": pd.to_datetime(["2011-01-01", "2014-12-31"]),
        })
        assert _check_year_out_of_range("查询2014年销售额", "查询2014年销售额", df) is None

    def test_02_year_above_range(self):
        df = pd.DataFrame({
            "日期": pd.to_datetime(["2011-01-01", "2014-12-31"]),
        })
        result = _check_year_out_of_range("查询2024年销售额", "查询2024年销售额", df)
        assert result is not None
        assert "2024" in result
        assert "2011" in result
        assert "2014" in result

    def test_03_year_below_range(self):
        df = pd.DataFrame({
            "日期": pd.to_datetime(["2020-01-01", "2023-12-31"]),
        })
        result = _check_year_out_of_range("查询2010年销售额", "查询2010年销售额", df)
        assert result is not None
        assert "2010" in result
        assert "2020" in result
        assert "2023" in result

    def test_04_no_year_in_question(self):
        df = pd.DataFrame({
            "日期": pd.to_datetime(["2011-01-01", "2014-12-31"]),
        })
        assert _check_year_out_of_range("查询总销售额", "查询总销售额", df) is None

    def test_05_no_date_columns_no_fabricated_range(self):
        df = pd.DataFrame({
            "Sales": [100.0, 200.0],
        })
        assert _check_year_out_of_range("查询2024年销售额", "查询2024年销售额", df) is None

    def test_06_multiple_years_skip(self):
        df = pd.DataFrame({
            "日期": pd.to_datetime(["2011-01-01", "2014-12-31"]),
        })
        assert _check_year_out_of_range("对比2024年和2025年", "对比2024年和2025年", df) is None

    def test_07_range_2020_2023_query_2024(self):
        df = pd.DataFrame({
            "日期": pd.to_datetime(["2020-01-01", "2023-12-31"]),
        })
        result = _check_year_out_of_range("查询2024年销售额", "查询2024年销售额", df)
        assert result is not None
        assert "2024" in result
        assert "2020" in result
        assert "2023" in result

    def test_08_range_2022_2026_query_2024_in_range(self):
        df = pd.DataFrame({
            "日期": pd.to_datetime(["2022-01-01", "2026-12-31"]),
        })
        assert _check_year_out_of_range("查询2024年销售额", "查询2024年销售额", df) is None

    def test_09_year_only_in_rewritten_question(self):
        df = pd.DataFrame({
            "日期": pd.to_datetime(["2011-01-01", "2014-12-31"]),
        })
        result = _check_year_out_of_range("查询销售额", "查询2024年销售额", df)
        assert result is not None
        assert "2024" in result

    def test_10_unparseable_dates_excluded_from_range(self):
        df = pd.DataFrame({
            "日期": pd.to_datetime(["2011-01-01", "2014-12-31", None, None]),
        })
        result = _check_year_out_of_range("查询2024年销售额", "查询2024年销售额", df)
        assert result is not None
        assert "2011" in result
        assert "2014" in result


class TestAgentYearOutOfRange:
    """Agent 级集成测试：超范围年份在计划生成前被拦截。"""

    def test_01_out_of_range_blocked_before_plan(self):
        """日期范围2011-2014，查询2024：在计划生成前拦截，LLM 只被调用一次（改写）。"""
        df = pd.DataFrame({
            "Order Date": pd.to_datetime(["2011-01-01", "2014-12-31", "2012-06-15"]),
            "Sales": [100.0, 200.0, 300.0],
        })
        plan = _plan_json("aggregate", {"agg": "sum", "column": "Sales"})
        llm = _make_llm_mock("查询2024年的总销售额", plan)
        exec_mock = MagicMock(return_value={"plan_id": "t", "output_type": "number", "data": 42.0})
        with patch("src.agent.get_llm", return_value=llm), \
             patch("src.agent.retrieve_context", return_value=("", [])), \
             patch("src.agent.execute_plan", exec_mock):
            result = ask_data_agent("查询2024年的总销售额", df)
        assert result["status"] == "ask"
        assert exec_mock.call_count == 0
        assert llm.invoke.call_count == 1
        assert "2024" in result["message"]
        assert "2011" in result["message"]
        assert "2014" in result["message"]

    def test_02_in_range_continues_analysis(self):
        """日期范围2011-2014，查询2014：正常继续分析。"""
        df = pd.DataFrame({
            "Order Date": pd.to_datetime(["2011-01-01", "2014-12-31", "2012-06-15"]),
            "Sales": [100.0, 200.0, 300.0],
        })
        plan = _plan_json("aggregate", {
            "agg": "sum", "column": "Sales",
            "filters": [{"field": "Order Date", "operator": "between",
                         "value": ["2014-01-01", "2014-12-31"]}],
        })
        result, exec_mock = _run_agent(
            "查询2014年的总销售额", "查询2014年的总销售额", plan, df
        )
        assert result["status"] == "success"
        assert exec_mock.call_count == 1

    def test_03_string_dates_with_unparseable_values(self):
        """字符串日期含无法解析的值：转换后范围计算不受干扰，超范围被拦截。"""
        df = pd.DataFrame({
            "成交日期": ["2020-01-15", "2023-06-01", "not-a-date", None, "2021-03-10"],
            "金额": [100.0, 200.0, 300.0, 400.0, 500.0],
        })
        plan = _plan_json("aggregate", {"agg": "sum", "column": "金额"})
        llm = _make_llm_mock("查询2024年的总金额", plan)
        exec_mock = MagicMock(return_value={"plan_id": "t", "output_type": "number", "data": 42.0})
        with patch("src.agent.get_llm", return_value=llm), \
             patch("src.agent.retrieve_context", return_value=("", [])), \
             patch("src.agent.execute_plan", exec_mock):
            result = ask_data_agent("查询2024年的总金额", df)
        assert result["status"] == "ask"
        assert exec_mock.call_count == 0
        assert "2024" in result["message"]
        assert "2020" in result["message"]
        assert "2023" in result["message"]


class TestDatasetIsolation:
    """更换数据集后不使用旧数据集的日期范围。"""

    def test_01_different_datasets_independent_ranges(self):
        df1 = pd.DataFrame({
            "日期": pd.to_datetime(["2011-01-01", "2014-12-31"]),
        })
        df2 = pd.DataFrame({
            "日期": pd.to_datetime(["2020-01-01", "2023-12-31"]),
        })
        r1 = _check_year_out_of_range("查询2024年数据", "查询2024年数据", df1)
        assert r1 is not None
        assert "2011" in r1 and "2014" in r1

        r2 = _check_year_out_of_range("查询2024年数据", "查询2024年数据", df2)
        assert r2 is not None
        assert "2020" in r2 and "2023" in r2

        r3 = _check_year_out_of_range("查询2022年数据", "查询2022年数据", df2)
        assert r3 is None

    def test_02_no_date_column_out_of_range_check_returns_none(self):
        """没有可识别日期字段：超范围检查返回 None，不编造日期范围。"""
        df = pd.DataFrame({
            "产品": ["A", "B", "C"],
            "销量": [10, 20, 30],
        })
        assert _check_year_out_of_range("查询2024年总销量", "查询2024年总销量", df) is None