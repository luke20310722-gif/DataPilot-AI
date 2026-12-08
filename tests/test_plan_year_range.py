"""专项测试：计划级精确日期范围检查。

验证当多个日期字段范围不同时，系统能根据计划中实际使用的日期筛选字段
判断目标年份是否超出该字段自身范围，而非合并所有日期字段的并集范围。

Mock 边界：
- Mock LLM（网络受限）
- 不 Mock ask_data_agent、validate_response、execute_plan

真实执行环节：
- 日期转换
- 计划校验（validate_response → _validate_plan_content）
- 计划级超范围检查（_check_year_out_of_range_for_plan）
- 年份筛选完整性检查（_check_year_filter_completeness）
- 白名单执行（execute_plan）
"""
import json
import pandas as pd
import pytest
from unittest.mock import MagicMock

from src.agent import ask_data_agent, _check_year_out_of_range_for_plan


def _make_mock_llm(responses):
    llm = MagicMock()
    if isinstance(responses, str):
        llm.invoke.return_value = MagicMock(content=responses)
    else:
        llm.invoke.side_effect = [MagicMock(content=r) for r in responses]
    return llm


def _plan_json(operation, params, output_type="number", output_format="json"):
    return json.dumps({
        "type": "plan",
        "operation": operation,
        "params": params,
        "output": {"type": output_type, "format": output_format},
    }, ensure_ascii=False)


def _run_agent(question, rewritten, plan_json, df, monkeypatch):
    llm = _make_mock_llm([rewritten, plan_json])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    monkeypatch.setattr("src.agent.retrieve_context", lambda q, df=None, k=5: ("", []))
    return ask_data_agent(question, df, history=[])


@pytest.fixture
def superstore_df():
    """模拟 Superstore 双日期字段：Order Date 2011-2014, Ship Date 2011-2015。"""
    return pd.DataFrame({
        "Order Date": pd.to_datetime(["2011-01-01", "2014-12-31", "2013-06-15"]),
        "Ship Date": pd.to_datetime(["2011-01-03", "2015-01-07", "2013-06-20"]),
        "Sales": [100.0, 200.0, 300.0],
    })


class TestPlanYearOutOfRange:
    """计划级精确日期范围检查的集成测试。"""

    def test_01_order_date_2015_out_of_range(self, superstore_df, monkeypatch):
        """Order Date 2011-2014, Ship Date 2011-2015, 查询2015年按 Order Date 筛选：超范围。"""
        plan = _plan_json("aggregate", {
            "agg": "sum", "column": "Sales",
            "filters": [{"field": "Order Date", "operator": "between",
                         "value": ["2015-01-01", "2015-12-31"]}],
        })
        result = _run_agent(
            "查询2015年的总销售额", "查询2015年的总销售额",
            plan, superstore_df, monkeypatch
        )
        assert result["status"] == "ask"
        assert "2015" in result["message"]
        assert "Order Date" in result["message"]
        assert "2011" in result["message"]
        assert "2014" in result["message"]

    def test_02_ship_date_2015_in_range(self, superstore_df, monkeypatch):
        """相同数据, 查询2015年按 Ship Date 筛选：允许继续执行。"""
        plan = _plan_json("aggregate", {
            "agg": "sum", "column": "Sales",
            "filters": [{"field": "Ship Date", "operator": "between",
                         "value": ["2015-01-01", "2015-12-31"]}],
        })
        result = _run_agent(
            "查询2015年的发货情况", "查询2015年的发货情况",
            plan, superstore_df, monkeypatch
        )
        assert result["status"] == "success"
        assert result["data"] == pytest.approx(200.0)

    def test_03_year_2016_caught_by_coarse_check(self, superstore_df, monkeypatch):
        """查询2016年：被计划前粗筛拦截（并集范围 2011-2015）。"""
        plan = _plan_json("aggregate", {
            "agg": "sum", "column": "Sales",
            "filters": [{"field": "Order Date", "operator": "between",
                         "value": ["2016-01-01", "2016-12-31"]}],
        })
        llm = _make_mock_llm(["查询2016年的总销售额", plan])
        monkeypatch.setattr("src.agent.get_llm", lambda: llm)
        monkeypatch.setattr("src.agent.retrieve_context", lambda q, df=None, k=5: ("", []))
        result = ask_data_agent("查询2016年的总销售额", superstore_df, history=[])
        assert result["status"] == "ask"
        assert "2016" in result["message"]
        assert "2011" in result["message"]
        assert "2015" in result["message"]

    def test_04_order_date_2014_in_range(self, superstore_df, monkeypatch):
        """查询2014年按 Order Date 筛选：允许继续执行。"""
        plan = _plan_json("aggregate", {
            "agg": "sum", "column": "Sales",
            "filters": [{"field": "Order Date", "operator": "between",
                         "value": ["2014-01-01", "2014-12-31"]}],
        })
        result = _run_agent(
            "查询2014年的总销售额", "查询2014年的总销售额",
            plan, superstore_df, monkeypatch
        )
        assert result["status"] == "success"

    def test_05_non_superstore_date_field(self, monkeypatch):
        """非 Superstore 日期字段名「成交日期」：双字段场景下精确判断。"""
        df = pd.DataFrame({
            "成交日期": pd.to_datetime(["2020-01-01", "2023-12-31", "2022-06-15"]),
            "发货日期": pd.to_datetime(["2020-01-03", "2024-01-07", "2022-06-20"]),
            "金额": [100.0, 200.0, 300.0],
        })
        plan = _plan_json("aggregate", {
            "agg": "sum", "column": "金额",
            "filters": [{"field": "成交日期", "operator": "between",
                         "value": ["2024-01-01", "2024-12-31"]}],
        })
        result = _run_agent(
            "查询2024年的总金额", "查询2024年的总金额",
            plan, df, monkeypatch
        )
        assert result["status"] == "ask"
        assert "2024" in result["message"]
        assert "成交日期" in result["message"]
        assert "2020" in result["message"]
        assert "2023" in result["message"]

    def test_06_nat_and_null_values(self, monkeypatch):
        """日期列含 NaT 和空值时：范围计算正确。"""
        df = pd.DataFrame({
            "Order Date": pd.to_datetime(["2011-01-01", "2014-12-31", None, None]),
            "Ship Date": pd.to_datetime(["2011-01-03", "2015-01-07", None, None]),
            "Sales": [100.0, 200.0, 300.0, 400.0],
        })
        plan = _plan_json("aggregate", {
            "agg": "sum", "column": "Sales",
            "filters": [{"field": "Order Date", "operator": "between",
                         "value": ["2015-01-01", "2015-12-31"]}],
        })
        result = _run_agent(
            "查询2015年的总销售额", "查询2015年的总销售额",
            plan, df, monkeypatch
        )
        assert result["status"] == "ask"
        assert "2015" in result["message"]
        assert "Order Date" in result["message"]
        assert "2014" in result["message"]

    def test_07_no_valid_date_field_no_fabrication(self, monkeypatch):
        """没有有效日期字段时：不编造范围，交由现有机制处理。"""
        df = pd.DataFrame({
            "产品": ["A", "B", "C"],
            "销量": [10, 20, 30],
        })
        plan = _plan_json("aggregate", {"agg": "sum", "column": "销量"})
        result = _run_agent(
            "查询总销量", "查询总销量",
            plan, df, monkeypatch
        )
        assert result["status"] == "success"

    def test_08_multiple_years_not_blocked(self, superstore_df, monkeypatch):
        """多年份查询：不误拦截。"""
        plan = _plan_json("aggregate", {
            "agg": "sum", "column": "Sales",
            "filters": [{"field": "Order Date", "operator": "between",
                         "value": ["2014-01-01", "2014-12-31"]}],
        })
        result = _run_agent(
            "对比2014年和2015年的销售额", "对比2014年和2015年的销售额",
            plan, superstore_df, monkeypatch
        )
        assert result["status"] == "success"


class TestPlanYearOutOfRangeUnit:
    """_check_year_out_of_range_for_plan 单元测试。"""

    def test_01_no_filters_returns_none(self):
        from src.validators import ValidatedPlan
        df = pd.DataFrame({
            "日期": pd.to_datetime(["2011-01-01", "2014-12-31"]),
            "Sales": [100.0, 200.0],
        })
        plan = ValidatedPlan(
            plan_id="t", operation="aggregate",
            params={"agg": "sum", "column": "Sales"},
            output_type="number", output_format="json",
        )
        assert _check_year_out_of_range_for_plan("查询2015年", "查询2015年", plan, df) is None

    def test_02_filter_not_covering_year_returns_none(self):
        from src.validators import ValidatedPlan
        df = pd.DataFrame({
            "Order Date": pd.to_datetime(["2011-01-01", "2014-12-31"]),
            "Sales": [100.0, 200.0],
        })
        plan = ValidatedPlan(
            plan_id="t", operation="aggregate",
            params={"agg": "sum", "column": "Sales",
                    "filters": [{"field": "Order Date", "operator": "eq",
                                 "value": "2014-06-01"}]},
            output_type="number", output_format="json",
        )
        assert _check_year_out_of_range_for_plan("查询2014年", "查询2014年", plan, df) is None

    def test_03_date_groupby_agg_uses_filter_not_date_column(self, monkeypatch):
        """date_groupby_agg：用 filters 中的日期字段判断，不用 date_column。"""
        df = pd.DataFrame({
            "Order Date": pd.to_datetime(["2011-01-01", "2014-12-31", "2013-06-15"]),
            "Ship Date": pd.to_datetime(["2011-01-03", "2015-01-07", "2013-06-20"]),
            "Sales": [100.0, 200.0, 300.0],
        })
        plan = _plan_json("date_groupby_agg", {
            "date_column": "Ship Date",
            "granularity": "year",
            "agg": "sum", "column": "Sales",
            "filters": [{"field": "Order Date", "operator": "between",
                         "value": ["2015-01-01", "2015-12-31"]}],
        }, output_type="table", output_format="dataframe")
        result = _run_agent(
            "查询2015年按年统计销售额", "查询2015年按年统计销售额",
            plan, df, monkeypatch
        )
        assert result["status"] == "ask"
        assert "2015" in result["message"]
        assert "Order Date" in result["message"]
        assert "2014" in result["message"]