"""专项测试：agent.py 年份筛选条件完整性检查。"""
import json
import pandas as pd
import pytest
from unittest.mock import MagicMock, patch

from src.agent import ask_data_agent, _filter_covers_year


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "Order Date": ["2014-01-15", "2014-06-01", "2013-03-10"],
        "Ship Date": ["2014-01-20", "2014-06-05", "2013-03-15"],
        "Sales": [100.0, 200.0, 300.0],
        "Region": ["East", "West", "Central"],
        "Category": ["Furniture", "Office Supplies", "Technology"],
    })


@pytest.fixture
def non_superstore_df():
    return pd.DataFrame({
        "成交日期": ["2023-01-15", "2023-06-01", "2022-03-10"],
        "金额": [100.0, 200.0, 300.0],
        "区域": ["浦东", "闵行", "徐汇"],
    })


def _make_llm_mock(rewritten_question, plan_json):
    """创建 mock LLM，第一次 invoke 返回改写问题，第二次返回计划 JSON。"""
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
    """运行 ask_data_agent，mock LLM/context/execute_plan，返回 (result, exec_mock)。"""
    if exec_return is None:
        exec_return = {"plan_id": "test", "output_type": "number", "data": 42.0}
    llm = _make_llm_mock(rewritten, plan_json)
    exec_mock = MagicMock(return_value=exec_return)
    with patch("src.agent.get_llm", return_value=llm), \
         patch("src.agent.retrieve_context", return_value=("", [])), \
         patch("src.agent.execute_plan", exec_mock):
        result = ask_data_agent(question, df)
    return result, exec_mock


class TestYearFilterCompleteness:
    """年份筛选条件完整性检查的 6 个测试用例。"""

    def test_01_question_has_year_rewrite_loses_year_no_filter(self, sample_df):
        """原始问题包含2024年，改写问题丢失年份，计划没有日期筛选：阻止执行。"""
        plan = _plan_json("aggregate", {"agg": "sum", "column": "Sales"})
        result, exec_mock = _run_agent(
            "查询2024年的总销售额",
            "查询总销售额",
            plan,
            sample_df,
        )
        assert result["status"] == "ask"
        assert exec_mock.call_count == 0
        assert "2024" in result["message"]

    def test_02_question_has_year_plan_has_correct_filter(self, sample_df):
        """原始问题包含2014年，计划包含2014年日期筛选：允许执行。"""
        plan = _plan_json("aggregate", {
            "agg": "sum", "column": "Sales",
            "filters": [{"field": "Order Date", "operator": "between",
                         "value": ["2014-01-01", "2014-12-31"]}],
        })
        result, exec_mock = _run_agent(
            "查询2014年的总销售额",
            "查询2014年的总销售额",
            plan,
            sample_df,
        )
        assert result["status"] == "success"
        assert exec_mock.call_count == 1

    def test_03_question_has_year_plan_has_wrong_year_filter(self, sample_df):
        """原始问题包含2014年，计划包含2013年筛选：阻止执行。"""
        plan = _plan_json("aggregate", {
            "agg": "sum", "column": "Sales",
            "filters": [{"field": "Order Date", "operator": "between",
                         "value": ["2013-01-01", "2013-12-31"]}],
        })
        result, exec_mock = _run_agent(
            "查询2014年的总销售额",
            "查询2014年的总销售额",
            plan,
            sample_df,
        )
        assert result["status"] == "ask"
        assert exec_mock.call_count == 0
        assert "2014" in result["message"]

    def test_04_plan_only_has_date_groupby_no_filter(self, sample_df):
        """计划只有日期分组，没有年份筛选：阻止执行。"""
        plan = _plan_json("date_groupby_agg", {
            "date_column": "Order Date", "granularity": "year",
            "agg": "sum", "column": "Sales",
        }, output_type="table", output_format="dataframe")
        result, exec_mock = _run_agent(
            "查询2014年的总销售额",
            "查询2014年的总销售额",
            plan,
            sample_df,
        )
        assert result["status"] == "ask"
        assert exec_mock.call_count == 0
        assert "2014" in result["message"]

    def test_05_year_out_of_range_blocked_before_plan(self, sample_df):
        """查询2024年但数据范围2013-2014：被超范围检查拦截，不执行计划。"""
        plan = _plan_json("aggregate", {
            "agg": "sum", "column": "Sales",
            "filters": [{"field": "Order Date", "operator": "between",
                         "value": ["2024-01-01", "2024-12-31"]}],
        })
        result, exec_mock = _run_agent(
            "查询2024年的总销售额",
            "查询2024年的总销售额",
            plan,
            sample_df,
            exec_return={"plan_id": "test", "output_type": "number", "data": None},
        )
        assert result["status"] == "ask"
        assert exec_mock.call_count == 0
        assert "2024" in result["message"]

    def test_06_no_explicit_year_normal_question(self, sample_df):
        """没有明确年份筛选要求的普通问题：不应被本次检查误拦截。"""
        plan = _plan_json("aggregate", {"agg": "sum", "column": "Sales"})
        result, exec_mock = _run_agent(
            "查询所有产品的总销售额",
            "查询所有产品的总销售额",
            plan,
            sample_df,
        )
        assert result["status"] == "success"
        assert exec_mock.call_count == 1

    def test_07_non_superstore_date_field_correct_filter(self, non_superstore_df):
        """非 Superstore 数据集（成交日期）的合法年份筛选不应被错误拦截。"""
        plan = _plan_json("aggregate", {
            "agg": "sum", "column": "金额",
            "filters": [{"field": "成交日期", "operator": "between",
                         "value": ["2023-01-01", "2023-12-31"]}],
        })
        result, exec_mock = _run_agent(
            "查询2023年的总金额",
            "查询2023年的总金额",
            plan,
            non_superstore_df,
        )
        assert result["status"] == "success"
        assert exec_mock.call_count == 1

class TestFilterCoversYearOperator:
    """_filter_covers_year 各操作符的保守判断测试。

    目标年份统一为 2014。仅 between 且边界恰好为 1 月 1 日至 12 月 31 日才放行。
    """

    DATE_COLS = {"Order Date", "Ship Date"}

    def test_01_between_exact_year_bounds(self):
        """between 2014-01-01 至 2014-12-31：放行。"""
        f = {"field": "Order Date", "operator": "between",
             "value": ["2014-01-01", "2014-12-31"]}
        assert _filter_covers_year(f, 2014, self.DATE_COLS) is True

    def test_02_between_lower_bound_off_by_one(self):
        """between 2014-01-02 至 2014-12-31：拦截。"""
        f = {"field": "Order Date", "operator": "between",
             "value": ["2014-01-02", "2014-12-31"]}
        assert _filter_covers_year(f, 2014, self.DATE_COLS) is False

    def test_03_between_wider_range(self):
        """between 2013-01-01 至 2015-12-31：拦截。"""
        f = {"field": "Order Date", "operator": "between",
             "value": ["2013-01-01", "2015-12-31"]}
        assert _filter_covers_year(f, 2014, self.DATE_COLS) is False

    def test_04_eq_single_date(self):
        """eq 2014-06-01：拦截。"""
        f = {"field": "Order Date", "operator": "eq", "value": "2014-06-01"}
        assert _filter_covers_year(f, 2014, self.DATE_COLS) is False

    def test_05_ne_single_date(self):
        """ne 2014-06-01：拦截。"""
        f = {"field": "Order Date", "operator": "ne", "value": "2014-06-01"}
        assert _filter_covers_year(f, 2014, self.DATE_COLS) is False

    def test_06_in_single_date(self):
        """in 只包含2014年某一天：拦截。"""
        f = {"field": "Order Date", "operator": "in", "value": ["2014-06-01"]}
        assert _filter_covers_year(f, 2014, self.DATE_COLS) is False

    def test_07_in_multiple_dates(self):
        """in 包含多个2014年日期：拦截。"""
        f = {"field": "Order Date", "operator": "in",
             "value": ["2014-01-01", "2014-06-01", "2014-12-31"]}
        assert _filter_covers_year(f, 2014, self.DATE_COLS) is False

    def test_08_ge_year_start(self):
        """ge 2014-01-01：拦截。"""
        f = {"field": "Order Date", "operator": "ge", "value": "2014-01-01"}
        assert _filter_covers_year(f, 2014, self.DATE_COLS) is False

    def test_09_gt_year_start(self):
        """gt 2014-01-01：拦截。"""
        f = {"field": "Order Date", "operator": "gt", "value": "2014-01-01"}
        assert _filter_covers_year(f, 2014, self.DATE_COLS) is False

    def test_10_le_year_end(self):
        """le 2014-12-31：拦截。"""
        f = {"field": "Order Date", "operator": "le", "value": "2014-12-31"}
        assert _filter_covers_year(f, 2014, self.DATE_COLS) is False

    def test_11_lt_year_end(self):
        """lt 2014-12-31：拦截。"""
        f = {"field": "Order Date", "operator": "lt", "value": "2014-12-31"}
        assert _filter_covers_year(f, 2014, self.DATE_COLS) is False

    def test_12_between_invalid_date_values(self):
        """日期格式错误或边界值无法解析：拦截。"""
        f = {"field": "Order Date", "operator": "between",
             "value": ["not-a-date", "2014-12-31"]}
        assert _filter_covers_year(f, 2014, self.DATE_COLS) is False

    def test_13_non_date_field(self):
        """非日期字段的 between：拦截。"""
        f = {"field": "Region", "operator": "between",
             "value": ["2014-01-01", "2014-12-31"]}
        assert _filter_covers_year(f, 2014, self.DATE_COLS) is False

    def test_14_ship_date_exact_year(self):
        """Ship Date 字段的正确 between 也应放行。"""
        f = {"field": "Ship Date", "operator": "between",
             "value": ["2014-01-01", "2014-12-31"]}
        assert _filter_covers_year(f, 2014, self.DATE_COLS) is True

    def test_15_non_superstore_date_field(self):
        """非 Superstore 日期字段（成交日期）的正确 between 也应放行。"""
        date_cols = {"成交日期"}
        f = {"field": "成交日期", "operator": "between",
             "value": ["2023-01-01", "2023-12-31"]}
        assert _filter_covers_year(f, 2023, date_cols) is True

    def test_16_non_superstore_date_field_not_in_date_cols(self):
        """字段不在 date_columns 集合中时：拦截。"""
        date_cols = {"成交日期"}
        f = {"field": "签约时间", "operator": "between",
             "value": ["2023-01-01", "2023-12-31"]}
        assert _filter_covers_year(f, 2023, date_cols) is False

class TestMultiFilterAndCombination:
    """多 filter AND 组合场景的 Agent 级测试。

    用户问题统一为"查询2014年总销售额"。
    阻止场景验证 execute_plan 未被调用，放行场景验证 execute_plan 被调用。
    """

    Q = "查询2014年的总销售额"
    RW = "查询2014年的总销售额"
    BETWEEN_2014 = {"field": "Order Date", "operator": "between",
                    "value": ["2014-01-01", "2014-12-31"]}

    def _run(self, filters, sample_df):
        plan = _plan_json("aggregate", {
            "agg": "sum", "column": "Sales", "filters": filters,
        })
        return _run_agent(self.Q, self.RW, plan, sample_df)

    def test_01_between_alone_allow(self, sample_df):
        """正确 between 单独存在：允许执行。"""
        result, exec_mock = self._run([self.BETWEEN_2014], sample_df)
        assert result["status"] == "success"
        assert exec_mock.call_count == 1

    def test_02_between_plus_same_field_eq_block(self, sample_df):
        """正确 between + 同字段 eq：阻止执行。"""
        filters = [self.BETWEEN_2014,
                   {"field": "Order Date", "operator": "eq", "value": "2014-06-01"}]
        result, exec_mock = self._run(filters, sample_df)
        assert result["status"] == "ask"
        assert exec_mock.call_count == 0

    def test_03_between_plus_same_field_ne_block(self, sample_df):
        """正确 between + 同字段 ne：阻止执行。"""
        filters = [self.BETWEEN_2014,
                   {"field": "Order Date", "operator": "ne", "value": "2014-06-01"}]
        result, exec_mock = self._run(filters, sample_df)
        assert result["status"] == "ask"
        assert exec_mock.call_count == 0

    def test_04_between_plus_same_field_in_block(self, sample_df):
        """正确 between + 同字段 in：阻止执行。"""
        filters = [self.BETWEEN_2014,
                   {"field": "Order Date", "operator": "in",
                    "value": ["2014-06-01", "2014-07-01"]}]
        result, exec_mock = self._run(filters, sample_df)
        assert result["status"] == "ask"
        assert exec_mock.call_count == 0

    def test_05_between_plus_same_field_gt_block(self, sample_df):
        """正确 between + 同字段 gt：阻止执行。"""
        filters = [self.BETWEEN_2014,
                   {"field": "Order Date", "operator": "gt", "value": "2014-06-01"}]
        result, exec_mock = self._run(filters, sample_df)
        assert result["status"] == "ask"
        assert exec_mock.call_count == 0

    def test_06_between_plus_same_field_lt_block(self, sample_df):
        """正确 between + 同字段 lt：阻止执行。"""
        filters = [self.BETWEEN_2014,
                   {"field": "Order Date", "operator": "lt", "value": "2014-06-01"}]
        result, exec_mock = self._run(filters, sample_df)
        assert result["status"] == "ask"
        assert exec_mock.call_count == 0

    def test_07_between_plus_other_date_field_block(self, sample_df):
        """正确 between + 其他日期字段筛选：阻止执行。"""
        filters = [self.BETWEEN_2014,
                   {"field": "Ship Date", "operator": "between",
                    "value": ["2014-06-01", "2014-06-30"]}]
        result, exec_mock = self._run(filters, sample_df)
        assert result["status"] == "ask"
        assert exec_mock.call_count == 0

    def test_08_between_plus_region_allow(self, sample_df):
        """正确 between + Region=East：允许执行。"""
        filters = [self.BETWEEN_2014,
                   {"field": "Region", "operator": "eq", "value": "East"}]
        result, exec_mock = self._run(filters, sample_df)
        assert result["status"] == "success"
        assert exec_mock.call_count == 1

    def test_09_between_plus_category_allow(self, sample_df):
        """正确 between + Category=Furniture：允许执行。"""
        filters = [self.BETWEEN_2014,
                   {"field": "Category", "operator": "eq", "value": "Furniture"}]
        result, exec_mock = self._run(filters, sample_df)
        assert result["status"] == "success"
        assert exec_mock.call_count == 1

    def test_10_between_plus_multiple_non_date_allow(self, sample_df):
        """正确 between + 非日期字段多个筛选：允许执行。"""
        filters = [self.BETWEEN_2014,
                   {"field": "Region", "operator": "eq", "value": "East"},
                   {"field": "Category", "operator": "eq", "value": "Furniture"}]
        result, exec_mock = self._run(filters, sample_df)
        assert result["status"] == "success"
        assert exec_mock.call_count == 1