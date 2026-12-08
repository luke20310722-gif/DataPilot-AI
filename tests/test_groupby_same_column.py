"""回归测试：groupby_agg / groupby_nunique_topn 中 group_by 与 column 同名时
reset_index() 列名冲突的修复，以及 PlanValidationError 与 ValueError 的区分。

覆盖场景：
1. 同字段分组并 count 自身字段（不抛异常）
2. 同字段分组并按统计结果降序排序
3. 统计结果正确，最高频岗位正确
4. 空值处理符合既定 count 语义
5. groupby_nunique_topn 同名字段场景
6. 非同名字段的原有 groupby_agg 行为不回归
7. 非法排序字段仍然被校验拒绝
8. Agent 执行异常不再显示成"执行前校验失败"
9. 真实 Agent 流程模拟"出现次数最多的岗位名称是什么？"
"""
import pandas as pd
import pytest
from unittest.mock import MagicMock

from src.validators import validate_response, ValidatedPlan, ValidationError
from src.whitelist import execute_plan, PlanValidationError
from src.agent import ask_data_agent


def _make_mock_llm(responses):
    llm = MagicMock()
    if isinstance(responses, str):
        llm.invoke.return_value = MagicMock(content=responses)
    else:
        llm.invoke.side_effect = [MagicMock(content=r) for r in responses]
    return llm


SAME_COL_COUNT_JSON = (
    '{"type":"plan","operation":"groupby_agg",'
    '"params":{"group_by":["岗位名称"],"agg":"count","column":"岗位名称"},'
    '"output":{"type":"table","format":"dataframe"}}'
)

SAME_COL_COUNT_SORT_DESC_JSON = (
    '{"type":"plan","operation":"groupby_agg",'
    '"params":{"group_by":["岗位名称"],"agg":"count","column":"岗位名称",'
    '"sort":{"by":"岗位名称","order":"desc"}},'
    '"output":{"type":"table","format":"dataframe"}}'
)

SAME_COL_NUNIQUE_JSON = (
    '{"type":"plan","operation":"groupby_nunique_topn",'
    '"params":{"group_by":["岗位名称"],"count_column":"岗位名称","top_n":3},'
    '"output":{"type":"table","format":"dataframe"}}'
)

DIFF_COL_GROUPBY_JSON = (
    '{"type":"plan","operation":"groupby_agg",'
    '"params":{"group_by":["地区"],"agg":"sum","column":"销售额"},'
    '"output":{"type":"table","format":"dataframe"}}'
)

INVALID_SORT_JSON = (
    '{"type":"plan","operation":"groupby_agg",'
    '"params":{"group_by":["岗位名称"],"agg":"count","column":"岗位名称",'
    '"sort":{"by":"不存在","order":"desc"}},'
    '"output":{"type":"table","format":"dataframe"}}'
)


@pytest.fixture
def df_jobs():
    return pd.DataFrame({
        "岗位名称": ["工程师", "工程师", "产品经理", "工程师", "产品经理", "设计师"]
    })


@pytest.fixture
def df_jobs_with_nan():
    return pd.DataFrame({
        "岗位名称": ["工程师", "工程师", None, "工程师", None]
    })


@pytest.fixture
def df_sales():
    return pd.DataFrame({
        "地区": ["华东", "华东", "华北", "华东"],
        "销售额": [100.0, 200.0, 150.0, 50.0],
    })


class TestGroupbyAggSameColumn:
    """测试 1-3：同字段分组并 count 自身字段。"""

    def test_same_column_count_no_exception(self, df_jobs):
        plan = validate_response(SAME_COL_COUNT_JSON, df_jobs)
        assert isinstance(plan, ValidatedPlan)
        result = execute_plan(plan, df_jobs)
        data = result["data"]

        assert "岗位名称" in data.columns
        assert "岗位名称_count" in data.columns
        assert len(data) == 3

    def test_same_column_count_sort_desc(self, df_jobs):
        plan = validate_response(SAME_COL_COUNT_SORT_DESC_JSON, df_jobs)
        assert isinstance(plan, ValidatedPlan)
        result = execute_plan(plan, df_jobs)
        data = result["data"]

        counts = data["岗位名称_count"].tolist()
        assert counts == sorted(counts, reverse=True)
        assert counts[0] == 3
        assert counts[1] == 2
        assert counts[2] == 1

    def test_most_frequent_job_correct(self, df_jobs):
        plan = validate_response(SAME_COL_COUNT_SORT_DESC_JSON, df_jobs)
        result = execute_plan(plan, df_jobs)
        data = result["data"]

        assert data.iloc[0]["岗位名称"] == "工程师"
        assert data.iloc[0]["岗位名称_count"] == 3
        assert data.iloc[1]["岗位名称"] == "产品经理"
        assert data.iloc[1]["岗位名称_count"] == 2
        assert data.iloc[2]["岗位名称"] == "设计师"
        assert data.iloc[2]["岗位名称_count"] == 1


class TestGroupbyAggSameColumnNullSemantics:
    """测试 4：空值处理符合既定 count 语义。"""

    def test_nan_group_count_is_zero(self, df_jobs_with_nan):
        plan = validate_response(SAME_COL_COUNT_JSON, df_jobs_with_nan)
        assert isinstance(plan, ValidatedPlan)
        result = execute_plan(plan, df_jobs_with_nan)
        data = result["data"]

        assert "岗位名称" in data.columns
        assert "岗位名称_count" in data.columns
        assert len(data) == 2

        engineer_rows = data[data["岗位名称"] == "工程师"]
        assert len(engineer_rows) == 1
        assert engineer_rows["岗位名称_count"].iloc[0] == 3

        nan_rows = data[data["岗位名称"].isna()]
        assert len(nan_rows) == 1
        assert nan_rows["岗位名称_count"].iloc[0] == 0


class TestGroupbyNuniqueTopnSameColumn:
    """测试 5：groupby_nunique_topn 同名字段场景。"""

    def test_nunique_same_column_no_exception(self, df_jobs):
        plan = validate_response(SAME_COL_NUNIQUE_JSON, df_jobs)
        assert isinstance(plan, ValidatedPlan)
        result = execute_plan(plan, df_jobs)
        data = result["data"]

        assert "岗位名称" in data.columns
        assert "岗位名称_nunique" in data.columns
        assert len(data) == 3
        assert all(v == 1 for v in data["岗位名称_nunique"].tolist())


class TestGroupbyAggDifferentColumnNoRegression:
    """测试 6：非同名字段的原有 groupby_agg 行为不回归。"""

    def test_different_column_not_renamed(self, df_sales):
        plan = validate_response(DIFF_COL_GROUPBY_JSON, df_sales)
        assert isinstance(plan, ValidatedPlan)
        result = execute_plan(plan, df_sales)
        data = result["data"]

        assert "地区" in data.columns
        assert "销售额" in data.columns
        assert len(data) == 2

        by_region = data.set_index("地区")["销售额"]
        assert by_region["华东"] == 350.0
        assert by_region["华北"] == 150.0


class TestInvalidSortStillRejected:
    """测试 7：非法排序字段仍然被校验拒绝。"""

    def test_invalid_sort_field_rejected(self, df_jobs):
        plan = validate_response(INVALID_SORT_JSON, df_jobs)
        assert isinstance(plan, ValidationError)
        assert plan.layer == "L4"


class TestAgentExecutionErrorNotValidationError:
    """测试 8：Agent 执行异常不再显示成"执行前校验失败"。"""

    def test_pandas_value_error_is_execution_error(self, monkeypatch):
        df = pd.DataFrame({"岗位名称": ["工程师", "产品经理"]})
        llm = _make_mock_llm(["出现次数最多的岗位名称", SAME_COL_COUNT_JSON])
        monkeypatch.setattr("src.agent.get_llm", lambda: llm)
        monkeypatch.setattr("src.agent.retrieve_context", lambda q, df=None, k=5: ("", []))
        monkeypatch.setattr(
            "src.agent.execute_plan",
            MagicMock(side_effect=ValueError("cannot insert 岗位名称, already exists")),
        )

        response = ask_data_agent("出现次数最多的岗位名称", df, history=[])

        assert response["status"] == "execution_error"
        assert "执行前校验失败" not in response["message"]
        assert "分析执行过程中出错" in response["message"]

    def test_plan_validation_error_is_validation_error(self, monkeypatch):
        df = pd.DataFrame({"岗位名称": ["工程师", "产品经理"]})
        llm = _make_mock_llm(["问题", SAME_COL_COUNT_JSON])
        monkeypatch.setattr("src.agent.get_llm", lambda: llm)
        monkeypatch.setattr("src.agent.retrieve_context", lambda q, df=None, k=5: ("", []))
        monkeypatch.setattr(
            "src.agent.execute_plan",
            MagicMock(side_effect=PlanValidationError("计划内容校验失败: L4: ...")),
        )

        response = ask_data_agent("问题", df, history=[])

        assert response["status"] == "validation_error"
        assert "执行前校验失败" in response["message"]


class TestAgentRealFlowMostFrequentJob:
    """测试 9：真实 Agent 流程模拟"出现次数最多的岗位名称是什么？"。"""

    def test_real_flow_returns_most_frequent_job(self, df_jobs, monkeypatch):
        llm = _make_mock_llm(["出现次数最多的岗位名称是什么？", SAME_COL_COUNT_SORT_DESC_JSON])
        monkeypatch.setattr("src.agent.get_llm", lambda: llm)
        monkeypatch.setattr("src.agent.retrieve_context", lambda q, df=None, k=5: ("字段名：岗位名称", []))

        response = ask_data_agent("出现次数最多的岗位名称是什么？", df_jobs, history=[])

        assert response["status"] == "success"
        data = response["data"]
        assert isinstance(data, pd.DataFrame)
        assert data.iloc[0]["岗位名称"] == "工程师"
        assert data.iloc[0]["岗位名称_count"] == 3