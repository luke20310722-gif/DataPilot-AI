"""通用 CSV 兼容测试：统计语义、默认记录数、结果列名、四种独立数据集。

覆盖：
- size（记录数）/ count（字段非空值）/ nunique（去重）语义区分
- sum/mean 等聚合不回归
- 排序、Top N、同名分组
- 日期分组 size/count
- 结果解释适配
- rewrite_question prompt 约束
- 四种独立数据集
- 错误处理
"""
import pandas as pd
import pytest
from unittest.mock import MagicMock

from src.validators import validate_response, ValidatedPlan, ValidationError, get_agg_result_name
from src.whitelist import execute_plan, PlanValidationError
from src.agent import rewrite_question, ask_data_agent
from src.result_explainer import extract_key_findings


def _make_plan(operation, params, output_type="table", output_format="dataframe"):
    return ValidatedPlan(
        plan_id="test", operation=operation, params=params,
        output_type=output_type, output_format=output_format,
    )


def _make_mock_llm(responses):
    llm = MagicMock()
    if isinstance(responses, str):
        llm.invoke.return_value = MagicMock(content=responses)
    else:
        llm.invoke.side_effect = [MagicMock(content=r) for r in responses]
    return llm


# ============================================================
# 四种独立数据集 fixtures
# ============================================================

@pytest.fixture
def df_jobs():
    """数据集 A：岗位数据"""
    return pd.DataFrame({
        "岗位名称": ["工程师", "工程师", "产品经理", "工程师", "设计师", None],
        "工作城市": ["北京", "上海", "北京", "杭州", "上海", "北京"],
        "薪资": [15000.0, 18000.0, 20000.0, 16000.0, 17000.0, None],
    })


@pytest.fixture
def df_products():
    """数据集 B：商品数据"""
    return pd.DataFrame({
        "商品类别": ["电子", "电子", "服装", "食品", "电子", "服装"],
        "商品名称": ["手机", "电脑", "T恤", "饼干", "平板", "裤子"],
        "单价": [2999.0, 5999.0, 99.0, 15.0, 1999.0, 129.0],
        "库存": [100, 50, 200, 500, 80, 150],
    })


@pytest.fixture
def df_orders():
    """数据集 C：订单数据"""
    return pd.DataFrame({
        "订单编号": ["ORD001", "ORD002", "ORD003", "ORD004", "ORD005"],
        "下单日期": pd.to_datetime(["2024-01-15", "2024-02-20", "2024-01-30", "2024-03-10", "2024-02-15"]),
        "订单金额": [1000.0, 2000.0, 1500.0, 3000.0, 2500.0],
        "客户地区": ["华东", "华北", "华东", "华南", "华北"],
    })


@pytest.fixture
def df_mixed():
    """数据集 D：自定义混合数据（不同字段名、列顺序、数据类型、缺失值）"""
    return pd.DataFrame({
        "类别": ["X", "Y", "X", None, "Y", "X", "Z"],
        "数值": [10.0, 20.0, None, 40.0, 50.0, 60.0, 70.0],
        "标签": ["a", "b", "a", "c", None, "a", "b"],
        "时间戳": pd.to_datetime(["2024-01-01", "2024-01-15", "2024-02-01", "2024-02-15", "2024-03-01", "2024-03-15", "2024-04-01"]),
    })


# ============================================================
# P0-1: Schema 完整性验证
# ============================================================

class TestSchemaSizeValidation:
    """size 不依赖 column，其他聚合仍要求 column。"""

    def test_size_without_column_passes_validation(self, df_jobs):
        """size 计划不提供 column 也能通过校验"""
        resp = '{"type":"plan","operation":"groupby_agg","params":{"group_by":["工作城市"],"agg":"size"},"output":{"type":"table","format":"dataframe"}}'
        plan = validate_response(resp, df_jobs)
        assert isinstance(plan, ValidatedPlan)

    def test_size_without_column_executes_correctly(self, df_jobs):
        """size 不提供 column 时正确执行，结果列名为"记录数" """
        plan = _make_plan("groupby_agg", {"group_by": ["工作城市"], "agg": "size"})
        result = execute_plan(plan, df_jobs)
        data = result["data"]
        assert "记录数" in data.columns
        assert "工作城市" in data.columns
        by_city = data.set_index("工作城市")["记录数"]
        assert by_city["北京"] == 3
        assert by_city["上海"] == 2
        assert by_city["杭州"] == 1

    def test_count_without_column_rejected(self, df_jobs):
        """count 不提供 column 时被校验拒绝"""
        resp = '{"type":"plan","operation":"groupby_agg","params":{"group_by":["工作城市"],"agg":"count"},"output":{"type":"table","format":"dataframe"}}'
        plan = validate_response(resp, df_jobs)
        assert isinstance(plan, ValidationError)
        assert "column" in plan.message

    def test_sum_without_column_rejected(self, df_jobs):
        """sum 不提供 column 时被校验拒绝"""
        resp = '{"type":"plan","operation":"groupby_agg","params":{"group_by":["工作城市"],"agg":"sum"},"output":{"type":"table","format":"dataframe"}}'
        plan = validate_response(resp, df_jobs)
        assert isinstance(plan, ValidationError)

    def test_date_groupby_size_without_column(self, df_orders):
        """date_groupby_agg size 不提供 column 也能通过校验"""
        resp = '{"type":"plan","operation":"date_groupby_agg","params":{"date_column":"下单日期","granularity":"month","agg":"size"},"output":{"type":"table","format":"dataframe"}}'
        plan = validate_response(resp, df_orders)
        assert isinstance(plan, ValidatedPlan)


# ============================================================
# 普通分组：size / count / nunique / sum / mean
# ============================================================

class TestGroupbyAggSize:
    """size 统计每组全部记录数，包括其他字段为空的行。"""

    def test_size_counts_all_rows_including_nan(self, df_jobs):
        """size 统计全部行数，包括岗位名称为空的行"""
        plan = _make_plan("groupby_agg", {"group_by": ["工作城市"], "agg": "size"})
        result = execute_plan(plan, df_jobs)
        data = result["data"]
        by_city = data.set_index("工作城市")["记录数"]
        assert by_city["北京"] == 3
        assert by_city["上海"] == 2
        assert by_city["杭州"] == 1
        assert data["记录数"].sum() == 6

    def test_size_result_column_name(self, df_jobs):
        plan = _make_plan("groupby_agg", {"group_by": ["工作城市"], "agg": "size"})
        result = execute_plan(plan, df_jobs)
        assert "记录数" in result["data"].columns

    def test_size_with_sort_desc(self, df_jobs):
        plan = _make_plan("groupby_agg", {
            "group_by": ["工作城市"], "agg": "size",
            "sort": {"by": "记录数", "order": "desc"}
        })
        result = execute_plan(plan, df_jobs)
        counts = result["data"]["记录数"].tolist()
        assert counts == sorted(counts, reverse=True)


class TestGroupbyAggCount:
    """count 统计指定字段的非空值数量。"""

    def test_count_excludes_nan(self, df_jobs):
        """count 排除 NaN 值"""
        plan = _make_plan("groupby_agg", {
            "group_by": ["工作城市"], "agg": "count", "column": "岗位名称"
        })
        result = execute_plan(plan, df_jobs)
        data = result["data"]
        assert "岗位名称_count" in data.columns
        by_city = data.set_index("工作城市")["岗位名称_count"]
        assert by_city["北京"] == 2
        assert by_city["上海"] == 2
        assert by_city["杭州"] == 1

    def test_count_result_column_name(self, df_jobs):
        plan = _make_plan("groupby_agg", {
            "group_by": ["工作城市"], "agg": "count", "column": "薪资"
        })
        result = execute_plan(plan, df_jobs)
        assert "薪资_count" in result["data"].columns

    def test_count_differs_from_size(self, df_jobs):
        """count 与 size 结果不同（当字段有 NaN 时）"""
        size_plan = _make_plan("groupby_agg", {"group_by": ["工作城市"], "agg": "size"})
        count_plan = _make_plan("groupby_agg", {
            "group_by": ["工作城市"], "agg": "count", "column": "岗位名称"
        })
        size_result = execute_plan(size_plan, df_jobs)["data"].set_index("工作城市")["记录数"]
        count_result = execute_plan(count_plan, df_jobs)["data"].set_index("工作城市")["岗位名称_count"]
        assert size_result["北京"] == 3
        assert count_result["北京"] == 2


class TestGroupbyAggNunique:
    """nunique 统计指定字段的不同非空值数量。"""

    def test_nunique_basic(self, df_jobs):
        plan = _make_plan("groupby_nunique_topn", {
            "group_by": ["工作城市"], "count_column": "岗位名称", "top_n": 10
        })
        result = execute_plan(plan, df_jobs)
        data = result["data"]
        assert "岗位名称_nunique" in data.columns
        by_city = data.set_index("工作城市")["岗位名称_nunique"]
        assert by_city["北京"] == 2
        assert by_city["上海"] == 2
        assert by_city["杭州"] == 1


class TestGroupbyAggSumMean:
    """sum/mean 不回归。"""

    def test_sum_basic(self, df_jobs):
        plan = _make_plan("groupby_agg", {
            "group_by": ["工作城市"], "agg": "sum", "column": "薪资"
        })
        result = execute_plan(plan, df_jobs)
        data = result["data"]
        assert "薪资" in data.columns
        by_city = data.set_index("工作城市")["薪资"]
        assert by_city["北京"] == 35000.0
        assert by_city["上海"] == 35000.0
        assert by_city["杭州"] == 16000.0

    def test_mean_basic(self, df_jobs):
        plan = _make_plan("groupby_agg", {
            "group_by": ["工作城市"], "agg": "mean", "column": "薪资"
        })
        result = execute_plan(plan, df_jobs)
        data = result["data"]
        by_city = data.set_index("工作城市")["薪资"]
        assert by_city["杭州"] == 16000.0


class TestGroupbyAggSort:
    """排序和 Top N。"""

    def test_sort_by_result_column_desc(self, df_jobs):
        plan = _make_plan("groupby_agg", {
            "group_by": ["工作城市"], "agg": "size",
            "sort": {"by": "记录数", "order": "desc"}
        })
        result = execute_plan(plan, df_jobs)
        counts = result["data"]["记录数"].tolist()
        assert counts == [3, 2, 1]

    def test_sort_by_count_result_desc(self, df_jobs):
        plan = _make_plan("groupby_agg", {
            "group_by": ["工作城市"], "agg": "count", "column": "岗位名称",
            "sort": {"by": "岗位名称_count", "order": "desc"}
        })
        result = execute_plan(plan, df_jobs)
        counts = result["data"]["岗位名称_count"].tolist()
        assert counts == sorted(counts, reverse=True)


class TestSameColumnGroupby:
    """同名分组字段计数不冲突。"""

    def test_same_column_size(self, df_jobs):
        plan = _make_plan("groupby_agg", {"group_by": ["岗位名称"], "agg": "size"})
        result = execute_plan(plan, df_jobs)
        data = result["data"]
        assert "岗位名称" in data.columns
        assert "记录数" in data.columns

    def test_same_column_count(self, df_jobs):
        plan = _make_plan("groupby_agg", {
            "group_by": ["岗位名称"], "agg": "count", "column": "岗位名称"
        })
        result = execute_plan(plan, df_jobs)
        data = result["data"]
        assert "岗位名称" in data.columns
        assert "岗位名称_count" in data.columns


# ============================================================
# 日期分组
# ============================================================

class TestDateGroupbyAgg:
    """日期分组 size/count。"""

    def test_date_size(self, df_orders):
        plan = _make_plan("date_groupby_agg", {
            "date_column": "下单日期", "granularity": "month", "agg": "size"
        })
        result = execute_plan(plan, df_orders)
        data = result["data"]
        assert "记录数" in data.columns
        assert "month" in data.columns
        assert data["记录数"].sum() == 5

    def test_date_count(self, df_orders):
        plan = _make_plan("date_groupby_agg", {
            "date_column": "下单日期", "granularity": "month",
            "agg": "count", "column": "订单金额"
        })
        result = execute_plan(plan, df_orders)
        data = result["data"]
        assert "订单金额_count" in data.columns

    def test_date_sum_not_regressed(self, df_orders):
        plan = _make_plan("date_groupby_agg", {
            "date_column": "下单日期", "granularity": "month",
            "agg": "sum", "column": "订单金额"
        })
        result = execute_plan(plan, df_orders)
        data = result["data"]
        assert "订单金额" in data.columns
        assert data["订单金额"].sum() == 10000.0

    def test_date_different_column_name(self, df_mixed):
        """不同日期字段名称（时间戳）"""
        plan = _make_plan("date_groupby_agg", {
            "date_column": "时间戳", "granularity": "month", "agg": "size"
        })
        result = execute_plan(plan, df_mixed)
        data = result["data"]
        assert "记录数" in data.columns
        assert data["记录数"].sum() == 7


# ============================================================
# 结果解释适配
# ============================================================

class TestResultExplainer:
    """结果解释适配 size/count 新列名。"""

    def test_size_explanation(self, df_jobs):
        plan = _make_plan("groupby_agg", {"group_by": ["工作城市"], "agg": "size"})
        result = execute_plan(plan, df_jobs)
        findings = extract_key_findings(plan.operation, plan.params, result["data"])
        assert findings["extraction_succeeded"] is True
        descriptions = [f["description"] for f in findings["findings"]]
        assert any("记录数" in d for d in descriptions)
        assert not any("员工" in d for d in descriptions)

    def test_count_explanation(self, df_jobs):
        plan = _make_plan("groupby_agg", {
            "group_by": ["工作城市"], "agg": "count", "column": "岗位名称"
        })
        result = execute_plan(plan, df_jobs)
        findings = extract_key_findings(plan.operation, plan.params, result["data"])
        assert findings["extraction_succeeded"] is True
        descriptions = [f["description"] for f in findings["findings"]]
        assert any("非空值数量" in d for d in descriptions)

    def test_sum_explanation_not_regressed(self, df_jobs):
        plan = _make_plan("groupby_agg", {
            "group_by": ["工作城市"], "agg": "sum", "column": "薪资"
        })
        result = execute_plan(plan, df_jobs)
        findings = extract_key_findings(plan.operation, plan.params, result["data"])
        assert findings["extraction_succeeded"] is True


# ============================================================
# rewrite_question prompt 约束
# ============================================================

class TestRewriteQuestionPrompt:
    """验证 rewrite_question prompt 包含禁止补充统计对象的规则。"""

    def _capture_prompt(self, question, history=None):
        captured = {}
        mock_response = MagicMock()
        mock_response.content = "占位"
        def fake_invoke(prompt):
            captured["prompt"] = prompt
            return mock_response
        mock_llm = MagicMock()
        mock_llm.invoke = fake_invoke
        rewrite_question(question, mock_llm, history or [])
        return captured["prompt"]

    def test_prompt_contains_no_business_entity_rule(self):
        prompt = self._capture_prompt("按工作城市分组统计")
        assert "不得补充用户未提及的统计对象" in prompt
        assert "员工数量" in prompt or "商品数量" in prompt

    def test_prompt_contains_no_business_rewrite_rule(self):
        prompt = self._capture_prompt("按工作城市分组统计")
        assert "不得将通用统计意图改写为特定业务实体的计数" in prompt


# ============================================================
# 四种独立数据集验证
# ============================================================

class TestFourDatasets:
    """四种独立数据集分别验证分组统计和空值行为。"""

    def test_jobs_size(self, df_jobs):
        plan = _make_plan("groupby_agg", {"group_by": ["工作城市"], "agg": "size"})
        result = execute_plan(plan, df_jobs)
        assert result["data"]["记录数"].sum() == 6

    def test_jobs_count_with_nan(self, df_jobs):
        plan = _make_plan("groupby_agg", {
            "group_by": ["工作城市"], "agg": "count", "column": "岗位名称"
        })
        result = execute_plan(plan, df_jobs)
        assert result["data"]["岗位名称_count"].sum() == 5

    def test_products_size(self, df_products):
        plan = _make_plan("groupby_agg", {"group_by": ["商品类别"], "agg": "size"})
        result = execute_plan(plan, df_products)
        by_cat = result["data"].set_index("商品类别")["记录数"]
        assert by_cat["电子"] == 3
        assert by_cat["服装"] == 2
        assert by_cat["食品"] == 1

    def test_products_sum(self, df_products):
        plan = _make_plan("groupby_agg", {
            "group_by": ["商品类别"], "agg": "sum", "column": "库存"
        })
        result = execute_plan(plan, df_products)
        by_cat = result["data"].set_index("商品类别")["库存"]
        assert by_cat["电子"] == 230
        assert by_cat["服装"] == 350

    def test_orders_size(self, df_orders):
        plan = _make_plan("groupby_agg", {"group_by": ["客户地区"], "agg": "size"})
        result = execute_plan(plan, df_orders)
        by_region = result["data"].set_index("客户地区")["记录数"]
        assert by_region["华东"] == 2
        assert by_region["华北"] == 2
        assert by_region["华南"] == 1

    def test_orders_date_size(self, df_orders):
        plan = _make_plan("date_groupby_agg", {
            "date_column": "下单日期", "granularity": "month", "agg": "size"
        })
        result = execute_plan(plan, df_orders)
        assert result["data"]["记录数"].sum() == 5

    def test_mixed_size_with_nan(self, df_mixed):
        plan = _make_plan("groupby_agg", {"group_by": ["类别"], "agg": "size"})
        result = execute_plan(plan, df_mixed)
        by_cat = result["data"].set_index("类别")["记录数"]
        assert by_cat["X"] == 3
        assert by_cat["Y"] == 2
        assert by_cat["Z"] == 1

    def test_mixed_count_with_nan(self, df_mixed):
        plan = _make_plan("groupby_agg", {
            "group_by": ["类别"], "agg": "count", "column": "数值"
        })
        result = execute_plan(plan, df_mixed)
        by_cat = result["data"].set_index("类别")["数值_count"]
        assert by_cat["X"] == 2
        assert by_cat["Y"] == 2
        assert by_cat["Z"] == 1

    def test_mixed_date_size(self, df_mixed):
        plan = _make_plan("date_groupby_agg", {
            "date_column": "时间戳", "granularity": "month", "agg": "size"
        })
        result = execute_plan(plan, df_mixed)
        assert result["data"]["记录数"].sum() == 7


# ============================================================
# 错误处理
# ============================================================

class TestErrorHandling:
    """字段不存在、不兼容类型时的错误处理。"""

    def test_nonexistent_group_column(self, df_jobs):
        resp = '{"type":"plan","operation":"groupby_agg","params":{"group_by":["不存在的字段"],"agg":"size"},"output":{"type":"table","format":"dataframe"}}'
        plan = validate_response(resp, df_jobs)
        assert isinstance(plan, ValidationError)

    def test_nonexistent_agg_column(self, df_jobs):
        resp = '{"type":"plan","operation":"groupby_agg","params":{"group_by":["工作城市"],"agg":"sum","column":"不存在的字段"},"output":{"type":"table","format":"dataframe"}}'
        plan = validate_response(resp, df_jobs)
        assert isinstance(plan, ValidationError)

    def test_sum_on_text_column_rejected(self, df_jobs):
        resp = '{"type":"plan","operation":"groupby_agg","params":{"group_by":["工作城市"],"agg":"sum","column":"岗位名称"},"output":{"type":"table","format":"dataframe"}}'
        plan = validate_response(resp, df_jobs)
        assert isinstance(plan, ValidationError)

    def test_invalid_sort_field_rejected(self, df_jobs):
        resp = '{"type":"plan","operation":"groupby_agg","params":{"group_by":["工作城市"],"agg":"size","sort":{"by":"不存在的字段","order":"desc"}},"output":{"type":"table","format":"dataframe"}}'
        plan = validate_response(resp, df_jobs)
        assert isinstance(plan, ValidationError)

    def test_nonexistent_date_column(self, df_orders):
        resp = '{"type":"plan","operation":"date_groupby_agg","params":{"date_column":"不存在的日期","granularity":"month","agg":"size"},"output":{"type":"table","format":"dataframe"}}'
        plan = validate_response(resp, df_orders)
        assert isinstance(plan, ValidationError)


# ============================================================
# 六种分析操作回归
# ============================================================

class TestSixOperationsRegression:
    """六种分析操作基本回归。"""

    def test_aggregate(self, df_jobs):
        plan = _make_plan("aggregate", {"agg": "sum", "column": "薪资"},
                          output_type="number", output_format="json")
        result = execute_plan(plan, df_jobs)
        assert result["data"] == 86000.0

    def test_groupby_agg(self, df_jobs):
        plan = _make_plan("groupby_agg", {
            "group_by": ["工作城市"], "agg": "sum", "column": "薪资"
        })
        result = execute_plan(plan, df_jobs)
        assert len(result["data"]) == 3

    def test_date_groupby_agg(self, df_orders):
        plan = _make_plan("date_groupby_agg", {
            "date_column": "下单日期", "granularity": "month",
            "agg": "sum", "column": "订单金额"
        })
        result = execute_plan(plan, df_orders)
        assert len(result["data"]) == 3

    def test_groupby_nunique_topn(self, df_jobs):
        plan = _make_plan("groupby_nunique_topn", {
            "group_by": ["工作城市"], "count_column": "岗位名称", "top_n": 3
        })
        result = execute_plan(plan, df_jobs)
        assert len(result["data"]) <= 3

    def test_period_comparison(self, df_orders):
        plan = _make_plan("period_comparison", {
            "date_column": "下单日期", "granularity": "month",
            "agg": "sum", "column": "订单金额", "comparison_type": "mom"
        })
        result = execute_plan(plan, df_orders)
        assert "current_value" in result["data"].columns

    def test_anomaly_detection(self, df_orders):
        plan = _make_plan("anomaly_detection", {
            "date_column": "下单日期", "granularity": "month",
            "agg": "sum", "column": "订单金额", "comparison_type": "mom"
        })
        result = execute_plan(plan, df_orders)
        assert "is_anomaly" in result["data"].columns