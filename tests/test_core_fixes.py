"""专项测试：多轮对话、年度趋势、客户排名。"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pytest
from src.validators import validate_response, ValidatedPlan, ValidationError
from src.whitelist import execute_plan, ResultLimitError


def _make_test_df():
    dates = pd.date_range("2021-01-01", periods=12, freq="ME")
    rows = []
    for d in dates:
        for oid in [f"ORD-{d.strftime('%Y%m')}-1", f"ORD-{d.strftime('%Y%m')}-2"]:
            rows.append({
                "Order ID": oid,
                "Order Date": d.strftime("%Y-%m-%d"),
                "Customer ID": "C001" if oid.endswith("-1") else "C002",
                "Customer Name": "张三" if oid.endswith("-1") else "李四",
                "Profit": 100.0 if oid.endswith("-1") else -50.0,
                "Sales": 200.0,
            })
    df = pd.DataFrame(rows)
    df["Order Date"] = pd.to_datetime(df["Order Date"])
    return df


class TestDateGroupbyAgg:
    def test_yearly_profit_sum(self):
        df = _make_test_df()
        resp = '{"type":"plan","operation":"date_groupby_agg","params":{"date_column":"Order Date","granularity":"year","agg":"sum","column":"Profit"},"output":{"type":"table","format":"dataframe"}}'
        plan = validate_response(resp, df)
        assert isinstance(plan, ValidatedPlan)
        result = execute_plan(plan, df)
        data = result["data"]
        assert "year" in data.columns
        assert "Profit" in data.columns
        assert len(data) == 1
        assert data["year"].iloc[0] == 2021
        expected = df["Profit"].sum()
        assert data["Profit"].iloc[0] == expected

    def test_yearly_sorted_ascending(self):
        df = _make_test_df()
        extra = pd.DataFrame({
            "Order ID": ["ORD-2020-1"],
            "Order Date": pd.to_datetime(["2020-06-15"]),
            "Customer ID": ["C003"],
            "Customer Name": ["王五"],
            "Profit": [500.0],
            "Sales": [300.0],
        })
        df = pd.concat([df, extra], ignore_index=True)
        resp = '{"type":"plan","operation":"date_groupby_agg","params":{"date_column":"Order Date","granularity":"year","agg":"sum","column":"Profit"},"output":{"type":"table","format":"dataframe"}}'
        plan = validate_response(resp, df)
        result = execute_plan(plan, df)
        data = result["data"]
        years = data["year"].tolist()
        assert years == sorted(years)
        assert years[0] == 2020

    def test_monthly_granularity(self):
        df = _make_test_df()
        resp = '{"type":"plan","operation":"date_groupby_agg","params":{"date_column":"Order Date","granularity":"month","agg":"sum","column":"Profit"},"output":{"type":"table","format":"dataframe"}}'
        plan = validate_response(resp, df)
        result = execute_plan(plan, df)
        data = result["data"]
        assert "month" in data.columns
        assert len(data) == 12

    def test_invalid_date_column(self):
        df = _make_test_df()
        resp = '{"type":"plan","operation":"date_groupby_agg","params":{"date_column":"BadDate","granularity":"year","agg":"sum","column":"Profit"},"output":{"type":"table","format":"dataframe"}}'
        plan = validate_response(resp, df)
        assert isinstance(plan, ValidationError)
        assert plan.layer == "L4"

    def test_non_datetime_column(self):
        df = _make_test_df()
        resp = '{"type":"plan","operation":"date_groupby_agg","params":{"date_column":"Customer Name","granularity":"year","agg":"sum","column":"Profit"},"output":{"type":"table","format":"dataframe"}}'
        plan = validate_response(resp, df)
        assert isinstance(plan, ValidationError)
        assert "datetime" in plan.message

    def test_original_df_not_mutated(self):
        df = _make_test_df()
        df_before = df.copy(deep=True)
        resp = '{"type":"plan","operation":"date_groupby_agg","params":{"date_column":"Order Date","granularity":"year","agg":"sum","column":"Profit"},"output":{"type":"table","format":"dataframe"}}'
        plan = validate_response(resp, df)
        execute_plan(plan, df)
        pd.testing.assert_frame_equal(df, df_before)


class TestGroupbyNuniqueTopN:
    def test_customer_order_count(self):
        df = _make_test_df()
        resp = '{"type":"plan","operation":"groupby_nunique_topn","params":{"group_by":["Customer ID","Customer Name"],"count_column":"Order ID","top_n":10},"output":{"type":"table","format":"dataframe"}}'
        plan = validate_response(resp, df)
        assert isinstance(plan, ValidatedPlan)
        result = execute_plan(plan, df)
        data = result["data"]
        assert "Order ID_nunique" in data.columns
        assert len(data) == 2
        assert data["Order ID_nunique"].iloc[0] >= data["Order ID_nunique"].iloc[1]

    def test_nunique_not_count(self):
        df = pd.DataFrame({
            "Order ID": ["A", "A", "A", "B", "B", "C"],
            "Customer ID": ["C1", "C1", "C1", "C2", "C2", "C3"],
            "Customer Name": ["张", "张", "张", "李", "李", "王"],
        })
        resp = '{"type":"plan","operation":"groupby_nunique_topn","params":{"group_by":["Customer ID"],"count_column":"Order ID","top_n":10},"output":{"type":"table","format":"dataframe"}}'
        plan = validate_response(resp, df)
        result = execute_plan(plan, df)
        data = result["data"]
        cols = {row["Customer ID"]: row["Order ID_nunique"] for _, row in data.iterrows()}
        assert cols["C1"] == 1
        assert cols["C2"] == 1
        assert cols["C3"] == 1

    def test_nunique_dedup(self):
        df = pd.DataFrame({
            "Order ID": ["A", "A", "B", "B", "C", "C"],
            "Customer ID": ["C1", "C1", "C1", "C1", "C2", "C2"],
        })
        resp = '{"type":"plan","operation":"groupby_nunique_topn","params":{"group_by":["Customer ID"],"count_column":"Order ID","top_n":10},"output":{"type":"table","format":"dataframe"}}'
        plan = validate_response(resp, df)
        result = execute_plan(plan, df)
        data = result["data"]
        cols = {row["Customer ID"]: row["Order ID_nunique"] for _, row in data.iterrows()}
        assert cols["C1"] == 2
        assert cols["C2"] == 1

    def test_top_n_limit(self):
        df = pd.DataFrame({
            "Order ID": [f"O{i}" for i in range(20)],
            "Customer ID": [f"C{i}" for i in range(20)],
        })
        resp = '{"type":"plan","operation":"groupby_nunique_topn","params":{"group_by":["Customer ID"],"count_column":"Order ID","top_n":5},"output":{"type":"table","format":"dataframe"}}'
        plan = validate_response(resp, df)
        result = execute_plan(plan, df)
        assert len(result["data"]) == 5

    def test_descending_order(self):
        df = pd.DataFrame({
            "Order ID": ["A1", "A2", "A3", "B1", "C1"],
            "Customer ID": ["C1", "C1", "C1", "C2", "C3"],
        })
        resp = '{"type":"plan","operation":"groupby_nunique_topn","params":{"group_by":["Customer ID"],"count_column":"Order ID","top_n":10},"output":{"type":"table","format":"dataframe"}}'
        plan = validate_response(resp, df)
        result = execute_plan(plan, df)
        data = result["data"]
        counts = data["Order ID_nunique"].tolist()
        assert counts == sorted(counts, reverse=True)
        assert data["Customer ID"].iloc[0] == "C1"

    def test_original_df_not_mutated(self):
        df = _make_test_df()
        df_before = df.copy(deep=True)
        resp = '{"type":"plan","operation":"groupby_nunique_topn","params":{"group_by":["Customer ID"],"count_column":"Order ID","top_n":5},"output":{"type":"table","format":"dataframe"}}'
        plan = validate_response(resp, df)
        execute_plan(plan, df)
        pd.testing.assert_frame_equal(df, df_before)


class TestMultiTurnDisplay:
    def test_three_different_results(self):
        df1 = pd.DataFrame({"A": [1, 2], "B": [3, 4]})
        df2 = pd.DataFrame({"X": [5, 6, 7], "Y": [8, 9, 10]})
        value3 = 42.0

        messages = []
        messages.append({"role": "user", "content": "问题1"})
        messages.append({"role": "assistant", "content": df1, "text": "DF1", "figure": None})
        messages.append({"role": "user", "content": "问题2"})
        messages.append({"role": "assistant", "content": df2, "text": "DF2", "figure": None})
        messages.append({"role": "user", "content": "问题3"})
        messages.append({"role": "assistant", "content": str(value3), "text": "数值42", "figure": None})

        assert isinstance(messages[1]["content"], pd.DataFrame)
        assert isinstance(messages[3]["content"], pd.DataFrame)
        assert messages[1]["content"] is not messages[3]["content"]
        assert messages[1]["content"].shape == (2, 2)
        assert messages[3]["content"].shape == (3, 2)
        assert messages[5]["content"] == "42.0"

    def test_history_text_not_dataframe(self):
        messages = [
            {"role": "user", "content": "问题1"},
            {"role": "assistant", "content": pd.DataFrame({"A": [1]}), "text": "返回1行", "figure": None},
        ]
        history = []
        for msg in messages:
            if msg["role"] == "user":
                history.append({"user": msg["content"], "assistant": ""})
            elif msg["role"] == "assistant" and history:
                history[-1]["assistant"] = msg.get("text", str(msg["content"]))

        assert isinstance(history[0]["assistant"], str)
        assert history[0]["assistant"] == "返回1行"

    def test_figure_stored_in_history(self):
        fig, ax = plt.subplots()
        ax.plot([1, 2, 3], [4, 5, 6])
        messages = [
            {"role": "user", "content": "绘制趋势图"},
            {"role": "assistant", "content": pd.DataFrame({"year": [2021], "Profit": [100]}), "text": "趋势图", "figure": fig},
        ]
        assert messages[1]["figure"] is not None
        assert isinstance(messages[1]["figure"], plt.Figure)
        plt.close(fig)


class TestChartGeneration:
    def test_agent_generates_figure_for_date_groupby(self):
        from src.agent import ask_data_agent
        from unittest.mock import patch, MagicMock

        df = _make_test_df()
        mock_llm = MagicMock()

        def invoke_side_effect(prompt):
            mock_resp = MagicMock()
            if "改写" in prompt:
                mock_resp.content = "按年统计利润趋势"
            else:
                mock_resp.content = '{"type":"plan","operation":"date_groupby_agg","params":{"date_column":"Order Date","granularity":"year","agg":"sum","column":"Profit"},"output":{"type":"table","format":"dataframe"}}'
            return mock_resp

        mock_llm.invoke = invoke_side_effect

        with patch("src.agent.get_llm", return_value=mock_llm), \
             patch("src.agent.retrieve_context", return_value=("", [])), \
             patch("src.plan_generator.get_llm", return_value=mock_llm):
            response = ask_data_agent("按年绘制利润趋势图", df)

        assert response["status"] == "success"
        assert isinstance(response["data"], pd.DataFrame)
        assert response["figure"] is not None
        assert isinstance(response["figure"], plt.Figure)
        plt.close(response["figure"])

class TestGroupbyAggSort:
    """groupby_agg 可选排序能力测试。"""

    def _make_sort_df(self):
        return pd.DataFrame({
            "Cat": ["B", "A", "C", "A", "B", "C"],
            "Val": [10.0, 30.0, 50.0, 20.0, 40.0, 60.0],
        })

    def _make_plan(self, params):
        from src.validators import ValidatedPlan
        return ValidatedPlan(
            plan_id="test", operation="groupby_agg", params=params,
            output_type="table", output_format="dataframe",
        )

    def test_no_sort_preserves_behavior(self):
        """不提供 sort 时保持原有行为（pandas groupby 默认按 group_by 列排序）。"""
        df = self._make_sort_df()
        plan = self._make_plan({"group_by": ["Cat"], "agg": "sum", "column": "Val"})
        result = execute_plan(plan, df)
        data = result["data"]
        assert list(data["Cat"]) == ["A", "B", "C"]
        assert list(data["Val"]) == [pytest.approx(50.0), pytest.approx(50.0), pytest.approx(110.0)]

    def test_sort_by_group_asc(self):
        """按分组字段升序。"""
        df = self._make_sort_df()
        plan = self._make_plan({
            "group_by": ["Cat"], "agg": "sum", "column": "Val",
            "sort": {"by": "Cat", "order": "asc"},
        })
        result = execute_plan(plan, df)
        assert list(result["data"]["Cat"]) == ["A", "B", "C"]

    def test_sort_by_group_desc(self):
        """按分组字段降序。"""
        df = self._make_sort_df()
        plan = self._make_plan({
            "group_by": ["Cat"], "agg": "sum", "column": "Val",
            "sort": {"by": "Cat", "order": "desc"},
        })
        result = execute_plan(plan, df)
        assert list(result["data"]["Cat"]) == ["C", "B", "A"]

    def test_sort_by_agg_asc(self):
        """按聚合结果字段升序：A=50, B=50, C=110 → C 在末尾。"""
        df = self._make_sort_df()
        plan = self._make_plan({
            "group_by": ["Cat"], "agg": "sum", "column": "Val",
            "sort": {"by": "Val", "order": "asc"},
        })
        result = execute_plan(plan, df)
        data = result["data"]
        assert data["Val"].iloc[-1] == pytest.approx(110.0)
        assert data["Val"].iloc[0] == pytest.approx(50.0)

    def test_sort_by_agg_desc(self):
        """按聚合结果字段降序：C=110 在首位，A/B=50 在后。"""
        df = self._make_sort_df()
        plan = self._make_plan({
            "group_by": ["Cat"], "agg": "sum", "column": "Val",
            "sort": {"by": "Val", "order": "desc"},
        })
        result = execute_plan(plan, df)
        data = result["data"]
        assert data["Val"].iloc[0] == pytest.approx(110.0)
        assert data["Val"].iloc[-1] == pytest.approx(50.0)

    def test_sort_index_reset(self):
        """排序后索引重置为 0,1,2,...。"""
        df = self._make_sort_df()
        plan = self._make_plan({
            "group_by": ["Cat"], "agg": "sum", "column": "Val",
            "sort": {"by": "Val", "order": "desc"},
        })
        result = execute_plan(plan, df)
        assert list(result["data"].index) == [0, 1, 2]

    def test_sort_with_filters(self):
        """带 filters 的排序：先筛选再分组聚合再排序。"""
        df = pd.DataFrame({
            "Cat": ["A", "A", "B", "B", "C", "C"],
            "Region": ["东", "西", "东", "西", "东", "西"],
            "Val": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        })
        plan = self._make_plan({
            "group_by": ["Cat"], "agg": "sum", "column": "Val",
            "filters": [{"field": "Region", "operator": "eq", "value": "东"}],
            "sort": {"by": "Val", "order": "desc"},
        })
        result = execute_plan(plan, df)
        data = result["data"]
        assert list(data["Cat"]) == ["C", "B", "A"]
        assert list(data["Val"]) == [pytest.approx(50.0), pytest.approx(30.0), pytest.approx(10.0)]

    def test_column_in_group_by_edge_case(self):
        """column 与 group_by 重名时不再抛 ValueError，结果列重命名为 Cat_count。

        使用 count 聚合（非 NUMERIC_AGGS）使字符串列通过 L4 校验。
        """
        df = pd.DataFrame({
            "Cat": ["A", "A", "B", "B"],
            "Val": [1.0, 2.0, 3.0, 4.0],
        })
        plan = self._make_plan({"group_by": ["Cat"], "agg": "count", "column": "Cat"})
        result = execute_plan(plan, df)
        data = result["data"]
        assert "Cat" in data.columns
        assert "Cat_count" in data.columns
        by_cat = data.set_index("Cat")["Cat_count"]
        assert by_cat["A"] == 2
        assert by_cat["B"] == 2