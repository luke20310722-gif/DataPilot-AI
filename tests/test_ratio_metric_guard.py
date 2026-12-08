import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock

from src.agent import (
    ask_data_agent,
    _check_ratio_metric_mismatch,
    _extract_plan_used_fields,
    _extract_plan_metric_fields,
)
from src.validators import ValidatedPlan


def _make_mock_llm(responses):
    llm = MagicMock()
    if isinstance(responses, str):
        llm.invoke.return_value = MagicMock(content=responses)
    else:
        llm.invoke.side_effect = [MagicMock(content=r) for r in responses]
    return llm


@pytest.fixture
def mock_rag(monkeypatch):
    monkeypatch.setattr(
        "src.agent.retrieve_context", lambda q, df=None, k=5: ("", [])
    )


def _make_simple_df():
    return pd.DataFrame({
        "销售额": [100.0, 200.0, 150.0, 300.0],
        "利润": [10.0, 20.0, 15.0, 30.0],
        "类别": ["A", "B", "A", "B"],
    })


def _make_plan(operation, params):
    return ValidatedPlan(
        plan_id="test",
        operation=operation,
        params=params,
        output_type="number",
        output_format="json",
    )


# ============================================================
# 场景 1: 利润率 → aggregate sum → 预期 ask
# ============================================================
def test_ratio_guard_profit_rate_aggregate(mock_rag, monkeypatch):
    df = _make_simple_df()
    plan_json = '{"type":"plan","operation":"aggregate","params":{"agg":"sum","column":"销售额"},"output":{"type":"number","format":"json"}}'
    llm = _make_mock_llm(["利润率是多少", plan_json])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)

    mock_execute = MagicMock()
    monkeypatch.setattr("src.agent.execute_plan", mock_execute)

    response = ask_data_agent("利润率是多少", df, history=[])

    assert response["status"] == "ask"
    assert "比率" in response["message"]
    mock_execute.assert_not_called()


# ============================================================
# 场景 2: 占比 → groupby_agg → 预期 ask
# ============================================================
def test_ratio_guard_proportion_groupby(mock_rag, monkeypatch):
    df = _make_simple_df()
    plan_json = '{"type":"plan","operation":"groupby_agg","params":{"group_by":["类别"],"agg":"sum","column":"销售额"},"output":{"type":"table","format":"dataframe"}}'
    llm = _make_mock_llm(["各类别占比情况", plan_json])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)

    mock_execute = MagicMock()
    monkeypatch.setattr("src.agent.execute_plan", mock_execute)

    response = ask_data_agent("各类别占比情况", df, history=[])

    assert response["status"] == "ask"
    assert "比率" in response["message"]
    mock_execute.assert_not_called()


# ============================================================
# 场景 3: 订单占比 → groupby_nunique_topn → 预期 ask
# ============================================================
def test_ratio_guard_order_proportion_nunique(mock_rag, monkeypatch):
    df = pd.DataFrame({
        "订单ID": ["O1", "O2", "O3", "O4"],
        "客户ID": ["C1", "C1", "C2", "C2"],
    })
    plan_json = '{"type":"plan","operation":"groupby_nunique_topn","params":{"group_by":["客户ID"],"count_column":"订单ID","top_n":10},"output":{"type":"table","format":"dataframe"}}'
    llm = _make_mock_llm(["各客户订单占比", plan_json])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)

    mock_execute = MagicMock()
    monkeypatch.setattr("src.agent.execute_plan", mock_execute)

    response = ask_data_agent("各客户订单占比", df, history=[])

    assert response["status"] == "ask"
    assert "比率" in response["message"]
    mock_execute.assert_not_called()


# ============================================================
# 场景 4: 利润总额 → aggregate sum → 预期 success（不误触发）
# ============================================================
def test_ratio_guard_total_profit_not_triggered(mock_rag, monkeypatch):
    df = _make_simple_df()
    plan_json = '{"type":"plan","operation":"aggregate","params":{"agg":"sum","column":"利润"},"output":{"type":"number","format":"json"}}'
    llm = _make_mock_llm(["利润总额是多少", plan_json])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)

    response = ask_data_agent("利润总额是多少", df, history=[])

    assert response["status"] == "success"
    assert response["data"] == df["利润"].sum()


# ============================================================
# 场景 5: "利润率"为真实列名 → aggregate → 预期 success
# ============================================================
def test_ratio_guard_keyword_is_column_name(mock_rag, monkeypatch):
    df = pd.DataFrame({
        "利润率": [0.1, 0.15, 0.2, 0.12],
        "销售额": [100.0, 200.0, 150.0, 300.0],
    })
    plan_json = '{"type":"plan","operation":"aggregate","params":{"agg":"sum","column":"利润率"},"output":{"type":"number","format":"json"}}'
    llm = _make_mock_llm(["利润率是多少", plan_json])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)

    response = ask_data_agent("利润率是多少", df, history=[])

    assert response["status"] == "success"
    assert response["data"] == df["利润率"].sum()


# ============================================================
# 场景 6: 同比/环比 → period_comparison → 预期 success
# ============================================================
def test_ratio_guard_yoy_not_triggered(mock_rag, monkeypatch):
    rng = np.random.RandomState(42)
    dates = pd.date_range("2023-01-01", periods=24, freq="MS")
    df = pd.DataFrame({
        "销售额": rng.rand(24) * 1000,
        "日期": dates,
    })
    plan_json = '{"type":"plan","operation":"period_comparison","params":{"date_column":"日期","granularity":"year","agg":"sum","column":"销售额","comparison_type":"yoy"},"output":{"type":"table","format":"dataframe"}}'
    llm = _make_mock_llm(["销售额同比增长情况", plan_json])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)

    response = ask_data_agent("销售额同比增长情况", df, history=[])

    assert response["status"] == "success"
    assert isinstance(response["data"], pd.DataFrame)


# ============================================================
# 场景 7: 普通分组金额 → groupby_agg → 预期 success
# ============================================================
def test_ratio_guard_normal_groupby_not_triggered(mock_rag, monkeypatch):
    df = _make_simple_df()
    plan_json = '{"type":"plan","operation":"groupby_agg","params":{"group_by":["类别"],"agg":"sum","column":"销售额"},"output":{"type":"table","format":"dataframe"}}'
    llm = _make_mock_llm(["按类别统计销售额", plan_json])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)

    response = ask_data_agent("按类别统计销售额", df, history=[])

    assert response["status"] == "success"
    assert isinstance(response["data"], pd.DataFrame)


# ============================================================
# 场景 8: 通用数据集（非 Superstore 字段名）→ 预期 ask
# ============================================================
def test_ratio_guard_generic_dataset(mock_rag, monkeypatch):
    df = pd.DataFrame({
        "收入": [1000.0, 2000.0, 1500.0],
        "成本": [800.0, 1500.0, 1200.0],
        "部门": ["X", "Y", "Z"],
    })
    plan_json = '{"type":"plan","operation":"aggregate","params":{"agg":"sum","column":"收入"},"output":{"type":"number","format":"json"}}'
    llm = _make_mock_llm(["利润率是多少", plan_json])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)

    mock_execute = MagicMock()
    monkeypatch.setattr("src.agent.execute_plan", mock_execute)

    response = ask_data_agent("利润率是多少", df, history=[])

    assert response["status"] == "ask"
    assert "比率" in response["message"]
    mock_execute.assert_not_called()


# ============================================================
# 直接单元测试：_check_ratio_metric_mismatch 边界覆盖
# ============================================================
def test_unit_no_ratio_keyword_passes():
    df = _make_simple_df()
    plan = _make_plan("aggregate", {"agg": "sum", "column": "销售额"})
    assert _check_ratio_metric_mismatch("总销售额是多少", "总销售额是多少", plan, df) is None


def test_unit_time_change_rate_keyword_passes():
    df = _make_simple_df()
    plan = _make_plan("period_comparison", {"date_column": "日期", "agg": "sum", "column": "销售额"})
    assert _check_ratio_metric_mismatch("销售额增长率", "销售额增长率", plan, df) is None


def test_unit_ratio_keyword_is_column_and_used_passes():
    df = pd.DataFrame({"利润率": [0.1, 0.2], "销售额": [100.0, 200.0]})
    plan = _make_plan("aggregate", {"agg": "sum", "column": "利润率"})
    assert _check_ratio_metric_mismatch("利润率是多少", "利润率是多少", plan, df) is None


def test_unit_ratio_keyword_is_column_but_not_used_triggers():
    df = pd.DataFrame({"利润率": [0.1, 0.2], "销售额": [100.0, 200.0]})
    plan = _make_plan("aggregate", {"agg": "sum", "column": "销售额"})
    result = _check_ratio_metric_mismatch("利润率是多少", "利润率是多少", plan, df)
    assert result is not None
    assert "比率" in result


def test_unit_english_ratio_keyword_triggers():
    df = pd.DataFrame({"revenue": [100.0, 200.0], "cost": [80.0, 150.0]})
    plan = _make_plan("aggregate", {"agg": "sum", "column": "revenue"})
    result = _check_ratio_metric_mismatch("what is the profit margin", "what is the profit margin", plan, df)
    assert result is not None
    assert "比率" in result


def test_unit_anomaly_detection_with_ratio_keyword_triggers():
    df = _make_simple_df()
    plan = _make_plan("anomaly_detection", {"date_column": "日期", "agg": "sum", "column": "销售额"})
    result = _check_ratio_metric_mismatch("利润率异常检测", "利润率异常检测", plan, df)
    assert result is not None
    assert "比率" in result


def test_unit_extract_plan_used_fields():
    plan = _make_plan("groupby_agg", {
        "group_by": ["类别", "地区"],
        "agg": "sum",
        "column": "销售额",
        "filters": [{"field": "日期", "operator": "eq", "value": "2024-01-01"}],
    })
    fields = _extract_plan_used_fields(plan)
    assert fields == {"类别", "地区", "销售额", "日期"}


def test_unit_extract_plan_used_fields_nunique():
    plan = ValidatedPlan(
        plan_id="t",
        operation="groupby_nunique_topn",
        params={"group_by": ["客户ID"], "count_column": "订单ID", "top_n": 5},
        output_type="table",
        output_format="dataframe",
    )
    fields = _extract_plan_used_fields(plan)
    assert fields == {"客户id", "订单id"}

# ============================================================
# P0-1 边界修复：时间变化率关键词不再无条件放行
# ============================================================

# --- 场景 P0-1.1: 利润率+同比增长，无利润率字段 → ask ---
def test_p01_ratio_with_yoy_no_column_triggers(mock_rag, monkeypatch):
    df = _make_simple_df()
    plan_json = '{"type":"plan","operation":"aggregate","params":{"agg":"sum","column":"利润"},"output":{"type":"number","format":"json"}}'
    llm = _make_mock_llm(["利润率同比增长多少", plan_json])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)

    mock_execute = MagicMock()
    monkeypatch.setattr("src.agent.execute_plan", mock_execute)

    response = ask_data_agent("利润率同比增长多少", df, history=[])

    assert response["status"] == "ask"
    assert "比率" in response["message"]
    mock_execute.assert_not_called()


# --- 场景 P0-1.2: 利润率+同比增长，有利润率字段但聚合利润 → ask ---
def test_p01_ratio_with_yoy_has_column_but_not_metric_triggers(mock_rag, monkeypatch):
    df = pd.DataFrame({
        "利润率": [0.1, 0.15, 0.2, 0.12],
        "利润": [10.0, 20.0, 15.0, 30.0],
        "销售额": [100.0, 200.0, 150.0, 300.0],
    })
    plan_json = '{"type":"plan","operation":"aggregate","params":{"agg":"sum","column":"利润"},"output":{"type":"number","format":"json"}}'
    llm = _make_mock_llm(["利润率同比增长多少", plan_json])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)

    mock_execute = MagicMock()
    monkeypatch.setattr("src.agent.execute_plan", mock_execute)

    response = ask_data_agent("利润率同比增长多少", df, history=[])

    assert response["status"] == "ask"
    assert "比率" in response["message"]
    mock_execute.assert_not_called()


# --- 场景 P0-1.3: 利润率+同比增长，period_comparison 实际使用利润率 → 放行 ---
def test_p01_ratio_with_yoy_has_column_and_is_metric_passes(mock_rag, monkeypatch):
    dates = pd.date_range("2023-01-01", periods=24, freq="MS")
    df = pd.DataFrame({
        "利润率": [0.1, 0.15, 0.2, 0.12] * 6,
        "日期": dates,
    })
    plan_json = '{"type":"plan","operation":"period_comparison","params":{"date_column":"日期","granularity":"year","agg":"sum","column":"利润率","comparison_type":"yoy"},"output":{"type":"table","format":"dataframe"}}'
    llm = _make_mock_llm(["利润率同比增长多少", plan_json])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)

    response = ask_data_agent("利润率同比增长多少", df, history=[])

    assert response["status"] == "success"
    assert isinstance(response["data"], pd.DataFrame)


# --- 场景 P0-1.4: 正常销售额同比增长 → 不误拦截 ---
def test_p01_normal_yoy_not_triggered(mock_rag, monkeypatch):
    rng = np.random.RandomState(42)
    dates = pd.date_range("2023-01-01", periods=24, freq="MS")
    df = pd.DataFrame({
        "销售额": rng.rand(24) * 1000,
        "日期": dates,
    })
    plan_json = '{"type":"plan","operation":"period_comparison","params":{"date_column":"日期","granularity":"year","agg":"sum","column":"销售额","comparison_type":"yoy"},"output":{"type":"table","format":"dataframe"}}'
    llm = _make_mock_llm(["销售额同比增长多少", plan_json])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)

    response = ask_data_agent("销售额同比增长多少", df, history=[])

    assert response["status"] == "success"
    assert isinstance(response["data"], pd.DataFrame)


# --- 场景 P0-1.5: 正常销售额环比增长 → 不误拦截 ---
def test_p01_normal_mom_not_triggered(mock_rag, monkeypatch):
    rng = np.random.RandomState(42)
    dates = pd.date_range("2023-01-01", periods=24, freq="MS")
    df = pd.DataFrame({
        "销售额": rng.rand(24) * 1000,
        "日期": dates,
    })
    plan_json = '{"type":"plan","operation":"period_comparison","params":{"date_column":"日期","granularity":"month","agg":"sum","column":"销售额","comparison_type":"mom"},"output":{"type":"table","format":"dataframe"}}'
    llm = _make_mock_llm(["销售额环比增长多少", plan_json])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)

    response = ask_data_agent("销售额环比增长多少", df, history=[])

    assert response["status"] == "success"
    assert isinstance(response["data"], pd.DataFrame)


# --- 单元测试 P0-1: _check_ratio_metric_mismatch 直接覆盖 ---

def test_unit_p01_ratio_with_yoy_no_column_triggers():
    """利润率+同比增长，数据集无利润率字段 → 拦截（不再因时间关键词放行）。"""
    df = _make_simple_df()
    plan = _make_plan("aggregate", {"agg": "sum", "column": "利润"})
    result = _check_ratio_metric_mismatch("利润率同比增长多少", "利润率同比增长多少", plan, df)
    assert result is not None
    assert "比率" in result


def test_unit_p01_ratio_with_yoy_has_column_but_not_metric_triggers():
    """利润率+同比增长，有利润率列但计划聚合利润 → 拦截。"""
    df = pd.DataFrame({"利润率": [0.1, 0.2], "利润": [10.0, 20.0]})
    plan = _make_plan("aggregate", {"agg": "sum", "column": "利润"})
    result = _check_ratio_metric_mismatch("利润率同比增长多少", "利润率同比增长多少", plan, df)
    assert result is not None
    assert "比率" in result


def test_unit_p01_ratio_with_yoy_has_column_and_is_metric_passes():
    """利润率+同比增长，有利润率列且计划聚合利润率 → 放行。"""
    df = pd.DataFrame({"利润率": [0.1, 0.2], "日期": ["2023", "2024"]})
    plan = _make_plan("period_comparison", {
        "date_column": "日期", "agg": "sum", "column": "利润率", "comparison_type": "yoy"
    })
    result = _check_ratio_metric_mismatch("利润率同比增长多少", "利润率同比增长多少", plan, df)
    assert result is None


def test_unit_p01_growth_rate_keyword_alone_passes():
    """纯增长率关键词（无比率关键词）→ 放行。"""
    df = _make_simple_df()
    plan = _make_plan("aggregate", {"agg": "sum", "column": "销售额"})
    result = _check_ratio_metric_mismatch("增长率是多少", "增长率是多少", plan, df)
    assert result is None


# ============================================================
# P0-2 边界修复：列名放行绑定实际指标字段
# ============================================================

def test_unit_p02_ratio_in_group_by_triggers():
    """利润率出现在 group_by 中，聚合字段为利润 → 拦截。"""
    df = pd.DataFrame({"利润率": [0.1, 0.2], "利润": [10.0, 20.0]})
    plan = _make_plan("groupby_agg", {
        "group_by": ["利润率"], "agg": "sum", "column": "利润"
    })
    result = _check_ratio_metric_mismatch("利润率是多少", "利润率是多少", plan, df)
    assert result is not None
    assert "比率" in result


def test_unit_p02_ratio_in_filters_triggers():
    """利润率出现在 filters 中，聚合字段为利润 → 拦截。"""
    df = pd.DataFrame({"利润率": [0.1, 0.2], "利润": [10.0, 20.0]})
    plan = _make_plan("groupby_agg", {
        "group_by": ["类别"], "agg": "sum", "column": "利润",
        "filters": [{"field": "利润率", "operator": "gt", "value": 0.1}]
    })
    result = _check_ratio_metric_mismatch("利润率是多少", "利润率是多少", plan, df)
    assert result is not None
    assert "比率" in result


def test_unit_p02_ratio_in_date_column_triggers():
    """利润率出现在 date_column 中，聚合字段为利润 → 拦截。"""
    df = pd.DataFrame({"利润率": [0.1, 0.2], "利润": [10.0, 20.0]})
    plan = _make_plan("date_groupby_agg", {
        "date_column": "利润率", "granularity": "year",
        "agg": "sum", "column": "利润"
    })
    result = _check_ratio_metric_mismatch("利润率是多少", "利润率是多少", plan, df)
    assert result is not None
    assert "比率" in result


def test_unit_p02_extract_plan_metric_fields():
    """_extract_plan_metric_fields 只返回指标字段，不含 group_by/filters/date_column。"""
    plan = _make_plan("groupby_agg", {
        "group_by": ["类别", "地区"],
        "agg": "sum",
        "column": "销售额",
        "date_column": "日期",
        "filters": [{"field": "日期", "operator": "eq", "value": "2024-01-01"}],
    })
    fields = _extract_plan_metric_fields(plan)
    assert fields == {"销售额"}


def test_unit_p02_extract_plan_metric_fields_nunique():
    """groupby_nunique_topn 的指标字段是 count_column。"""
    plan = ValidatedPlan(
        plan_id="t",
        operation="groupby_nunique_topn",
        params={"group_by": ["客户ID"], "count_column": "订单ID", "top_n": 5},
        output_type="table",
        output_format="dataframe",
    )
    fields = _extract_plan_metric_fields(plan)
    assert fields == {"订单id"}


def test_p02_ratio_in_group_by_integration_triggers(mock_rag, monkeypatch):
    """集成：利润率在 group_by 中，聚合利润 → ask。"""
    df = pd.DataFrame({
        "利润率": [0.1, 0.15, 0.2, 0.12],
        "利润": [10.0, 20.0, 15.0, 30.0],
        "类别": ["A", "B", "A", "B"],
    })
    plan_json = '{"type":"plan","operation":"groupby_agg","params":{"group_by":["利润率"],"agg":"sum","column":"利润"},"output":{"type":"table","format":"dataframe"}}'
    llm = _make_mock_llm(["按利润率分组统计利润", plan_json])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)

    mock_execute = MagicMock()
    monkeypatch.setattr("src.agent.execute_plan", mock_execute)

    response = ask_data_agent("按利润率分组统计利润", df, history=[])

    assert response["status"] == "ask"
    assert "比率" in response["message"]
    mock_execute.assert_not_called()