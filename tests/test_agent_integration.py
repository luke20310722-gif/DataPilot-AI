import pytest
import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
from unittest.mock import MagicMock

from src.agent import ask_data_agent, _is_likely_date_column
from src.whitelist import ResultLimitError
from src.validators import AskResult


@pytest.fixture(scope="session")
def df():
    return pd.read_csv("data/superstore_clean.csv", encoding="utf-8-sig")


def _make_mock_llm(responses):
    llm = MagicMock()
    if isinstance(responses, str):
        llm.invoke.return_value = MagicMock(content=responses)
    else:
        llm.invoke.side_effect = [MagicMock(content=r) for r in responses]
    return llm


VALID_AGGREGATE_JSON = '{"type":"plan","operation":"aggregate","params":{"agg":"sum","column":"Sales"},"output":{"type":"number","format":"json"}}'
VALID_GROUPBY_JSON = '{"type":"plan","operation":"groupby_agg","params":{"group_by":["Region"],"agg":"sum","column":"Sales"},"output":{"type":"table","format":"dataframe"}}'
ASK_JSON = '{"type":"ask","message":"请问您想分析哪个字段？"}'
INVALID_JSON = '{"type":"plan","operation":"aggregate","params":{"agg":"sum","column":"hacked"},"output":{"type":"number","format":"json"}}'


@pytest.fixture
def mock_rag(monkeypatch):
    monkeypatch.setattr(
        "src.agent.retrieve_context", lambda q, df=None, k=5: ("字段名：Sales\n含义：销售额", [])
    )


def test_agent_success_aggregate(df, mock_rag, monkeypatch):
    llm = _make_mock_llm(["总销售额是多少", VALID_AGGREGATE_JSON])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)

    response = ask_data_agent("总销售额是多少", df, history=[])

    assert response["status"] == "success"
    assert isinstance(response["data"], (int, float, np.number))
    assert response["data"] == df["Sales"].sum()


def test_agent_success_groupby(df, mock_rag, monkeypatch):
    llm = _make_mock_llm(["按地区统计销售额", VALID_GROUPBY_JSON])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)

    response = ask_data_agent("按地区统计销售额", df, history=[])

    assert response["status"] == "success"
    assert isinstance(response["data"], pd.DataFrame)
    assert len(response["data"]) == df["Region"].nunique()


def test_agent_ask_not_execute(df, mock_rag, monkeypatch):
    llm = _make_mock_llm(["帮我分析一下", ASK_JSON])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)

    mock_execute = MagicMock()
    monkeypatch.setattr("src.agent.execute_plan", mock_execute)

    response = ask_data_agent("帮我分析一下", df, history=[])

    assert response["status"] == "ask"
    assert response["message"] == "请问您想分析哪个字段？"
    mock_execute.assert_not_called()


def test_agent_validation_error_not_execute(df, mock_rag, monkeypatch):
    llm = _make_mock_llm(["问题", INVALID_JSON, INVALID_JSON, INVALID_JSON])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)

    mock_execute = MagicMock()
    monkeypatch.setattr("src.agent.execute_plan", mock_execute)

    response = ask_data_agent("按hacked统计", df, history=[])

    assert response["status"] == "validation_error"
    assert response["error_detail"] is not None
    assert "layer" in response["error_detail"]
    mock_execute.assert_not_called()


def test_agent_llm_error(df, mock_rag, monkeypatch):
    llm = MagicMock()
    llm.invoke.side_effect = [
        MagicMock(content="问题"),
        RuntimeError("API connection failed"),
    ]
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)

    response = ask_data_agent("总销售额", df, history=[])

    assert response["status"] == "llm_error"
    assert response["error_detail"] is not None
    assert "cause" in response["error_detail"]


def test_agent_resource_limit(df, mock_rag, monkeypatch):
    llm = _make_mock_llm(["问题", VALID_AGGREGATE_JSON])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    monkeypatch.setattr(
        "src.agent.execute_plan",
        MagicMock(side_effect=ResultLimitError("分组组合数为 1590，超过上限 10000")),
    )

    response = ask_data_agent("总销售额", df, history=[])

    assert response["status"] == "resource_limit"
    assert "查询结果数据量过大" in response["message"]


def test_agent_nan_float_result_not_success(df, mock_rag, monkeypatch):
    """聚合结果为 Python float('nan') 时，不返回 nan 成功结果。"""
    llm = _make_mock_llm(["问题", VALID_AGGREGATE_JSON])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    monkeypatch.setattr(
        "src.agent.execute_plan",
        MagicMock(return_value={"plan_id": "t", "output_type": "number", "data": float("nan")}),
    )

    response = ask_data_agent("总销售额", df, history=[])

    assert response["status"] == "success"
    assert response["data"] != float("nan")
    assert isinstance(response["data"], str)
    assert "没有有效数值" in response["data"]


def test_agent_nan_numpy_result_not_success(df, mock_rag, monkeypatch):
    """聚合结果为 NumPy 浮点 NaN 时，不返回 nan 成功结果。"""
    llm = _make_mock_llm(["问题", VALID_AGGREGATE_JSON])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    monkeypatch.setattr(
        "src.agent.execute_plan",
        MagicMock(return_value={"plan_id": "t", "output_type": "number", "data": np.float64("nan")}),
    )

    response = ask_data_agent("总销售额", df, history=[])

    assert response["status"] == "success"
    assert not pd.isna(response["data"])
    assert isinstance(response["data"], str)
    assert "没有有效数值" in response["data"]


def test_agent_zero_int_not_intercepted(df, mock_rag, monkeypatch):
    """合法结果 0 不受影响。"""
    llm = _make_mock_llm(["问题", VALID_AGGREGATE_JSON])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    monkeypatch.setattr(
        "src.agent.execute_plan",
        MagicMock(return_value={"plan_id": "t", "output_type": "number", "data": 0}),
    )

    response = ask_data_agent("总销售额", df, history=[])

    assert response["status"] == "success"
    assert response["data"] == 0


def test_agent_zero_float_not_intercepted(df, mock_rag, monkeypatch):
    """合法结果 0.0 不受影响。"""
    llm = _make_mock_llm(["问题", VALID_AGGREGATE_JSON])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    monkeypatch.setattr(
        "src.agent.execute_plan",
        MagicMock(return_value={"plan_id": "t", "output_type": "number", "data": 0.0}),
    )

    response = ask_data_agent("总销售额", df, history=[])

    assert response["status"] == "success"
    assert response["data"] == 0.0


def test_agent_dataframe_result_not_affected(df, mock_rag, monkeypatch):
    """DataFrame 结果不因新增标量检查而发生异常。"""
    llm = _make_mock_llm(["按地区统计", VALID_GROUPBY_JSON])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    result_df = pd.DataFrame({"Region": ["East", "West"], "Sales": [100.0, 200.0]})
    monkeypatch.setattr(
        "src.agent.execute_plan",
        MagicMock(return_value={"plan_id": "t", "output_type": "table", "data": result_df}),
    )

    response = ask_data_agent("按地区统计销售额", df, history=[])

    assert response["status"] == "success"
    assert isinstance(response["data"], pd.DataFrame)
    assert len(response["data"]) == 2


def test_agent_series_result_not_affected(df, mock_rag, monkeypatch):
    """Series 结果不因新增标量检查而发生异常。"""
    llm = _make_mock_llm(["问题", VALID_AGGREGATE_JSON])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    result_series = pd.Series([100.0, 200.0], name="Sales")
    monkeypatch.setattr(
        "src.agent.execute_plan",
        MagicMock(return_value={"plan_id": "t", "output_type": "table", "data": result_series}),
    )

    response = ask_data_agent("总销售额", df, history=[])

    assert response["status"] == "success"
    assert isinstance(response["data"], pd.Series)


def test_agent_list_result_not_affected(df, mock_rag, monkeypatch):
    """列表等非标量结果不因 NaN 判断产生异常。"""
    llm = _make_mock_llm(["问题", VALID_AGGREGATE_JSON])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    result_list = [100.0, 200.0, 300.0]
    monkeypatch.setattr(
        "src.agent.execute_plan",
        MagicMock(return_value={"plan_id": "t", "output_type": "table", "data": result_list}),
    )

    response = ask_data_agent("总销售额", df, history=[])

    assert response["status"] == "success"
    assert response["data"] == [100.0, 200.0, 300.0]


def test_agent_dict_result_not_affected(df, mock_rag, monkeypatch):
    """字典等非标量结果不因 NaN 判断产生异常。"""
    llm = _make_mock_llm(["问题", VALID_AGGREGATE_JSON])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    result_dict = {"East": 100.0, "West": 200.0}
    monkeypatch.setattr(
        "src.agent.execute_plan",
        MagicMock(return_value={"plan_id": "t", "output_type": "table", "data": result_dict}),
    )

    response = ask_data_agent("按地区统计销售额", df, history=[])

    assert response["status"] == "success"
    assert response["data"] == {"East": 100.0, "West": 200.0}


def test_agent_none_result_keeps_original_message(df, mock_rag, monkeypatch):
    """原有无匹配数据提示保持不变。"""
    llm = _make_mock_llm(["问题", VALID_AGGREGATE_JSON])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    monkeypatch.setattr(
        "src.agent.execute_plan",
        MagicMock(return_value={"plan_id": "t", "output_type": "number", "data": None}),
    )

    response = ask_data_agent("总销售额", df, history=[])

    assert response["status"] == "success"
    assert isinstance(response["data"], str)
    assert "未查询到匹配数据" in response["data"]
    assert response["message"] is None
    assert response["error_detail"] is None


def test_agent_execute_exception(df, mock_rag, monkeypatch):
    llm = _make_mock_llm(["问题", VALID_AGGREGATE_JSON])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    monkeypatch.setattr(
        "src.agent.execute_plan",
        MagicMock(side_effect=TypeError("unexpected type")),
    )

    response = ask_data_agent("总销售额", df, history=[])

    assert response["status"] == "internal_error"
    assert response["error_detail"] is not None
    assert response["error_detail"]["exception_type"] == "TypeError"


def test_agent_zero_result_not_empty(df, mock_rag, monkeypatch):
    llm = _make_mock_llm(["问题", VALID_AGGREGATE_JSON])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    monkeypatch.setattr(
        "src.agent.execute_plan",
        MagicMock(return_value={"plan_id": "test", "output_type": "number", "data": 0}),
    )

    response = ask_data_agent("总销售额", df, history=[])

    assert response["status"] == "success"
    assert response["data"] == 0


def test_agent_df_not_mutated(df, mock_rag, monkeypatch):
    llm = _make_mock_llm(["问题", VALID_AGGREGATE_JSON])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)

    df_before = df.copy()
    ask_data_agent("总销售额是多少", df, history=[])

    pd.testing.assert_frame_equal(df, df_before)


def test_agent_rag_failure_continues(df, monkeypatch):
    llm = _make_mock_llm(["问题", VALID_AGGREGATE_JSON])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    monkeypatch.setattr(
        "src.agent.retrieve_context",
        MagicMock(side_effect=RuntimeError("RAG failed")),
    )

    response = ask_data_agent("总销售额是多少", df, history=[])

    assert response["status"] == "success"
    assert response["context"] == ""
    assert response["context_sources"] == []

def test_agent_rejects_unknown_kwargs(df, mock_rag, monkeypatch):
    llm = _make_mock_llm(["问题", VALID_AGGREGATE_JSON])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)

    with pytest.raises(TypeError):
        ask_data_agent("总销售额", df, history=[], force_execute=True)


def test_agent_all_nat_date_no_crash(mock_rag, monkeypatch):
    df_nat = pd.DataFrame(
        {"Order Date": ["invalid", "bad", "not_a_date"], "Sales": [1, 2, 3]}
    )
    llm = _make_mock_llm(["去年总销售额", VALID_AGGREGATE_JSON])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    monkeypatch.setattr(
        "src.agent.execute_plan",
        MagicMock(return_value={"plan_id": "t", "output_type": "number", "data": 6}),
    )

    response = ask_data_agent("去年总销售额", df_nat, history=[])

    assert response["status"] == "success"
    assert response["data"] == 6


def test_agent_date_preprocess_exception(df, mock_rag, monkeypatch):
    llm = _make_mock_llm(["问题", VALID_AGGREGATE_JSON])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)

    original_to_datetime = pd.to_datetime

    def failing_to_datetime(*args, **kwargs):
        if kwargs.get("errors") == "coerce":
            raise ValueError("Simulated date parse error")
        return original_to_datetime(*args, **kwargs)

    monkeypatch.setattr(pd, "to_datetime", failing_to_datetime)

    response = ask_data_agent("总销售额", df, history=[])

    assert response["status"] == "internal_error"
    assert "日期预处理失败" in response["message"]


def test_agent_execute_unexpected_exception(df, mock_rag, monkeypatch):
    llm = _make_mock_llm(["问题", VALID_AGGREGATE_JSON])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    monkeypatch.setattr(
        "src.agent.execute_plan",
        MagicMock(side_effect=KeyError("operation")),
    )

    response = ask_data_agent("总销售额", df, history=[])

    assert response["status"] == "internal_error"
    assert response["error_detail"]["exception_type"] == "KeyError"


REQUIRED_KEYS = {"status", "rewritten_question", "context", "context_sources", "data", "figure", "message", "error_detail", "explanation"}


def test_agent_response_uniform_structure(df, mock_rag, monkeypatch):
    llm = _make_mock_llm(["问题", VALID_AGGREGATE_JSON])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    response = ask_data_agent("总销售额", df, history=[])
    assert set(response.keys()) == REQUIRED_KEYS

    llm = _make_mock_llm(["问题", ASK_JSON])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    response = ask_data_agent("帮我分析", df, history=[])
    assert set(response.keys()) == REQUIRED_KEYS

    llm = _make_mock_llm(["问题", INVALID_JSON, INVALID_JSON, INVALID_JSON])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    response = ask_data_agent("按hacked", df, history=[])
    assert set(response.keys()) == REQUIRED_KEYS

    llm = MagicMock()
    llm.invoke.side_effect = [MagicMock(content="问题"), RuntimeError("fail")]
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    response = ask_data_agent("总销售额", df, history=[])
    assert set(response.keys()) == REQUIRED_KEYS


def test_agent_explanation_exception_isolation(df, mock_rag, monkeypatch):
    """解释器异常不破坏原有分析成功结果。

    模拟数据分析已成功，注入解释器异常，验证：
    1. status 仍为 success
    2. 原始 data 完整保留
    3. explanation 为 None
    4. error_detail 为 None
    5. 不会因解释器异常进入失败分支
    """
    llm = _make_mock_llm(["总销售额是多少", VALID_AGGREGATE_JSON])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)

    def boom(*args, **kwargs):
        raise RuntimeError("explanation explosion")
    monkeypatch.setattr("src.result_explainer.extract_key_findings", boom)

    response = ask_data_agent("总销售额是多少", df, history=[])

    assert response["status"] == "success"
    assert response["data"] == df["Sales"].sum()
    assert response["explanation"] is None
    assert response["error_detail"] is None
    assert set(response.keys()) == REQUIRED_KEYS


def test_agent_explanation_exception_isolation_with_figure(df, mock_rag, monkeypatch):
    """解释器异常不破坏原有分析成功结果（含非空 figure）。

    使用 anomaly_detection 操作，Agent success 流程生成非空 Matplotlib Figure。
    注入解释器异常，验证：
    1. status 仍为 success
    2. 原始 data 完整保留（DataFrame 含异常检测列，行数与独立预期一致）
    3. figure 非 None 且为有效 Matplotlib Figure，axes 有数据
    4. explanation 为 None
    5. error_detail 为 None
    6. 响应键集合等于 REQUIRED_KEYS
    """
    import matplotlib.figure

    anomaly_json = (
        '{"type":"plan","operation":"anomaly_detection",'
        '"params":{"date_column":"Order Date","granularity":"month",'
        '"agg":"sum","column":"Sales","comparison_type":"mom"},'
        '"output":{"type":"table","format":"dataframe"}}'
    )
    llm = _make_mock_llm(["检测销售额异常", anomaly_json])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)

    def boom(*args, **kwargs):
        raise RuntimeError("explanation explosion")
    monkeypatch.setattr("src.result_explainer.extract_key_findings", boom)

    df_check = df.copy()
    df_check["Order Date"] = pd.to_datetime(df_check["Order Date"])
    expected_num_periods = df_check.groupby(
        df_check["Order Date"].dt.to_period("M")
    ).ngroups

    period_series = df_check["Order Date"].dt.to_period("M").astype(str)
    expected_monthly = dict(df_check.groupby(period_series)["Sales"].sum())

    response = ask_data_agent("检测销售额异常", df, history=[])

    assert response["status"] == "success"
    assert isinstance(response["data"], pd.DataFrame)
    assert "is_anomaly" in response["data"].columns
    assert "period" in response["data"].columns
    assert "current_value" in response["data"].columns
    assert len(response["data"]) == expected_num_periods

    actual_monthly = dict(zip(
        response["data"]["period"], response["data"]["current_value"]
    ))
    assert set(actual_monthly.keys()) == set(expected_monthly.keys())
    for month in expected_monthly:
        assert actual_monthly[month] == pytest.approx(
            expected_monthly[month], rel=1e-9
        )

    assert response["figure"] is not None
    assert isinstance(response["figure"], matplotlib.figure.Figure)
    assert len(response["figure"].axes) > 0
    assert response["figure"].axes[0].has_data()

    assert response["explanation"] is None
    assert response["error_detail"] is None
    assert set(response.keys()) == REQUIRED_KEYS


def test_app_does_not_show_error_detail():
    with open("app.py", "r", encoding="utf-8") as f:
        source = f.read()
    assert "error_detail" not in source, "app.py 不应展示 error_detail 给用户"


def test_app_success_branch_displays_message():
    """app.py success 分支应读取 response message 并用 st.warning 展示。"""
    with open("app.py", "r", encoding="utf-8") as f:
        source = f.read()
    assert "st.warning" in source, "app.py 应使用 st.warning 展示日期转换警告"
    assert 'response.get("message")' in source, "app.py 应读取 response message"


def test_app_success_message_is_conditional():
    """app.py 不应在 message 为空时展示警告。"""
    with open("app.py", "r", encoding="utf-8") as f:
        source = f.read()
    assert "if success_msg:" in source, "app.py 应对 message 做非空判断后再展示"


def test_app_check_data_quality_isolated_from_agent():
    """app.py 中 check_data_quality 调用应被 try/except 隔离，异常不阻断 ask_data_agent。"""
    with open("app.py", "r", encoding="utf-8") as f:
        source = f.read()
    assert "try:\n        _conv[\"dq_report\"] = check_data_quality(df)" in source, \
        "check_data_quality 调用应被 try 包裹"
    assert '"status": "error"' in source, \
        "异常分支应构造 status=error 的报告"
    assert "数据分析功能仍可正常使用" in source, \
        "异常消息应告知用户分析功能仍可用"
    assert "error_detail" not in source, \
        "不应向用户暴露内部异常详情"


def test_agent_order_date_converted(df, mock_rag, monkeypatch):
    llm = _make_mock_llm(["问题", VALID_AGGREGATE_JSON])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)

    captured = []
    def capture(plan, d):
        captured.append(d)
        return {"plan_id": "t", "output_type": "number", "data": 1}
    monkeypatch.setattr("src.agent.execute_plan", capture)

    ask_data_agent("总销售额", df, history=[])

    assert pd.api.types.is_datetime64_any_dtype(captured[0]["Order Date"])


def test_agent_ship_date_converted(df, mock_rag, monkeypatch):
    llm = _make_mock_llm(["问题", VALID_AGGREGATE_JSON])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)

    captured = []
    def capture(plan, d):
        captured.append(d)
        return {"plan_id": "t", "output_type": "number", "data": 1}
    monkeypatch.setattr("src.agent.execute_plan", capture)

    ask_data_agent("总销售额", df, history=[])

    assert pd.api.types.is_datetime64_any_dtype(captured[0]["Ship Date"])


def test_agent_non_date_field_not_converted(mock_rag, monkeypatch):
    df_test = pd.DataFrame({
        "Order Date": ["2021-01-01", "2021-02-01"],
        "Sales": [100, 200],
        "Remark": ["正常备注", "另一条备注"],
    })
    llm = _make_mock_llm(["问题", VALID_AGGREGATE_JSON])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)

    captured = []
    def capture(plan, d):
        captured.append(d)
        return {"plan_id": "t", "output_type": "number", "data": 300}
    monkeypatch.setattr("src.agent.execute_plan", capture)

    ask_data_agent("总销售额", df_test, history=[])

    assert captured[0]["Remark"].dtype == object


def test_agent_empty_date_column(mock_rag, monkeypatch):
    df_empty = pd.DataFrame({
        "Order Date": pd.Series([], dtype=object),
        "Sales": pd.Series([], dtype=float),
    })
    llm = _make_mock_llm(["问题", VALID_AGGREGATE_JSON])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    monkeypatch.setattr(
        "src.agent.execute_plan",
        MagicMock(return_value={"plan_id": "t", "output_type": "number", "data": 0}),
    )

    response = ask_data_agent("总销售额", df_empty, history=[])

    assert response["status"] == "success"
    assert set(response.keys()) == REQUIRED_KEYS


def test_agent_last_year_not_intercepted(df, mock_rag, monkeypatch):
    llm = _make_mock_llm(["去年总销售额", VALID_AGGREGATE_JSON])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)

    mock_execute = MagicMock(
        return_value={"plan_id": "t", "output_type": "number", "data": 999}
    )
    monkeypatch.setattr("src.agent.execute_plan", mock_execute)

    response = ask_data_agent("去年总销售额", df, history=[])

    assert response["status"] == "success"
    assert response["rewritten_question"] == "去年总销售额"
    mock_execute.assert_called_once()


def test_agent_resource_limit_safe_message(df, mock_rag, monkeypatch):
    llm = _make_mock_llm(["问题", VALID_AGGREGATE_JSON])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    monkeypatch.setattr(
        "src.agent.execute_plan",
        MagicMock(side_effect=ResultLimitError("输入数据行数 200000 超过上限 100000")),
    )

    response = ask_data_agent("总销售额", df, history=[])

    assert response["status"] == "resource_limit"
    assert "200000" not in response["message"]
    assert "100000" not in response["message"]
    assert "查询结果数据量过大" in response["message"]

# ---------- 动态日期字段识别测试 ----------


def test_date_identification_chinese_date_column():
    """'成交日期'标准日期字符串能够被识别。"""
    series = pd.Series(["2023-01-15", "2023-02-20", "2023-03-10", "2023-04-05"])
    assert _is_likely_date_column("成交日期", series) is True


def test_date_identification_accounting_date():
    """'记账日期'标准日期字符串能够被识别。"""
    series = pd.Series(["2023-01-15", "2023-06-20", "2023-09-10", "2023-12-31"])
    assert _is_likely_date_column("记账日期", series) is True


def test_date_identification_order_date_backward_compatible(df):
    """原有 Order Date、Ship Date 行为不退化。"""
    assert _is_likely_date_column("Order Date", df["Order Date"]) is True
    assert _is_likely_date_column("Ship Date", df["Ship Date"]) is True


def test_date_identification_string_columns_not_date(df):
    """普通城市名称、客户名称等字符串不被误判。"""
    assert _is_likely_date_column("City", df["City"]) is False
    assert _is_likely_date_column("Customer Name", df["Customer Name"]) is False
    assert _is_likely_date_column("Region", df["Region"]) is False


def test_date_identification_numeric_string_not_date():
    """纯数字编号或年份编码不被轻易误判为日期。"""
    series = pd.Series(["1001", "1002", "1003", "1004", "1005"])
    assert _is_likely_date_column("Row ID", series) is False

    year_series = pd.Series(["2020", "2021", "2022", "2023", "2024"])
    assert _is_likely_date_column("Year Code", year_series) is False


def test_date_identification_with_anomalies_keyword():
    """存在少量异常日期值时（字段名含关键词），识别行为符合设计。"""
    dates = ["2023-01-15"] * 45 + ["无效值"] * 5
    series = pd.Series(dates)
    assert _is_likely_date_column("订单日期", series) is True


def test_date_identification_with_anomalies_no_keyword():
    """存在少量异常日期值时（字段名不含关键词），不被识别。"""
    dates = ["2023-01-15"] * 45 + ["异常文本"] * 5
    series = pd.Series(dates)
    assert _is_likely_date_column("备注", series) is False


def test_date_identification_already_datetime():
    """已经是 datetime 类型的字段保持正常（不重复转换）。"""
    series = pd.Series(pd.to_datetime(["2023-01-15", "2023-02-20", "2023-03-10"]))
    assert _is_likely_date_column("Some Date", series) is False


def test_date_identification_does_not_modify_original():
    """日期识别不改变原始 df。"""
    df_orig = pd.DataFrame({
        "成交日期": ["2023-01-15", "2023-02-20", "2023-03-10"],
        "City": ["Beijing", "Shanghai", "Guangzhou"],
    })
    original_values = df_orig["成交日期"].tolist()
    original_dtypes = df_orig.dtypes.to_dict()

    _is_likely_date_column("成交日期", df_orig["成交日期"])
    _is_likely_date_column("City", df_orig["City"])

    assert df_orig["成交日期"].tolist() == original_values
    assert df_orig.dtypes.to_dict() == original_dtypes


def test_date_identification_numeric_column_not_date(df):
    """数值类型列（如 Postal Code、Sales）不被误判为日期。"""
    assert _is_likely_date_column("Postal Code", df["Postal Code"]) is False
    assert _is_likely_date_column("Sales", df["Sales"]) is False
    assert _is_likely_date_column("Quantity", df["Quantity"]) is False

# ---------- P1-1: 字段名关键词词边界匹配测试 ----------

_DATES_90PCT = ["2023-01-15"] * 45 + ["无效值"] * 5
_DATES_CLEAN = ["2023-01-15", "2023-02-20", "2023-03-10", "2023-04-05"]


def test_keyword_runtime_not_matched():
    """Runtime 不应被识别为日期字段（'time' 不是独立单词）。"""
    series = pd.Series(_DATES_90PCT)
    assert _is_likely_date_column("Runtime", series) is False


def test_keyword_lifetime_not_matched():
    """Lifetime 不应被识别为日期字段。"""
    series = pd.Series(_DATES_90PCT)
    assert _is_likely_date_column("Lifetime", series) is False


def test_keyword_timestamp_not_matched():
    """Timestamp 不应被识别为日期字段。"""
    series = pd.Series(_DATES_90PCT)
    assert _is_likely_date_column("Timestamp", series) is False


def test_keyword_datetime_not_matched():
    """Datetime 不应被识别为日期字段。"""
    series = pd.Series(_DATES_90PCT)
    assert _is_likely_date_column("Datetime", series) is False


def test_keyword_deadline_not_matched():
    """Deadline 不应被识别为日期字段。"""
    series = pd.Series(_DATES_90PCT)
    assert _is_likely_date_column("Deadline", series) is False


def test_keyword_update_time_matched():
    """Update_time 应被识别为日期字段（'time' 是独立单词）。"""
    series = pd.Series(_DATES_CLEAN)
    assert _is_likely_date_column("Update_time", series) is True


def test_keyword_order_date_matched():
    """Order Date 应被识别为日期字段。"""
    series = pd.Series(_DATES_CLEAN)
    assert _is_likely_date_column("Order Date", series) is True


def test_keyword_chinese_date_matched():
    """成交日期 应被识别为日期字段。"""
    series = pd.Series(_DATES_CLEAN)
    assert _is_likely_date_column("成交日期", series) is True


# ---------- P1-2: 日期转换失败警告测试 ----------

VALID_AGGREGATE_WITH_FILTER_JSON = '{"type":"plan","operation":"aggregate","params":{"agg":"sum","column":"Sales","filters":[{"field":"Region","operator":"eq","value":"A"}]},"output":{"type":"number","format":"json"}}'


def test_date_conversion_warning_in_message(mock_rag, monkeypatch):
    """含关键词日期列中有无法解析的非空值时，返回消息包含转换失败提示。"""
    df_test = pd.DataFrame({
        "成交日期": ["2023-01-15", "2023-02-20", "无法解析的值", "2023-04-05"],
        "Sales": [100, 200, 300, 400],
    })
    llm = _make_mock_llm(["问题", VALID_AGGREGATE_JSON])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    monkeypatch.setattr(
        "src.agent.execute_plan",
        MagicMock(return_value={"plan_id": "t", "output_type": "number", "data": 1000}),
    )

    response = ask_data_agent("总销售额", df_test, history=[])

    assert response["status"] == "success"
    assert response["message"] is not None
    assert "成交日期" in response["message"]
    assert "1" in response["message"]
    assert "无法解析" in response["message"]
    assert "检查日期格式" in response["message"]


def test_date_conversion_warning_survives_filter(mock_rag, monkeypatch):
    """即使后续分析对 DataFrame 执行筛选，警告仍然可见。"""
    df_test = pd.DataFrame({
        "成交日期": ["2023-01-15", "2023-02-20", "坏数据", "2023-04-05"],
        "Sales": [100, 200, 300, 400],
        "Region": ["A", "B", "A", "B"],
    })
    llm = _make_mock_llm(["问题", VALID_AGGREGATE_WITH_FILTER_JSON])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    monkeypatch.setattr(
        "src.agent.execute_plan",
        MagicMock(return_value={"plan_id": "t", "output_type": "number", "data": 300}),
    )

    response = ask_data_agent("A区销售额", df_test, history=[])

    assert response["status"] == "success"
    assert response["message"] is not None
    assert "成交日期" in response["message"]
    assert "1" in response["message"]


def test_date_conversion_original_nan_not_counted(mock_rag, monkeypatch):
    """原始缺失值不应被统计为转换失败。"""
    df_test = pd.DataFrame({
        "成交日期": ["2023-01-15", None, "2023-03-10", "2023-04-05"],
        "Sales": [100, 200, 300, 400],
    })
    llm = _make_mock_llm(["问题", VALID_AGGREGATE_JSON])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    monkeypatch.setattr(
        "src.agent.execute_plan",
        MagicMock(return_value={"plan_id": "t", "output_type": "number", "data": 1000}),
    )

    response = ask_data_agent("总销售额", df_test, history=[])

    assert response["status"] == "success"
    assert response["message"] is None


def test_date_conversion_no_warning_when_clean(mock_rag, monkeypatch):
    """没有转换失败时，不应出现多余警告。"""
    df_test = pd.DataFrame({
        "成交日期": ["2023-01-15", "2023-02-20", "2023-03-10"],
        "Sales": [100, 200, 300],
    })
    llm = _make_mock_llm(["问题", VALID_AGGREGATE_JSON])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    monkeypatch.setattr(
        "src.agent.execute_plan",
        MagicMock(return_value={"plan_id": "t", "output_type": "number", "data": 600}),
    )

    response = ask_data_agent("总销售额", df_test, history=[])

    assert response["status"] == "success"
    assert response["message"] is None


def test_date_conversion_multiple_columns_warning(mock_rag, monkeypatch):
    """多个日期列有转换失败时，消息中均包含各列警告。"""
    df_test = pd.DataFrame({
        "成交日期": ["2023-01-15", "坏值1", "2023-03-10"],
        "发货日期": ["2023-02-20", "2023-04-05", "坏值2"],
        "Sales": [100, 200, 300],
    })
    llm = _make_mock_llm(["问题", VALID_AGGREGATE_JSON])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    monkeypatch.setattr(
        "src.agent.execute_plan",
        MagicMock(return_value={"plan_id": "t", "output_type": "number", "data": 600}),
    )

    response = ask_data_agent("总销售额", df_test, history=[])

    assert response["status"] == "success"
    assert response["message"] is not None
    assert "成交日期" in response["message"]
    assert "发货日期" in response["message"]

# ---------- 端到端：中文日期字段真实转换验证 ----------


def test_agent_chinese_date_column_converted_correctly(mock_rag, monkeypatch):
    """端到端验证：中文日期字段在 ask_data_agent 真实调用流程中被正确转换为 datetime。"""
    df_test = pd.DataFrame({
        "成交日期": ["2023-01-15", "2023-02-20", "2023-03-10"],
        "销售金额": [100, 200, 300],
    })
    original_values = df_test["成交日期"].tolist()
    original_dtypes = df_test.dtypes.to_dict()

    plan_json = '{"type":"plan","operation":"aggregate","params":{"agg":"sum","column":"销售金额"},"output":{"type":"number","format":"json"}}'
    llm = _make_mock_llm(["总销售金额", plan_json])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)

    captured = []
    def capture(plan, d):
        captured.append(d)
        return {"plan_id": "t", "output_type": "number", "data": 600}
    monkeypatch.setattr("src.agent.execute_plan", capture)

    response = ask_data_agent("总销售金额", df_test, history=[])

    assert response["status"] == "success"
    assert len(captured) == 1

    converted_df = captured[0]

    # 1. 成交日期已转换为 datetime64
    assert pd.api.types.is_datetime64_any_dtype(converted_df["成交日期"])

    # 2. 第一个值是 pd.Timestamp("2023-01-15")
    assert converted_df["成交日期"].iloc[0] == pd.Timestamp("2023-01-15")

    # 3. 所有日期值与原始对应，无偏移
    expected_dates = pd.to_datetime(["2023-01-15", "2023-02-20", "2023-03-10"])
    for i, expected in enumerate(expected_dates):
        assert converted_df["成交日期"].iloc[i] == expected

    # 4. 销售金额值和 dtype 未改变
    assert converted_df["销售金额"].tolist() == [100, 200, 300]
    assert converted_df["销售金额"].dtype == df_test["销售金额"].dtype

    # 5. 原始 DataFrame 未被修改
    assert df_test["成交日期"].tolist() == original_values
    assert df_test.dtypes.to_dict() == original_dtypes
    assert df_test["成交日期"].dtype == object

def test_agent_field_profile_passed_to_generate_with_retry(df, mock_rag, monkeypatch):
    """generate_field_profile 正常返回时，画像文本被完整传递给 generate_with_retry。"""
    llm = _make_mock_llm("改写后的问题")
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)

    expected_profile = "Sales: float64, 范围 [1.0, 22961.0]\nRegion: object, 唯一值 4 个"
    monkeypatch.setattr(
        "src.agent.generate_field_profile", lambda df_work: expected_profile
    )

    mock_generate = MagicMock(return_value=AskResult(message="测试追问"))
    monkeypatch.setattr("src.agent.generate_with_retry", mock_generate)

    response = ask_data_agent("总销售额是多少", df, history=[])

    assert response["status"] == "ask"
    assert response["message"] == "测试追问"
    call_kwargs = mock_generate.call_args
    assert call_kwargs.kwargs["field_profile"] == expected_profile


def test_agent_field_profile_exception_falls_back_to_empty(df, mock_rag, monkeypatch):
    """generate_field_profile 抛异常时，field_profile 回退为空字符串，流程不中断。"""
    llm = _make_mock_llm("改写后的问题")
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)

    def raise_profile(df_work):
        raise RuntimeError("画像生成失败")

    monkeypatch.setattr("src.agent.generate_field_profile", raise_profile)

    mock_generate = MagicMock(return_value=AskResult(message="测试追问"))
    monkeypatch.setattr("src.agent.generate_with_retry", mock_generate)

    response = ask_data_agent("总销售额是多少", df, history=[])

    assert response["status"] == "ask"
    assert response["message"] == "测试追问"
    call_kwargs = mock_generate.call_args
    assert call_kwargs.kwargs["field_profile"] == ""

# ============================================================
# date_groupby_agg 图表异常隔离测试
# ============================================================


def _make_date_groupby_df():
    dates = pd.to_datetime(["2024-01-10", "2024-02-10", "2024-03-10", "2024-04-10"])
    return pd.DataFrame({"Order Date": dates, "Sales": [100, 200, 150, 300]})


def _date_groupby_plan_json():
    return json.dumps({
        "type": "plan",
        "operation": "date_groupby_agg",
        "params": {
            "date_column": "Order Date",
            "granularity": "month",
            "agg": "sum",
            "column": "Sales",
        },
        "output": {"type": "table", "format": "dataframe"},
    })


def test_date_groupby_chart_subplots_failure(monkeypatch):
    """plt.subplots 创建失败时, Agent 仍返回 success, figure=None, data 完整。"""
    df = _make_date_groupby_df()
    plan_json = _date_groupby_plan_json()

    original_subplots = plt.subplots
    call_count = {"n": 0}

    def fail_subplots(*args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise RuntimeError("模拟 subplots 失败")
        return original_subplots(*args, **kwargs)

    monkeypatch.setattr("matplotlib.pyplot.subplots", fail_subplots)
    monkeypatch.setattr("src.agent.retrieve_context", lambda q, df=None, k=5: ("", []))
    llm = _make_mock_llm(["按月统计销售额", plan_json])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)

    response = ask_data_agent("按月统计销售额", df, history=[])

    assert response["status"] == "success"
    assert isinstance(response["data"], pd.DataFrame)
    assert response["figure"] is None
    assert len(response["data"]) == 4
    assert list(response["data"]["Sales"]) == [100, 200, 150, 300]


def test_date_groupby_chart_plot_failure(monkeypatch):
    """绘图阶段失败时, 已创建 Figure 被关闭, Agent 仍返回 success, data 完整。"""
    df = _make_date_groupby_df()
    plan_json = _date_groupby_plan_json()

    created_figs = []
    original_subplots = plt.subplots

    def track_subplots(*args, **kwargs):
        fig, ax = original_subplots(*args, **kwargs)
        created_figs.append(fig)
        return fig, ax

    original_plot = pd.DataFrame.plot
    plot_call_count = {"n": 0}

    def fail_plot(self, *args, **kwargs):
        plot_call_count["n"] += 1
        if plot_call_count["n"] == 1:
            raise RuntimeError("模拟绘图失败")
        return original_plot(self, *args, **kwargs)

    monkeypatch.setattr("matplotlib.pyplot.subplots", track_subplots)
    monkeypatch.setattr("pandas.DataFrame.plot", fail_plot)
    monkeypatch.setattr("src.agent.retrieve_context", lambda q, df=None, k=5: ("", []))
    llm = _make_mock_llm(["按月统计销售额", plan_json])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)

    response = ask_data_agent("按月统计销售额", df, history=[])

    assert response["status"] == "success"
    assert isinstance(response["data"], pd.DataFrame)
    assert response["figure"] is None
    assert len(response["data"]) == 4
    assert list(response["data"]["Sales"]) == [100, 200, 150, 300]

    assert len(created_figs) == 1
    assert not plt.fignum_exists(created_figs[0].number), "已创建的 Figure 应被正确关闭"


def test_date_groupby_chart_normal_no_regression(monkeypatch):
    """正常绘图不回归: figure 非空, 类型正确, 包含预期数据。"""
    df = _make_date_groupby_df()
    plan_json = _date_groupby_plan_json()

    monkeypatch.setattr("src.agent.retrieve_context", lambda q, df=None, k=5: ("", []))
    llm = _make_mock_llm(["按月统计销售额", plan_json])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)

    response = ask_data_agent("按月统计销售额", df, history=[])

    assert response["status"] == "success"
    assert isinstance(response["data"], pd.DataFrame)
    assert response["figure"] is not None
    assert isinstance(response["figure"], plt.Figure)

    expected_periods = ["2024-01", "2024-02", "2024-03", "2024-04"]
    expected_sales = [100, 200, 150, 300]

    actual_data = response["data"]
    assert list(actual_data["month"]) == expected_periods
    assert list(actual_data["Sales"]) == expected_sales

    ax = response["figure"].get_axes()[0]
    lines = ax.get_lines()
    assert len(lines) > 0, "图表应包含折线"
    line_y = [float(v) for v in lines[0].get_ydata()]
    assert line_y == expected_sales, f"折线 y 数据不符: {line_y}"

class TestAgentRagIntegration:
    """Agent 与 RAG 集成测试。"""

    def test_context_sources_in_success_response(self, df, monkeypatch):
        """RAG 返回结果时, success response 包含 context_sources。"""
        llm = _make_mock_llm(["总销售额", VALID_AGGREGATE_JSON])
        monkeypatch.setattr("src.agent.get_llm", lambda: llm)
        monkeypatch.setattr(
            "src.agent.retrieve_context",
            lambda q, df=None, k=5: (
                "【数据集字段说明】\n字段名：Sales\n含义：销售额",
                [{"file": "data_dict.txt", "type": "dataset_specific", "matched_content": "字段名：Sales\n含义：销售额"}],
            ),
        )

        response = ask_data_agent("总销售额是多少", df, history=[])
        assert response["status"] == "success"
        assert "context_sources" in response
        assert len(response["context_sources"]) == 1
        assert response["context_sources"][0]["file"] == "data_dict.txt"

    def test_context_sources_empty_when_rag_empty(self, df, monkeypatch):
        """RAG 返回空结果时, context_sources 为空列表。"""
        llm = _make_mock_llm(["总销售额", VALID_AGGREGATE_JSON])
        monkeypatch.setattr("src.agent.get_llm", lambda: llm)
        monkeypatch.setattr(
            "src.agent.retrieve_context",
            lambda q, df=None, k=5: ("", []),
        )

        response = ask_data_agent("总销售额是多少", df, history=[])
        assert response["status"] == "success"
        assert response["context_sources"] == []

    def test_context_passed_to_plan_generator(self, df, monkeypatch):
        """RAG 检索到的 context 被传入 plan_generator。"""
        llm = _make_mock_llm(["总销售额", VALID_AGGREGATE_JSON])
        monkeypatch.setattr("src.agent.get_llm", lambda: llm)

        captured_context = []
        original_generate = None

        import src.plan_generator as pg
        original_generate = pg.generate_with_retry

        def capture_generate(question, df, context="", llm=None, field_profile=""):
            captured_context.append(context)
            return original_generate(question, df, context=context, llm=llm, field_profile=field_profile)

        monkeypatch.setattr("src.agent.generate_with_retry", capture_generate)
        monkeypatch.setattr(
            "src.agent.retrieve_context",
            lambda q, df=None, k=5: ("字段名：Sales\n含义：销售额", []),
        )

        response = ask_data_agent("总销售额是多少", df, history=[])
        assert response["status"] == "success"
        assert len(captured_context) == 1
        assert "销售额" in captured_context[0]

    def test_rag_failure_does_not_crash_agent(self, df, monkeypatch):
        """retrieve_context 抛异常时, Agent 降级为空 context, 仍正常返回。"""
        llm = _make_mock_llm(["总销售额", VALID_AGGREGATE_JSON])
        monkeypatch.setattr("src.agent.get_llm", lambda: llm)
        monkeypatch.setattr(
            "src.agent.retrieve_context",
            MagicMock(side_effect=RuntimeError("RAG unavailable")),
        )

        response = ask_data_agent("总销售额是多少", df, history=[])
        assert response["status"] == "success"
        assert response["context"] == ""
        assert response["context_sources"] == []
    def test_rag_context_appears_in_final_llm_prompt(self, df, monkeypatch):
        """RAG context 真实进入 llm.invoke 收到的完整 Prompt 文本。

        捕获 llm.invoke 的所有调用参数，验证第二次调用（计划生成）
        的 Prompt 包含 RAG context 标记内容，且位于"字段说明与知识"区域。
        """
        RAG_MARKER = "UNIQUE_RAG_MARKER_KNOWLEDGE_TEST"
        rag_context = f"【数据集字段说明】\n字段名：Sales\n含义：{RAG_MARKER}"

        captured_prompts = []

        llm = MagicMock()
        def invoke_side_effect(prompt):
            captured_prompts.append(prompt)
            mock_resp = MagicMock()
            if len(captured_prompts) == 1:
                mock_resp.content = "总销售额是多少"
            else:
                mock_resp.content = VALID_AGGREGATE_JSON
            return mock_resp
        llm.invoke.side_effect = invoke_side_effect

        monkeypatch.setattr("src.agent.get_llm", lambda: llm)
        monkeypatch.setattr(
            "src.agent.retrieve_context",
            lambda q, df=None, k=5: (rag_context, []),
        )

        response = ask_data_agent("总销售额是多少", df, history=[])
        assert response["status"] == "success"

        assert len(captured_prompts) >= 2, "应至少调用 llm.invoke 两次（改写+计划）"
        plan_prompt = captured_prompts[1]
        assert RAG_MARKER in plan_prompt, "RAG context 标记应出现在计划生成 Prompt 中"
        assert "字段说明与知识" in plan_prompt, "Prompt 应包含'字段说明与知识'标签"
        marker_pos = plan_prompt.index(RAG_MARKER)
        label_pos = plan_prompt.index("字段说明与知识")
        profile_pos = plan_prompt.index("字段画像")
        assert label_pos < marker_pos < profile_pos, "RAG context 应位于'字段说明与知识'和'字段画像'之间"

    def test_empty_context_still_builds_valid_prompt(self, df, monkeypatch):
        """context 为空时 Prompt 仍正常构建，包含'字段说明与知识'标签。"""
        captured_prompts = []

        llm = MagicMock()
        def invoke_side_effect(prompt):
            captured_prompts.append(prompt)
            mock_resp = MagicMock()
            if len(captured_prompts) == 1:
                mock_resp.content = "总销售额是多少"
            else:
                mock_resp.content = VALID_AGGREGATE_JSON
            return mock_resp
        llm.invoke.side_effect = invoke_side_effect

        monkeypatch.setattr("src.agent.get_llm", lambda: llm)
        monkeypatch.setattr(
            "src.agent.retrieve_context",
            lambda q, df=None, k=5: ("", []),
        )

        response = ask_data_agent("总销售额是多少", df, history=[])
        assert response["status"] == "success"
        assert len(captured_prompts) >= 2
        plan_prompt = captured_prompts[1]
        assert "字段说明与知识" in plan_prompt