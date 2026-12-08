"""跨数据集端到端测试：验证非 Superstore 结构的 CSV 能走通完整分析链路。

Mock 边界：
- Mock LLM（网络受限，无法调用真实 API）
- 不 Mock ask_data_agent、generate_field_profile、validate_response、execute_plan

真实执行环节：
- 日期转换（_is_likely_date_column → pd.to_datetime）
- 字段画像生成（generate_field_profile）
- 计划校验（validate_response → _validate_plan_content）
- 年份筛选完整性检查（_check_year_filter_completeness）
- 白名单执行（execute_plan → _aggregate / _groupby_agg / _date_groupby_agg）
"""
import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest
from unittest.mock import MagicMock

from src.agent import ask_data_agent
from src.plan_generator import generate_with_retry as _original_generate_with_retry


@pytest.fixture
def df_e2e():
    return pd.DataFrame({
        "记录日期": ["2023-01-15", "2023-06-01", "2022-03-10", "2023-09-20", "2022-11-05"],
        "指标值": [100.0, 200.0, 300.0, 150.0, 250.0],
        "业务类别": ["类别A", "类别B", "类别A", "类别C", "类别B"],
    })


@pytest.fixture
def df_multi_date():
    return pd.DataFrame({
        "记录日期": ["2022-03-15", "2022-06-10", "2023-01-15", "2023-09-20", "2023-12-28"],
        "发货日期": ["2022-03-20", "2022-06-15", "2023-01-20", "2023-09-25", "2024-02-05"],
        "指标值": [100.0, 200.0, 300.0, 150.0, 250.0],
        "业务类别": ["类别A", "类别B", "类别A", "类别C", "类别B"],
    })


@pytest.fixture
def df_no_date():
    return pd.DataFrame({
        "员工编号": ["E001", "E002", "E001", "E003", "E002", "E001"],
        "项目编号": ["P100", "P100", "P200", "P100", "P300", "P200"],
        "部门": ["研发", "市场", "研发", "财务", "市场", "研发"],
        "工时": [8.0, 6.0, 7.0, 5.0, 4.0, 9.0],
    })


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


def _run_agent_e2e(question, rewritten, plan_json, df, monkeypatch):
    llm = _make_mock_llm([rewritten, plan_json])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    monkeypatch.setattr("src.agent.retrieve_context", lambda q, df=None, k=5: ("", []))
    return ask_data_agent(question, df, history=[])


_AGG_SUM = _plan_json("aggregate", {"agg": "sum", "column": "指标值"})
_GROUPBY_SUM = _plan_json(
    "groupby_agg",
    {"group_by": ["业务类别"], "agg": "sum", "column": "指标值"},
    "table", "dataframe",
)
_YEAR_FILTER_SUM = _plan_json("aggregate", {
    "agg": "sum", "column": "指标值",
    "filters": [{"field": "记录日期", "operator": "between",
                 "value": ["2023-01-01", "2023-12-31"]}],
})
_DATE_GROUPBY_SUM = _plan_json(
    "date_groupby_agg",
    {"date_column": "记录日期", "granularity": "year",
     "agg": "sum", "column": "指标值"},
    "table", "dataframe",
)


def test_e2e_aggregate_sum(df_e2e, monkeypatch):
    """普通聚合：查询指标值总和，预期1000。"""
    response = _run_agent_e2e(
        "查询指标值的总和", "查询指标值的总和", _AGG_SUM, df_e2e, monkeypatch
    )
    assert response["status"] == "success"
    assert response["data"] == pytest.approx(1000.0)


def test_e2e_groupby_agg(df_e2e, monkeypatch):
    """分组聚合：按业务类别统计指标值之和，预期类别A=400、类别B=450、类别C=150。"""
    response = _run_agent_e2e(
        "按业务类别统计指标值之和", "按业务类别统计指标值之和",
        _GROUPBY_SUM, df_e2e, monkeypatch
    )
    assert response["status"] == "success"
    result = response["data"]
    assert isinstance(result, pd.DataFrame)
    by_category = result.set_index("业务类别")["指标值"]
    assert by_category["类别A"] == pytest.approx(400.0)
    assert by_category["类别B"] == pytest.approx(450.0)
    assert by_category["类别C"] == pytest.approx(150.0)


def test_e2e_year_filter(df_e2e, monkeypatch):
    """年份筛选：查询2023年指标值总和，预期450。"""
    response = _run_agent_e2e(
        "查询2023年的指标值总和", "查询2023年的指标值总和",
        _YEAR_FILTER_SUM, df_e2e, monkeypatch
    )
    assert response["status"] == "success"
    assert response["data"] == pytest.approx(450.0)


def test_e2e_date_groupby(df_e2e, monkeypatch):
    """日期分组：按年统计指标值，预期2022=550、2023=450。"""
    response = _run_agent_e2e(
        "按年统计指标值", "按年统计指标值",
        _DATE_GROUPBY_SUM, df_e2e, monkeypatch
    )
    assert response["status"] == "success"
    result = response["data"]
    assert isinstance(result, pd.DataFrame)
    by_year = result.set_index("year")["指标值"]
    assert by_year[2022] == pytest.approx(550.0)
    assert by_year[2023] == pytest.approx(450.0)


def test_e2e_field_profile_generated(df_e2e, monkeypatch):
    """字段画像接入：验证真实 Agent 调用过程中生成的字段画像包含记录日期和指标值。"""
    captured = {}

    def _capturing_wrapper(*args, **kwargs):
        captured["field_profile"] = kwargs.get("field_profile", "")
        return _original_generate_with_retry(*args, **kwargs)

    monkeypatch.setattr("src.agent.generate_with_retry", _capturing_wrapper)

    llm = _make_mock_llm(["查询指标值的总和", _AGG_SUM])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    monkeypatch.setattr("src.agent.retrieve_context", lambda q, df=None, k=5: ("", []))

    response = ask_data_agent("查询指标值的总和", df_e2e, history=[])

    assert response["status"] == "success"
    assert "记录日期" in captured["field_profile"]
    assert "指标值" in captured["field_profile"]
    assert "业务类别" in captured["field_profile"]

# ============================================================================
# 异常分支端到端测试（非 Superstore 数据集）
# ============================================================================

def test_e2e_ask_branch(df_e2e, monkeypatch):
    """ask 分支：LLM 判断需要澄清，返回 ask 状态，不执行白名单。

    真实执行：ask_data_agent → rewrite_question → generate_field_profile
              → generate_with_retry → validate_response（返回 AskResult）
    Mock：get_llm（返回改写文本 + ask JSON）
    验证：execute_plan 未被调用
    """
    ask_json = json.dumps({
        "type": "ask",
        "message": "请问您想分析哪个业务类别的指标值？",
    }, ensure_ascii=False)
    llm = _make_mock_llm(["查询指标值", ask_json])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)

    mock_execute = MagicMock()
    monkeypatch.setattr("src.agent.execute_plan", mock_execute)
    monkeypatch.setattr("src.agent.retrieve_context", lambda q, df=None, k=5: ("", []))

    response = ask_data_agent("查询指标值", df_e2e, history=[])

    assert response["status"] == "ask"
    assert response["data"] is None
    assert response["figure"] is None
    assert response["message"] == "请问您想分析哪个业务类别的指标值？"
    assert response["error_detail"] is None
    mock_execute.assert_not_called()


def test_e2e_validation_error_branch(df_e2e, monkeypatch):
    """validation_error 分支：LLM 反复生成非法计划，重试耗尽后返回校验失败。

    真实执行：ask_data_agent → rewrite_question → generate_field_profile
              → generate_with_retry（含 2 次重试）→ validate_response（返回 ValidationError）
    Mock：get_llm（返回改写文本 + 3 次非法计划 JSON）
    不 Mock：validate_response、execute_plan
    验证：非法计划未进入白名单执行（status 为 validation_error，
          error_detail 来自 validate_response 而非 execute_pre_check）
    """
    invalid_json = _plan_json("aggregate", {"agg": "sum", "column": "不存在的字段"})
    llm = _make_mock_llm(["查询指标值", invalid_json, invalid_json, invalid_json])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    monkeypatch.setattr("src.agent.retrieve_context", lambda q, df=None, k=5: ("", []))

    response = ask_data_agent("查询指标值", df_e2e, history=[])

    assert response["status"] == "validation_error"
    assert response["data"] is None
    assert response["figure"] is None
    assert response["error_detail"] is not None
    assert response["error_detail"]["layer"] == "L4"
    assert "不存在" in response["error_detail"]["message"]


def test_e2e_empty_result_branch(df_e2e, monkeypatch):
    """空结果分支：合法计划 + 合法但无匹配的筛选 → 真实白名单执行返回空结果。

    真实执行：ask_data_agent → rewrite_question → generate_field_profile
              → generate_with_retry → validate_response（通过）
              → _check_year_out_of_range_for_plan → _check_year_filter_completeness
              → execute_plan → _aggregate（筛选后 df 为空，返回 None）
    Mock：get_llm（返回改写文本 + 合法计划 JSON）
    不 Mock：execute_plan
    验证：空结果被正确识别为 success + 提示信息，而非内部异常
    """
    empty_filter_plan = _plan_json("aggregate", {
        "agg": "sum", "column": "指标值",
        "filters": [{"field": "业务类别", "operator": "eq", "value": "类别X"}],
    })
    response = _run_agent_e2e(
        "查询类别X的指标值总和", "查询类别X的指标值总和",
        empty_filter_plan, df_e2e, monkeypatch
    )

    assert response["status"] == "success"
    assert isinstance(response["data"], str)
    assert "未查询到匹配数据" in response["data"]
    assert response["figure"] is None
    assert response["error_detail"] is None

def test_e2e_multi_date_precise_check(df_multi_date, monkeypatch):
    """多日期字段精筛：粗筛通过（并集 2022-2024 含 2024），精筛按记录日期拦截（该字段 max 2023）。

    真实执行：ask_data_agent → 日期转换（记录日期+发货日期）→ rewrite_question
              → _check_year_out_of_range（粗筛，并集 2022-2024，放行）
              → generate_field_profile → generate_with_retry → validate_response（通过）
              → _check_year_out_of_range_for_plan（精筛，记录日期 max 2023 < 2024，拦截）
    Mock：get_llm（返回改写文本 + 合法计划 JSON）
    验证：execute_plan 未被调用；拦截消息来自精筛（含"记录日期"）而非粗筛（含"当前数据集"）
    """
    plan_json = _plan_json("aggregate", {
        "agg": "sum", "column": "指标值",
        "filters": [{"field": "记录日期", "operator": "between",
                      "value": ["2024-01-01", "2024-12-31"]}],
    })

    mock_execute = MagicMock()
    monkeypatch.setattr("src.agent.execute_plan", mock_execute)

    response = _run_agent_e2e(
        "查询2024年指标值总和", "查询2024年指标值总和",
        plan_json, df_multi_date, monkeypatch
    )

    assert response["status"] == "ask"
    assert response["data"] is None
    assert response["figure"] is None
    assert response["error_detail"] is None
    assert "记录日期" in response["message"]
    assert "2024" in response["message"]
    assert "2023" in response["message"]
    mock_execute.assert_not_called()
# ============================================================================
# 无日期字段数据集 + 排序端到端测试
# ============================================================================

def test_e2e_no_date_dataset_groupby_sort(df_no_date, monkeypatch):
    """无日期字段数据集 + groupby_agg 排序端到端：验证无日期列时整条链路正常完成。

    真实执行：ask_data_agent → 日期转换（无日期列，全部跳过）→ rewrite_question
              → _check_year_out_of_range（无年份，返回 None）→ generate_field_profile
              → generate_with_retry → validate_response（L4 校验 部门/工时/sort.by 通过）
              → _check_year_out_of_range_for_plan（无年份，返回 None）
              → _check_year_filter_completeness（无年份，返回 None）
              → execute_plan → _groupby_agg（分组求和 + 降序排序）
    Mock：get_llm（返回改写文本 + 合法计划 JSON）
    不 Mock：execute_plan、validate_response、generate_field_profile
    验证：无日期字段仍能完成完整分析流程；排序结果正确
    """
    plan_json = _plan_json(
        "groupby_agg",
        {"group_by": ["部门"], "agg": "sum", "column": "工时",
         "sort": {"by": "工时", "order": "desc"}},
        "table", "dataframe",
    )
    response = _run_agent_e2e(
        "按部门统计总工时，从高到低排列", "按部门统计总工时，从高到低排列",
        plan_json, df_no_date, monkeypatch
    )

    assert response["status"] == "success"
    result = response["data"]
    assert isinstance(result, pd.DataFrame)
    assert result.shape == (3, 2)
    assert list(result.columns) == ["部门", "工时"]

    assert result.iloc[0]["部门"] == "研发"
    assert result.iloc[0]["工时"] == pytest.approx(24.0)
    assert result.iloc[1]["部门"] == "市场"
    assert result.iloc[1]["工时"] == pytest.approx(10.0)
    assert result.iloc[2]["部门"] == "财务"
    assert result.iloc[2]["工时"] == pytest.approx(5.0)

    assert isinstance(response["figure"], plt.Figure)
    assert response["error_detail"] is None