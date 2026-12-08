import pytest
import pandas as pd
import numpy as np

from src.validators import (
    validate_response,
    ValidatedPlan,
    AskResult,
    ValidationError,
)
from src.whitelist import execute_plan, ResultLimitError


@pytest.fixture(scope="session")
def df():
    return pd.read_csv("data/superstore_clean.csv", encoding="utf-8-sig")


def test_L1_invalid_syntax(df):
    result = validate_response('{"type":', df)
    assert isinstance(result, ValidationError)
    assert result.layer == "L1"


def test_L1_empty_string(df):
    result = validate_response("", df)
    assert isinstance(result, ValidationError)
    assert result.layer == "L1"


def test_L2_missing_type(df):
    result = validate_response('{"operation":"aggregate"}', df)
    assert isinstance(result, ValidationError)
    assert result.layer == "L2"


def test_L2_ask_with_operation(df):
    result = validate_response(
        '{"type":"ask","message":"?","operation":"aggregate"}', df
    )
    assert isinstance(result, ValidationError)
    assert result.layer == "L2"


def test_L2_plan_missing_operation(df):
    result = validate_response('{"type":"plan","params":{},"output":{}}', df)
    assert isinstance(result, ValidationError)
    assert result.layer == "L2"


def test_L2_invalid_operation(df):
    result = validate_response(
        '{"type":"plan","operation":"hack","params":{},"output":{"type":"number","format":"json"}}',
        df,
    )
    assert isinstance(result, ValidationError)
    assert result.layer == "L2"


def test_L2_extra_field_in_params(df):
    result = validate_response(
        '{"type":"plan","operation":"aggregate","params":{"agg":"sum","column":"Sales","hack":1},"output":{"type":"number","format":"json"}}',
        df,
    )
    assert isinstance(result, ValidationError)
    assert result.layer == "L2"


def test_L2_extra_field_in_output(df):
    result = validate_response(
        '{"type":"plan","operation":"aggregate","params":{"agg":"sum","column":"Sales"},"output":{"type":"number","format":"json","hack":1}}',
        df,
    )
    assert isinstance(result, ValidationError)
    assert result.layer == "L2"


def test_L3_output_mismatch(df):
    result = validate_response(
        '{"type":"plan","operation":"aggregate","params":{"agg":"sum","column":"Sales"},"output":{"type":"table","format":"dataframe"}}',
        df,
    )
    assert isinstance(result, ValidationError)
    assert result.layer == "L3"


def test_L4_col_not_exist(df):
    result = validate_response(
        '{"type":"plan","operation":"aggregate","params":{"agg":"sum","column":"hacked"},"output":{"type":"number","format":"json"}}',
        df,
    )
    assert isinstance(result, ValidationError)
    assert result.layer == "L4"


def test_L4_text_col_sum(df):
    result = validate_response(
        '{"type":"plan","operation":"aggregate","params":{"agg":"sum","column":"Region"},"output":{"type":"number","format":"json"}}',
        df,
    )
    assert isinstance(result, ValidationError)
    assert result.layer == "L4"


def test_L4_groupby_col_not_exist(df):
    result = validate_response(
        '{"type":"plan","operation":"groupby_agg","params":{"group_by":["hacked"],"agg":"sum","column":"Sales"},"output":{"type":"table","format":"dataframe"}}',
        df,
    )
    assert isinstance(result, ValidationError)
    assert result.layer == "L4"


def test_valid_ask(df):
    result = validate_response(
        '{"type":"ask","message":"请问您想分析哪个字段？"}', df
    )
    assert isinstance(result, AskResult)
    assert result.message == "请问您想分析哪个字段？"


def test_valid_aggregate_sum(df):
    result = validate_response(
        '{"type":"plan","operation":"aggregate","params":{"agg":"sum","column":"Sales"},"output":{"type":"number","format":"json"}}',
        df,
    )
    assert isinstance(result, ValidatedPlan)
    assert result.operation == "aggregate"
    assert result.output_type == "number"


def test_valid_aggregate_count(df):
    result = validate_response(
        '{"type":"plan","operation":"aggregate","params":{"agg":"count","column":"Region"},"output":{"type":"number","format":"json"}}',
        df,
    )
    assert isinstance(result, ValidatedPlan)
    assert result.operation == "aggregate"


def test_valid_groupby_agg(df):
    result = validate_response(
        '{"type":"plan","operation":"groupby_agg","params":{"group_by":["Region"],"agg":"sum","column":"Sales"},"output":{"type":"table","format":"dataframe"}}',
        df,
    )
    assert isinstance(result, ValidatedPlan)
    assert result.operation == "groupby_agg"
    assert result.output_type == "table"


def test_valid_groupby_multi(df):
    result = validate_response(
        '{"type":"plan","operation":"groupby_agg","params":{"group_by":["Region","Category"],"agg":"mean","column":"Profit"},"output":{"type":"table","format":"dataframe"}}',
        df,
    )
    assert isinstance(result, ValidatedPlan)
    assert result.operation == "groupby_agg"


def test_exec_aggregate_returns_number(df):
    response = (
        '{"type":"plan","operation":"aggregate","params":{"agg":"sum","column":"Sales"},'
        '"output":{"type":"number","format":"json"}}'
    )
    plan = validate_response(response, df)
    assert isinstance(plan, ValidatedPlan)
    exec_result = execute_plan(plan, df)
    assert exec_result["output_type"] == "number"
    assert isinstance(exec_result["data"], (int, float, np.number))


def test_exec_groupby_returns_df(df):
    response = (
        '{"type":"plan","operation":"groupby_agg","params":{"group_by":["Region"],"agg":"sum","column":"Sales"},'
        '"output":{"type":"table","format":"dataframe"}}'
    )
    plan = validate_response(response, df)
    assert isinstance(plan, ValidatedPlan)
    exec_result = execute_plan(plan, df)
    assert exec_result["output_type"] == "table"
    assert isinstance(exec_result["data"], pd.DataFrame)
    expected_rows = df.groupby(["Region"], dropna=False).ngroups
    assert len(exec_result["data"]) == expected_rows


def test_exec_groupby_row_count(df):
    response = (
        '{"type":"plan","operation":"groupby_agg","params":{"group_by":["Region","Category"],"agg":"mean","column":"Profit"},'
        '"output":{"type":"table","format":"dataframe"}}'
    )
    plan = validate_response(response, df)
    assert isinstance(plan, ValidatedPlan)
    exec_result = execute_plan(plan, df)
    assert isinstance(exec_result["data"], pd.DataFrame)
    expected_rows = df.groupby(["Region", "Category"], dropna=False).ngroups
    assert len(exec_result["data"]) == expected_rows

def test_L4_bool_col_sum(df):
    df_bool = df.copy()
    df_bool["is_profit"] = df_bool["Profit"] > 0
    result = validate_response(
        '{"type":"plan","operation":"aggregate","params":{"agg":"sum","column":"is_profit"},"output":{"type":"number","format":"json"}}',
        df_bool,
    )
    assert isinstance(result, ValidationError)
    assert result.layer == "L4"


def test_exec_forged_validated_plan_rejected(df):
    forged = ValidatedPlan(
        plan_id="fake",
        operation="aggregate",
        params={"agg": "sum", "column": "Region"},
        output_type="number",
        output_format="json",
    )
    with pytest.raises(ValueError, match="计划内容校验失败"):
        execute_plan(forged, df)


def test_exec_modified_params_rejected(df):
    response = (
        '{"type":"plan","operation":"aggregate","params":{"agg":"sum","column":"Sales"},'
        '"output":{"type":"number","format":"json"}}'
    )
    plan = validate_response(response, df)
    assert isinstance(plan, ValidatedPlan)
    plan.params["column"] = "Region"
    with pytest.raises(ValueError, match="计划内容校验失败"):
        execute_plan(plan, df)


def test_exec_input_too_large(df):
    big_df = pd.concat([df] * 3, ignore_index=True)
    assert len(big_df) > 100_000
    response = (
        '{"type":"plan","operation":"aggregate","params":{"agg":"sum","column":"Sales"},'
        '"output":{"type":"number","format":"json"}}'
    )
    plan = validate_response(response, big_df)
    assert isinstance(plan, ValidatedPlan)
    with pytest.raises(ResultLimitError, match="输入数据"):
        execute_plan(plan, big_df)


def test_exec_too_many_groups(df):
    df_many = df.copy()
    df_many["high_card"] = range(len(df_many))
    response = (
        '{"type":"plan","operation":"groupby_agg","params":{"group_by":["high_card"],"agg":"sum","column":"Sales"},'
        '"output":{"type":"table","format":"dataframe"}}'
    )
    plan = validate_response(response, df_many)
    assert isinstance(plan, ValidatedPlan)
    with pytest.raises(ResultLimitError, match="分组组合数"):
        execute_plan(plan, df_many)


def test_exec_result_too_many_rows(df, monkeypatch):
    import src.whitelist as wl

    monkeypatch.setattr(wl, "MAX_GROUPBY_GROUPS", 100_000)
    df_many = df.copy()
    df_many["high_card"] = range(len(df_many))
    response = (
        '{"type":"plan","operation":"groupby_agg","params":{"group_by":["high_card"],"agg":"sum","column":"Sales"},'
        '"output":{"type":"table","format":"dataframe"}}'
    )
    plan = validate_response(response, df_many)
    assert isinstance(plan, ValidatedPlan)
    with pytest.raises(ResultLimitError, match="操作结果"):
        execute_plan(plan, df_many)


def test_exec_rejects_bare_dict(df):
    with pytest.raises(TypeError, match="ValidatedPlan"):
        execute_plan({"operation": "aggregate", "params": {}}, df)


def test_L3_groupby_duplicate_columns(df):
    result = validate_response(
        '{"type":"plan","operation":"groupby_agg","params":{"group_by":["Region","Region"],"agg":"sum","column":"Sales"},"output":{"type":"table","format":"dataframe"}}',
        df,
    )
    assert isinstance(result, ValidationError)
    assert result.layer == "L3"

# ============================================================================
# groupby_agg sort 参数校验
# ============================================================================

def test_sort_valid_by_group_column(df):
    """sort.by 为分组字段，校验通过。"""
    result = validate_response(
        '{"type":"plan","operation":"groupby_agg","params":{"group_by":["Region"],"agg":"sum","column":"Sales","sort":{"by":"Region","order":"asc"}},"output":{"type":"table","format":"dataframe"}}',
        df,
    )
    assert isinstance(result, ValidatedPlan)


def test_sort_valid_by_agg_column(df):
    """sort.by 为聚合结果字段，校验通过。"""
    result = validate_response(
        '{"type":"plan","operation":"groupby_agg","params":{"group_by":["Region"],"agg":"sum","column":"Sales","sort":{"by":"Sales","order":"desc"}},"output":{"type":"table","format":"dataframe"}}',
        df,
    )
    assert isinstance(result, ValidatedPlan)


def test_sort_invalid_by_l4(df):
    """sort.by 不是分组字段也不是聚合列 → L4 拒绝。"""
    result = validate_response(
        '{"type":"plan","operation":"groupby_agg","params":{"group_by":["Region"],"agg":"sum","column":"Sales","sort":{"by":"Profit","order":"asc"}},"output":{"type":"table","format":"dataframe"}}',
        df,
    )
    assert isinstance(result, ValidationError)
    assert result.layer == "L4"


def test_sort_invalid_order_l2(df):
    """sort.order 非 asc/desc → L2 拒绝。"""
    result = validate_response(
        '{"type":"plan","operation":"groupby_agg","params":{"group_by":["Region"],"agg":"sum","column":"Sales","sort":{"by":"Region","order":"descending"}},"output":{"type":"table","format":"dataframe"}}',
        df,
    )
    assert isinstance(result, ValidationError)
    assert result.layer == "L2"


def test_sort_missing_by_l2(df):
    """sort 缺少 by → L2 拒绝。"""
    result = validate_response(
        '{"type":"plan","operation":"groupby_agg","params":{"group_by":["Region"],"agg":"sum","column":"Sales","sort":{"order":"asc"}},"output":{"type":"table","format":"dataframe"}}',
        df,
    )
    assert isinstance(result, ValidationError)
    assert result.layer == "L2"


def test_sort_missing_order_l2(df):
    """sort 缺少 order → L2 拒绝。"""
    result = validate_response(
        '{"type":"plan","operation":"groupby_agg","params":{"group_by":["Region"],"agg":"sum","column":"Sales","sort":{"by":"Region"}},"output":{"type":"table","format":"dataframe"}}',
        df,
    )
    assert isinstance(result, ValidationError)
    assert result.layer == "L2"


def test_sort_extra_field_l2(df):
    """sort 内包含额外字段 → L2 拒绝。"""
    result = validate_response(
        '{"type":"plan","operation":"groupby_agg","params":{"group_by":["Region"],"agg":"sum","column":"Sales","sort":{"by":"Region","order":"asc","extra":1}},"output":{"type":"table","format":"dataframe"}}',
        df,
    )
    assert isinstance(result, ValidationError)
    assert result.layer == "L2"


def test_sort_not_in_nunique_schema(df):
    """groupby_nunique_topn 的 schema 不包含 sort → L2 拒绝。"""
    result = validate_response(
        '{"type":"plan","operation":"groupby_nunique_topn","params":{"group_by":["Region"],"count_column":"Order ID","top_n":5,"sort":{"by":"Region","order":"asc"}},"output":{"type":"table","format":"dataframe"}}',
        df,
    )
    assert isinstance(result, ValidationError)
    assert result.layer == "L2"