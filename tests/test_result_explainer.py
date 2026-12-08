"""result_explainer 模块测试（T01-T55，P0 范围）。

测试预期值全部独立计算，不调用待测函数生成。
"""

import json
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from src.result_explainer import (
    extract_key_findings,
    generate_explanation,
    validate_and_assemble,
    _to_number,
    _format_value,
    _generate_recommendation_content,
    DIRECTION_HINTS,
)


# ============================================================
# T01-T07: _to_number 精度与类型转换
# ============================================================


def test_t01_to_number_numpy_int64_to_python_int():
    val = np.int64(42)
    result = _to_number(val)
    assert result == 42
    assert isinstance(result, int)
    assert not isinstance(result, np.integer)


def test_t02_to_number_numpy_float64_to_python_float():
    val = np.float64(3.14)
    result = _to_number(val)
    assert result == pytest.approx(3.14)
    assert isinstance(result, float)
    assert not isinstance(result, np.floating)


def test_t03_to_number_none_returns_none():
    assert _to_number(None) is None


def test_t04_to_number_bool_returns_none():
    assert _to_number(True) is None
    assert _to_number(False) is None
    assert _to_number(np.bool_(True)) is None


def test_t05_to_number_inf_returns_none():
    assert _to_number(np.inf) is None
    assert _to_number(float("inf")) is None


def test_t06_to_number_nan_returns_none():
    assert _to_number(np.nan) is None
    assert _to_number(float("nan")) is None


def test_t07_to_number_large_int_preserves_precision():
    big = 9007199254740993
    val = np.int64(big)
    result = _to_number(val)
    assert result == big
    assert isinstance(result, int)
    assert str(result) == "9007199254740993"


# ============================================================
# T08-T10: _format_value 格式化
# ============================================================


def test_t08_format_value_int_uses_str_not_2f():
    assert _format_value(42) == "42"
    assert _format_value(9007199254740993) == "9007199254740993"


def test_t09_format_value_float_uses_2f():
    assert _format_value(3.14159) == "3.14"
    assert _format_value(-0.5) == "-0.50"


def test_t10_format_value_none_returns_unknown():
    assert _format_value(None) == "未知"


# ============================================================
# T11-T15: extract_key_findings — aggregate
# ============================================================


def test_t11_extract_aggregate_int():
    params = {"column": "Sales", "agg": "sum"}
    result = extract_key_findings("aggregate", params, 1000)
    assert result["extraction_succeeded"] is True
    assert len(result["findings"]) == 1
    f = result["findings"][0]
    assert f["finding_id"] == "f1"
    assert f["type"] == "single_value"
    assert f["metric"] == "Sales"
    assert f["value"] == 1000
    assert isinstance(f["value"], int)
    assert f["description"] == "Sales 的 sum 为 1000"


def test_t12_extract_aggregate_float():
    params = {"column": "Profit", "agg": "mean"}
    result = extract_key_findings("aggregate", params, 123.456)
    assert result["extraction_succeeded"] is True
    f = result["findings"][0]
    assert f["value"] == pytest.approx(123.456)
    assert isinstance(f["value"], float)
    assert f["description"] == "Profit 的 mean 为 123.46"


def test_t13_extract_aggregate_none():
    params = {"column": "Sales", "agg": "sum"}
    result = extract_key_findings("aggregate", params, None)
    assert result["extraction_succeeded"] is False
    assert len(result["findings"]) == 0


def test_t14_extract_aggregate_numpy_int64_precision():
    big = np.int64(9007199254740993)
    params = {"column": "Sales", "agg": "sum"}
    result = extract_key_findings("aggregate", params, big)
    assert result["extraction_succeeded"] is True
    f = result["findings"][0]
    assert f["value"] == 9007199254740993
    assert isinstance(f["value"], int)
    assert "9007199254740993" in f["description"]
    assert ".00" not in f["description"]


def test_t15_extract_aggregate_string_result():
    params = {"column": "Sales", "agg": "sum"}
    result = extract_key_findings("aggregate", params, "not a number")
    assert result["extraction_succeeded"] is False


# ============================================================
# T16-T21: extract_key_findings — groupby_agg
# ============================================================


def test_t16_extract_groupby_agg_basic():
    df = pd.DataFrame({
        "Region": ["East", "West", "Central"],
        "Sales": [300, 100, 200],
    })
    params = {"column": "Sales", "agg": "mean", "group_by": ["Region"]}
    result = extract_key_findings("groupby_agg", params, df)
    assert result["extraction_succeeded"] is True
    types = [f["type"] for f in result["findings"]]
    assert "top_group" in types
    assert "bottom_group" in types
    assert "group_count" in types
    top = next(f for f in result["findings"] if f["type"] == "top_group")
    assert top["value"] == 300
    assert "East" in top["source"]
    bottom = next(f for f in result["findings"] if f["type"] == "bottom_group")
    assert bottom["value"] == 100
    gc = next(f for f in result["findings"] if f["type"] == "group_count")
    assert gc["value"] == 3


def test_t17_extract_groupby_agg_sum_has_total():
    df = pd.DataFrame({
        "Region": ["East", "West"],
        "Sales": [300, 200],
    })
    params = {"column": "Sales", "agg": "sum", "group_by": ["Region"]}
    result = extract_key_findings("groupby_agg", params, df)
    totals = [f for f in result["findings"] if f["type"] == "total"]
    assert len(totals) == 1
    assert totals[0]["value"] == 500
    assert "过滤" not in totals[0]["description"]


def test_t18_extract_groupby_agg_sum_with_filters_suffix():
    df = pd.DataFrame({
        "Region": ["East", "West"],
        "Sales": [300, 200],
    })
    params = {"column": "Sales", "agg": "sum", "group_by": ["Region"],
              "filters": [{"column": "Region", "op": "eq", "value": "East"}]}
    result = extract_key_findings("groupby_agg", params, df)
    totals = [f for f in result["findings"] if f["type"] == "total"]
    assert len(totals) == 1
    assert "过滤" in totals[0]["description"]


def test_t19_extract_groupby_agg_empty_df():
    df = pd.DataFrame({"Region": [], "Sales": []})
    params = {"column": "Sales", "agg": "sum", "group_by": ["Region"]}
    result = extract_key_findings("groupby_agg", params, df)
    assert result["extraction_succeeded"] is False


def test_t20_extract_groupby_agg_missing_column():
    df = pd.DataFrame({"Region": ["East"], "Profit": [100]})
    params = {"column": "Sales", "agg": "sum", "group_by": ["Region"]}
    result = extract_key_findings("groupby_agg", params, df)
    assert result["extraction_succeeded"] is False


def test_t21_extract_groupby_agg_max_five_findings():
    regions = [f"R{i}" for i in range(10)]
    sales = list(range(10, 0, -1))
    df = pd.DataFrame({"Region": regions, "Sales": sales})
    params = {"column": "Sales", "agg": "sum", "group_by": ["Region"]}
    result = extract_key_findings("groupby_agg", params, df)
    assert len(result["findings"]) <= 5


# ============================================================
# T22-T27: extract_key_findings — period_comparison
# ============================================================


def _make_period_df():
    return pd.DataFrame({
        "period": ["2024-01", "2024-02", "2024-03"],
        "change_rate": [10.0, -5.0, 20.0],
        "base_status": ["normal", "normal", "normal"],
    })


def test_t22_extract_period_comparison_increase_decrease():
    df = _make_period_df()
    params = {"column": "Sales", "comparison_type": "环比"}
    result = extract_key_findings("period_comparison", params, df)
    assert result["extraction_succeeded"] is True
    types = [f["type"] for f in result["findings"]]
    assert "max_increase" in types
    assert "max_decrease" in types
    assert "average_change_rate" in types
    inc = next(f for f in result["findings"] if f["type"] == "max_increase")
    assert inc["value"] == pytest.approx(20.0)
    assert inc["period"] == "2024-03"
    assert inc["direction"] == "up"
    dec = next(f for f in result["findings"] if f["type"] == "max_decrease")
    assert dec["value"] == pytest.approx(-5.0)
    assert dec["period"] == "2024-02"
    assert dec["direction"] == "down"


def test_t23_extract_period_comparison_abnormal_base():
    df = pd.DataFrame({
        "period": ["2024-01", "2024-02", "2024-03"],
        "change_rate": [10.0, None, 20.0],
        "base_status": ["normal", "zero", "normal"],
    })
    params = {"column": "Sales", "comparison_type": "环比"}
    result = extract_key_findings("period_comparison", params, df)
    abnormal = [f for f in result["findings"] if f["type"] == "abnormal_base_count"]
    assert len(abnormal) == 1
    assert abnormal[0]["value"] == 1


def test_t24_extract_period_comparison_only_increase():
    df = pd.DataFrame({
        "period": ["2024-01", "2024-02"],
        "change_rate": [5.0, 10.0],
        "base_status": ["normal", "normal"],
    })
    params = {"column": "Sales", "comparison_type": "环比"}
    result = extract_key_findings("period_comparison", params, df)
    types = [f["type"] for f in result["findings"]]
    assert "max_increase" in types
    assert "max_decrease" not in types


def test_t25_extract_period_comparison_empty_df():
    df = pd.DataFrame({"period": [], "change_rate": [], "base_status": []})
    params = {"column": "Sales", "comparison_type": "环比"}
    result = extract_key_findings("period_comparison", params, df)
    assert result["extraction_succeeded"] is False


def test_t26_extract_period_comparison_missing_columns():
    df = pd.DataFrame({"period": ["2024-01"], "change_rate": [10.0]})
    params = {"column": "Sales", "comparison_type": "环比"}
    result = extract_key_findings("period_comparison", params, df)
    assert result["extraction_succeeded"] is False


def test_t27_extract_period_comparison_average_rate():
    df = _make_period_df()
    params = {"column": "Sales", "comparison_type": "环比"}
    result = extract_key_findings("period_comparison", params, df)
    avg = next(f for f in result["findings"] if f["type"] == "average_change_rate")
    expected_avg = (10.0 + (-5.0) + 20.0) / 3
    assert avg["value"] == pytest.approx(expected_avg)


# ============================================================
# T28-T34: extract_key_findings — anomaly_detection
# ============================================================


def _make_anomaly_df():
    return pd.DataFrame({
        "period": ["2024-01", "2024-02", "2024-03", "2024-04"],
        "current_value": [100, 500, 50, 110],
        "change_rate": [0.0, 400.0, -50.0, 10.0],
        "is_anomaly": [False, True, True, False],
        "anomaly_type": ["", "spike", "drop", ""],
        "anomaly_severity": ["", "high", "medium", ""],
        "anomaly_score": [0.0, 5.0, 3.0, 0.0],
    })


def test_t28_extract_anomaly_detection_with_anomalies():
    df = _make_anomaly_df()
    params = {"column": "Sales"}
    result = extract_key_findings("anomaly_detection", params, df)
    assert result["extraction_succeeded"] is True
    types = [f["type"] for f in result["findings"]]
    assert "anomaly_count" in types
    ac = next(f for f in result["findings"] if f["type"] == "anomaly_count")
    assert ac["value"] == 2
    assert "spike_list" in types or "drop_list" in types


def test_t29_extract_anomaly_detection_no_anomalies():
    df = _make_anomaly_df()
    df["is_anomaly"] = [False, False, False, False]
    params = {"column": "Sales"}
    result = extract_key_findings("anomaly_detection", params, df)
    assert result["extraction_succeeded"] is True
    assert len(result["findings"]) == 1
    assert result["findings"][0]["type"] == "no_anomaly"
    assert result["findings"][0]["value"] == 0


def test_t30_extract_anomaly_detection_severity_sorting():
    df = pd.DataFrame({
        "period": ["2024-01", "2024-02", "2024-03"],
        "current_value": [100, 200, 50],
        "change_rate": [100.0, 200.0, -80.0],
        "is_anomaly": [True, True, True],
        "anomaly_type": ["spike", "spike", "drop"],
        "anomaly_severity": ["low", "high", "medium"],
        "anomaly_score": [1.0, 5.0, 3.0],
    })
    params = {"column": "Sales"}
    result = extract_key_findings("anomaly_detection", params, df)
    detail_findings = [f for f in result["findings"] if f["type"] in ("spike_list", "drop_list")]
    assert len(detail_findings) >= 2
    assert detail_findings[0]["period"] == "2024-02"


def test_t31_extract_anomaly_detection_empty_df():
    df = pd.DataFrame({"period": [], "is_anomaly": []})
    params = {"column": "Sales"}
    result = extract_key_findings("anomaly_detection", params, df)
    assert result["extraction_succeeded"] is False


def test_t32_extract_anomaly_detection_missing_is_anomaly():
    df = pd.DataFrame({"period": ["2024-01"], "change_rate": [10.0]})
    params = {"column": "Sales"}
    result = extract_key_findings("anomaly_detection", params, df)
    assert result["extraction_succeeded"] is False


def test_t33_extract_anomaly_detection_count_value():
    df = _make_anomaly_df()
    params = {"column": "Sales"}
    result = extract_key_findings("anomaly_detection", params, df)
    ac = next(f for f in result["findings"] if f["type"] == "anomaly_count")
    expected_count = int(df["is_anomaly"].sum())
    assert ac["value"] == expected_count
    assert isinstance(ac["value"], int)


def test_t34_extract_anomaly_detection_severity_summary():
    df = _make_anomaly_df()
    params = {"column": "Sales"}
    result = extract_key_findings("anomaly_detection", params, df)
    ss = [f for f in result["findings"] if f["type"] == "severity_summary"]
    assert len(ss) == 1
    assert "高风险" in ss[0]["description"]
    assert "中风险" in ss[0]["description"]


# ============================================================
# T35-T38: generate_explanation
# ============================================================


def _make_mock_llm(response_content):
    llm = MagicMock()
    llm.invoke.return_value = MagicMock(content=response_content)
    return llm


def test_t35_generate_explanation_valid_response():
    key_findings = {
        "metric_name": "Sales",
        "findings": [{"finding_id": "f1", "type": "single_value", "description": "Sales 的 sum 为 1000"}],
        "extraction_succeeded": True,
    }
    llm_output = '{"key_findings_ref": ["f1"], "recommendations": []}'
    llm = _make_mock_llm(llm_output)
    result = generate_explanation("总销售额", "aggregate", {"agg": "sum", "column": "Sales"},
                                  key_findings, ["Sales", "Region"], llm)
    assert result is not None
    assert result["key_findings_ref"] == ["f1"]


def test_t36_generate_explanation_llm_exception():
    llm = MagicMock()
    llm.invoke.side_effect = RuntimeError("LLM unavailable")
    key_findings = {"metric_name": "Sales", "findings": [], "extraction_succeeded": True}
    result = generate_explanation("q", "aggregate", {}, key_findings, [], llm)
    assert result is None


def test_t37_generate_explanation_invalid_json():
    llm = _make_mock_llm("this is not json")
    key_findings = {"metric_name": "Sales", "findings": [], "extraction_succeeded": True}
    result = generate_explanation("q", "aggregate", {}, key_findings, [], llm)
    assert result is None


def test_t38_generate_explanation_json_wrapped_in_codeblock():
    key_findings = {
        "metric_name": "Sales",
        "findings": [{"finding_id": "f1", "type": "single_value", "description": "test"}],
        "extraction_succeeded": True,
    }
    wrapped = '```json\n{"key_findings_ref": ["f1"], "recommendations": []}\n```'
    llm = _make_mock_llm(wrapped)
    result = generate_explanation("q", "aggregate", {}, key_findings, ["Sales"], llm)
    assert result is not None
    assert result["key_findings_ref"] == ["f1"]


# ============================================================
# T39-T50: validate_and_assemble
# ============================================================


def _make_simple_key_findings():
    return {
        "metric_name": "Sales",
        "findings": [
            {"finding_id": "f1", "type": "single_value", "metric": "Sales",
             "period": None, "value": 1000, "unit": "Sales", "direction": None,
             "source": "aggregate:result", "description": "Sales 的 sum 为 1000"},
        ],
        "extraction_succeeded": True,
    }


def test_t39_validate_and_assemble_valid():
    kf = _make_simple_key_findings()
    llm_output = {"key_findings_ref": ["f1"], "recommendations": []}
    result = validate_and_assemble(llm_output, kf, ["Sales", "Region"])
    assert result is not None
    assert "conclusion" in result
    assert "key_findings_ref" in result
    assert "data_interpretation" in result
    assert "recommendations" in result
    assert "limitations" in result
    assert len(result["key_findings_ref"]) == 1
    ref = result["key_findings_ref"][0]
    assert ref["finding_id"] == "f1"
    assert ref["metric"] == "Sales"
    assert ref["value"] == 1000


def test_t40_validate_and_assemble_empty_refs():
    kf = _make_simple_key_findings()
    llm_output = {"key_findings_ref": [], "recommendations": []}
    result = validate_and_assemble(llm_output, kf, ["Sales"])
    assert result is None


def test_t41_validate_and_assemble_duplicate_refs():
    kf = _make_simple_key_findings()
    llm_output = {"key_findings_ref": ["f1", "f1"], "recommendations": []}
    result = validate_and_assemble(llm_output, kf, ["Sales"])
    assert result is None


def test_t42_validate_and_assemble_invalid_finding_id():
    kf = _make_simple_key_findings()
    llm_output = {"key_findings_ref": ["f99"], "recommendations": []}
    result = validate_and_assemble(llm_output, kf, ["Sales"])
    assert result is None


def test_t43_validate_and_assemble_too_many_recommendations():
    kf = {
        "metric_name": "Sales",
        "findings": [
            {"finding_id": "f1", "type": "top_group", "metric": "Sales",
             "period": None, "value": 300, "unit": "Sales", "direction": None,
             "source": "groupby_agg:group=East", "description": "East 最高"},
        ],
        "extraction_succeeded": True,
    }
    recs = []
    for i in range(5):
        recs.append({
            "type": "data_supported",
            "basis": ["f1"],
            "direction_hint": "view_details",
            "referenced_columns": [],
        })
    llm_output = {"key_findings_ref": ["f1"], "recommendations": recs}
    result = validate_and_assemble(llm_output, kf, ["Sales", "Region"])
    assert result is not None
    assert len(result["recommendations"]) == 3


def test_t44_validate_and_assemble_invalid_rec_type():
    kf = _make_simple_key_findings()
    llm_output = {
        "key_findings_ref": ["f1"],
        "recommendations": [{"type": "invalid_type", "basis": ["f1"], "direction_hint": "x", "referenced_columns": []}],
    }
    result = validate_and_assemble(llm_output, kf, ["Sales"])
    assert result is None


def test_t45_validate_and_assemble_basis_not_in_refs():
    kf = {
        "metric_name": "Sales",
        "findings": [
            {"finding_id": "f1", "type": "single_value", "metric": "Sales",
             "period": None, "value": 100, "unit": "Sales", "direction": None,
             "source": "agg", "description": "d1"},
            {"finding_id": "f2", "type": "single_value", "metric": "Sales",
             "period": None, "value": 200, "unit": "Sales", "direction": None,
             "source": "agg", "description": "d2"},
        ],
        "extraction_succeeded": True,
    }
    llm_output = {
        "key_findings_ref": ["f1"],
        "recommendations": [{"type": "data_supported", "basis": ["f2"], "direction_hint": "view_details", "referenced_columns": []}],
    }
    result = validate_and_assemble(llm_output, kf, ["Sales"])
    assert result is None


def test_t46_validate_and_assemble_direction_hint_mismatch():
    kf = _make_simple_key_findings()
    llm_output = {
        "key_findings_ref": ["f1"],
        "recommendations": [{"type": "data_supported", "basis": ["f1"], "direction_hint": "check_sample_size", "referenced_columns": []}],
    }
    result = validate_and_assemble(llm_output, kf, ["Sales"])
    assert result is None


def test_t47_validate_and_assemble_ref_column_not_available():
    kf = {
        "metric_name": "Sales",
        "findings": [
            {"finding_id": "f1", "type": "top_group", "metric": "Sales",
             "period": None, "value": 300, "unit": "Sales", "direction": None,
             "source": "g", "description": "d"},
        ],
        "extraction_succeeded": True,
    }
    llm_output = {
        "key_findings_ref": ["f1"],
        "recommendations": [{"type": "data_supported", "basis": ["f1"], "direction_hint": "split_data", "referenced_columns": ["NonExistent"]}],
    }
    result = validate_and_assemble(llm_output, kf, ["Sales", "Region"])
    assert result is None


def test_t48_validate_and_assemble_split_data_without_columns():
    kf = {
        "metric_name": "Sales",
        "findings": [
            {"finding_id": "f1", "type": "top_group", "metric": "Sales",
             "period": None, "value": 300, "unit": "Sales", "direction": None,
             "source": "g", "description": "d"},
        ],
        "extraction_succeeded": True,
    }
    llm_output = {
        "key_findings_ref": ["f1"],
        "recommendations": [{"type": "data_supported", "basis": ["f1"], "direction_hint": "split_data", "referenced_columns": []}],
    }
    result = validate_and_assemble(llm_output, kf, ["Sales", "Region"])
    assert result is None


def test_t49_validate_and_assemble_data_supported_wrong_basis_type():
    kf = {
        "metric_name": "Sales",
        "findings": [
            {"finding_id": "f1", "type": "anomaly_count", "metric": "Sales",
             "period": None, "value": 3, "unit": None, "direction": None,
             "source": "anomaly", "description": "3 个异常"},
        ],
        "extraction_succeeded": True,
    }
    llm_output = {
        "key_findings_ref": ["f1"],
        "recommendations": [{"type": "data_supported", "basis": ["f1"], "direction_hint": "view_details", "referenced_columns": []}],
    }
    result = validate_and_assemble(llm_output, kf, ["Sales"])
    assert result is None


def test_t50_validate_and_assemble_verify_hypothesis_wrong_basis_type():
    kf = {
        "metric_name": "Sales",
        "findings": [
            {"finding_id": "f1", "type": "single_value", "metric": "Sales",
             "period": None, "value": 1000, "unit": "Sales", "direction": None,
             "source": "agg", "description": "d"},
        ],
        "extraction_succeeded": True,
    }
    llm_output = {
        "key_findings_ref": ["f1"],
        "recommendations": [{"type": "hypothesis_to_verify", "basis": ["f1"], "direction_hint": "verify_hypothesis", "referenced_columns": []}],
    }
    result = validate_and_assemble(llm_output, kf, ["Sales"])
    assert result is None


# ============================================================
# T51-T55: _generate_recommendation_content + 端到端
# ============================================================


def test_t51_rec_content_data_supported_view_details():
    fm = {"f1": {"description": "Sales 的 sum 为 1000", "type": "single_value"}}
    content = _generate_recommendation_content("data_supported", "view_details", ["f1"], fm, [])
    assert "Sales 的 sum 为 1000" in content
    assert "查看相关明细记录" in content


def test_t52_rec_content_data_supported_split_data():
    fm = {"f1": {"description": "East 最高", "type": "top_group"}}
    content = _generate_recommendation_content("data_supported", "split_data", ["f1"], fm, ["Region"])
    assert "East 最高" in content
    assert "Region" in content
    assert "拆分" in content


def test_t53_rec_content_verify_hypothesis_spike():
    fm = {"f1": {"description": "2024-03 突增 400.00%", "type": "spike_list", "period": "2024-03"}}
    content = _generate_recommendation_content("hypothesis_to_verify", "verify_hypothesis", ["f1"], fm, [])
    assert "2024-03" in content
    assert "核查" in content
    assert "原始记录" in content


def test_t54_end_to_end_aggregate():
    params = {"column": "Sales", "agg": "sum"}
    kf = extract_key_findings("aggregate", params, 5000)
    assert kf["extraction_succeeded"]
    llm_output = {"key_findings_ref": ["f1"], "recommendations": []}
    explanation = validate_and_assemble(llm_output, kf, ["Sales", "Region"])
    assert explanation is not None
    assert "Sales" in explanation["conclusion"]
    assert len(explanation["key_findings_ref"]) == 1
    assert explanation["key_findings_ref"][0]["value"] == 5000
    assert isinstance(explanation["key_findings_ref"][0]["value"], int)


def test_t55_end_to_end_anomaly_detection():
    df = _make_anomaly_df()
    params = {"column": "Sales"}
    kf = extract_key_findings("anomaly_detection", params, df)
    assert kf["extraction_succeeded"]
    finding_ids = [f["finding_id"] for f in kf["findings"]]
    spike_or_drop_id = next(
        f["finding_id"] for f in kf["findings"] if f["type"] in ("spike_list", "drop_list")
    )
    llm_output = {
        "key_findings_ref": [finding_ids[0], spike_or_drop_id],
        "recommendations": [
            {"type": "hypothesis_to_verify", "basis": [spike_or_drop_id],
             "direction_hint": "verify_hypothesis", "referenced_columns": []},
        ],
    }
    explanation = validate_and_assemble(llm_output, kf, ["Sales", "Order Date"])
    assert explanation is not None
    assert len(explanation["key_findings_ref"]) == 2
    assert len(explanation["recommendations"]) == 1
    rec = explanation["recommendations"][0]
    assert rec["type"] == "hypothesis_to_verify"
    assert "核查" in rec["content"]

# ============================================================
# P0-1: basis 校验与内容生成一致性测试
# ============================================================


def _make_mixed_type_findings():
    """f1=anomaly_count（非 DATA_SUPPORTED_TYPES），f2=top_group（DATA_SUPPORTED_TYPES）。"""
    return {
        "metric_name": "Sales",
        "findings": [
            {"finding_id": "f1", "type": "anomaly_count", "metric": "Sales",
             "period": None, "value": 3, "unit": None, "direction": None,
             "source": "anomaly", "description": "共 3 个异常"},
            {"finding_id": "f2", "type": "top_group", "metric": "Sales",
             "period": None, "value": 500, "unit": "Sales", "direction": None,
             "source": "groupby_agg:group=East", "description": "East 最高，为 500"},
        ],
        "extraction_succeeded": True,
    }


def test_basis_valid_passes():
    """合法 basis 正常通过。"""
    kf = _make_mixed_type_findings()
    llm_output = {
        "key_findings_ref": ["f2"],
        "recommendations": [{"type": "data_supported", "basis": ["f2"], "direction_hint": "view_details", "referenced_columns": []}],
    }
    result = validate_and_assemble(llm_output, kf, ["Sales", "Region"])
    assert result is not None
    assert len(result["recommendations"]) == 1


def test_basis_invalid_rejected():
    """非法类型 basis 被拒绝：data_supported 引用 anomaly_count。"""
    kf = _make_mixed_type_findings()
    llm_output = {
        "key_findings_ref": ["f1"],
        "recommendations": [{"type": "data_supported", "basis": ["f1"], "direction_hint": "view_details", "referenced_columns": []}],
    }
    result = validate_and_assemble(llm_output, kf, ["Sales"])
    assert result is None


def test_basis_mixed_valid_first():
    """合法与非法 Finding 混合，合法项在前：basis=["f2", "f1"]。"""
    kf = _make_mixed_type_findings()
    llm_output = {
        "key_findings_ref": ["f1", "f2"],
        "recommendations": [{"type": "data_supported", "basis": ["f2", "f1"], "direction_hint": "view_details", "referenced_columns": []}],
    }
    result = validate_and_assemble(llm_output, kf, ["Sales", "Region"])
    assert result is not None
    rec = result["recommendations"][0]
    assert "East 最高" in rec["content"]
    assert "共 3 个异常" not in rec["content"]


def test_basis_mixed_invalid_first():
    """合法与非法 Finding 混合，非法项在前：basis=["f1", "f2"]。

    修复前：content 使用 basis[0]=f1（anomaly_count），引用了不符合条件的 Finding。
    修复后：content 使用 effective_basis[0]=f2（top_group），引用通过校验的 Finding。
    """
    kf = _make_mixed_type_findings()
    llm_output = {
        "key_findings_ref": ["f1", "f2"],
        "recommendations": [{"type": "data_supported", "basis": ["f1", "f2"], "direction_hint": "view_details", "referenced_columns": []}],
    }
    result = validate_and_assemble(llm_output, kf, ["Sales", "Region"])
    assert result is not None
    rec = result["recommendations"][0]
    assert "East 最高" in rec["content"]
    assert "共 3 个异常" not in rec["content"]


def test_basis_verify_hypothesis_mixed():
    """verify_hypothesis 混合异常类与非异常类 Finding。

    basis=["f2", "f1"]，f2=top_group（非 ANOMALY_TYPES_FOR_VERIFY），f1=anomaly_count（ANOMALY_TYPES_FOR_VERIFY）。
    修复前：content 使用 basis[0]=f2（top_group），verify_hypothesis 分支返回 None。
    修复后：content 使用 effective_basis[0]=f1（anomaly_count），生成正确内容。
    """
    kf = _make_mixed_type_findings()
    llm_output = {
        "key_findings_ref": ["f1", "f2"],
        "recommendations": [{"type": "hypothesis_to_verify", "basis": ["f2", "f1"], "direction_hint": "verify_hypothesis", "referenced_columns": []}],
    }
    result = validate_and_assemble(llm_output, kf, ["Sales", "Region"])
    assert result is not None
    rec = result["recommendations"][0]
    assert "共 3 个异常" in rec["content"]
    assert "查看异常记录明细" in rec["content"]


def test_basis_content_references_valid_finding():
    """最终建议内容确实引用通过校验的 Finding，而非 basis[0]。"""
    kf = {
        "metric_name": "Sales",
        "findings": [
            {"finding_id": "f1", "type": "no_anomaly", "metric": "Sales",
             "period": None, "value": 0, "unit": None, "direction": None,
             "source": "anomaly", "description": "未检测到异常"},
            {"finding_id": "f2", "type": "single_value", "metric": "Sales",
             "period": None, "value": 999, "unit": "Sales", "direction": None,
             "source": "aggregate:result", "description": "Sales 的 sum 为 999"},
            {"finding_id": "f3", "type": "top_group", "metric": "Sales",
             "period": None, "value": 500, "unit": "Sales", "direction": None,
             "source": "groupby_agg:group=East", "description": "East 最高，为 500"},
        ],
        "extraction_succeeded": True,
    }
    llm_output = {
        "key_findings_ref": ["f1", "f2", "f3"],
        "recommendations": [{"type": "data_supported", "basis": ["f1", "f2", "f3"], "direction_hint": "view_details", "referenced_columns": []}],
    }
    result = validate_and_assemble(llm_output, kf, ["Sales", "Region"])
    assert result is not None
    rec = result["recommendations"][0]
    assert "Sales 的 sum 为 999" in rec["content"]
    assert "未检测到异常" not in rec["content"]


# ============================================================
# P0-2: T45a-T45g 大整数精度专项测试
# ============================================================

_BIG_INT = 9007199254740993  # 2^53 + 1，超过 JavaScript 安全整数范围


def test_t45a_large_int_sum_precision():
    """T45a：大整数 sum 精度。"""
    big = np.int64(_BIG_INT)
    params = {"column": "Sales", "agg": "sum"}
    result = extract_key_findings("aggregate", params, big)
    assert result["extraction_succeeded"] is True
    f = result["findings"][0]
    assert f["value"] == _BIG_INT
    assert isinstance(f["value"], int)
    assert not isinstance(f["value"], np.integer)


def test_t45b_large_int_max_precision():
    """T45b：大整数 max 精度。"""
    big = np.int64(_BIG_INT)
    params = {"column": "Sales", "agg": "max"}
    result = extract_key_findings("aggregate", params, big)
    assert result["extraction_succeeded"] is True
    f = result["findings"][0]
    assert f["value"] == _BIG_INT
    assert isinstance(f["value"], int)


def test_t45c_large_int_min_precision():
    """T45c：大整数 min 精度。"""
    big = np.int64(_BIG_INT)
    params = {"column": "Sales", "agg": "min"}
    result = extract_key_findings("aggregate", params, big)
    assert result["extraction_succeeded"] is True
    f = result["findings"][0]
    assert f["value"] == _BIG_INT
    assert isinstance(f["value"], int)


def test_t45d_groupby_large_int_top_precision():
    """T45d：groupby 大整数聚合及 top 结果精度。"""
    df = pd.DataFrame({
        "Region": ["East", "West"],
        "Sales": [np.int64(_BIG_INT), np.int64(100)],
    })
    params = {"column": "Sales", "agg": "sum", "group_by": ["Region"]}
    result = extract_key_findings("groupby_agg", params, df)
    assert result["extraction_succeeded"] is True
    top = next(f for f in result["findings"] if f["type"] == "top_group")
    assert top["value"] == _BIG_INT
    assert isinstance(top["value"], int)
    assert str(top["value"]) == "9007199254740993"


def test_t45e_groupby_large_int_bottom_precision():
    """T45e：groupby 大整数 bottom 结果精度。

    East=-9007199254740993（大负整数），West=100。
    bottom=-9007199254740993（大整数精度验证目标），top=100。
    """
    df = pd.DataFrame({
        "Region": ["East", "West"],
        "Sales": [np.int64(-_BIG_INT), np.int64(100)],
    })
    params = {"column": "Sales", "agg": "sum", "group_by": ["Region"]}
    result = extract_key_findings("groupby_agg", params, df)
    assert result["extraction_succeeded"] is True
    bottom = next(f for f in result["findings"] if f["type"] == "bottom_group")
    assert bottom["value"] == -_BIG_INT
    assert isinstance(bottom["value"], int)
    assert not isinstance(bottom["value"], (np.integer, float))
    top = next(f for f in result["findings"] if f["type"] == "top_group")
    assert top["value"] == 100
    assert isinstance(top["value"], int)


def test_t45f_large_int_json_roundtrip_precision():
    """T45f：大整数 JSON 往返精度。"""
    big = np.int64(_BIG_INT)
    params = {"column": "Sales", "agg": "sum"}
    result = extract_key_findings("aggregate", params, big)
    f = result["findings"][0]
    serialized = json.dumps(f["value"])
    deserialized = json.loads(serialized)
    assert deserialized == _BIG_INT
    assert isinstance(deserialized, int)
    assert serialized == "9007199254740993"


def test_t45g_large_int_format_no_float_loss():
    """T45g：大整数格式化不使用浮点格式化导致精度丢失。"""
    big = np.int64(_BIG_INT)
    formatted = _format_value(_to_number(big))
    assert formatted == "9007199254740993"
    assert ".00" not in formatted
    assert "9007199254740992" not in formatted


# ============================================================
# P0-3: P1 operation gate 测试
# ============================================================


def test_date_groupby_agg_reachable():
    """date_groupby_agg 解释分支可达，能提取 finding。"""
    df = pd.DataFrame({"month": ["2024-01", "2024-02"], "Sales": [100, 200]})
    params = {"column": "Sales", "agg": "sum", "granularity": "month"}
    result = extract_key_findings("date_groupby_agg", params, df)
    assert result["extraction_succeeded"] is True
    assert result["operation"] == "date_groupby_agg"
    assert len(result["findings"]) > 0


def test_groupby_nunique_topn_reachable():
    """groupby_nunique_topn 解释分支可达，能提取 finding。"""
    df = pd.DataFrame({"Region": ["East", "West"], "Customer_nunique": [5, 3]})
    params = {"count_column": "Customer", "group_by": ["Region"], "top_n": 10}
    result = extract_key_findings("groupby_nunique_topn", params, df)
    assert result["extraction_succeeded"] is True
    assert result["operation"] == "groupby_nunique_topn"
    assert len(result["findings"]) > 0


# ============================================================
# date_groupby_agg 解释测试
# ============================================================


def test_date_groupby_size_explanation():
    """size 结果解释为"记录数"，metric_label 为"记录数"。"""
    df = pd.DataFrame({
        "month": ["2024-01", "2024-02", "2024-03"],
        "记录数": [2, 3, 1],
    })
    params = {"date_column": "下单日期", "granularity": "month", "agg": "size"}
    result = extract_key_findings("date_groupby_agg", params, df)
    assert result["extraction_succeeded"] is True
    assert result["metric_name"] == "记录数"
    descriptions = [f["description"] for f in result["findings"]]
    assert any("记录数" in d for d in descriptions)
    assert not any("员工" in d for d in descriptions)


def test_date_groupby_count_explanation():
    """count 结果解释中 metric_label 为"字段名的非空值数量"。"""
    df = pd.DataFrame({
        "month": ["2024-01", "2024-02"],
        "订单金额_count": [5, 3],
    })
    params = {
        "date_column": "下单日期", "granularity": "month",
        "agg": "count", "column": "订单金额",
    }
    result = extract_key_findings("date_groupby_agg", params, df)
    assert result["extraction_succeeded"] is True
    assert result["metric_name"] == "订单金额_count"
    descriptions = [f["description"] for f in result["findings"]]
    assert any("非空值数量" in d for d in descriptions)


def test_date_groupby_sum_explanation():
    """sum 数值聚合解释，metric_label 为原列名。"""
    df = pd.DataFrame({
        "month": ["2024-01", "2024-02", "2024-03"],
        "订单金额": [2500.0, 4500.0, 3000.0],
    })
    params = {
        "date_column": "下单日期", "granularity": "month",
        "agg": "sum", "column": "订单金额",
    }
    result = extract_key_findings("date_groupby_agg", params, df)
    assert result["extraction_succeeded"] is True
    assert result["metric_name"] == "订单金额"
    types = [f["type"] for f in result["findings"]]
    assert "first_last_change" in types
    assert "peak_period" in types
    assert "trough_period" in types
    assert "average" in types


def test_date_groupby_first_last_change():
    """首末周期变化值与真实数据一致。"""
    df = pd.DataFrame({
        "month": ["2024-01", "2024-02", "2024-03"],
        "金额": [100.0, 200.0, 150.0],
    })
    params = {
        "date_column": "日期", "granularity": "month",
        "agg": "sum", "column": "金额",
    }
    result = extract_key_findings("date_groupby_agg", params, df)
    fl = next(f for f in result["findings"] if f["type"] == "first_last_change")
    expected_diff = 150.0 - 100.0
    assert fl["value"] == pytest.approx(expected_diff)
    assert fl["direction"] == "up"
    assert "2024-01" in fl["period"]
    assert "2024-03" in fl["period"]


def test_date_groupby_peak_trough():
    """峰值和低谷的 period 和 value 与真实数据一致。"""
    df = pd.DataFrame({
        "month": ["2024-01", "2024-02", "2024-03"],
        "金额": [100.0, 300.0, 50.0],
    })
    params = {
        "date_column": "日期", "granularity": "month",
        "agg": "sum", "column": "金额",
    }
    result = extract_key_findings("date_groupby_agg", params, df)
    peak = next(f for f in result["findings"] if f["type"] == "peak_period")
    assert peak["period"] == "2024-02"
    assert peak["value"] == pytest.approx(300.0)
    trough = next(f for f in result["findings"] if f["type"] == "trough_period")
    assert trough["period"] == "2024-03"
    assert trough["value"] == pytest.approx(50.0)


def test_date_groupby_average_volatility():
    """平均值和标准差与独立计算一致。"""
    values = [100.0, 200.0, 300.0]
    df = pd.DataFrame({"month": ["2024-01", "2024-02", "2024-03"], "金额": values})
    params = {
        "date_column": "日期", "granularity": "month",
        "agg": "sum", "column": "金额",
    }
    result = extract_key_findings("date_groupby_agg", params, df)
    avg = next(f for f in result["findings"] if f["type"] == "average")
    expected_avg = sum(values) / len(values)
    assert avg["value"] == pytest.approx(expected_avg)
    vol = next(f for f in result["findings"] if f["type"] == "volatility")
    expected_std = pd.Series(values).std()
    assert vol["value"] == pytest.approx(expected_std)


def test_date_groupby_empty_df():
    """空 DataFrame 安全返回。"""
    df = pd.DataFrame({"month": [], "金额": []})
    params = {
        "date_column": "日期", "granularity": "month",
        "agg": "sum", "column": "金额",
    }
    result = extract_key_findings("date_groupby_agg", params, df)
    assert result["extraction_succeeded"] is False
    assert len(result["findings"]) == 0


def test_date_groupby_missing_granularity_col():
    """结果缺少 granularity 列时安全返回。"""
    df = pd.DataFrame({"金额": [100.0, 200.0]})
    params = {
        "date_column": "日期", "granularity": "month",
        "agg": "sum", "column": "金额",
    }
    result = extract_key_findings("date_groupby_agg", params, df)
    assert result["extraction_succeeded"] is False


def test_date_groupby_missing_result_col():
    """结果缺少聚合结果列时安全返回。"""
    df = pd.DataFrame({"month": ["2024-01", "2024-02"], "其他列": [100, 200]})
    params = {
        "date_column": "日期", "granularity": "month",
        "agg": "sum", "column": "金额",
    }
    result = extract_key_findings("date_groupby_agg", params, df)
    assert result["extraction_succeeded"] is False


def test_date_groupby_single_period():
    """仅 1 个周期时 first_last_change diff=0，仍有 peak/trough/average。"""
    df = pd.DataFrame({"month": ["2024-01"], "金额": [100.0]})
    params = {
        "date_column": "日期", "granularity": "month",
        "agg": "sum", "column": "金额",
    }
    result = extract_key_findings("date_groupby_agg", params, df)
    assert result["extraction_succeeded"] is True
    types = [f["type"] for f in result["findings"]]
    assert "peak_period" in types
    assert "trough_period" in types
    fl = next(f for f in result["findings"] if f["type"] == "first_last_change")
    assert fl["value"] == pytest.approx(0.0)
    assert fl["direction"] == "flat"


def test_date_groupby_max_five_findings():
    """finding 数量不超过 5。"""
    df = pd.DataFrame({
        "month": [f"2024-{i:02d}" for i in range(1, 13)],
        "金额": [float(i * 100) for i in range(1, 13)],
    })
    params = {
        "date_column": "日期", "granularity": "month",
        "agg": "sum", "column": "金额",
    }
    result = extract_key_findings("date_groupby_agg", params, df)
    assert len(result["findings"]) <= 5


# ============================================================
# groupby_nunique_topn 解释测试
# ============================================================


def test_nunique_topn_basic():
    """基本 Top N 结果：top_group + bottom_ranked + rank_count。"""
    df = pd.DataFrame({
        "工作城市": ["北京", "上海", "杭州"],
        "岗位名称_nunique": [2, 2, 1],
    })
    params = {"group_by": ["工作城市"], "count_column": "岗位名称", "top_n": 10}
    result = extract_key_findings("groupby_nunique_topn", params, df)
    assert result["extraction_succeeded"] is True
    types = [f["type"] for f in result["findings"]]
    assert "top_group" in types
    assert "bottom_ranked" in types
    assert "rank_count" in types


def test_nunique_topn_values_match():
    """去重数量与真实结果一致。"""
    df = pd.DataFrame({
        "类别": ["A", "B", "C"],
        "编号_nunique": [5, 3, 1],
    })
    params = {"group_by": ["类别"], "count_column": "编号", "top_n": 10}
    result = extract_key_findings("groupby_nunique_topn", params, df)
    top = next(f for f in result["findings"] if f["type"] == "top_group")
    assert top["value"] == 5
    assert "A" in top["source"]
    bottom = next(f for f in result["findings"] if f["type"] == "bottom_ranked")
    assert bottom["value"] == 1
    assert "C" in bottom["source"]


def test_nunique_topn_sorted_desc():
    """结果已降序排列，top_group 为第一行。"""
    df = pd.DataFrame({
        "地区": ["华东", "华北", "华南"],
        "客户编号_nunique": [10, 7, 4],
    })
    params = {"group_by": ["地区"], "count_column": "客户编号", "top_n": 10}
    result = extract_key_findings("groupby_nunique_topn", params, df)
    top = next(f for f in result["findings"] if f["type"] == "top_group")
    assert top["value"] == 10
    assert "华东" in top["source"]


def test_nunique_topn_fewer_than_n():
    """不足 N 组时正常处理。"""
    df = pd.DataFrame({
        "类别": ["X", "Y"],
        "标签_nunique": [3, 1],
    })
    params = {"group_by": ["类别"], "count_column": "标签", "top_n": 10}
    result = extract_key_findings("groupby_nunique_topn", params, df)
    assert result["extraction_succeeded"] is True
    rc = next(f for f in result["findings"] if f["type"] == "rank_count")
    assert rc["value"] == 2


def test_nunique_topn_empty_df():
    """空 DataFrame 安全返回。"""
    df = pd.DataFrame({"类别": [], "标签_nunique": []})
    params = {"group_by": ["类别"], "count_column": "标签", "top_n": 10}
    result = extract_key_findings("groupby_nunique_topn", params, df)
    assert result["extraction_succeeded"] is False
    assert len(result["findings"]) == 0


def test_nunique_topn_missing_count_col():
    """缺少 {col}_nunique 列时安全返回。"""
    df = pd.DataFrame({"类别": ["A", "B"], "其他列": [1, 2]})
    params = {"group_by": ["类别"], "count_column": "标签", "top_n": 10}
    result = extract_key_findings("groupby_nunique_topn", params, df)
    assert result["extraction_succeeded"] is False


def test_nunique_topn_max_five_findings():
    """finding 数量不超过 5。"""
    groups = [f"G{i}" for i in range(20)]
    counts = list(range(20, 0, -1))
    df = pd.DataFrame({"类别": groups, "编号_nunique": counts})
    params = {"group_by": ["类别"], "count_column": "编号", "top_n": 20}
    result = extract_key_findings("groupby_nunique_topn", params, df)
    assert len(result["findings"]) <= 5


# ============================================================
# validate_and_assemble 兼容性测试
# ============================================================


def test_end_to_end_date_groupby_agg():
    """date_groupby_agg 完整流水线：extract → validate_and_assemble。"""
    df = pd.DataFrame({
        "month": ["2024-01", "2024-02", "2024-03"],
        "金额": [100.0, 300.0, 200.0],
    })
    params = {
        "date_column": "日期", "granularity": "month",
        "agg": "sum", "column": "金额",
    }
    kf = extract_key_findings("date_groupby_agg", params, df)
    assert kf["extraction_succeeded"]
    assert len(kf["findings"]) > 0
    finding_ids = [f["finding_id"] for f in kf["findings"]]
    llm_output = {"key_findings_ref": finding_ids[:2], "recommendations": []}
    explanation = validate_and_assemble(llm_output, kf, ["日期", "金额"])
    assert explanation is not None
    assert "conclusion" in explanation
    assert "key_findings_ref" in explanation
    assert "data_interpretation" in explanation
    assert "recommendations" in explanation
    assert "limitations" in explanation
    assert len(explanation["key_findings_ref"]) == 2


def test_end_to_end_groupby_nunique_topn():
    """groupby_nunique_topn 完整流水线：extract → validate_and_assemble。"""
    df = pd.DataFrame({
        "类别": ["A", "B", "C"],
        "编号_nunique": [5, 3, 1],
    })
    params = {"group_by": ["类别"], "count_column": "编号", "top_n": 10}
    kf = extract_key_findings("groupby_nunique_topn", params, df)
    assert kf["extraction_succeeded"]
    finding_ids = [f["finding_id"] for f in kf["findings"]]
    top_id = next(
        f["finding_id"] for f in kf["findings"] if f["type"] == "top_group"
    )
    llm_output = {
        "key_findings_ref": finding_ids[:2],
        "recommendations": [
            {
                "type": "data_supported",
                "basis": [top_id],
                "direction_hint": "view_details",
                "referenced_columns": [],
            },
        ],
    }
    explanation = validate_and_assemble(llm_output, kf, ["类别", "编号"])
    assert explanation is not None
    assert len(explanation["key_findings_ref"]) == 2
    assert len(explanation["recommendations"]) == 1
    rec = explanation["recommendations"][0]
    assert rec["type"] == "data_supported"
    assert "去重计数" in rec["content"]