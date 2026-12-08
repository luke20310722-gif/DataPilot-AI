"""anomaly_detection 操作测试。

所有测试直接调用生产代码：
- src.whitelist._anomaly_detection（核心执行函数）
- src.validators.validate_response（四层校验）
- src.whitelist.execute_plan（完整执行链）

测试预期值全部独立计算，不调用待测函数生成。
"""

import json

import numpy as np
import pandas as pd
import pytest

from src.validators import (
    validate_response,
    ValidatedPlan,
    ValidationError,
    AskResult,
)
from src.whitelist import (
    _anomaly_detection,
    execute_plan,
    ResultLimitError,
)


@pytest.fixture(autouse=True)
def _mock_retrieve_context(monkeypatch):
    """自动隔离 RAG，防止测试触发正式 Chroma 初始化。"""
    monkeypatch.setattr("src.agent.retrieve_context", lambda q, df=None, k=5: ("", []))


# ============================================================
# 测试数据构造
# ============================================================


def _make_anomaly_df():
    """含明显突增突降的月度数据。

    Sales = [100, 110, 105, 500, 90, 100, 10, 110]
    2024-04: 突增 (500 vs 105, change_rate ≈ 376.19%)
    2024-07: 突降 (10 vs 100, change_rate = -90%)
    2024-08: 突增 (110 vs 10, change_rate = 1000%)
    """
    return pd.DataFrame({
        "Order Date": pd.to_datetime([f"2024-{m:02d}-10" for m in range(1, 9)]),
        "Sales": [100, 110, 105, 500, 90, 100, 10, 110],
    })


def _make_flat_change_df():
    """变化率全相同：每期 Sales 递增 10%。

    change_rate 全为 10%，std=0，z-score 不可用。
    """
    sales = [100]
    for _ in range(7):
        sales.append(sales[-1] * 1.1)
    return pd.DataFrame({
        "Order Date": pd.to_datetime([f"2024-{m:02d}-10" for m in range(1, 9)]),
        "Sales": sales,
    })


def _make_n4_valid_df():
    """仅 4 个有效周期：z-score 不启用（N < 5）。

    2024-01: 无基期 (missing)
    2024-02..05: 有效 (4 个)
    """
    return pd.DataFrame({
        "Order Date": pd.to_datetime([f"2024-{m:02d}-10" for m in range(1, 6)]),
        "Sales": [100, 120, 150, 130, 110],
    })


def _make_n5_valid_df():
    """恰好 5 个有效周期：z-score 启用（N = 5）。

    2024-01: 无基期 (missing)
    2024-02..06: 有效 (5 个)
    """
    return pd.DataFrame({
        "Order Date": pd.to_datetime([f"2024-{m:02d}-10" for m in range(1, 7)]),
        "Sales": [100, 120, 150, 130, 110, 140],
    })


def _make_zero_base_df():
    """某期基期值为 0：base_status=zero, change_rate=None。"""
    return pd.DataFrame({
        "Order Date": pd.to_datetime([f"2024-{m:02d}-10" for m in range(1, 6)]),
        "Sales": [0, 100, 120, 130, 140],
    })


def _make_negative_base_df():
    """某期基期值为负：base_status=negative, change_rate=None。"""
    return pd.DataFrame({
        "Order Date": pd.to_datetime([f"2024-{m:02d}-10" for m in range(1, 6)]),
        "Sales": [-10, 100, 120, 130, 140],
    })


def _make_grouped_anomaly_df():
    """两组数据，各含独立突增点。

    East: [100, 110, 105, 500, 90, 100]
    West: [200, 210, 205, 220, 215, 230]
    East 2024-04: 突增 (500 vs 105)
    West: 无明显异常
    """
    dates = pd.to_datetime([f"2024-{m:02d}-10" for m in range(1, 7)])
    return pd.DataFrame({
        "Order Date": list(dates) + list(dates),
        "Sales": [100, 110, 105, 500, 90, 100, 200, 210, 205, 220, 215, 230],
        "Region": ["East"] * 6 + ["West"] * 6,
    })


def _make_severity_test_df():
    """change_rate = [30, 25, 28, 32, 27, 31] 的月度数据。

    目标期 2024-02: change_rate=30%
    留一法 z = 0.486 < 2.0 → z-score 不触发
    rate_threshold=10 → threshold 触发
    severity: abs(30) > 50? No → "low" (固定分级)
    """
    return pd.DataFrame({
        "Order Date": pd.to_datetime([f"2024-{m:02d}-10" for m in range(1, 8)]),
        "Sales": [100, 130, 162.5, 208, 274.56, 348.69, 456.78],
    })


def _make_inf_df():
    """含 inf 的月度数据。

    Sales = [100, 110, inf, 120, 130, 140, 150, 160]
    2024-03: change_rate=inf → 被过滤
    2024-04: change_rate=NaN → 被过滤
    有效周期=5
    """
    return pd.DataFrame({
        "Order Date": pd.to_datetime([f"2024-{m:02d}-10" for m in range(1, 9)]),
        "Sales": [100, 110, float("inf"), 120, 130, 140, 150, 160],
    })


def _make_nan_df():
    """含 NaN 的月度数据（某期聚合结果为 NaN）。

    Sales = [100, 110, NaN, 120, 130, 140, 150, 160]
    2024-03: current=NaN, change_rate=NaN → 被过滤
    有效周期=6
    """
    return pd.DataFrame({
        "Order Date": pd.to_datetime([f"2024-{m:02d}-10" for m in range(1, 9)]),
        "Sales": [100, 110, float("nan"), 120, 130, 140, 150, 160],
    })


def _build_plan(params, operation="anomaly_detection"):
    """构造 ValidatedPlan 用于 execute_plan。"""
    return ValidatedPlan(
        plan_id="test-plan",
        operation=operation,
        params=params,
        output_type="table",
        output_format="dataframe",
    )


def _base_params(**overrides):
    """构造基础 anomaly_detection 参数。"""
    params = {
        "date_column": "Order Date",
        "granularity": "month",
        "agg": "sum",
        "column": "Sales",
        "comparison_type": "mom",
    }
    params.update(overrides)
    return params


BASE_FIELDS = {
    "period", "current_value", "current_row_count",
    "base_period", "base_value", "base_row_count",
    "change", "change_rate", "base_status",
    "is_anomaly", "anomaly_type", "anomaly_direction",
    "anomaly_score", "anomaly_severity", "anomaly_reason", "detection_method",
}


# ============================================================
# 1. 突增检测
# ============================================================


def test_spike_detected():
    """2024-04: change_rate=376.19%, threshold 触发, z-score 不触发。"""
    df = _make_anomaly_df()
    result = _anomaly_detection(_base_params(), df)

    row = result[result["period"] == "2024-04"].iloc[0]
    assert row["is_anomaly"] == True
    assert row["anomaly_type"] == "spike"
    assert row["anomaly_direction"] == "up"
    assert row["change_rate"] == pytest.approx(376.1905, rel=1e-3)
    assert row["detection_method"] == "threshold"
    assert row["anomaly_score"] == pytest.approx(376.1905 / 50.0, rel=1e-3)
    assert row["anomaly_severity"] == "high"


# ============================================================
# 2. 突降检测
# ============================================================


def test_drop_detected():
    """2024-07: change_rate=-90%, threshold 触发。"""
    df = _make_anomaly_df()
    result = _anomaly_detection(_base_params(), df)

    row = result[result["period"] == "2024-07"].iloc[0]
    assert row["is_anomaly"] == True
    assert row["anomaly_type"] == "drop"
    assert row["anomaly_direction"] == "down"
    assert row["change_rate"] == pytest.approx(-90.0, rel=1e-3)
    assert row["detection_method"] == "threshold"


# ============================================================
# 3. 两者同时触发
# ============================================================


def test_both_triggered():
    """2024-08: change_rate=1000%, z=5.5898, threshold 也触发 → both。"""
    df = _make_anomaly_df()
    result = _anomaly_detection(_base_params(), df)

    row = result[result["period"] == "2024-08"].iloc[0]
    assert row["is_anomaly"] == True
    assert row["anomaly_type"] == "spike"
    assert row["detection_method"] == "both"
    assert row["anomaly_score"] == pytest.approx(5.5898, rel=1e-3)
    assert row["anomaly_severity"] == "high"


# ============================================================
# 4. 仅阈值法触发
# ============================================================


def test_threshold_only():
    """N=4 < 5, z-score 不启用, 阈值触发。

    Sales = [100, 120, 150, 130, 110]
    change_rates = [20.0, 25.0, -13.33, -15.38]
    rate_threshold=10 → 20 > 10 触发
    """
    df = _make_n4_valid_df()
    result = _anomaly_detection(_base_params(rate_threshold=10.0), df)

    row = result[result["period"] == "2024-02"].iloc[0]
    assert row["is_anomaly"] == True
    assert row["detection_method"] == "threshold"
    assert row["change_rate"] == pytest.approx(20.0, rel=1e-3)


# ============================================================
# 5. 仅 Z-score 触发
# ============================================================


def test_zscore_only():
    """阈值宽松 (rate_threshold=1000), z-score 触发。

    使用 _make_anomaly_df, 2024-02: cr=10%, z=-0.449 → 不触发
    2024-08: cr=1000%, z=5.59 → z-score 触发, threshold 也触发 → both

    需要构造仅 z-score 触发的场景：
    使用 _make_inf_df, 2024-02: cr=10%, z=3.539 → z-score 触发
    rate_threshold=1000 → threshold 不触发 (10 < 1000)
    """
    df = _make_inf_df()
    result = _anomaly_detection(_base_params(rate_threshold=1000.0), df)

    row = result[result["period"] == "2024-02"].iloc[0]
    assert row["is_anomaly"] == True
    assert row["detection_method"] == "z_score"
    assert row["anomaly_score"] == pytest.approx(3.5392, rel=1e-3)


# ============================================================
# 6. N=4 短序列
# ============================================================


def test_short_series_n4():
    """仅 4 有效周期: z-score 不启用, 仅阈值法。"""
    df = _make_n4_valid_df()
    result = _anomaly_detection(_base_params(), df)

    for _, row in result.iterrows():
        if row["is_anomaly"]:
            assert row["detection_method"] == "threshold"


# ============================================================
# 7. N=5 恰好启用 z-score
# ============================================================


def test_short_series_n5():
    """恰好 5 有效周期: z-score 启用, 留一后 4 参考样本。

    Sales = [100, 120, 150, 130, 110, 140]
    change_rates = [20.0, 25.0, -13.3333, -15.3846, 27.2727]
    rate_threshold=1000 → 阈值法不触发
    z_threshold=0.5 → 所有周期 |z| > 0.5, z-score 触发

    独立计算留一法 Z-score（ddof=1）：
    2024-02: z=0.602703, 2024-03: z=0.919144, 2024-04: z=-1.379826,
    2024-05: z=-1.588821, 2024-06: z=1.084489
    """
    df = _make_n5_valid_df()
    result = _anomaly_detection(_base_params(rate_threshold=1000.0, z_threshold=0.5), df)

    anomaly_count = result["is_anomaly"].sum()
    assert anomaly_count == 5
    has_zscore = (result["detection_method"] == "z_score").any() or \
                 (result["detection_method"] == "both").any()
    assert has_zscore

    expected_z = {
        "2024-02": 0.602703,
        "2024-03": 0.919144,
        "2024-04": -1.379826,
        "2024-05": -1.588821,
        "2024-06": 1.084489,
    }
    for period, z_exp in expected_z.items():
        row = result[result["period"] == period].iloc[0]
        assert row["is_anomaly"] == True
        assert row["detection_method"] == "z_score"
        assert row["anomaly_score"] == pytest.approx(abs(z_exp), rel=1e-3)


# ============================================================
# 8. 标准差为 0
# ============================================================


def test_std_zero():
    """变化率全相同 (10%): std=0, z-score 跳过。"""
    df = _make_flat_change_df()
    result = _anomaly_detection(_base_params(rate_threshold=5.0), df)

    for _, row in result.iterrows():
        if row["is_anomaly"]:
            assert row["detection_method"] == "threshold"


# ============================================================
# 9. 分组独立检测
# ============================================================


def test_groupby_independent():
    """两组独立检测, East 含突增, West 无异常。"""
    df = _make_grouped_anomaly_df()
    result = _anomaly_detection(_base_params(group_by=["Region"]), df)

    east = result[result["Region"] == "East"]
    west = result[result["Region"] == "West"]

    east_anomalies = east[east["is_anomaly"] == True]
    assert len(east_anomalies) > 0
    assert (east_anomalies["period"] == "2024-04").any()

    west_anomalies = west[west["is_anomaly"] == True]
    assert len(west_anomalies) == 0


# ============================================================
# 10. 空分组结果
# ============================================================


def test_empty_group_result():
    """某组无有效周期: 不报错, 全 is_anomaly=False。"""
    dates = pd.to_datetime([f"2024-{m:02d}-10" for m in range(1, 4)])
    df = pd.DataFrame({
        "Order Date": list(dates) + list(dates),
        "Sales": [100, 110, 120, 0, 0, 0],
        "Region": ["East", "East", "East", "West", "West", "West"],
    })
    result = _anomaly_detection(_base_params(group_by=["Region"]), df)

    west = result[result["Region"] == "West"]
    for _, row in west.iterrows():
        assert row["is_anomaly"] == False


# ============================================================
# 11. 零基期跳过
# ============================================================


def test_zero_base_skipped():
    """基期=0: base_status=zero, is_anomaly=False。"""
    df = _make_zero_base_df()
    result = _anomaly_detection(_base_params(), df)

    row = result[result["period"] == "2024-02"].iloc[0]
    assert row["base_status"] == "zero"
    assert row["is_anomaly"] == False
    assert row["anomaly_type"] is None
    assert row["change_rate"] is None or pd.isna(row["change_rate"])


# ============================================================
# 12. 负基期跳过
# ============================================================


def test_negative_base_skipped():
    """基期<0: base_status=negative, is_anomaly=False。"""
    df = _make_negative_base_df()
    result = _anomaly_detection(_base_params(), df)

    row = result[result["period"] == "2024-02"].iloc[0]
    assert row["base_status"] == "negative"
    assert row["is_anomaly"] == False
    assert row["anomaly_type"] is None


# ============================================================
# 13. 缺失基期跳过
# ============================================================


def test_missing_base_skipped():
    """首期无基期: base_status=missing, is_anomaly=False。"""
    df = _make_anomaly_df()
    result = _anomaly_detection(_base_params(), df)

    row = result[result["period"] == "2024-01"].iloc[0]
    assert row["base_status"] == "missing"
    assert row["is_anomaly"] == False
    assert row["anomaly_type"] is None


# ============================================================
# 14. year + mom 拒绝
# ============================================================


def test_year_mom_rejected():
    """year + mom: L4 拒绝。"""
    df = _make_anomaly_df()
    plan_json = json.dumps({
        "type": "plan",
        "operation": "anomaly_detection",
        "params": _base_params(granularity="year", comparison_type="mom"),
        "output": {"type": "table", "format": "dataframe"},
    })
    result = validate_response(plan_json, df)
    assert isinstance(result, ValidationError)
    assert result.layer == "L4"


# ============================================================
# 15. include_normal=True
# ============================================================


def test_include_normal_true():
    """include_normal=True: 输出含正常周期。"""
    df = _make_anomaly_df()
    result = _anomaly_detection(_base_params(include_normal=True), df)

    assert len(result) == 8
    assert (result["is_anomaly"] == False).any()


# ============================================================
# 16. include_normal=False
# ============================================================


def test_include_normal_false():
    """include_normal=False: 仅输出异常行。"""
    df = _make_anomaly_df()
    result = _anomaly_detection(_base_params(include_normal=False), df)

    assert len(result) == result["is_anomaly"].sum()
    assert (result["is_anomaly"] == True).all()


# ============================================================
# 17-19. 输出字段数量
# ============================================================


def test_output_fields_no_group():
    """无分组: 16 列。"""
    df = _make_anomaly_df()
    result = _anomaly_detection(_base_params(), df)

    assert set(result.columns) == BASE_FIELDS
    assert len(result.columns) == 16


def test_output_fields_single_group():
    """单分组: 17 列。"""
    df = _make_grouped_anomaly_df()
    result = _anomaly_detection(_base_params(group_by=["Region"]), df)

    assert set(result.columns) == BASE_FIELDS | {"Region"}
    assert len(result.columns) == 17


def test_output_fields_multi_group():
    """多分组: 19 列。"""
    dates = pd.to_datetime([f"2024-{m:02d}-10" for m in range(1, 5)])
    df = pd.DataFrame({
        "Order Date": list(dates) * 4,
        "Sales": [100, 110, 105, 120] * 4,
        "Region": ["East"] * 4 + ["West"] * 4 + ["East"] * 4 + ["West"] * 4,
        "Category": ["Furniture"] * 8 + ["Office"] * 8,
        "Segment": ["A", "B"] * 8,
    })
    result = _anomaly_detection(_base_params(group_by=["Region", "Category", "Segment"]), df)

    assert set(result.columns) == BASE_FIELDS | {"Region", "Category", "Segment"}
    assert len(result.columns) == 19


# ============================================================
# 20. 异常原因文本
# ============================================================


def test_anomaly_reason_text():
    """anomaly_reason 含具体数值。"""
    df = _make_anomaly_df()
    result = _anomaly_detection(_base_params(), df)

    row = result[result["period"] == "2024-04"].iloc[0]
    assert row["anomaly_reason"] is not None
    assert "376" in row["anomaly_reason"]
    assert "阈值" in row["anomaly_reason"]
    assert "突增" in row["anomaly_reason"]


# ============================================================
# 21. 完整执行链集成测试
# ============================================================


def test_execute_plan_integration():
    """validate_response → execute_plan 完整链。"""
    df = _make_anomaly_df()
    plan_json = json.dumps({
        "type": "plan",
        "operation": "anomaly_detection",
        "params": _base_params(),
        "output": {"type": "table", "format": "dataframe"},
    })
    validated = validate_response(plan_json, df)
    assert isinstance(validated, ValidatedPlan)
    assert validated.operation == "anomaly_detection"

    exec_result = execute_plan(validated, df)
    result_df = exec_result["data"]
    assert isinstance(result_df, pd.DataFrame)
    assert "is_anomaly" in result_df.columns
    assert result_df["is_anomaly"].sum() > 0


# ============================================================
# 22. rate_threshold=0
# ============================================================


def test_rate_threshold_zero():
    """rate_threshold=0: 任何非零变化率触发, 无除零。

    Sales = [100, 110, 105, 500, 90, 100, 10, 110]
    2024-02: cr=10% > 0 → threshold 触发
    score = abs(10) = 10.0 (原始值, 不除以 0)
    severity: abs(10) > 50? No → "low"
    """
    df = _make_anomaly_df()
    result = _anomaly_detection(_base_params(rate_threshold=0.0), df)

    row = result[result["period"] == "2024-02"].iloc[0]
    assert row["is_anomaly"] == True
    assert row["detection_method"] in ("threshold", "both")
    assert not pd.isna(row["anomaly_score"])
    assert row["anomaly_score"] != float("inf")

    row_normal = result[result["period"] == "2024-01"].iloc[0]
    assert row_normal["is_anomaly"] == False


# ============================================================
# 23. group_by=[] 空数组
# ============================================================


def test_groupby_empty_list():
    """group_by=[]: 全表检测, 与不传一致。"""
    df = _make_anomaly_df()
    result = _anomaly_detection(_base_params(group_by=[]), df)

    assert set(result.columns) == BASE_FIELDS
    assert len(result.columns) == 16

    result_no_group = _anomaly_detection(_base_params(), df)
    pd.testing.assert_frame_equal(result, result_no_group)


# ============================================================
# 24. severity 固定分级
# ============================================================


def test_severity_fixed_standard():
    """severity 固定分级独立于 rate_threshold。

    rate_threshold=10, change_rate=30 → threshold 触发。
    z=0.486 < 2.0 → z-score 不触发。
    severity: abs(30) > 50? No → "low" (固定分级)。
    """
    df = _make_severity_test_df()
    result = _anomaly_detection(_base_params(rate_threshold=10.0, z_threshold=2.0), df)

    row = result[result["period"] == "2024-02"].iloc[0]
    assert row["is_anomaly"] == True
    assert row["detection_method"] == "threshold"
    assert row["anomaly_severity"] == "low"
    assert row["anomaly_score"] == pytest.approx(3.0, rel=1e-3)


# ============================================================
# 25. Inf change_rate 过滤
# ============================================================


def test_invalid_change_rate_filtered():
    """inf/NaN change_rate 的周期不参与 z-score, 不污染其他周期统计。

    Sales = [100, 110, inf, 120, 130, 140, 150, 160]
    2024-03: change_rate=inf → 被过滤
    2024-04: change_rate=NaN → 被过滤
    有效周期=5, 2024-02 z=3.5392 → z-score 触发
    """
    df = _make_inf_df()
    result = _anomaly_detection(_base_params(), df)

    row_03 = result[result["period"] == "2024-03"].iloc[0]
    assert row_03["is_anomaly"] == False
    assert row_03["anomaly_type"] is None

    row_04 = result[result["period"] == "2024-04"].iloc[0]
    assert row_04["is_anomaly"] == False
    assert row_04["anomaly_type"] is None

    row_02 = result[result["period"] == "2024-02"].iloc[0]
    assert row_02["is_anomaly"] == True
    assert row_02["detection_method"] == "z_score"
    assert row_02["anomaly_score"] == pytest.approx(3.5392, rel=1e-3)
    assert row_02["anomaly_severity"] == "high"

    for p in ["2024-05", "2024-06", "2024-07", "2024-08"]:
        assert result[result["period"] == p].iloc[0]["is_anomaly"] == False


# ============================================================
# 26. NaN change_rate 过滤
# ============================================================


def test_nan_change_rate_filtered():
    """NaN current_value 的周期不参与统计。

    Sales = [100, 110, NaN, 120, 130, 140, 150, 160]
    2024-03: current=NaN, change_rate=NaN → 被过滤
    2024-04: base=NaN → base_status="empty" → 被过滤
    有效周期=5 (2024-02, 2024-05..08)
    2024-02: cr=10%, z=3.5392 → z-score 触发 (与 inf 情况相同)
    """
    df = _make_nan_df()
    result = _anomaly_detection(_base_params(), df)

    row_03 = result[result["period"] == "2024-03"].iloc[0]
    assert row_03["is_anomaly"] == False

    row_04 = result[result["period"] == "2024-04"].iloc[0]
    assert row_04["is_anomaly"] == False

    row_02 = result[result["period"] == "2024-02"].iloc[0]
    assert row_02["is_anomaly"] == True
    assert row_02["detection_method"] == "z_score"
    assert row_02["anomaly_score"] == pytest.approx(3.5392, rel=1e-3)


# ============================================================
# 27. group_by 保留字段冲突
# ============================================================


def test_group_by_field_conflict():
    """group_by 与保留输出字段同名时 L4 拒绝。"""
    df = pd.DataFrame({
        "Order Date": pd.to_datetime(["2024-01-10", "2024-02-10"]),
        "Sales": [100, 120],
        "change": ["A", "B"],
    })
    plan_json = json.dumps({
        "type": "plan",
        "operation": "anomaly_detection",
        "params": _base_params(group_by=["change"]),
        "output": {"type": "table", "format": "dataframe"},
    })
    result = validate_response(plan_json, df)
    assert isinstance(result, ValidationError)
    assert result.layer == "L4"
    assert "冲突" in result.message
    assert "change" in result.message

# ============================================================
# 28-33. 图表生成测试
# ============================================================

from unittest.mock import MagicMock
from src.agent import ask_data_agent
import matplotlib.pyplot as plt


def _make_mock_llm(responses):
    llm = MagicMock()
    if isinstance(responses, str):
        llm.invoke.return_value = MagicMock(content=responses)
    else:
        llm.invoke.side_effect = [MagicMock(content=r) for r in responses]
    return llm


def _anomaly_plan_json(params):
    return json.dumps({
        "type": "plan",
        "operation": "anomaly_detection",
        "params": params,
        "output": {"type": "table", "format": "dataframe"},
    })


def test_chart_no_group(monkeypatch):
    """无分组: 生成图表, data 不含 _group_label, 16 列。"""
    df = _make_anomaly_df()
    llm = _make_mock_llm(["检测异常", _anomaly_plan_json(_base_params())])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    response = ask_data_agent("检测异常", df, history=[])

    assert response["status"] == "success"
    assert response["figure"] is not None
    assert "_group_label" not in response["data"].columns
    assert set(response["data"].columns) == BASE_FIELDS
    assert len(response["data"].columns) == 16


def test_chart_single_group(monkeypatch):
    """单分组: 2 条独立线, label 为 Region 值, ydata 归属正确。"""
    df = _make_grouped_anomaly_df()
    params = _base_params(group_by=["Region"])
    llm = _make_mock_llm(["各地区异常检测", _anomaly_plan_json(params)])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    response = ask_data_agent("各地区异常检测", df, history=[])

    assert response["status"] == "success"
    assert response["figure"] is not None
    assert "_group_label" not in response["data"].columns
    assert set(response["data"].columns) == BASE_FIELDS | {"Region"}
    assert len(response["data"].columns) == 17

    ax = response["figure"].get_axes()[0]
    lines = ax.get_lines()
    assert len(lines) == 2

    line_by_label = {line.get_label(): line for line in lines}
    assert set(line_by_label.keys()) == {"East", "West"}

    east_y = list(line_by_label["East"].get_ydata())
    west_y = list(line_by_label["West"].get_ydata())
    assert east_y == [100, 110, 105, 500, 90, 100]
    assert west_y == [200, 210, 205, 220, 215, 230]

    east_x = list(line_by_label["East"].get_xdata())
    west_x = list(line_by_label["West"].get_xdata())
    expected_periods = [f"2024-{m:02d}" for m in range(1, 7)]
    assert list(east_x) == expected_periods
    assert list(west_x) == expected_periods


def test_chart_multi_group(monkeypatch):
    """多分组: 4 条独立线, 复合标签, 各组 ydata 不同且归属正确。"""
    dates = pd.to_datetime([f"2024-{m:02d}-10" for m in range(1, 9)])
    ef_sales = [100, 110, 105, 500, 90, 100, 10, 110]
    eo_sales = [200, 210, 205, 220, 215, 230, 225, 240]
    wf_sales = [50, 55, 53, 250, 45, 50, 5, 55]
    wo_sales = [300, 310, 305, 320, 315, 330, 325, 340]
    df = pd.DataFrame({
        "Order Date": list(dates) * 4,
        "Sales": ef_sales + eo_sales + wf_sales + wo_sales,
        "Region": ["East"] * 16 + ["West"] * 16,
        "Category": (["Furniture"] * 8 + ["Office"] * 8) * 2,
    })
    params = _base_params(group_by=["Region", "Category"])
    llm = _make_mock_llm(["多维度异常检测", _anomaly_plan_json(params)])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    response = ask_data_agent("多维度异常检测", df, history=[])

    assert response["status"] == "success"
    assert response["figure"] is not None
    assert "_group_label" not in response["data"].columns
    assert set(response["data"].columns) == BASE_FIELDS | {"Region", "Category"}
    assert len(response["data"].columns) == 18

    ax = response["figure"].get_axes()[0]
    lines = ax.get_lines()
    assert len(lines) == 4

    expected_ydata = {
        "East-Furniture": ef_sales,
        "East-Office": eo_sales,
        "West-Furniture": wf_sales,
        "West-Office": wo_sales,
    }
    line_by_label = {line.get_label(): line for line in lines}
    assert set(line_by_label.keys()) == set(expected_ydata.keys())

    for label, expected_y in expected_ydata.items():
        actual_y = [float(v) for v in line_by_label[label].get_ydata()]
        assert actual_y == [float(v) for v in expected_y], f"{label} ydata mismatch"


def _build_anomaly_series(anomaly_positions):
    """构造 8 个月序列, 指定位置为异常 (cr=200%), 其余正常 (cr=10%)。

    anomaly_positions: 1-based 环比位置集合 (1..7)。
    独立计算: rate_threshold=50 时 |cr|=200%>50 触发, |cr|=10%<50 不触发。
    z_threshold=10 时 z-score 不触发。
    """
    values = [100.0]
    for i in range(1, 8):
        if i in anomaly_positions:
            values.append(values[-1] * 3.0)
        else:
            values.append(values[-1] * 1.1)
    return values


def test_chart_more_than_5_groups(monkeypatch):
    """6 分组异常数量严格递减 5,4,3,2,1,0: 展示异常最多的 5 组, R6 不展示。"""
    dates = pd.to_datetime([f"2024-{m:02d}-10" for m in range(1, 9)])
    anomaly_specs = {
        "R1": {1, 2, 3, 4, 5},
        "R2": {1, 2, 3, 4},
        "R3": {1, 2, 3},
        "R4": {1, 2},
        "R5": {1},
        "R6": set(),
    }
    expected_counts = {"R1": 5, "R2": 4, "R3": 3, "R4": 2, "R5": 1, "R6": 0}

    all_dates = []
    all_sales = []
    all_regions = []
    for region, positions in anomaly_specs.items():
        sales = _build_anomaly_series(positions)
        all_dates.extend(dates)
        all_sales.extend(sales)
        all_regions.extend([region] * 8)

    df = pd.DataFrame({
        "Order Date": pd.to_datetime(all_dates),
        "Sales": all_sales,
        "Region": all_regions,
    })
    params = _base_params(group_by=["Region"], rate_threshold=50.0, z_threshold=10.0)
    llm = _make_mock_llm(["六区域异常检测", _anomaly_plan_json(params)])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    response = ask_data_agent("六区域异常检测", df, history=[])

    assert response["status"] == "success"
    assert response["figure"] is not None
    assert "_group_label" not in response["data"].columns

    data = response["data"]
    for region, expected in expected_counts.items():
        actual = data[(data["Region"] == region) & (data["is_anomaly"] == True)].shape[0]
        assert actual == expected, f"{region}: expected {expected} anomalies, got {actual}"

    ax = response["figure"].get_axes()[0]
    lines = ax.get_lines()
    assert len(lines) == 5

    line_labels = [line.get_label() for line in lines]
    assert set(line_labels) == {"R1", "R2", "R3", "R4", "R5"}
    assert "R6" not in line_labels


def test_chart_include_normal_false(monkeypatch):
    """include_normal=False: 生成异常散点图表, 仅返回异常行。"""
    df = _make_anomaly_df()
    params = _base_params(include_normal=False)
    llm = _make_mock_llm(["仅看异常", _anomaly_plan_json(params)])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    response = ask_data_agent("仅看异常", df, history=[])

    assert response["status"] == "success"
    assert response["figure"] is not None
    assert (response["data"]["is_anomaly"] == True).all()


def test_chart_anomaly_marking(monkeypatch):
    """异常散点 (period, current_value) 配对精确对应异常行, 正常行未被标记。

    Sales = [100, 120, 105, 500, 90, 130, 10, 110] (全唯一)
    rate_threshold=50, z_threshold=10 → 仅阈值法触发。

    独立计算环比变化率：
    cr_1 = (120-100)/100 = 20%      → 正常 (|cr|<50)
    cr_2 = (105-120)/120 = -12.5%   → 正常 (|cr|<50)
    cr_3 = (500-105)/105 = 376.19%  → spike (|cr|>50, cr>0)
    cr_4 = (90-500)/500 = -82%      → drop  (|cr|>50, cr<0)
    cr_5 = (130-90)/90 = 44.44%     → 正常 (|cr|<50)
    cr_6 = (10-130)/130 = -92.31%   → drop  (|cr|>50, cr<0)
    cr_7 = (110-10)/10 = 1000%      → spike (|cr|>50, cr>0)

    预期异常（独立计算，不依赖待测函数输出）：
    2024-04: spike, current_value=500
    2024-05: drop,  current_value=90
    2024-07: drop,  current_value=10
    2024-08: spike, current_value=110

    正常周期: 2024-01(无基期), 2024-02, 2024-03, 2024-06
    """
    df = pd.DataFrame({
        "Order Date": pd.to_datetime([f"2024-{m:02d}-10" for m in range(1, 9)]),
        "Sales": [100, 120, 105, 500, 90, 130, 10, 110],
    })
    params = _base_params(rate_threshold=50.0, z_threshold=10.0)
    llm = _make_mock_llm(["检测异常", _anomaly_plan_json(params)])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    response = ask_data_agent("检测异常", df, history=[])

    assert response["status"] == "success"
    assert response["figure"] is not None
    ax = response["figure"].get_axes()[0]

    expected_spike = {("2024-04", 500.0), ("2024-08", 110.0)}
    expected_drop = {("2024-05", 90.0), ("2024-07", 10.0)}
    expected_all = expected_spike | expected_drop
    normal_periods = {"2024-01", "2024-02", "2024-03", "2024-06"}

    line = ax.get_lines()[0]
    line_xdata = list(line.get_xdata())
    pos_to_period = {i: p for i, p in enumerate(line_xdata)}

    spike_points = set()
    drop_points = set()
    for c in ax.collections:
        offsets = c.get_offsets()
        if len(offsets) == 0:
            continue
        facecolor = c.get_facecolor()
        is_spike = facecolor[0][0] > 0.9 and facecolor[0][2] < 0.1
        is_drop = facecolor[0][2] > 0.9 and facecolor[0][0] < 0.1

        for j in range(len(offsets)):
            x_pos = int(round(float(offsets[j, 0])))
            y_val = float(offsets[j, 1])
            assert x_pos in pos_to_period, f"scatter x={x_pos} 不对应任何已知 period 位置"
            period = pos_to_period[x_pos]
            if is_spike:
                spike_points.add((period, y_val))
            elif is_drop:
                drop_points.add((period, y_val))

    assert spike_points == expected_spike, f"spike (period, y) 配对不匹配: {spike_points} != {expected_spike}"
    assert drop_points == expected_drop, f"drop (period, y) 配对不匹配: {drop_points} != {expected_drop}"

    all_scatter = spike_points | drop_points
    assert all_scatter == expected_all, f"全部 scatter (period, y) 配对不匹配: {all_scatter} != {expected_all}"

    scatter_periods = {p for p, _ in all_scatter}
    assert scatter_periods.isdisjoint(normal_periods), f"正常周期被标记: {scatter_periods & normal_periods}"

# ============================================================
# 34-40. include_normal=False 图表深度验证
# ============================================================


def _get_scatter_by_label(ax):
    """获取所有散点集合, 按 label 分组: {label: [(x, y), ...]}。"""
    result = {}
    for c in ax.collections:
        label = c.get_label()
        offsets = c.get_offsets()
        if len(offsets) == 0:
            continue
        points = [(float(offsets[j, 0]), float(offsets[j, 1])) for j in range(len(offsets))]
        result[label] = points
    return result


def test_chart_false_no_group_scatter_data(monkeypatch):
    """False 无分组: 散点 y 数据与异常记录 current_value 一致, 无折线。"""
    df = _make_anomaly_df()
    params = _base_params(include_normal=False, rate_threshold=50.0, z_threshold=10.0)
    llm = _make_mock_llm(["仅看异常", _anomaly_plan_json(params)])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    response = ask_data_agent("仅看异常", df, history=[])

    assert response["figure"] is not None
    ax = response["figure"].get_axes()[0]
    result = response["data"]

    lines = ax.get_lines()
    assert len(lines) == 0, f"False 模式不应绘制折线, 实际 {len(lines)} 条"

    scatter = _get_scatter_by_label(ax)
    assert "突增" in scatter, "应有突增散点"
    assert "突降" in scatter, "应有突降散点"

    spike_rows = result[result["anomaly_type"] == "spike"]
    drop_rows = result[result["anomaly_type"] == "drop"]

    spike_y = sorted([p[1] for p in scatter["突增"]])
    expected_spike_y = sorted(spike_rows["current_value"].tolist())
    assert spike_y == expected_spike_y, f"突增 y 不符: {spike_y} vs {expected_spike_y}"

    drop_y = sorted([p[1] for p in scatter["突降"]])
    expected_drop_y = sorted(drop_rows["current_value"].tolist())
    assert drop_y == expected_drop_y, f"突降 y 不符: {drop_y} vs {expected_drop_y}"


def test_chart_false_grouped_no_cross_group(monkeypatch):
    """False 有分组: 各组独立散点, 无折线, 不跨组。"""
    df = _make_grouped_anomaly_df()
    params = _base_params(include_normal=False, group_by=["Region"], rate_threshold=50.0, z_threshold=10.0)
    llm = _make_mock_llm(["各地区异常", _anomaly_plan_json(params)])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    response = ask_data_agent("各地区异常", df, history=[])

    assert response["figure"] is not None
    ax = response["figure"].get_axes()[0]
    result = response["data"]

    lines = ax.get_lines()
    assert len(lines) == 0, f"False 分组模式不应绘制折线"

    scatter = _get_scatter_by_label(ax)
    for label in scatter:
        assert "-" in label, f"图例应区分分组和类型: {label}"

    atype_zh = {"spike": "突增", "drop": "突降"}
    for region in result["Region"].unique():
        region_anomalies = result[result["Region"] == region]
        for _, row in region_anomalies.iterrows():
            atype = row["anomaly_type"]
            expected_label = f"{region}-{atype_zh.get(atype, atype)}"
            assert expected_label in scatter, f"缺少图例 {expected_label}"
            y_vals = [p[1] for p in scatter[expected_label]]
            assert float(row["current_value"]) in y_vals, (
                f"{expected_label} 缺少 current_value={row['current_value']}"
            )


def test_chart_false_no_anomaly(monkeypatch):
    """False 无异常: figure=None, 空结果提示。"""
    dates = pd.to_datetime([f"2024-{m:02d}-10" for m in range(1, 9)])
    df = pd.DataFrame({"Order Date": dates, "Sales": [100, 110, 120, 130, 140, 150, 160, 170]})
    params = _base_params(include_normal=False, rate_threshold=50.0, z_threshold=10.0)
    llm = _make_mock_llm(["仅看异常", _anomaly_plan_json(params)])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    response = ask_data_agent("仅看异常", df, history=[])

    assert response["status"] == "success"
    assert response["figure"] is None
    assert isinstance(response["data"], str)

    data_str = response["data"]
    assert any(kw in data_str for kw in ["未查询到", "无异常", "没有检测到", "未检测到", "未找到"]), (
        f"提示应明确表达无异常或无匹配数据: {data_str}"
    )


def test_chart_false_spike_drop_colors(monkeypatch):
    """False 无分组: spike 红色, drop 蓝色, marker 区分。"""
    df = _make_anomaly_df()
    params = _base_params(include_normal=False, rate_threshold=50.0, z_threshold=10.0)
    llm = _make_mock_llm(["仅看异常", _anomaly_plan_json(params)])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    response = ask_data_agent("仅看异常", df, history=[])

    ax = response["figure"].get_axes()[0]
    result = response["data"]

    spike_rows = result[result["anomaly_type"] == "spike"]
    drop_rows = result[result["anomaly_type"] == "drop"]
    assert len(spike_rows) > 0, "测试数据应有 spike"
    assert len(drop_rows) > 0, "测试数据应有 drop"

    for c in ax.collections:
        label = c.get_label()
        offsets = c.get_offsets()
        if len(offsets) == 0:
            continue
        facecolor = c.get_facecolor()
        r, g, b = float(facecolor[0][0]), float(facecolor[0][1]), float(facecolor[0][2])
        if label == "突增":
            assert r > 0.9 and b < 0.1, f"突增应为红色, 实际 ({r},{g},{b})"
        elif label == "突降":
            assert b > 0.9 and r < 0.1, f"突降应为蓝色, 实际 ({r},{g},{b})"

    for c in ax.collections:
        label = c.get_label()
        offsets = c.get_offsets()
        if len(offsets) == 0:
            continue
        paths = c.get_paths()
        if len(paths) == 0:
            continue
        verts = paths[0].vertices[:-1]
        y_pos_count = int(np.sum(verts[:, 1] > 0.01))
        if label == "突增":
            assert y_pos_count == 1, (
                f"突增 marker 应为 ^ (1 个顶点朝上), 实际 y_pos_count={y_pos_count}"
            )
        elif label == "突降":
            assert y_pos_count == 2, (
                f"突降 marker 应为 v (2 个顶点朝上, 1 个朝下), 实际 y_pos_count={y_pos_count}"
            )


def test_chart_false_top5(monkeypatch):
    """False 超 5 组: 按异常数量降序 + 字典序稳定排序, 展示前 5 组。"""
    dates = pd.to_datetime([f"2024-{m:02d}-10" for m in range(1, 9)])
    anomaly_specs = {
        "R1": {1, 2, 3, 4, 5},
        "R2": {1, 2, 3, 4},
        "R3": {1, 2, 3},
        "R4": {1, 2},
        "R5": {1, 2},
        "R6": {1},
    }
    all_dates = []
    all_sales = []
    all_regions = []
    for region, positions in anomaly_specs.items():
        sales = _build_anomaly_series(positions)
        all_dates.extend(dates)
        all_sales.extend(sales)
        all_regions.extend([region] * 8)

    df = pd.DataFrame({
        "Order Date": pd.to_datetime(all_dates),
        "Sales": all_sales,
        "Region": all_regions,
    })
    params = _base_params(include_normal=False, group_by=["Region"], rate_threshold=50.0, z_threshold=10.0)
    llm = _make_mock_llm(["六区域异常", _anomaly_plan_json(params)])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    response = ask_data_agent("六区域异常", df, history=[])

    assert response["figure"] is not None
    ax = response["figure"].get_axes()[0]

    scatter = _get_scatter_by_label(ax)
    shown_groups = set()
    for label in scatter:
        if "-" in label:
            shown_groups.add(label.rsplit("-", 1)[0])

    expected_top5 = {"R1", "R2", "R3", "R4", "R5"}
    assert shown_groups == expected_top5, f"展示分组 {shown_groups}, 期望 {expected_top5}"
    assert "R6" not in shown_groups

    texts = [t.get_text() for t in ax.texts]
    hidden_msg = [t for t in texts if "未展示" in t]
    assert len(hidden_msg) == 1, f"应有 1 条隐藏提示, 实际 {len(hidden_msg)}"
    assert "1" in hidden_msg[0], f"应隐藏 1 组, 实际 {hidden_msg[0]}"

    expected_counts = {region: len(positions) for region, positions in anomaly_specs.items()}

    actual_counts = {}
    for label, points in scatter.items():
        if "-" in label:
            group = label.rsplit("-", 1)[0]
            actual_counts[group] = actual_counts.get(group, 0) + len(points)

    for group in expected_top5:
        expected = expected_counts[group]
        actual = actual_counts.get(group, 0)
        assert actual == expected, (
            f"{group}: 预期 {expected} 个散点, 实际 {actual}"
        )

    assert actual_counts.get("R6", 0) == 0, (
        f"R6 不应有散点, 实际 {actual_counts.get('R6', 0)}"
    )


def test_chart_false_change_rate_annotation(monkeypatch):
    """False 无分组: 有限 change_rate 正确标注, 无 nan/inf。"""
    df = _make_anomaly_df()
    params = _base_params(include_normal=False, rate_threshold=50.0, z_threshold=10.0)
    llm = _make_mock_llm(["仅看异常", _anomaly_plan_json(params)])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    response = ask_data_agent("仅看异常", df, history=[])

    ax = response["figure"].get_axes()[0]
    result = response["data"]

    annotations = [t.get_text() for t in ax.texts if t.get_text() and "%" in t.get_text()]
    normal_finite = result[
        result["change_rate"].apply(lambda v: pd.notna(v) and np.isfinite(pd.to_numeric(v, errors="coerce")))
    ]
    assert len(annotations) == len(normal_finite), (
        f"标注数 {len(annotations)}, 有限 change_rate 行数 {len(normal_finite)}"
    )
    for ann_text in annotations:
        assert "nan" not in ann_text.lower()
        assert "inf" not in ann_text.lower()
    for _, row in normal_finite.iterrows():
        cr_val = float(row["change_rate"])
        assert f"{cr_val:.1f}%" in annotations, f"标注 {cr_val:.1f}% 未找到"


def test_anomaly_figure_exception_closes_figure(monkeypatch):
    """绘图异常时只关闭本次 Figure, 不影响其他 Figure。"""
    pre_fig, pre_ax = plt.subplots()
    pre_ax.plot([1, 2, 3], [4, 5, 6])

    original_subplots = plt.subplots
    call_count = {"n": 0}

    def fail_subplots(*args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise RuntimeError("模拟绘图异常")
        return original_subplots(*args, **kwargs)

    monkeypatch.setattr("matplotlib.pyplot.subplots", fail_subplots)
    df = _make_anomaly_df()
    params = _base_params()
    llm = _make_mock_llm(["检测异常", _anomaly_plan_json(params)])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    response = ask_data_agent("检测异常", df, history=[])

    assert response["figure"] is None
    assert plt.fignum_exists(pre_fig.number), "预先创建的 Figure 不应被关闭"
    plt.close(pre_fig)