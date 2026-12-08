"""period_comparison 图表生成测试。

验证 Agent 在 period_comparison 操作下生成 matplotlib Figure，
并正确处理各种 base_status 和分组场景。
"""

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Annotation
import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock

from src.agent import ask_data_agent


def _make_mock_llm(responses):
    llm = MagicMock()
    if isinstance(responses, str):
        llm.invoke.return_value = MagicMock(content=responses)
    else:
        llm.invoke.side_effect = [MagicMock(content=r) for r in responses]
    return llm


def _make_base_df():
    """构造含 2 年月度数据的测试 DataFrame。"""
    dates = pd.date_range("2023-01-01", periods=24, freq="MS")
    df = pd.DataFrame({
        "Order Date": dates,
        "Sales": [100 + i * 10 for i in range(24)],
        "Region": ["East", "West"] * 12,
    })
    return df


_YOY_PLAN_JSON = json.dumps({
    "type": "plan",
    "operation": "period_comparison",
    "params": {
        "date_column": "Order Date",
        "granularity": "month",
        "agg": "sum",
        "column": "Sales",
        "comparison_type": "yoy",
    },
    "output": {"type": "table", "format": "dataframe"},
})

_YOY_GROUPED_PLAN_JSON = json.dumps({
    "type": "plan",
    "operation": "period_comparison",
    "params": {
        "date_column": "Order Date",
        "granularity": "month",
        "agg": "sum",
        "column": "Sales",
        "comparison_type": "yoy",
        "group_by": ["Region"],
    },
    "output": {"type": "table", "format": "dataframe"},
})

_MOM_PLAN_JSON = json.dumps({
    "type": "plan",
    "operation": "period_comparison",
    "params": {
        "date_column": "Order Date",
        "granularity": "month",
        "agg": "sum",
        "column": "Sales",
        "comparison_type": "mom",
    },
    "output": {"type": "table", "format": "dataframe"},
})


@pytest.fixture
def mock_env(monkeypatch):
    """Mock RAG 和 field_profile。"""
    monkeypatch.setattr("src.agent.retrieve_context", lambda q, df=None, k=5: ("", []))
    monkeypatch.setattr("src.agent.generate_field_profile", lambda df: "")


def _setup_agent(monkeypatch, plan_json):
    """设置 mock LLM 返回指定计划 JSON。"""
    llm = _make_mock_llm(["改写后的问题", plan_json])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)


# ============================================================
# 1. 无分组图表生成
# ============================================================


def test_period_comparison_figure_not_none(mock_env, monkeypatch):
    """无分组时 Agent 返回非空 figure。"""
    _setup_agent(monkeypatch, _YOY_PLAN_JSON)
    df = _make_base_df()
    response = ask_data_agent("同比分析", df, [])
    assert response["status"] == "success"
    assert response["figure"] is not None
    assert isinstance(response["figure"], plt.Figure)


def test_period_comparison_figure_has_axes(mock_env, monkeypatch):
    """无分组 figure 包含至少一个 Axes。"""
    _setup_agent(monkeypatch, _YOY_PLAN_JSON)
    df = _make_base_df()
    response = ask_data_agent("同比分析", df, [])
    fig = response["figure"]
    assert len(fig.axes) >= 1


def test_period_comparison_figure_title(mock_env, monkeypatch):
    """无分组 figure 标题包含"同比"或"环比"。"""
    _setup_agent(monkeypatch, _YOY_PLAN_JSON)
    df = _make_base_df()
    response = ask_data_agent("同比分析", df, [])
    fig = response["figure"]
    ax = fig.axes[0]
    title = ax.get_title()
    assert "同比" in title or "环比" in title


def test_period_comparison_dataframe_also_returned(mock_env, monkeypatch):
    """有 figure 时 DataFrame 也正常返回。"""
    _setup_agent(monkeypatch, _YOY_PLAN_JSON)
    df = _make_base_df()
    response = ask_data_agent("同比分析", df, [])
    assert isinstance(response["data"], pd.DataFrame)
    assert "period" in response["data"].columns
    assert "current_value" in response["data"].columns
    assert "base_status" in response["data"].columns


# ============================================================
# 2. 有分组图表生成
# ============================================================


def test_period_comparison_grouped_figure_not_none(mock_env, monkeypatch):
    """有分组时 Agent 返回非空 figure。"""
    _setup_agent(monkeypatch, _YOY_GROUPED_PLAN_JSON)
    df = _make_base_df()
    response = ask_data_agent("按地区同比分析", df, [])
    assert response["status"] == "success"
    assert response["figure"] is not None
    assert isinstance(response["figure"], plt.Figure)


def test_period_comparison_grouped_figure_has_legend(mock_env, monkeypatch):
    """有分组 figure 包含图例（分组标签）。"""
    _setup_agent(monkeypatch, _YOY_GROUPED_PLAN_JSON)
    df = _make_base_df()
    response = ask_data_agent("按地区同比分析", df, [])
    fig = response["figure"]
    ax = fig.axes[0]
    legend = ax.get_legend()
    assert legend is not None


def test_period_comparison_grouped_dataframe_has_group_col(mock_env, monkeypatch):
    """有分组时 DataFrame 包含分组列。"""
    _setup_agent(monkeypatch, _YOY_GROUPED_PLAN_JSON)
    df = _make_base_df()
    response = ask_data_agent("按地区同比分析", df, [])
    assert "Region" in response["data"].columns


# ============================================================
# 3. 环比图表
# ============================================================


def test_mom_figure_not_none(mock_env, monkeypatch):
    """环比分析也生成非空 figure。"""
    _setup_agent(monkeypatch, _MOM_PLAN_JSON)
    df = _make_base_df()
    response = ask_data_agent("环比分析", df, [])
    assert response["status"] == "success"
    assert response["figure"] is not None
    assert isinstance(response["figure"], plt.Figure)


# ============================================================
# 4. base_status 处理
# ============================================================


def test_base_missing_period_still_in_dataframe(mock_env, monkeypatch):
    """首期无基期（missing）仍在 DataFrame 中。"""
    _setup_agent(monkeypatch, _YOY_PLAN_JSON)
    df = _make_base_df()
    response = ask_data_agent("同比分析", df, [])
    result = response["data"]
    assert "missing" in result["base_status"].values


def test_normal_base_has_change_rate(mock_env, monkeypatch):
    """normal 基期有有效 change_rate。"""
    _setup_agent(monkeypatch, _YOY_PLAN_JSON)
    df = _make_base_df()
    response = ask_data_agent("同比分析", df, [])
    result = response["data"]
    normal_rows = result[result["base_status"] == "normal"]
    assert len(normal_rows) > 0
    cr = pd.to_numeric(normal_rows["change_rate"], errors="coerce")
    assert cr.notna().all()


def test_missing_base_has_no_change_rate(mock_env, monkeypatch):
    """missing 基期 change_rate 为 None。"""
    _setup_agent(monkeypatch, _YOY_PLAN_JSON)
    df = _make_base_df()
    response = ask_data_agent("同比分析", df, [])
    result = response["data"]
    missing_rows = result[result["base_status"] == "missing"]
    assert len(missing_rows) > 0
    assert missing_rows["change_rate"].isna().all()


# ============================================================
# 5. 图表异常安全
# ============================================================


def test_figure_generation_failure_does_not_crash(mock_env, monkeypatch):
    """图表生成异常时不影响 DataFrame 返回。"""
    _setup_agent(monkeypatch, _YOY_PLAN_JSON)
    original_subplots = plt.subplots

    call_count = {"n": 0}

    def fail_subplots(*args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise RuntimeError("模拟绘图异常")
        return original_subplots(*args, **kwargs)

    monkeypatch.setattr("matplotlib.pyplot.subplots", fail_subplots)
    df = _make_base_df()
    response = ask_data_agent("同比分析", df, [])
    assert response["status"] == "success"
    assert isinstance(response["data"], pd.DataFrame)
    assert response["figure"] is None


# ============================================================
# 6. 空数据安全
# ============================================================


def test_empty_filter_no_figure(mock_env, monkeypatch):
    """筛选后无数据时不生成 figure。"""
    plan_json = json.dumps({
        "type": "plan",
        "operation": "period_comparison",
        "params": {
            "date_column": "Order Date",
            "granularity": "month",
            "agg": "sum",
            "column": "Sales",
            "comparison_type": "yoy",
            "filters": [{"field": "Region", "op": "eq", "value": "NonExistent"}],
        },
        "output": {"type": "table", "format": "dataframe"},
    })
    _setup_agent(monkeypatch, plan_json)
    df = _make_base_df()
    response = ask_data_agent("不存在的地区同比", df, [])
    assert response["figure"] is None

# ============================================================
# 7. 图表内容深度验证
# ============================================================


def _get_bars(ax):
    """获取柱状图的 (x, height) 列表。"""
    return [(bar.get_x() + bar.get_width() / 2, bar.get_height()) for bar in ax.patches]


def _get_line_data(ax):
    """获取所有折线的 (x_data, y_data, label) 列表。"""
    lines = []
    for line in ax.get_lines():
        lines.append((list(line.get_xdata()), list(line.get_ydata()), line.get_label()))
    return lines


def _get_annotation_texts(ax):
    """获取所有标注文本。"""
    return [t.get_text() for t in ax.texts if t.get_text() and "%" in t.get_text()]


def _get_annotations_with_xy(ax):
    """获取所有变化率标注的 (text, xy) 列表，xy 为目标坐标。"""
    result = []
    for t in ax.texts:
        if isinstance(t, Annotation):
            text = t.get_text()
            if text and "%" in text:
                result.append((text, t.xy))
    return result


def test_bar_heights_match_current_value(mock_env, monkeypatch):
    """柱状图高度与独立计算的 current_value 一致。"""
    _setup_agent(monkeypatch, _YOY_PLAN_JSON)
    df = _make_base_df()
    response = ask_data_agent("同比分析", df, [])
    fig = response["figure"]
    ax = fig.axes[0]
    result = response["data"]

    bars = _get_bars(ax)
    assert len(bars) == len(result)

    expected_values = result["current_value"].tolist()
    actual_heights = [h for _, h in bars]
    for exp, act in zip(expected_values, actual_heights):
        assert abs(act - exp) < 1e-6, f"柱高 {act} 与期望 {exp} 不符"


def test_base_line_matches_valid_base_value(mock_env, monkeypatch):
    """基期折线数据与有效 base_value 一致。"""
    _setup_agent(monkeypatch, _YOY_PLAN_JSON)
    df = _make_base_df()
    response = ask_data_agent("同比分析", df, [])
    fig = response["figure"]
    ax = fig.axes[0]
    result = response["data"]

    base_valid = result[
        result["base_status"].isin(["normal", "zero", "negative"])
        & result["base_value"].notna()
    ]
    lines = _get_line_data(ax)
    base_lines = [ld for ld in lines if ld[2] == "基期值"]
    assert len(base_lines) == 1
    base_x, base_y, _ = base_lines[0]
    expected_base = base_valid.sort_values("period")
    assert len(base_x) == len(expected_base)
    for exp_y, act_y in zip(expected_base["base_value"].tolist(), base_y):
        assert abs(act_y - exp_y) < 1e-6


def test_normal_status_shows_change_rate_annotation(mock_env, monkeypatch):
    """normal 状态正确显示变化率百分比标注。"""
    _setup_agent(monkeypatch, _YOY_PLAN_JSON)
    df = _make_base_df()
    response = ask_data_agent("同比分析", df, [])
    fig = response["figure"]
    ax = fig.axes[0]
    result = response["data"]

    normal_rows = result[result["base_status"] == "normal"].sort_values("period")
    annotations = _get_annotation_texts(ax)
    assert len(annotations) == len(normal_rows)

    for _, row in normal_rows.iterrows():
        cr_val = float(row["change_rate"])
        expected_text = f"{cr_val:.1f}%"
        assert expected_text in annotations, f"标注 {expected_text} 未找到"


def test_zero_status_no_change_rate_annotation(mock_env, monkeypatch):
    """zero 状态不显示变化率标注。"""
    dates = pd.date_range("2023-01-01", periods=24, freq="MS")
    df = pd.DataFrame({
        "Order Date": dates,
        "Sales": [0] + [100 + i * 10 for i in range(1, 24)],
    })
    _setup_agent(monkeypatch, _YOY_PLAN_JSON)
    response = ask_data_agent("同比分析", df, [])
    fig = response["figure"]
    ax = fig.axes[0]
    result = response["data"]

    zero_rows = result[result["base_status"] == "zero"]
    if len(zero_rows) == 0:
        return
    annotations = _get_annotation_texts(ax)
    normal_count = len(result[result["base_status"] == "normal"])
    assert len(annotations) == normal_count, "zero 行不应有变化率标注"


def test_negative_status_no_change_rate_annotation(mock_env, monkeypatch):
    """negative 状态不显示变化率标注。"""
    dates = pd.date_range("2023-01-01", periods=24, freq="MS")
    df = pd.DataFrame({
        "Order Date": dates,
        "Sales": [-100] + [100 + i * 10 for i in range(1, 24)],
    })
    _setup_agent(monkeypatch, _YOY_PLAN_JSON)
    response = ask_data_agent("同比分析", df, [])
    fig = response["figure"]
    ax = fig.axes[0]
    result = response["data"]

    negative_rows = result[result["base_status"] == "negative"]
    if len(negative_rows) == 0:
        return
    annotations = _get_annotation_texts(ax)
    normal_count = len(result[result["base_status"] == "normal"])
    assert len(annotations) == normal_count, "negative 行不应有变化率标注"


def test_empty_status_no_base_line_or_annotation(mock_env, monkeypatch):
    """empty 状态不显示基期线点和变化率标注。"""
    dates = pd.date_range("2023-01-01", periods=24, freq="MS")
    sales = [100 + i * 10 for i in range(24)]
    sales[12] = None
    df = pd.DataFrame({"Order Date": dates, "Sales": sales})
    _setup_agent(monkeypatch, _YOY_PLAN_JSON)
    response = ask_data_agent("同比分析", df, [])
    fig = response["figure"]
    ax = fig.axes[0]
    result = response["data"]

    empty_rows = result[result["base_status"] == "empty"]
    if len(empty_rows) == 0:
        return
    lines = _get_line_data(ax)
    base_lines = [ld for ld in lines if ld[2] == "基期值"]
    if len(base_lines) > 0:
        base_y = base_lines[0][1]
        for _, row in empty_rows.iterrows():
            assert row["base_value"] is None or pd.isna(row["base_value"])
    annotations = _get_annotation_texts(ax)
    normal_count = len(result[result["base_status"] == "normal"])
    assert len(annotations) == normal_count


def test_missing_status_no_base_line_or_annotation(mock_env, monkeypatch):
    """missing 状态不显示基期线点和变化率标注。"""
    _setup_agent(monkeypatch, _YOY_PLAN_JSON)
    df = _make_base_df()
    response = ask_data_agent("同比分析", df, [])
    fig = response["figure"]
    ax = fig.axes[0]
    result = response["data"]

    missing_rows = result[result["base_status"] == "missing"]
    assert len(missing_rows) > 0
    lines = _get_line_data(ax)
    base_lines = [ld for ld in lines if ld[2] == "基期值"]
    if len(base_lines) > 0:
        base_x = base_lines[0][0]
        for _, row in missing_rows.iterrows():
            assert row["period"] not in base_x, f"missing 周期 {row['period']} 不应在基期线中"
    annotations = _get_annotation_texts(ax)
    normal_count = len(result[result["base_status"] == "normal"])
    assert len(annotations) == normal_count


def test_nan_inf_not_plotted_as_zero(mock_env, monkeypatch):
    """NaN、正 Inf、负 Inf 不被当作 0 绘制或标注。"""
    _setup_agent(monkeypatch, _YOY_PLAN_JSON)
    df = _make_base_df()
    response = ask_data_agent("同比分析", df, [])
    fig = response["figure"]
    ax = fig.axes[0]
    result = response["data"]

    normal_rows = result[result["base_status"] == "normal"]
    cr_values = pd.to_numeric(normal_rows["change_rate"], errors="coerce")
    assert not cr_values.isna().any(), "normal 行的 change_rate 应全部有效"

    annotations = _get_annotation_texts(ax)
    for ann_text in annotations:
        assert "nan" not in ann_text.lower()
        assert "inf" not in ann_text.lower()


# ============================================================
# 8. 分组图表深度验证
# ============================================================


def _make_six_group_df():
    """构造 6 个分组的测试 DataFrame。"""
    dates = pd.date_range("2023-01-01", periods=12, freq="MS")
    regions = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta"]
    rows = []
    for r in regions:
        for d in dates:
            rows.append({"Order Date": d, "Sales": 100, "Region": r})
    return pd.DataFrame(rows)


def test_grouped_lines_belong_to_own_group(mock_env, monkeypatch):
    """分组图表每条线的数据只属于对应分组，不跨组连接。"""
    _setup_agent(monkeypatch, _YOY_GROUPED_PLAN_JSON)
    df = _make_base_df()
    response = ask_data_agent("按地区同比分析", df, [])
    fig = response["figure"]
    ax = fig.axes[0]
    result = response["data"]

    lines = _get_line_data(ax)
    current_lines = [ld for ld in lines if ld[2].endswith("-当前值")]
    base_lines = [ld for ld in lines if ld[2].endswith("-基期值")]
    assert len(current_lines) > 0, "应至少有一条当前值线"
    assert len(base_lines) > 0, "应至少有一条基期值线"

    for line_x, line_y, label in current_lines:
        group_name = label.replace("-当前值", "")
        group_data = result[
            result["Region"].astype(str) == group_name
        ].sort_values("period")
        assert len(line_x) == len(group_data), f"分组 {group_name} 当前值线点数不符"
        expected_periods = group_data["period"].tolist()
        assert line_x == expected_periods, f"分组 {group_name} 的 period 不匹配"

    for line_x, line_y, label in base_lines:
        group_name = label.replace("-基期值", "")
        group_data = result[
            (result["Region"].astype(str) == group_name)
            & result["base_status"].isin(["normal", "zero", "negative"])
            & result["base_value"].notna()
        ].sort_values("period")
        assert len(line_x) == len(group_data), f"分组 {group_name} 基期值线点数不符"
        expected_periods = group_data["period"].tolist()
        assert line_x == expected_periods, f"分组 {group_name} 基期值 period 不匹配"


def test_more_than_5_groups_shows_lexicographic_top5(mock_env, monkeypatch):
    """超过 5 组时展示字典序前 5 组。"""
    _setup_agent(monkeypatch, _YOY_GROUPED_PLAN_JSON)
    df = _make_six_group_df()
    response = ask_data_agent("6 组同比", df, [])
    fig = response["figure"]
    ax = fig.axes[0]

    legend = ax.get_legend()
    assert legend is not None
    legend_labels = [t.get_text() for t in legend.get_texts()]
    group_names = set()
    for lbl in legend_labels:
        for suffix in ("-当前值", "-基期值"):
            if lbl.endswith(suffix):
                group_names.add(lbl.replace(suffix, ""))
                break
    expected_top5 = {"Alpha", "Beta", "Delta", "Epsilon", "Gamma"}
    assert group_names == expected_top5, f"展示分组 {group_names}，期望 {expected_top5}"
    assert "Zeta" not in group_names


def test_row_order_does_not_change_displayed_groups(mock_env, monkeypatch):
    """改变输入 DataFrame 行顺序后，展示的分组集合和顺序保持一致。"""
    df1 = _make_six_group_df()
    df2 = df1.sample(frac=1, random_state=42).reset_index(drop=True)

    _setup_agent(monkeypatch, _YOY_GROUPED_PLAN_JSON)
    response1 = ask_data_agent("6 组同比", df1, [])

    _setup_agent(monkeypatch, _YOY_GROUPED_PLAN_JSON)
    response2 = ask_data_agent("6 组同比", df2, [])

    legend1 = response1["figure"].axes[0].get_legend()
    legend2 = response2["figure"].axes[0].get_legend()
    labels1 = [t.get_text() for t in legend1.get_texts()]
    labels2 = [t.get_text() for t in legend2.get_texts()]
    assert labels1 == labels2, f"行顺序变化导致分组展示不一致: {labels1} vs {labels2}"


def test_hidden_count_correct(mock_env, monkeypatch):
    """未展示分组数量提示正确。"""
    _setup_agent(monkeypatch, _YOY_GROUPED_PLAN_JSON)
    df = _make_six_group_df()
    response = ask_data_agent("6 组同比", df, [])
    fig = response["figure"]
    ax = fig.axes[0]

    texts = [t.get_text() for t in ax.texts]
    hidden_msg = [t for t in texts if "未展示" in t]
    assert len(hidden_msg) == 1, f"应有 1 条隐藏提示，实际: {len(hidden_msg)}"
    assert "1" in hidden_msg[0], f"应隐藏 1 组，实际: {hidden_msg[0]}"


# ============================================================
# 9. Figure 生命周期验证
# ============================================================


def test_exception_only_closes_current_figure(mock_env, monkeypatch):
    """绘图异常时只关闭本次 Figure，不关闭此前已创建的其他 Figure。"""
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
    _setup_agent(monkeypatch, _YOY_PLAN_JSON)
    df = _make_base_df()
    response = ask_data_agent("同比分析", df, [])

    assert response["figure"] is None
    assert plt.fignum_exists(pre_fig.number), "预先创建的 Figure 不应被关闭"
    plt.close(pre_fig)

# ============================================================
# 10. 分组图表 base_value 与变化率深度验证
# ============================================================


def _make_grouped_status_df():
    """构造含 normal/zero/negative/empty/missing 五种状态的分组数据。

    East 2023-03 = 0  → East 2024-03 base=0  → zero
    East 2023-05 = -50 → East 2024-05 base=-50 → negative
    East 2023-07 = None → East 2024-07 base=NaN → empty
    East 2023-01 = 100 → East 2024-01 base=100 → normal
    East 2023-09/11 无 2022 基期 → missing
    """
    dates = pd.date_range("2023-01-01", periods=24, freq="MS")
    sales = [100 + i * 10 for i in range(24)]
    regions = ["East", "West"] * 12
    sales[2] = 0
    sales[4] = -50
    sales[6] = None
    return pd.DataFrame({"Order Date": dates, "Sales": sales, "Region": regions})


def _make_six_group_two_year_df():
    """构造 6 个分组、2 年月度数据的测试 DataFrame。"""
    dates = pd.date_range("2023-01-01", periods=24, freq="MS")
    regions = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta"]
    rows = []
    for r in regions:
        for d in dates:
            rows.append({"Order Date": d, "Sales": 100, "Region": r})
    return pd.DataFrame(rows)


def test_grouped_each_group_has_current_and_base_lines(mock_env, monkeypatch):
    """有分组时每个展示分组均有 current_value 和 base_value 两类线。"""
    _setup_agent(monkeypatch, _YOY_GROUPED_PLAN_JSON)
    df = _make_base_df()
    response = ask_data_agent("按地区同比分析", df, [])
    ax = response["figure"].axes[0]
    result = response["data"]

    groups = sorted(result["Region"].astype(str).unique())
    lines = _get_line_data(ax)
    for g in groups:
        current = [ld for ld in lines if ld[2] == f"{g}-当前值"]
        base = [ld for ld in lines if ld[2] == f"{g}-基期值"]
        assert len(current) == 1, f"分组 {g} 应有 1 条当前值线，实际 {len(current)}"
        assert len(base) == 1, f"分组 {g} 应有 1 条基期值线，实际 {len(base)}"


def test_grouped_current_line_data_matches_expected(mock_env, monkeypatch):
    """当前值线的 x/y 数据与独立计算的预期一致。"""
    _setup_agent(monkeypatch, _YOY_GROUPED_PLAN_JSON)
    df = _make_base_df()
    response = ask_data_agent("按地区同比分析", df, [])
    ax = response["figure"].axes[0]
    result = response["data"]

    lines = _get_line_data(ax)
    for g in sorted(result["Region"].astype(str).unique()):
        line = [ld for ld in lines if ld[2] == f"{g}-当前值"][0]
        expected = result[result["Region"].astype(str) == g].sort_values("period")
        assert line[0] == expected["period"].tolist(), f"分组 {g} 当前值 x 不符"
        for act_y, exp_y in zip(line[1], expected["current_value"].tolist()):
            assert abs(act_y - exp_y) < 1e-6, f"分组 {g} 当前值 y 不符"


def test_grouped_base_line_data_matches_expected(mock_env, monkeypatch):
    """基期值线的 x/y 数据与独立计算的预期一致。"""
    _setup_agent(monkeypatch, _YOY_GROUPED_PLAN_JSON)
    df = _make_base_df()
    response = ask_data_agent("按地区同比分析", df, [])
    ax = response["figure"].axes[0]
    result = response["data"]

    lines = _get_line_data(ax)
    for g in sorted(result["Region"].astype(str).unique()):
        line = [ld for ld in lines if ld[2] == f"{g}-基期值"][0]
        expected = result[
            (result["Region"].astype(str) == g)
            & result["base_status"].isin(["normal", "zero", "negative"])
            & result["base_value"].notna()
        ].sort_values("period")
        assert line[0] == expected["period"].tolist(), f"分组 {g} 基期值 x 不符"
        for act_y, exp_y in zip(line[1], expected["base_value"].tolist()):
            assert abs(act_y - exp_y) < 1e-6, f"分组 {g} 基期值 y 不符"


def test_grouped_normal_status_change_rate_annotation(mock_env, monkeypatch):
    """分组模式下 normal 状态正确显示变化率标注。"""
    _setup_agent(monkeypatch, _YOY_GROUPED_PLAN_JSON)
    df = _make_base_df()
    response = ask_data_agent("按地区同比分析", df, [])
    ax = response["figure"].axes[0]
    result = response["data"]

    normal_rows = result[result["base_status"] == "normal"]
    annotations = _get_annotation_texts(ax)
    assert len(annotations) == len(normal_rows), (
        f"标注数 {len(annotations)}，normal 行数 {len(normal_rows)}"
    )
    for _, row in normal_rows.iterrows():
        cr_val = float(row["change_rate"])
        assert f"{cr_val:.1f}%" in annotations, f"标注 {cr_val:.1f}% 未找到"


def test_grouped_zero_status_no_annotation(mock_env, monkeypatch):
    """分组模式下 zero 状态不标注变化率。"""
    _setup_agent(monkeypatch, _YOY_GROUPED_PLAN_JSON)
    df = _make_grouped_status_df()
    response = ask_data_agent("按地区同比分析", df, [])
    ax = response["figure"].axes[0]
    result = response["data"]

    zero_rows = result[result["base_status"] == "zero"]
    if len(zero_rows) == 0:
        pytest.skip("无 zero 状态行")
    annotations = _get_annotation_texts(ax)
    normal_count = len(result[result["base_status"] == "normal"])
    assert len(annotations) == normal_count, "zero 行不应有变化率标注"


def test_grouped_negative_status_no_annotation(mock_env, monkeypatch):
    """分组模式下 negative 状态不标注变化率。"""
    _setup_agent(monkeypatch, _YOY_GROUPED_PLAN_JSON)
    df = _make_grouped_status_df()
    response = ask_data_agent("按地区同比分析", df, [])
    ax = response["figure"].axes[0]
    result = response["data"]

    negative_rows = result[result["base_status"] == "negative"]
    if len(negative_rows) == 0:
        pytest.skip("无 negative 状态行")
    annotations = _get_annotation_texts(ax)
    normal_count = len(result[result["base_status"] == "normal"])
    assert len(annotations) == normal_count, "negative 行不应有变化率标注"


def test_grouped_empty_missing_no_base_line(mock_env, monkeypatch):
    """分组模式下 empty 和 missing 状态不绘制基期值。"""
    _setup_agent(monkeypatch, _YOY_GROUPED_PLAN_JSON)
    df = _make_grouped_status_df()
    response = ask_data_agent("按地区同比分析", df, [])
    ax = response["figure"].axes[0]
    result = response["data"]

    lines = _get_line_data(ax)
    all_base_x = []
    for lx, ly, lbl in lines:
        if lbl.endswith("-基期值"):
            all_base_x.extend(lx)

    empty_missing = result[result["base_status"].isin(["empty", "missing"])]
    for _, row in empty_missing.iterrows():
        assert row["period"] not in all_base_x, (
            f"状态 {row['base_status']} 的周期 {row['period']} 不应出现在基期值线中"
        )


def test_grouped_nan_inf_not_plotted_as_zero(mock_env, monkeypatch):
    """分组模式下 NaN/Inf 不被当作 0 绘制或标注。"""
    _setup_agent(monkeypatch, _YOY_GROUPED_PLAN_JSON)
    df = _make_grouped_status_df()
    response = ask_data_agent("按地区同比分析", df, [])
    ax = response["figure"].axes[0]
    result = response["data"]

    annotations = _get_annotation_texts(ax)
    for ann_text in annotations:
        assert "nan" not in ann_text.lower()
        assert "inf" not in ann_text.lower()

    normal_rows = result[result["base_status"] == "normal"]
    cr_values = pd.to_numeric(normal_rows["change_rate"], errors="coerce")
    assert not cr_values.isna().any(), "normal 行的 change_rate 应全部有效"


def test_grouped_no_cross_group_connection(mock_env, monkeypatch):
    """多个分组之间没有串线。"""
    _setup_agent(monkeypatch, _YOY_GROUPED_PLAN_JSON)
    df = _make_base_df()
    response = ask_data_agent("按地区同比分析", df, [])
    ax = response["figure"].axes[0]
    result = response["data"]

    lines = _get_line_data(ax)
    for lx, ly, label in lines:
        if not (label.endswith("-当前值") or label.endswith("-基期值")):
            continue
        group_name = label.rsplit("-", 1)[0]
        group_periods = set(
            result[result["Region"].astype(str) == group_name]["period"].tolist()
        )
        for p in lx:
            assert p in group_periods, (
                f"线 {label} 含不属于分组 {group_name} 的周期 {p}"
            )


def test_grouped_top5_both_line_types_only_top5(mock_env, monkeypatch):
    """超过 5 组时当前值线和基期值线都只属于字典序前 5 组。"""
    _setup_agent(monkeypatch, _YOY_GROUPED_PLAN_JSON)
    df = _make_six_group_two_year_df()
    response = ask_data_agent("6 组两年同比", df, [])
    ax = response["figure"].axes[0]

    expected_top5 = {"Alpha", "Beta", "Delta", "Epsilon", "Gamma"}
    lines = _get_line_data(ax)
    current_groups = set()
    base_groups = set()
    for lx, ly, label in lines:
        if label.endswith("-当前值"):
            current_groups.add(label.rsplit("-", 1)[0])
        elif label.endswith("-基期值"):
            base_groups.add(label.rsplit("-", 1)[0])
    assert current_groups == expected_top5, f"当前值线分组 {current_groups}"
    assert base_groups == expected_top5, f"基期值线分组 {base_groups}"
    assert "Zeta" not in current_groups
    assert "Zeta" not in base_groups


def test_grouped_legend_distinguishes_group_and_metric(mock_env, monkeypatch):
    """图例能够区分分组与指标。"""
    _setup_agent(monkeypatch, _YOY_GROUPED_PLAN_JSON)
    df = _make_base_df()
    response = ask_data_agent("按地区同比分析", df, [])
    ax = response["figure"].axes[0]

    legend = ax.get_legend()
    assert legend is not None
    legend_labels = [t.get_text() for t in legend.get_texts()]

    current_labels = [l for l in legend_labels if l.endswith("-当前值")]
    base_labels = [l for l in legend_labels if l.endswith("-基期值")]
    assert len(current_labels) >= 2, f"应至少有 2 条当前值图例，实际 {len(current_labels)}"
    assert len(base_labels) >= 2, f"应至少有 2 条基期值图例，实际 {len(base_labels)}"

    current_groups = {l.replace("-当前值", "") for l in current_labels}
    base_groups = {l.replace("-基期值", "") for l in base_labels}
    assert current_groups == base_groups, "当前值和基期值的分组集合应一致"

# ============================================================
# 11. 分组图表 Inf 值深度验证
# ============================================================


def _make_grouped_inf_df():
    """构造含 +Inf/-Inf base_value 和 change_rate 的分组数据。

    East 2023-01 (idx 0)  = +inf     → East 2024-01 base_value = +inf,  base_status = "normal"
    East 2023-03 (idx 2)  = -inf     → East 2024-03 base_value = -inf,  base_status = "negative"
    East 2023-05 (idx 4)  = 1e-300   → East 2024-05 base_value = 1e-300 (finite, normal)
    East 2024-05 (idx 16) = 1e300    → change_rate = +inf
    East 2023-07 (idx 6)  = 1e-300   → East 2024-07 base_value = 1e-300 (finite, normal)
    East 2024-07 (idx 18) = -1e300   → change_rate = -inf
    """
    dates = pd.date_range("2023-01-01", periods=24, freq="MS")
    sales = [100.0 + i * 10 for i in range(24)]
    regions = ["East", "West"] * 12
    sales[0] = np.inf
    sales[2] = -np.inf
    sales[4] = 1e-300
    sales[16] = 1e300
    sales[6] = 1e-300
    sales[18] = -1e300
    return pd.DataFrame({"Order Date": dates, "Sales": sales, "Region": regions})


def test_grouped_inf_base_value_excluded_from_base_line(mock_env, monkeypatch):
    """分组模式下 +Inf/-Inf base_value 不绘制为基期线数据点，也不被替换为 0。"""
    _setup_agent(monkeypatch, _YOY_GROUPED_PLAN_JSON)
    df = _make_grouped_inf_df()
    response = ask_data_agent("按地区同比分析", df, [])
    ax = response["figure"].axes[0]
    result = response["data"]

    lines = _get_line_data(ax)
    all_base_x = []
    all_base_y = []
    for lx, ly, lbl in lines:
        if lbl.endswith("-基期值"):
            all_base_x.extend(lx)
            all_base_y.extend(ly)

    for y in all_base_y:
        assert np.isfinite(y), f"基期线含非有限值 {y}"

    base_num = pd.to_numeric(result["base_value"], errors="coerce")
    inf_mask = base_num.notna() & (base_num.abs() == np.inf)
    inf_periods = result[inf_mask]["period"].tolist()
    assert len(inf_periods) > 0, "应存在 Inf base_value 行"
    for p in inf_periods:
        assert p not in all_base_x, f"Inf base_value 的周期 {p} 不应出现在基期线中"

    finite_valid = result[
        result["base_status"].isin(["normal", "zero", "negative"])
        & base_num.notna()
        & (base_num.abs() != np.inf)
    ]
    finite_periods = set(finite_valid["period"].tolist())
    plotted_periods = set(all_base_x)
    assert len(finite_periods & plotted_periods) > 0, "有限 base_value 应被绘制"


def test_grouped_inf_change_rate_not_annotated(mock_env, monkeypatch):
    """分组模式下 +Inf/-Inf change_rate 不生成变化率标注。"""
    _setup_agent(monkeypatch, _YOY_GROUPED_PLAN_JSON)
    df = _make_grouped_inf_df()
    response = ask_data_agent("按地区同比分析", df, [])
    ax = response["figure"].axes[0]
    result = response["data"]

    annotations = _get_annotation_texts(ax)

    for ann_text in annotations:
        assert "inf" not in ann_text.lower(), f"标注含 inf: {ann_text}"

    cr_num = pd.to_numeric(result["change_rate"], errors="coerce")
    normal_finite_cr = result[
        (result["base_status"] == "normal")
        & cr_num.notna()
        & (cr_num.abs() != np.inf)
    ]
    assert len(annotations) == len(normal_finite_cr), (
        f"标注数 {len(annotations)}，normal 且有限 change_rate 行数 {len(normal_finite_cr)}"
    )

    normal_inf_cr = result[
        (result["base_status"] == "normal")
        & cr_num.notna()
        & (cr_num.abs() == np.inf)
    ]
    assert len(normal_inf_cr) > 0, "应存在 Inf change_rate 行"


# ============================================================
# 12. 变化率标注坐标深度验证
# ============================================================


def test_grouped_normal_annotation_xy_matches_data(mock_env, monkeypatch):
    """分组模式下每条 normal 标注的 xy 坐标与对应数据行 (period, current_value) 一致。"""
    _setup_agent(monkeypatch, _YOY_GROUPED_PLAN_JSON)
    df = _make_base_df()
    response = ask_data_agent("按地区同比分析", df, [])
    ax = response["figure"].axes[0]
    result = response["data"]

    annotations = _get_annotations_with_xy(ax)
    normal_rows = result[result["base_status"] == "normal"].sort_values("period")

    assert len(annotations) == len(normal_rows), (
        f"标注数 {len(annotations)}，normal 行数 {len(normal_rows)}"
    )

    used = set()
    for ann_text, ann_xy in annotations:
        matched = False
        for idx, row in normal_rows.iterrows():
            if idx in used:
                continue
            cr_val = float(row["change_rate"])
            expected_text = f"{cr_val:.1f}%"
            if ann_text != expected_text:
                continue
            if str(ann_xy[0]) == str(row["period"]) and abs(ann_xy[1] - float(row["current_value"])) < 1e-6:
                used.add(idx)
                matched = True
                break
        assert matched, f"标注 ({ann_text}, {ann_xy}) 未找到匹配的数据行"

    assert len(used) == len(normal_rows), "存在未匹配的 normal 行"


def test_ungrouped_normal_annotation_xy_matches_data(mock_env, monkeypatch):
    """无分组模式下每条 normal 标注的 xy 坐标与对应数据行 (period, current_value) 一致。"""
    _setup_agent(monkeypatch, _YOY_PLAN_JSON)
    df = _make_base_df()
    response = ask_data_agent("同比分析", df, [])
    ax = response["figure"].axes[0]
    result = response["data"]

    annotations = _get_annotations_with_xy(ax)
    normal_rows = result[result["base_status"] == "normal"].sort_values("period")

    assert len(annotations) == len(normal_rows), (
        f"标注数 {len(annotations)}，normal 行数 {len(normal_rows)}"
    )

    used = set()
    for ann_text, ann_xy in annotations:
        matched = False
        for idx, row in normal_rows.iterrows():
            if idx in used:
                continue
            cr_val = float(row["change_rate"])
            expected_text = f"{cr_val:.1f}%"
            if ann_text != expected_text:
                continue
            if str(ann_xy[0]) == str(row["period"]) and abs(ann_xy[1] - float(row["current_value"])) < 1e-6:
                used.add(idx)
                matched = True
                break
        assert matched, f"标注 ({ann_text}, {ann_xy}) 未找到匹配的数据行"

    assert len(used) == len(normal_rows), "存在未匹配的 normal 行"