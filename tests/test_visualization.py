import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from src.visualization import (
    create_figure,
    _create_date_groupby_figure,
    _create_anomaly_detection_figure,
    _create_period_comparison_figure,
    _create_groupby_agg_figure,
    _create_groupby_nunique_topn_figure,
)


def _is_figure(fig):
    return isinstance(fig, plt.Figure)


def _make_date_groupby_df():
    return pd.DataFrame({"year": [2021, 2022, 2023], "Sales": [100, 200, 150]})


def _make_date_groupby_params(agg="sum", col="Sales"):
    return {"granularity": "year", "agg": agg, "column": col}


def _make_anomaly_df():
    return pd.DataFrame({
        "period": ["2021", "2022", "2023"],
        "current_value": [100, 300, 80],
        "is_anomaly": [False, True, True],
        "anomaly_type": [None, "spike", "drop"],
        "change_rate": [None, 200.0, -60.0],
    })


def _make_anomaly_params(group_by=None, include_normal=True):
    p = {"column": "Sales", "include_normal": include_normal}
    if group_by is not None:
        p["group_by"] = group_by
    return p


def _make_period_comparison_df():
    return pd.DataFrame({
        "period": ["2021", "2022", "2023"],
        "current_value": [100, 120, 90],
        "base_value": [80, 100, 120],
        "change_rate": [25.0, 20.0, -25.0],
        "base_status": ["normal", "normal", "normal"],
    })


def _make_period_comparison_params(group_by=None):
    p = {"column": "Sales"}
    if group_by is not None:
        p["group_by"] = group_by
    return p


def _make_groupby_agg_df():
    return pd.DataFrame({"地区": ["华东", "华北", "华南"], "Sales": [1000, 800, 600]})


def _make_groupby_agg_params(agg="sum", col="Sales", group_by=None, sort=None):
    p = {"agg": agg, "column": col}
    p["group_by"] = group_by if group_by is not None else ["地区"]
    if sort is not None:
        p["sort"] = sort
    return p


def _make_groupby_nunique_df():
    return pd.DataFrame({"地区": ["华东", "华北", "华南"], "客户ID_nunique": [10, 8, 5]})


def _make_groupby_nunique_params(count_column="客户ID", top_n=5, group_by=None):
    return {
        "count_column": count_column,
        "top_n": top_n,
        "group_by": group_by if group_by is not None else ["地区"],
    }


class TestDateGroupbyAggBaseline:
    def test_date_groupby_agg_line_chart(self):
        fig = _create_date_groupby_figure(_make_date_groupby_df(), _make_date_groupby_params())
        assert _is_figure(fig)

    def test_date_groupby_agg_title_and_labels(self):
        fig = _create_date_groupby_figure(_make_date_groupby_df(), _make_date_groupby_params())
        ax = fig.axes[0]
        assert ax.get_title() == "按year趋势图"
        assert ax.get_xlabel() == "year"
        assert ax.get_ylabel() == "Sales"

    def test_date_groupby_agg_markers(self):
        fig = _create_date_groupby_figure(_make_date_groupby_df(), _make_date_groupby_params())
        ax = fig.axes[0]
        line = ax.get_lines()[0]
        assert line.get_marker() == "o"


class TestAnomalyDetectionBaseline:
    def test_anomaly_detection_with_normal(self):
        fig = _create_anomaly_detection_figure(_make_anomaly_df(), _make_anomaly_params())
        assert _is_figure(fig)
        ax = fig.axes[0]
        assert ax.get_title() == "异常检测趋势图"

    def test_anomaly_detection_only_anomaly(self):
        fig = _create_anomaly_detection_figure(_make_anomaly_df(), _make_anomaly_params(include_normal=False))
        assert _is_figure(fig)

    def test_anomaly_detection_multi_group(self):
        df = pd.DataFrame({
            "period": ["2021", "2021", "2022", "2022"],
            "current_value": [100, 200, 150, 300],
            "is_anomaly": [False, True, False, True],
            "anomaly_type": [None, "spike", None, "spike"],
            "change_rate": [None, 100.0, None, 100.0],
            "group": ["A", "A", "B", "B"],
        })
        params = {"column": "Sales", "include_normal": True, "group_by": ["group"]}
        fig = _create_anomaly_detection_figure(df, params)
        assert _is_figure(fig)

    def test_anomaly_detection_annotations(self):
        fig = _create_anomaly_detection_figure(_make_anomaly_df(), _make_anomaly_params(include_normal=False))
        assert _is_figure(fig)
        ax = fig.axes[0]
        assert len(ax.texts) > 0 or len(ax.collections) > 0

    def test_anomaly_detection_hidden_count(self):
        groups = [f"G{i}" for i in range(8)]
        rows = []
        for g in groups:
            for p in ["2021", "2022"]:
                rows.append({"period": p, "current_value": 100, "is_anomaly": True,
                             "anomaly_type": "spike", "change_rate": 100.0, "group": g})
        df = pd.DataFrame(rows)
        params = {"column": "Sales", "include_normal": True, "group_by": ["group"]}
        fig = _create_anomaly_detection_figure(df, params)
        assert _is_figure(fig)
        ax = fig.axes[0]
        has_hidden_text = any("未展示" in t.get_text() for t in ax.texts)
        assert has_hidden_text


class TestPeriodComparisonBaseline:
    def test_period_comparison_no_group(self):
        fig = _create_period_comparison_figure(_make_period_comparison_df(), _make_period_comparison_params())
        assert _is_figure(fig)
        ax = fig.axes[0]
        assert ax.get_title() == "同比/环比分析"

    def test_period_comparison_with_group(self):
        df = _make_period_comparison_df().assign(group=["A", "A", "B"])
        fig = _create_period_comparison_figure(df, _make_period_comparison_params(group_by=["group"]))
        assert _is_figure(fig)

    def test_period_comparison_change_rate(self):
        fig = _create_period_comparison_figure(_make_period_comparison_df(), _make_period_comparison_params())
        assert _is_figure(fig)
        ax = fig.axes[0]
        assert len(ax.texts) > 0

    def test_period_comparison_base_line(self):
        fig = _create_period_comparison_figure(_make_period_comparison_df(), _make_period_comparison_params())
        assert _is_figure(fig)
        ax = fig.axes[0]
        assert len(ax.get_lines()) > 0


class TestCreateFigureDispatch:
    def test_create_figure_aggregate_returns_none(self):
        result = create_figure("aggregate", pd.DataFrame({"a": [1]}), {"column": "a", "agg": "sum"})
        assert result is None

    def test_create_figure_empty_df_returns_none(self):
        for op in ["date_groupby_agg", "anomaly_detection", "period_comparison", "groupby_agg", "groupby_nunique_topn"]:
            result = create_figure(op, pd.DataFrame(), {"column": "x", "agg": "sum", "group_by": ["g"], "count_column": "c", "top_n": 5, "granularity": "year"})
            assert result is None

    def test_create_figure_unknown_operation(self):
        result = create_figure("unknown_op", pd.DataFrame({"a": [1]}), {})
        assert result is None

    def test_create_figure_dispatch(self):
        fig = create_figure("date_groupby_agg", _make_date_groupby_df(), _make_date_groupby_params())
        assert _is_figure(fig)
        fig2 = create_figure("groupby_agg", _make_groupby_agg_df(), _make_groupby_agg_params())
        assert _is_figure(fig2)

    def test_create_figure_none_on_exception(self):
        bad_df = pd.DataFrame({"wrong_col": [1, 2]})
        result = create_figure("date_groupby_agg", bad_df, _make_date_groupby_params())
        assert result is None

    def test_create_figure_period_comparison(self):
        fig = create_figure("period_comparison", _make_period_comparison_df(), _make_period_comparison_params())
        assert _is_figure(fig)

    def test_create_figure_anomaly_detection(self):
        fig = create_figure("anomaly_detection", _make_anomaly_df(), _make_anomaly_params())
        assert _is_figure(fig)

    def test_create_figure_date_groupby_agg(self):
        fig = create_figure("date_groupby_agg", _make_date_groupby_df(), _make_date_groupby_params())
        assert _is_figure(fig)


class TestDateGroupbySizeRegression:
    def test_date_groupby_size_figure(self):
        df = pd.DataFrame({"year": [2021, 2022, 2023], "记录数": [10, 20, 15]})
        params = {"granularity": "year", "agg": "size", "column": ""}
        fig = _create_date_groupby_figure(df, params)
        assert _is_figure(fig)
        ax = fig.axes[0]
        assert ax.get_ylabel() == "记录数"

    def test_date_groupby_count_figure(self):
        df = pd.DataFrame({"year": [2021, 2022, 2023], "Sales_count": [10, 20, 15]})
        params = {"granularity": "year", "agg": "count", "column": "Sales"}
        fig = _create_date_groupby_figure(df, params)
        assert _is_figure(fig)
        ax = fig.axes[0]
        assert ax.get_ylabel() == "Sales_count"

    def test_date_groupby_size_title(self):
        df = pd.DataFrame({"year": [2021, 2022], "记录数": [5, 10]})
        params = {"granularity": "year", "agg": "size", "column": ""}
        fig = _create_date_groupby_figure(df, params)
        ax = fig.axes[0]
        assert ax.get_title() == "按year趋势图"


class TestGroupbyAggChart:
    def test_groupby_agg_bar_chart(self):
        fig = _create_groupby_agg_figure(_make_groupby_agg_df(), _make_groupby_agg_params())
        assert _is_figure(fig)

    def test_groupby_agg_title_and_labels(self):
        fig = _create_groupby_agg_figure(_make_groupby_agg_df(), _make_groupby_agg_params())
        ax = fig.axes[0]
        assert ax.get_title() == "按地区统计 Sales（求和）"
        assert ax.get_xlabel() == "地区"
        assert ax.get_ylabel() == "Sales"

    def test_groupby_agg_multi_group_label(self):
        df = pd.DataFrame({"A": ["a1", "a2"], "B": ["b1", "b2"], "Sales": [100, 200]})
        params = _make_groupby_agg_params(group_by=["A", "B"])
        fig = _create_groupby_agg_figure(df, params)
        assert _is_figure(fig)
        ax = fig.axes[0]
        labels = [t.get_text() for t in ax.get_xticklabels()]
        assert "a1-b1" in labels

    def test_groupby_agg_size_label(self):
        df = pd.DataFrame({"地区": ["华东", "华北"], "记录数": [10, 20]})
        params = _make_groupby_agg_params(agg="size", col="", group_by=["地区"])
        fig = _create_groupby_agg_figure(df, params)
        assert _is_figure(fig)
        ax = fig.axes[0]
        assert ax.get_ylabel() == "记录数"

    def test_groupby_agg_top15_truncation(self):
        df = pd.DataFrame({"地区": [f"G{i}" for i in range(20)], "Sales": range(20)})
        fig = _create_groupby_agg_figure(df, _make_groupby_agg_params())
        assert _is_figure(fig)
        ax = fig.axes[0]
        has_hidden = any("未展示" in t.get_text() for t in ax.texts)
        assert has_hidden

    def test_groupby_agg_long_label_rotation(self):
        long_label = "X" * 25
        df = pd.DataFrame({"地区": [long_label, "short"], "Sales": [100, 200]})
        fig = _create_groupby_agg_figure(df, _make_groupby_agg_params())
        assert _is_figure(fig)
        ax = fig.axes[0]
        for label in ax.get_xticklabels():
            if label.get_text() == long_label:
                assert label.get_rotation() == 45

    def test_groupby_agg_sorted_by_result(self):
        df = pd.DataFrame({"地区": ["C", "A", "B"], "Sales": [300, 100, 200]})
        fig = _create_groupby_agg_figure(df, _make_groupby_agg_params())
        assert _is_figure(fig)
        ax = fig.axes[0]
        bars = ax.containers[0]
        heights = [b.get_height() for b in bars]
        assert heights == [300, 100, 200]

    def test_groupby_agg_sorted_by_group(self):
        df = pd.DataFrame({"地区": ["A", "B", "C"], "Sales": [100, 200, 300]})
        fig = _create_groupby_agg_figure(df, _make_groupby_agg_params())
        assert _is_figure(fig)
        ax = fig.axes[0]
        labels = [t.get_text() for t in ax.get_xticklabels()]
        assert labels == ["A", "B", "C"]

    def test_groupby_agg_no_sort_default(self):
        df = pd.DataFrame({"地区": ["B", "A", "C"], "Sales": [200, 100, 300]})
        fig = _create_groupby_agg_figure(df, _make_groupby_agg_params())
        assert _is_figure(fig)
        ax = fig.axes[0]
        labels = [t.get_text() for t in ax.get_xticklabels()]
        assert labels == ["B", "A", "C"]


class TestGroupbyNuniqueTopnChart:
    def test_groupby_nunique_topn_barh(self):
        fig = _create_groupby_nunique_topn_figure(_make_groupby_nunique_df(), _make_groupby_nunique_params())
        assert _is_figure(fig)

    def test_groupby_nunique_topn_sorted(self):
        df = pd.DataFrame({"地区": ["A", "B", "C"], "客户ID_nunique": [10, 8, 5]})
        fig = _create_groupby_nunique_topn_figure(df, _make_groupby_nunique_params())
        assert _is_figure(fig)
        ax = fig.axes[0]
        bars = ax.containers[0]
        widths = [b.get_width() for b in bars]
        assert widths == [10, 8, 5]

    def test_groupby_nunique_topn_top20_truncation(self):
        df = pd.DataFrame({"地区": [f"G{i}" for i in range(25)], "客户ID_nunique": range(25)})
        fig = _create_groupby_nunique_topn_figure(df, _make_groupby_nunique_params(top_n=25))
        assert _is_figure(fig)
        ax = fig.axes[0]
        has_truncation = any("仅展示" in t.get_text() for t in ax.texts)
        assert has_truncation

    def test_groupby_nunique_topn_column_name(self):
        df = pd.DataFrame({"地区": ["A", "B"], "客户ID_nunique": [5, 3]})
        fig = _create_groupby_nunique_topn_figure(df, _make_groupby_nunique_params())
        assert _is_figure(fig)
        ax = fig.axes[0]
        assert ax.get_xlabel() == "客户ID_nunique"

    def test_groupby_nunique_topn_title(self):
        df = pd.DataFrame({"地区": ["A", "B"], "客户ID_nunique": [5, 3]})
        fig = _create_groupby_nunique_topn_figure(df, _make_groupby_nunique_params(top_n=10))
        ax = fig.axes[0]
        assert ax.get_title() == "按地区统计客户ID唯一值 Top 10"


class TestExceptionHandling:
    def test_fig_groupby_agg_empty_result(self):
        df = pd.DataFrame({"地区": [], "Sales": []})
        result = _create_groupby_agg_figure(df, _make_groupby_agg_params())
        assert result is None

    def test_fig_date_groupby_agg_missing_column(self):
        df = pd.DataFrame({"wrong": [1, 2], "Sales": [100, 200]})
        result = _create_date_groupby_figure(df, _make_date_groupby_params())
        assert result is None

    def test_fig_period_comparison_missing_column(self):
        df = pd.DataFrame({"wrong": [1, 2]})
        result = _create_period_comparison_figure(df, _make_period_comparison_params())
        assert result is None

    def test_fig_anomaly_detection_no_anomaly(self):
        df = pd.DataFrame({
            "period": ["2021", "2022"],
            "current_value": [100, 200],
            "is_anomaly": [False, False],
            "anomaly_type": [None, None],
            "change_rate": [None, None],
        })
        fig = _create_anomaly_detection_figure(df, _make_anomaly_params())
        assert _is_figure(fig)

    def test_fig_groupby_nunique_topn_empty_result(self):
        df = pd.DataFrame({"地区": [], "客户ID_nunique": []})
        result = _create_groupby_nunique_topn_figure(df, _make_groupby_nunique_params())
        assert result is None

class TestGroupbyAggDynamicTitle:
    def test_groupby_agg_sum_title(self):
        df = pd.DataFrame({"地区": ["A", "B"], "Sales": [100, 200]})
        params = _make_groupby_agg_params(agg="sum", col="Sales")
        fig = _create_groupby_agg_figure(df, params)
        ax = fig.axes[0]
        assert ax.get_title() == "按地区统计 Sales（求和）"

    def test_groupby_agg_mean_title(self):
        df = pd.DataFrame({"地区": ["A", "B"], "Sales": [100, 200]})
        params = _make_groupby_agg_params(agg="mean", col="Sales")
        fig = _create_groupby_agg_figure(df, params)
        ax = fig.axes[0]
        assert ax.get_title() == "按地区统计 Sales（平均值）"

    def test_groupby_agg_count_title(self):
        df = pd.DataFrame({"地区": ["A", "B"], "Sales_count": [10, 20]})
        params = _make_groupby_agg_params(agg="count", col="Sales")
        fig = _create_groupby_agg_figure(df, params)
        ax = fig.axes[0]
        assert ax.get_title() == "按地区统计 Sales（计数）"

    def test_groupby_agg_size_title(self):
        df = pd.DataFrame({"地区": ["A", "B"], "记录数": [10, 20]})
        params = _make_groupby_agg_params(agg="size", col="", group_by=["地区"])
        fig = _create_groupby_agg_figure(df, params)
        ax = fig.axes[0]
        assert ax.get_title() == "按地区统计记录数"

    def test_groupby_agg_multi_group_title(self):
        df = pd.DataFrame({"A": ["a1", "a2"], "B": ["b1", "b2"], "Sales": [100, 200]})
        params = _make_groupby_agg_params(agg="sum", col="Sales", group_by=["A", "B"])
        fig = _create_groupby_agg_figure(df, params)
        ax = fig.axes[0]
        assert ax.get_title() == "按A-B统计 Sales（求和）"


class TestGroupbyNuniqueTopnDynamicTitle:
    def test_groupby_nunique_topn_title_with_group(self):
        df = pd.DataFrame({"地区": ["A", "B"], "客户ID_nunique": [10, 8]})
        fig = _create_groupby_nunique_topn_figure(df, _make_groupby_nunique_params(top_n=10))
        ax = fig.axes[0]
        assert ax.get_title() == "按地区统计客户ID唯一值 Top 10"

    def test_groupby_nunique_topn_multi_group_title(self):
        df = pd.DataFrame({"A": ["a1", "a2"], "B": ["b1", "b2"], "客户ID_nunique": [10, 8]})
        params = _make_groupby_nunique_params(top_n=5, group_by=["A", "B"])
        fig = _create_groupby_nunique_topn_figure(df, params)
        ax = fig.axes[0]
        assert ax.get_title() == "按A-B统计客户ID唯一值 Top 5"

    def test_groupby_nunique_topn_different_topn(self):
        df = pd.DataFrame({"地区": ["A", "B"], "订单编号_nunique": [10, 8]})
        params = _make_groupby_nunique_params(count_column="订单编号", top_n=20)
        fig = _create_groupby_nunique_topn_figure(df, params)
        ax = fig.axes[0]
        assert ax.get_title() == "按地区统计订单编号唯一值 Top 20"