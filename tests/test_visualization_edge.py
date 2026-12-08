import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from src.visualization import (
    create_figure,
    _create_groupby_agg_figure,
    _create_date_groupby_figure,
    _create_anomaly_detection_figure,
    _create_period_comparison_figure,
    _create_groupby_nunique_topn_figure,
)


def _is_figure(fig):
    return isinstance(fig, plt.Figure)


def _ga_params(agg="sum", col="Sales", group_by=None):
    return {"agg": agg, "column": col, "group_by": group_by or ["地区"]}


def _dga_params(agg="sum", col="Sales"):
    return {"granularity": "year", "agg": agg, "column": col}


def _ad_params(group_by=None, include_normal=True):
    p = {"column": "Sales", "include_normal": include_normal}
    if group_by is not None:
        p["group_by"] = group_by
    return p


def _pc_params(group_by=None):
    p = {"column": "Sales"}
    if group_by is not None:
        p["group_by"] = group_by
    return p


def _nunique_params(count_column="客户ID", top_n=5, group_by=None):
    return {"count_column": count_column, "top_n": top_n, "group_by": group_by or ["地区"]}


class TestEmptyDataFrame:
    def test_empty_df_groupby_agg(self):
        df = pd.DataFrame({"地区": pd.Series([], dtype=object), "Sales": pd.Series([], dtype=float)})
        assert _create_groupby_agg_figure(df, _ga_params()) is None

    def test_empty_df_date_groupby_agg(self):
        df = pd.DataFrame({"year": pd.Series([], dtype=int), "Sales": pd.Series([], dtype=float)})
        assert _create_date_groupby_figure(df, _dga_params()) is None

    def test_empty_df_anomaly_detection(self):
        df = pd.DataFrame({
            "period": pd.Series([], dtype=object),
            "current_value": pd.Series([], dtype=float),
            "is_anomaly": pd.Series([], dtype=bool),
            "anomaly_type": pd.Series([], dtype=object),
            "change_rate": pd.Series([], dtype=float),
        })
        assert _create_anomaly_detection_figure(df, _ad_params()) is None


class TestAllNaN:
    def test_all_nan_groupby_agg(self):
        df = pd.DataFrame({"地区": ["A", "B"], "Sales": [np.nan, np.nan]})
        fig = _create_groupby_agg_figure(df, _ga_params())
        assert _is_figure(fig)

    def test_all_nan_date_groupby_agg(self):
        df = pd.DataFrame({"year": [2021, 2022], "Sales": [np.nan, np.nan]})
        fig = _create_date_groupby_figure(df, _dga_params())
        assert _is_figure(fig)

    def test_all_nan_period_comparison(self):
        df = pd.DataFrame({
            "period": ["2021", "2022"],
            "current_value": [np.nan, np.nan],
            "base_value": [np.nan, np.nan],
            "change_rate": [np.nan, np.nan],
            "base_status": ["missing", "missing"],
        })
        fig = _create_period_comparison_figure(df, _pc_params())
        assert _is_figure(fig)


class TestSingleRow:
    def test_single_row_groupby_agg(self):
        df = pd.DataFrame({"地区": ["A"], "Sales": [100]})
        fig = _create_groupby_agg_figure(df, _ga_params())
        assert _is_figure(fig)

    def test_single_row_date_groupby_agg(self):
        df = pd.DataFrame({"year": [2021], "Sales": [100]})
        fig = _create_date_groupby_figure(df, _dga_params())
        assert _is_figure(fig)

    def test_single_row_groupby_nunique(self):
        df = pd.DataFrame({"地区": ["A"], "客户ID_nunique": [5]})
        fig = _create_groupby_nunique_topn_figure(df, _nunique_params())
        assert _is_figure(fig)


class TestNegativeValues:
    def test_negative_groupby_agg(self):
        df = pd.DataFrame({"地区": ["A", "B"], "Sales": [-100, -200]})
        fig = _create_groupby_agg_figure(df, _ga_params())
        assert _is_figure(fig)

    def test_negative_period_comparison(self):
        df = pd.DataFrame({
            "period": ["2021", "2022"],
            "current_value": [-100, -120],
            "base_value": [-80, -100],
            "change_rate": [25.0, 20.0],
            "base_status": ["normal", "normal"],
        })
        fig = _create_period_comparison_figure(df, _pc_params())
        assert _is_figure(fig)

    def test_negative_anomaly_detection(self):
        df = pd.DataFrame({
            "period": ["2021", "2022"],
            "current_value": [-100, -300],
            "is_anomaly": [False, True],
            "anomaly_type": [None, "drop"],
            "change_rate": [None, -200.0],
        })
        fig = _create_anomaly_detection_figure(df, _ad_params())
        assert _is_figure(fig)


class TestEmptyGroup:
    def test_empty_group_groupby_agg(self):
        df = pd.DataFrame({"地区": ["A", "B", "C"], "Sales": [100, 0, 200]})
        fig = _create_groupby_agg_figure(df, _ga_params())
        assert _is_figure(fig)

    def test_empty_group_date_groupby_agg(self):
        df = pd.DataFrame({"year": [2021, 2022, 2023], "Sales": [100, 0, 200]})
        fig = _create_date_groupby_figure(df, _dga_params())
        assert _is_figure(fig)

    def test_empty_group_period_comparison(self):
        df = pd.DataFrame({
            "period": ["2021", "2022", "2023"],
            "current_value": [100, 0, 200],
            "base_value": [80, 0, 150],
            "change_rate": [25.0, 0.0, 33.3],
            "base_status": ["normal", "zero", "normal"],
        })
        fig = _create_period_comparison_figure(df, _pc_params())
        assert _is_figure(fig)


class TestLongLabel:
    def test_long_label_groupby_agg(self):
        long_label = "这是一个非常长的分组标签名称用于测试旋转功能" + "X" * 30
        df = pd.DataFrame({"地区": [long_label, "short"], "Sales": [100, 200]})
        fig = _create_groupby_agg_figure(df, _ga_params())
        assert _is_figure(fig)

    def test_long_label_groupby_nunique(self):
        long_label = "这是一个非常长的分组标签名称用于测试旋转功能" + "X" * 30
        df = pd.DataFrame({"地区": [long_label, "short"], "客户ID_nunique": [10, 5]})
        fig = _create_groupby_nunique_topn_figure(df, _nunique_params())
        assert _is_figure(fig)

    def test_long_label_period_comparison(self):
        df = pd.DataFrame({
            "period": ["2021", "2022"],
            "current_value": [100, 200],
            "base_value": [80, 150],
            "change_rate": [25.0, 33.3],
            "base_status": ["normal", "normal"],
        })
        fig = _create_period_comparison_figure(df, _pc_params())
        assert _is_figure(fig)


class TestExtremeValue:
    def test_extreme_value_groupby_agg(self):
        df = pd.DataFrame({"地区": ["A", "B"], "Sales": [1e15, -1e15]})
        fig = _create_groupby_agg_figure(df, _ga_params())
        assert _is_figure(fig)

    def test_extreme_value_anomaly_detection(self):
        df = pd.DataFrame({
            "period": ["2021", "2022"],
            "current_value": [1e15, -1e15],
            "is_anomaly": [False, True],
            "anomaly_type": [None, "drop"],
            "change_rate": [None, -200.0],
        })
        fig = _create_anomaly_detection_figure(df, _ad_params())
        assert _is_figure(fig)

    def test_extreme_value_period_comparison(self):
        df = pd.DataFrame({
            "period": ["2021", "2022"],
            "current_value": [1e15, 2e15],
            "base_value": [1e15, 1.5e15],
            "change_rate": [0.0, 33.3],
            "base_status": ["normal", "normal"],
        })
        fig = _create_period_comparison_figure(df, _pc_params())
        assert _is_figure(fig)


class TestManyCategories:
    def test_many_categories_groupby_agg(self):
        df = pd.DataFrame({"地区": [f"G{i}" for i in range(100)], "Sales": range(100)})
        fig = _create_groupby_agg_figure(df, _ga_params())
        assert _is_figure(fig)
        ax = fig.axes[0]
        assert any("未展示" in t.get_text() for t in ax.texts)

    def test_many_categories_groupby_nunique(self):
        df = pd.DataFrame({"地区": [f"G{i}" for i in range(100)], "客户ID_nunique": range(100)})
        fig = _create_groupby_nunique_topn_figure(df, _nunique_params(top_n=100))
        assert _is_figure(fig)
        ax = fig.axes[0]
        assert any("仅展示" in t.get_text() for t in ax.texts)

    def test_many_categories_anomaly_detection(self):
        groups = [f"G{i}" for i in range(8)]
        rows = []
        for g in groups:
            for p in ["2021", "2022"]:
                rows.append({"period": p, "current_value": 100, "is_anomaly": True,
                             "anomaly_type": "spike", "change_rate": 100.0, "group": g})
        df = pd.DataFrame(rows)
        fig = _create_anomaly_detection_figure(df, _ad_params(group_by=["group"]))
        assert _is_figure(fig)


class TestInfNaN:
    def test_inf_nan_groupby_agg(self):
        df = pd.DataFrame({"地区": ["A", "B", "C"], "Sales": [np.inf, -np.inf, np.nan]})
        fig = _create_groupby_agg_figure(df, _ga_params())
        assert _is_figure(fig)

    def test_inf_nan_date_groupby_agg(self):
        df = pd.DataFrame({"year": [2021, 2022, 2023], "Sales": [np.inf, -np.inf, np.nan]})
        fig = _create_date_groupby_figure(df, _dga_params())
        assert _is_figure(fig)

    def test_inf_nan_anomaly_detection(self):
        df = pd.DataFrame({
            "period": ["2021", "2022", "2023"],
            "current_value": [100, np.inf, np.nan],
            "is_anomaly": [False, True, False],
            "anomaly_type": [None, "spike", None],
            "change_rate": [None, np.inf, None],
        })
        fig = _create_anomaly_detection_figure(df, _ad_params())
        assert fig is None or _is_figure(fig)


class TestUnicodeLabel:
    def test_unicode_label_groupby_agg(self):
        df = pd.DataFrame({"地区": ["华东地区", "华北地区", "华南地区"], "Sales": [1000, 800, 600]})
        fig = _create_groupby_agg_figure(df, _ga_params())
        assert _is_figure(fig)
        ax = fig.axes[0]
        labels = [t.get_text() for t in ax.get_xticklabels()]
        assert "华东地区" in labels

    def test_unicode_label_groupby_nunique(self):
        df = pd.DataFrame({"地区": ["東京支店", "大阪支店"], "客户ID_nunique": [10, 8]})
        fig = _create_groupby_nunique_topn_figure(df, _nunique_params())
        assert _is_figure(fig)
        ax = fig.axes[0]
        labels = [t.get_text() for t in ax.get_yticklabels()]
        assert "東京支店" in labels

    def test_unicode_label_period_comparison(self):
        df = pd.DataFrame({
            "period": ["2021", "2022"],
            "current_value": [100, 200],
            "base_value": [80, 150],
            "change_rate": [25.0, 33.3],
            "base_status": ["normal", "normal"],
            "地区": ["华东", "华北"],
        })
        fig = _create_period_comparison_figure(df, _pc_params(group_by=["地区"]))
        assert _is_figure(fig)