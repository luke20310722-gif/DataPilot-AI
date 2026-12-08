import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from typing import Optional

from src.validators import get_agg_result_name

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

_AGG_CN_MAP = {
    "sum": "求和", "mean": "平均值", "max": "最大值",
    "min": "最小值", "median": "中位数", "std": "标准差",
    "count": "计数", "size": "计数",
}


def create_figure(operation: str, result_data, params: dict) -> Optional[plt.Figure]:
    if not isinstance(result_data, pd.DataFrame):
        return None
    if operation == "date_groupby_agg":
        return _create_date_groupby_figure(result_data, params)
    if operation == "anomaly_detection":
        return _create_anomaly_detection_figure(result_data, params)
    if operation == "period_comparison":
        return _create_period_comparison_figure(result_data, params)
    if operation == "groupby_agg":
        return _create_groupby_agg_figure(result_data, params)
    if operation == "groupby_nunique_topn":
        return _create_groupby_nunique_topn_figure(result_data, params)
    return None


def _create_date_groupby_figure(result_data, params) -> Optional[plt.Figure]:
    granularity = params["granularity"]
    agg = params.get("agg", "")
    col = params.get("column", "")
    value_col = get_agg_result_name(agg, col, [])
    if granularity not in result_data.columns or value_col not in result_data.columns:
        return None
    if len(result_data) == 0:
        return None
    fig = None
    try:
        fig, ax = plt.subplots(figsize=(10, 5))
        result_data.plot(
            x=granularity, y=value_col, kind="line", ax=ax, marker="o"
        )
        ax.set_title(f"按{granularity}趋势图")
        ax.set_xlabel(granularity)
        ax.set_ylabel(value_col)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        plt.tight_layout()
        return fig
    except Exception:
        if fig is not None:
            plt.close(fig)
        return None


def _create_anomaly_detection_figure(result_data, params) -> Optional[plt.Figure]:
    if (
        "period" not in result_data.columns
        or "current_value" not in result_data.columns
        or "is_anomaly" not in result_data.columns
    ):
        return None
    if len(result_data) == 0:
        return None
    ad_group_by = params.get("group_by", [])
    ad_include_normal = params.get("include_normal", True)
    value_col = params["column"]
    fig = None
    try:
        fig, ax = plt.subplots(figsize=(10, 5))

        if ad_include_normal:
            if not ad_group_by:
                ax.plot(
                    result_data["period"], result_data["current_value"],
                    marker="o", color="gray", label="current_value"
                )
                anomaly_df = result_data[result_data["is_anomaly"] == True]
                if len(anomaly_df) > 0:
                    spike_df = anomaly_df[anomaly_df["anomaly_type"] == "spike"]
                    drop_df = anomaly_df[anomaly_df["anomaly_type"] == "drop"]
                    if len(spike_df) > 0:
                        ax.scatter(spike_df["period"], spike_df["current_value"], color="red", s=100, zorder=5, label="突增")
                    if len(drop_df) > 0:
                        ax.scatter(drop_df["period"], drop_df["current_value"], color="blue", s=100, zorder=5, label="突降")
            else:
                group_label = result_data[ad_group_by].astype(str).agg("-".join, axis=1)
                plot_data = result_data.assign(_group_label=group_label)
                anomaly_counts = plot_data[plot_data["is_anomaly"] == True]["_group_label"].value_counts()
                all_labels = plot_data["_group_label"].unique()
                if len(all_labels) > 5:
                    top_labels = anomaly_counts.head(5).index.tolist()
                    if len(top_labels) < 5:
                        remaining = [l for l in all_labels if l not in top_labels]
                        top_labels.extend(remaining[:5 - len(top_labels)])
                    plot_df = plot_data[plot_data["_group_label"].isin(top_labels)]
                    hidden_count = len(all_labels) - len(top_labels)
                else:
                    plot_df = plot_data
                    top_labels = list(all_labels)
                    hidden_count = 0

                colors = plt.cm.tab10(np.linspace(0, 1, len(top_labels)))
                for label, color in zip(top_labels, colors):
                    subset = plot_df[plot_df["_group_label"] == label].sort_values("period")
                    ax.plot(subset["period"], subset["current_value"], marker="o", color=color, label=label)
                    anomalies = subset[subset["is_anomaly"] == True]
                    if len(anomalies) > 0:
                        ax.scatter(anomalies["period"], anomalies["current_value"], color=color, s=150, zorder=5, edgecolors="black", linewidths=2)

                if hidden_count > 0:
                    ax.text(0.02, 0.98, f"还有 {hidden_count} 个分组未展示", transform=ax.transAxes, fontsize=9, verticalalignment="top")
        else:
            anomaly_df = result_data[result_data["is_anomaly"] == True]
            if not ad_group_by:
                spike_df = anomaly_df[anomaly_df["anomaly_type"] == "spike"]
                drop_df = anomaly_df[anomaly_df["anomaly_type"] == "drop"]
                if len(spike_df) > 0:
                    ax.scatter(spike_df["period"], spike_df["current_value"], color="red", s=120, zorder=5, marker="^", label="突增")
                if len(drop_df) > 0:
                    ax.scatter(drop_df["period"], drop_df["current_value"], color="blue", s=120, zorder=5, marker="v", label="突降")
                for _, row in anomaly_df.iterrows():
                    cr_val = pd.to_numeric(row["change_rate"], errors="coerce")
                    if pd.notna(cr_val) and np.isfinite(cr_val):
                        ann_color = "red" if cr_val > 0 else "green"
                        ax.annotate(
                            f"{cr_val:.1f}%",
                            xy=(row["period"], row["current_value"]),
                            xytext=(0, 10), textcoords="offset points",
                            ha="center", fontsize=8, color=ann_color, fontweight="bold"
                        )
            else:
                group_label = result_data[ad_group_by].astype(str).agg("-".join, axis=1)
                plot_data = result_data.assign(_group_label=group_label)
                anomaly_data = plot_data[plot_data["is_anomaly"] == True]
                anomaly_counts = anomaly_data["_group_label"].value_counts()
                all_labels = sorted(plot_data["_group_label"].unique())
                if len(all_labels) > 5:
                    sorted_labels = sorted(all_labels, key=lambda l: (-anomaly_counts.get(l, 0), l))
                    top_labels = sorted_labels[:5]
                    hidden_count = len(all_labels) - len(top_labels)
                else:
                    top_labels = all_labels
                    hidden_count = 0

                colors = plt.cm.tab10(np.linspace(0, 1, len(top_labels)))
                for label, color in zip(top_labels, colors):
                    subset = anomaly_data[anomaly_data["_group_label"] == label].sort_values("period")
                    spike_subset = subset[subset["anomaly_type"] == "spike"]
                    drop_subset = subset[subset["anomaly_type"] == "drop"]
                    if len(spike_subset) > 0:
                        ax.scatter(spike_subset["period"], spike_subset["current_value"], color=color, s=120, zorder=5, marker="^", label=f"{label}-突增")
                    if len(drop_subset) > 0:
                        ax.scatter(drop_subset["period"], drop_subset["current_value"], color=color, s=120, zorder=5, marker="v", label=f"{label}-突降")

                if hidden_count > 0:
                    ax.text(0.02, 0.98, f"还有 {hidden_count} 个分组未展示", transform=ax.transAxes, fontsize=9, verticalalignment="top")

        if any(result_data["is_anomaly"] == True):
            ax.legend()
        ax.set_title("异常检测趋势图")
        ax.set_xlabel("周期")
        ax.set_ylabel(value_col)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        plt.xticks(rotation=45)
        plt.tight_layout()
        return fig
    except Exception:
        if fig is not None:
            plt.close(fig)
        return None


def _create_period_comparison_figure(result_data, params) -> Optional[plt.Figure]:
    if (
        "period" not in result_data.columns
        or "current_value" not in result_data.columns
    ):
        return None
    pc_group_by = params.get("group_by", [])
    pc_value_col = params["column"]
    fig = None
    try:
        fig, ax = plt.subplots(figsize=(10, 5))
        show_legend = True

        if not pc_group_by:
            ax.bar(
                result_data["period"], result_data["current_value"],
                color="steelblue", label="当前值"
            )
            base_valid = result_data[
                result_data["base_status"].isin(["normal", "zero", "negative"])
                & result_data["base_value"].notna()
            ]
            if len(base_valid) > 0:
                ax.plot(
                    base_valid["period"], base_valid["base_value"],
                    marker="s", color="orange", linewidth=2, label="基期值"
                )
            normal_mask = result_data["base_status"] == "normal"
            normal_df = result_data[normal_mask]
            if len(normal_df) > 0:
                for _, row in normal_df.iterrows():
                    cr_val = pd.to_numeric(row["change_rate"], errors="coerce")
                    if pd.notna(cr_val) and np.isfinite(cr_val):
                        color = "red" if cr_val > 0 else "green"
                        ax.annotate(
                            f"{cr_val:.1f}%",
                            xy=(row["period"], row["current_value"]),
                            xytext=(0, 8), textcoords="offset points",
                            ha="center", fontsize=8, color=color, fontweight="bold"
                        )
        else:
            group_label = result_data[pc_group_by].astype(str).agg("-".join, axis=1)
            plot_data = result_data.assign(_group_label=group_label)
            all_labels = sorted(plot_data["_group_label"].unique())
            if len(all_labels) > 5:
                top_labels = all_labels[:5]
                plot_df = plot_data[plot_data["_group_label"].isin(top_labels)]
                hidden_count = len(all_labels) - len(top_labels)
            else:
                top_labels = all_labels
                plot_df = plot_data
                hidden_count = 0

            colors = plt.cm.tab10(np.linspace(0, 1, len(top_labels)))
            for label, color in zip(top_labels, colors):
                subset = plot_df[plot_df["_group_label"] == label].sort_values("period")
                ax.plot(
                    subset["period"], subset["current_value"],
                    marker="o", color=color, linestyle="-",
                    label=f"{label}-当前值"
                )
                base_num = pd.to_numeric(subset["base_value"], errors="coerce")
                base_valid = subset[
                    subset["base_status"].isin(["normal", "zero", "negative"])
                    & base_num.notna()
                    & np.isfinite(base_num)
                ]
                if len(base_valid) > 0:
                    ax.plot(
                        base_valid["period"], base_valid["base_value"],
                        marker="s", color=color, linestyle="--", linewidth=2,
                        label=f"{label}-基期值"
                    )
                normal_df = subset[subset["base_status"] == "normal"]
                if len(normal_df) > 0:
                    for _, row in normal_df.iterrows():
                        cr_val = pd.to_numeric(row["change_rate"], errors="coerce")
                        if pd.notna(cr_val) and np.isfinite(cr_val):
                            ann_color = "red" if cr_val > 0 else "green"
                            ax.annotate(
                                f"{cr_val:.1f}%",
                                xy=(row["period"], row["current_value"]),
                                xytext=(0, 8), textcoords="offset points",
                                ha="center", fontsize=8, color=ann_color,
                                fontweight="bold"
                            )

            if hidden_count > 0:
                ax.text(
                    0.02, 0.98, f"还有 {hidden_count} 个分组未展示",
                    transform=ax.transAxes, fontsize=9, verticalalignment="top"
                )

        ax.set_title("同比/环比分析")
        ax.set_xlabel("周期")
        ax.set_ylabel(pc_value_col)
        if show_legend:
            ax.legend()
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        plt.xticks(rotation=45)
        plt.tight_layout()
        return fig
    except Exception:
        if fig is not None:
            plt.close(fig)
        return None

def _create_groupby_agg_figure(result_data, params) -> Optional[plt.Figure]:
    group_cols = params.get("group_by", [])
    agg = params.get("agg", "")
    col = params.get("column", "")
    agg_result_name = get_agg_result_name(agg, col, group_cols)

    if agg_result_name not in result_data.columns:
        return None
    if len(result_data) == 0:
        return None
    for gc in group_cols:
        if gc not in result_data.columns:
            return None

    fig = None
    try:
        fig, ax = plt.subplots(figsize=(10, 5))

        if len(group_cols) == 1:
            x_labels = result_data[group_cols[0]].astype(str).tolist()
        else:
            x_labels = result_data[group_cols].astype(str).agg("-".join, axis=1).tolist()

        values = result_data[agg_result_name].tolist()

        hidden_count = 0
        if len(x_labels) > 15:
            hidden_count = len(x_labels) - 15
            x_labels = x_labels[:15]
            values = values[:15]

        bars = ax.bar(range(len(x_labels)), values, color="steelblue")
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        if len(x_labels) <= 15:
            ax.bar_label(bars, fmt='{:,.0f}', padding=3, fontsize=8)

        need_rotation = any(len(str(l)) > 20 for l in x_labels)
        ax.set_xticks(range(len(x_labels)))
        ax.set_xticklabels(x_labels, rotation=45 if need_rotation else 0, ha="right" if need_rotation else "center")

        if hidden_count > 0:
            ax.text(0.02, 0.98, f"还有 {hidden_count} 个分组未展示", transform=ax.transAxes, fontsize=9, verticalalignment="top")

        title_group = "-".join(group_cols)
        if agg == "size":
            ax.set_title(f"按{title_group}统计记录数")
        else:
            agg_cn = _AGG_CN_MAP.get(agg, agg)
            ax.set_title(f"按{title_group}统计 {col}（{agg_cn}）")
        ax.set_xlabel(title_group)
        ax.set_ylabel(agg_result_name)
        plt.tight_layout()
        return fig
    except Exception:
        if fig is not None:
            plt.close(fig)
        return None


def _create_groupby_nunique_topn_figure(result_data, params) -> Optional[plt.Figure]:
    group_cols = params.get("group_by", [])
    count_column = params.get("count_column", "")
    top_n = params.get("top_n", 10)
    count_col_name = f"{count_column}_nunique"

    if count_col_name not in result_data.columns:
        return None
    if len(result_data) == 0:
        return None
    for gc in group_cols:
        if gc not in result_data.columns:
            return None

    fig = None
    try:
        fig, ax = plt.subplots(figsize=(10, 5))

        if len(group_cols) == 1:
            y_labels = result_data[group_cols[0]].astype(str).tolist()
        else:
            y_labels = result_data[group_cols].astype(str).agg("-".join, axis=1).tolist()

        values = result_data[count_col_name].tolist()

        hidden_count = 0
        if len(y_labels) > 20:
            hidden_count = len(y_labels) - 20
            y_labels = y_labels[:20]
            values = values[:20]

        bars = ax.barh(range(len(y_labels)), values, color="steelblue")
        ax.grid(axis='x', alpha=0.3, linestyle='--')
        if len(y_labels) <= 20:
            ax.bar_label(bars, fmt='{:,.0f}', padding=3, fontsize=8)
        ax.set_yticks(range(len(y_labels)))
        ax.set_yticklabels(y_labels)
        ax.invert_yaxis()

        if hidden_count > 0:
            ax.text(0.98, 0.02, "仅展示前 20 个分组", transform=ax.transAxes, fontsize=9, verticalalignment="bottom", ha="right")

        ax.set_title(f"按{'-'.join(group_cols)}统计{count_column}唯一值 Top {top_n}")
        ax.set_xlabel(count_col_name)
        ax.set_ylabel("-".join(group_cols))
        plt.tight_layout()
        return fig
    except Exception:
        if fig is not None:
            plt.close(fig)
        return None