"""首页仪表盘模块。

负责首页数据概览：动态 KPI、字段分布、数据预览。
不负责分析结果图表（由 visualization.py 负责）。
不反向依赖 agent.py 或 visualization.py。
依赖 field_profile._is_sensitive() 复用敏感字段判定。
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from pandas.api.types import is_numeric_dtype, is_bool_dtype, is_datetime64_any_dtype

from src.field_profile import _is_sensitive


_METRIC_KEYWORDS_EN = (
    "sum", "total", "amount", "revenue", "sales", "profit",
    "cost", "price", "qty", "quantity", "count", "volume",
)
_METRIC_KEYWORDS_CN = ("金额", "数量", "总计", "总额")
_RATIO_KEYWORDS_EN = (
    "rate", "ratio", "percent", "proportion", "margin", "pct", "fraction",
)
_RATIO_KEYWORDS_CN = ("率",)
_IDENTIFIER_KEYWORDS_EN = ("id", "code", "number", "seq", "index", "uid", "key")
_IDENTIFIER_KEYWORDS_CN = ("编号",)
_ID_NO_SUFFIXES = ("_no", "_no.")
_CURRENCY_KEYWORDS = ("sales", "profit", "revenue", "cost", "price", "amount")



@dataclass
class KPI:
    label: str
    value: str
    delta: Optional[str] = None


def _match_tokens(col_name: str, keywords: tuple) -> bool:
    col_lower = str(col_name).lower()
    tokens = set(col_lower.split("_"))
    return any(kw in tokens for kw in keywords)


def _match_chinese(col_name: str, keywords: tuple) -> bool:
    col_lower = str(col_name).lower()
    return any(kw in col_lower for kw in keywords)


def _match_field_name(col_name: str, keywords_en: tuple, keywords_cn: tuple) -> bool:
    return _match_tokens(col_name, keywords_en) or _match_chinese(col_name, keywords_cn)


def classify_field_for_kpi(series: pd.Series, col_name: str) -> str:
    """返回: metric / ratio / identifier / datetime / unknown / excluded"""
    try:
        if series.dropna().empty:
            return "excluded"
        if is_bool_dtype(series):
            return "excluded"
        if _is_sensitive(col_name):
            return "excluded"

        if is_datetime64_any_dtype(series):
            return "datetime"
        if series.dtype == object:
            parsed = pd.to_datetime(series, errors="coerce")
            if len(series) > 0 and parsed.notna().sum() / len(series) > 0.8:
                return "datetime"

        if not is_numeric_dtype(series):
            return "excluded"

        clean = series.dropna()
        clean = clean[np.isfinite(clean)]
        if clean.empty:
            return "excluded"

        nunique_ratio = clean.nunique() / len(clean) if len(clean) > 0 else 0
        min_val, max_val = clean.min(), clean.max()

        if _match_field_name(col_name, _RATIO_KEYWORDS_EN, _RATIO_KEYWORDS_CN):
            if min_val >= 0 and max_val <= 1:
                return "ratio"
            if min_val >= 0 and max_val <= 100:
                return "ratio"

        if _match_field_name(col_name, _METRIC_KEYWORDS_EN, _METRIC_KEYWORDS_CN):
            return "metric"

        if nunique_ratio > 0.5 and (
            _match_tokens(col_name, _IDENTIFIER_KEYWORDS_EN)
            or _match_chinese(col_name, _IDENTIFIER_KEYWORDS_CN)
            or any(str(col_name).lower().endswith(s) for s in _ID_NO_SUFFIXES)
        ):
            return "identifier"
        if nunique_ratio > 0.9 and pd.api.types.is_integer_dtype(series):
            return "identifier"

        return "unknown"
    except Exception:
        return "excluded"


def classify_field_for_distribution(series: pd.Series, col_name: str) -> str:
    """返回: numeric / categorical / datetime / excluded"""
    try:
        if series.dropna().empty:
            return "excluded"
        if _is_sensitive(col_name):
            return "excluded"

        if is_datetime64_any_dtype(series):
            return "datetime"
        if series.dtype == object:
            parsed = pd.to_datetime(series, errors="coerce")
            if len(series) > 0 and parsed.notna().sum() / len(series) > 0.8:
                return "datetime"

        if is_numeric_dtype(series) and not is_bool_dtype(series):
            return "numeric"

        return "categorical"
    except Exception:
        return "excluded"


def _format_metric_value(value, col_name: str) -> str:
    try:
        if _match_tokens(col_name, _CURRENCY_KEYWORDS):
            return f"${value:,.2f}"
        return f"{value:,.2f}"
    except Exception:
        return str(value)


def _format_ratio_value(value, min_val, max_val) -> str:
    try:
        if min_val >= 0 and max_val <= 1:
            return f"{value:.1%}"
        return f"{value:.1f}%"
    except Exception:
        return str(value)


def _format_datetime_value(value) -> str:
    try:
        return pd.Timestamp(value).strftime("%Y-%m-%d")
    except Exception:
        return str(value)


def _clean_numeric(series):
    clean = series.dropna()
    clean = clean[np.isfinite(clean)]
    return clean


def generate_dynamic_kpis(df: pd.DataFrame, max_kpis: int = 4) -> list:
    """根据字段语义分类生成动态 KPI 列表。"""
    try:
        if df is None or df.empty:
            return [KPI("记录数", "0")]

        row_count = len(df)
        kpis = []

        field_types = {}
        for col in df.columns:
            ftype = classify_field_for_kpi(df[col], col)
            if ftype != "excluded":
                field_types[col] = ftype

        metrics = [c for c, t in field_types.items() if t == "metric"]
        ratios = [c for c, t in field_types.items() if t == "ratio"]
        unknowns = [c for c, t in field_types.items() if t == "unknown"]
        identifiers = [c for c, t in field_types.items() if t == "identifier"]
        datetimes = [c for c, t in field_types.items() if t == "datetime"]

        max_field_kpis = max_kpis - 1

        for col in metrics:
            if len(kpis) >= max_field_kpis:
                break
            clean = _clean_numeric(df[col])
            if clean.empty:
                continue
            total = clean.sum()
            mean = clean.mean()
            kpis.append(KPI(
                label=f"{col} 总和",
                value=_format_metric_value(total, col),
                delta=f"均值 {_format_metric_value(mean, col)}",
            ))

        for col in ratios:
            if len(kpis) >= max_field_kpis:
                break
            clean = _clean_numeric(df[col])
            if clean.empty:
                continue
            mean = clean.mean()
            min_val, max_val = clean.min(), clean.max()
            kpis.append(KPI(
                label=f"{col} 均值",
                value=_format_ratio_value(mean, min_val, max_val),
            ))

        for col in unknowns:
            if len(kpis) >= max_field_kpis:
                break
            clean = _clean_numeric(df[col])
            if clean.empty:
                continue
            mean = clean.mean()
            median = clean.median()
            kpis.append(KPI(
                label=f"{col} 均值",
                value=f"{mean:,.2f}",
                delta=f"中位数 {median:,.2f}",
            ))

        for col in identifiers:
            if len(kpis) >= max_field_kpis:
                break
            clean = df[col].dropna()
            count = len(clean)
            nunique = clean.nunique()
            kpis.append(KPI(
                label=f"{col} 唯一值数",
                value=f"{nunique:,}",
                delta=f"非空 {count:,}",
            ))

        for col in datetimes:
            if len(kpis) >= max_field_kpis:
                break
            clean = df[col].dropna()
            if clean.empty:
                continue
            min_val = clean.min()
            max_val = clean.max()
            kpis.append(KPI(
                label=f"{col} 范围",
                value=_format_datetime_value(min_val),
                delta=f"至 {_format_datetime_value(max_val)}",
            ))

        kpis.append(KPI("记录数", f"{row_count:,}"))

        return kpis[:max_kpis]
    except Exception:
        try:
            return [KPI("记录数", f"{len(df):,}")]
        except Exception:
            return [KPI("记录数", "0")]


def render_dynamic_kpis(df: pd.DataFrame) -> None:
    try:
        kpis = generate_dynamic_kpis(df)
        if not kpis:
            return
        cols = st.columns(len(kpis))
        for i, kpi in enumerate(kpis):
            with cols[i]:
                if kpi.delta:
                    st.metric(kpi.label, kpi.value, kpi.delta)
                else:
                    st.metric(kpi.label, kpi.value)
    except Exception:
        try:
            st.metric("记录数", f"{len(df):,}")
        except Exception:
            pass


def _render_single_field_distribution(df, col, dist_type, kpi_type):
    series = df[col]

    if dist_type == "numeric" and kpi_type == "identifier":
        clean = series.dropna()
        st.markdown(f"**{col}**（标识符字段）")
        info_cols = st.columns(3)
        info_cols[0].metric("唯一值数", f"{clean.nunique():,}")
        info_cols[1].metric("非空值数", f"{len(clean):,}")
        info_cols[2].metric("缺失值数", f"{series.isna().sum():,}")
        return

    if dist_type == "numeric":
        clean = _clean_numeric(series)
        if clean.empty:
            st.info(f"字段 **{col}** 无有效数值。")
            return
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(clean, bins=30, edgecolor="white", color="#4C78A8")
        ax.set_title(f"{col} 分布")
        ax.set_xlabel(col)
        ax.set_ylabel("频数")
        st.pyplot(fig)
        plt.close(fig)
        return

    if dist_type == "categorical":
        counts = series.value_counts().head(15)
        if counts.empty:
            st.info(f"字段 **{col}** 无有效分类。")
            return
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh(range(len(counts)), counts.values, color="#4C78A8")
        ax.set_yticks(range(len(counts)))
        labels = [str(v) for v in counts.index]
        if max(len(l) for l in labels) > 20:
            labels = [l[:18] + "…" if len(l) > 20 else l for l in labels]
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_title(f"{col} 分布（Top {len(counts)}）")
        ax.set_xlabel("频数")
        total_cats = series.nunique()
        if total_cats > len(counts):
            ax.text(0.95, 0.05, f"共 {total_cats} 个分类，仅展示前 {len(counts)} 个",
                    transform=ax.transAxes, ha="right", fontsize=8, color="gray")
        st.pyplot(fig)
        plt.close(fig)
        return

    if dist_type == "datetime":
        clean = series.dropna()
        if clean.empty:
            st.info(f"字段 **{col}** 无有效日期。")
            return
        if not is_datetime64_any_dtype(clean):
            clean = pd.to_datetime(clean, errors="coerce").dropna()
        if clean.empty:
            st.info(f"字段 **{col}** 日期解析失败。")
            return
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(clean, bins=30, edgecolor="white", color="#4C78A8")
        ax.set_title(f"{col} 分布")
        ax.set_xlabel("日期")
        ax.set_ylabel("频数")
        fig.autofmt_xdate()
        st.pyplot(fig)
        plt.close(fig)
        return


def render_field_distribution(df: pd.DataFrame, max_fields: int = 5) -> None:
    try:
        if df is None or df.empty:
            st.info("数据为空，无法展示字段分布。")
            return

        available_fields = []
        for col in df.columns:
            dist_type = classify_field_for_distribution(df[col], col)
            if dist_type != "excluded":
                kpi_type = classify_field_for_kpi(df[col], col)
                available_fields.append((col, dist_type, kpi_type))

        if not available_fields:
            st.info("没有可展示的字段分布（所有字段均为敏感或空）。")
            return

        with st.expander("📊 字段分布", expanded=False):
            field_names = [f[0] for f in available_fields]
            selected = st.selectbox("选择字段", field_names, key="field_dist_select")

            if selected is None:
                return

            for col, dist_type, kpi_type in available_fields:
                if col == selected:
                    _render_single_field_distribution(df, col, dist_type, kpi_type)
                    break
    except Exception:
        st.warning("字段分布渲染出错，已跳过。")


def render_data_preview(df: pd.DataFrame, view_mode: str) -> None:
    try:
        if df is None or df.empty:
            st.info("数据为空，无法预览。")
            return

        if view_mode == "表格视图":
            st.dataframe(df.head(10))
        else:
            numeric_cols = []
            for c in df.columns:
                try:
                    if not is_numeric_dtype(df[c]) or is_bool_dtype(df[c]):
                        continue
                    clean = df[c].dropna()
                    if clean.empty:
                        continue
                    clean = clean[np.isfinite(clean)]
                    if not clean.empty:
                        numeric_cols.append(c)
                except Exception:
                    continue

            if not numeric_cols:
                st.info("当前数据无数值列，请切换至表格视图。")
                return

            selected = st.selectbox("选择字段查看趋势", numeric_cols, key="data_preview_field")
            if selected is None:
                return

            st.caption(f"📊 数据预览：{selected}（前 50 条记录，横轴为记录顺序）")
            st.line_chart(df[selected].head(50))
    except Exception:
        st.warning("数据预览渲染出错，已跳过。")