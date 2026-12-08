"""Explanation 展示模块。

从 app.py 347-383 行提取的 explanation 渲染逻辑，
增加类型异常安全处理，保证单个异常区域不会中断整体展示。

类型异常安全策略：
- explanation 非 dict：安全跳过整个区域。
- key_findings_ref 非 list：跳过关键发现区域，其他区域继续展示。
- Finding 元素非 dict：跳过该元素，其他 Finding 继续展示。
- recommendations 非 list：跳过建议区域，其他区域继续展示。
- Recommendation 元素非 dict：跳过该元素，其他 Recommendation 继续展示。
- 其他正常字段继续展示，不因单个异常区域而中断。
"""

import pandas as pd
import streamlit as st


def render_explanation(explanation):
    """渲染分析结果解释与建议。

    与 app.py 原展示逻辑保持一致：相同的展示区域、顺序、标签和格式。
    在原逻辑基础上增加类型异常安全处理，避免异常数据导致页面崩溃。

    参数:
        explanation: Agent 返回的 explanation dict，包含 conclusion、
                     key_findings_ref、data_interpretation、recommendations、
                     limitations 等字段。
    """
    if not explanation or not isinstance(explanation, dict):
        return

    with st.expander("💡 分析结果解释与建议", expanded=True):
        # 结论
        if explanation.get("conclusion"):
            st.markdown(f"**结论**\n\n{explanation['conclusion']}")

        # 关键发现
        key_refs = explanation.get("key_findings_ref", [])
        if isinstance(key_refs, list) and key_refs:
            ref_rows = []
            for ref in key_refs:
                if not isinstance(ref, dict):
                    continue
                val_str = str(ref.get("value")) if ref.get("value") is not None else "—"
                unit = ref.get("unit") or ""
                ref_rows.append({
                    "Finding ID": ref.get("finding_id", ""),
                    "指标": ref.get("metric", ""),
                    "周期": ref.get("period", ""),
                    "值": f"{val_str} {unit}".strip(),
                    "方向": ref.get("direction", ""),
                    "来源": ref.get("source", ""),
                })
            if ref_rows:
                st.markdown("**关键发现**")
                st.dataframe(pd.DataFrame(ref_rows), use_container_width=True, hide_index=True)

        # 数据解读
        if explanation.get("data_interpretation"):
            st.markdown(f"**数据解读**\n\n{explanation['data_interpretation']}")

        # 建议
        recs = explanation.get("recommendations", [])
        if isinstance(recs, list) and recs:
            st.markdown("**建议**")
            for i, rec in enumerate(recs, 1):
                if not isinstance(rec, dict):
                    continue
                rec_type = rec.get("type", "")
                type_label = "数据支持的建议" if rec_type == "data_supported" else "待验证的假设"
                content = rec.get("content", "")
                st.markdown(f"{i}. **[{type_label}]** {content}")

        # 局限性
        if explanation.get("limitations"):
            st.markdown(f"**局限性**\n\n{explanation['limitations']}")