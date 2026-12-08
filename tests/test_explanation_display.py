"""explanation_display 页面展示测试。

使用 Streamlit AppTest.from_string 调用真实 render_explanation()，
不复制生产展示逻辑。测试预期值全部独立构造。

覆盖场景：
1. 完整非空 explanation 的五个展示区域。
2. 多条 key_findings_ref 的行数和字段映射。
3. 多条 recommendations 的编号及类型标签。
4. limitations 正常展示。
5. explanation=None。
6. explanation={}。
7. explanation 非 dict。
8. 缺少可选字段。
9. 可选字段为空列表或空字符串。
10. Finding.value=None。
11. Finding.unit=None。
12. Finding 缺少可选字段。
13. Recommendation 缺少可选字段。
14. key_findings_ref 非列表。
15. Finding 元素非 dict。
16. recommendations 非列表。
17. Recommendation 元素非 dict。

异常数据测试验证页面不因异常区域崩溃，并验证其他正常区域仍能展示。
"""

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

# 调用真实生产渲染函数的脚本：从 session_state 注入 explanation，
# 调用 src.explanation_display.render_explanation，不复制展示逻辑。
_RENDER_SCRIPT = """
import streamlit as st
from src.explanation_display import render_explanation

explanation = st.session_state["test_explanation"]
render_explanation(explanation)
"""


def _run(explanation):
    """运行渲染脚本并返回 AppTest 对象。"""
    at = AppTest.from_string(_RENDER_SCRIPT, default_timeout=30)
    at.session_state["test_explanation"] = explanation
    at.run()
    return at


def _markdown_values(at):
    """提取所有 markdown 元素的 value。"""
    return [m.value for m in at.markdown]


def _contains(values, substr):
    """判断 markdown values 中是否存在包含 substr 的项。"""
    return any(substr in v for v in values)


def _make_full_explanation():
    """构造完整非空 explanation，覆盖五个展示区域。

    独立构造，不调用待测函数生成。
    """
    return {
        "conclusion": "Sales 的 sum 为 1000",
        "key_findings_ref": [
            {
                "finding_id": "f1",
                "metric": "Sales",
                "period": None,
                "value": 1000,
                "unit": "Sales",
                "direction": None,
                "source": "aggregate:result",
            },
        ],
        "data_interpretation": "Sales 总计 1000，反映整体销售规模",
        "recommendations": [
            {
                "type": "data_supported",
                "content": "Sales 的 sum 为 1000，建议查看相关明细记录",
                "basis": ["f1"],
                "referenced_columns": [],
            },
        ],
        "limitations": "本次分析基于当前数据，结果仅供参考",
    }


# ============================================================
# 场景 1: 完整非空 explanation 的五个展示区域
# ============================================================


def test_full_explanation_renders_five_areas():
    """完整 explanation 展示五个区域：结论、关键发现、数据解读、建议、局限性。"""
    explanation = _make_full_explanation()
    at = _run(explanation)

    # 不崩溃
    assert at.exception == [], f"不应有异常: {at.exception}"

    # 展开器存在
    assert len(at.expander) == 1, f"应有 1 个 expander，实际: {len(at.expander)}"
    assert at.expander[0].label == "💡 分析结果解释与建议"

    md_values = _markdown_values(at)

    # 区域 1: 结论
    assert _contains(md_values, "**结论**")
    assert _contains(md_values, "Sales 的 sum 为 1000")

    # 区域 2: 关键发现（标题 + dataframe）
    assert _contains(md_values, "**关键发现**")
    assert len(at.dataframe) == 1, f"应有 1 个 dataframe，实际: {len(at.dataframe)}"

    # 区域 3: 数据解读
    assert _contains(md_values, "**数据解读**")
    assert _contains(md_values, "Sales 总计 1000，反映整体销售规模")

    # 区域 4: 建议
    assert _contains(md_values, "**建议**")
    assert _contains(md_values, "**[数据支持的建议]**")

    # 区域 5: 局限性
    assert _contains(md_values, "**局限性**")
    assert _contains(md_values, "本次分析基于当前数据，结果仅供参考")


# ============================================================
# 场景 2: 多条 key_findings_ref 的行数和字段映射
# ============================================================


def test_multiple_key_findings_ref_rows_and_field_mapping():
    """多条 key_findings_ref 渲染多行，字段映射正确。"""
    explanation = {
        "conclusion": "多发现结论",
        "key_findings_ref": [
            {
                "finding_id": "f1",
                "metric": "Sales",
                "period": "2024-01",
                "value": 1000,
                "unit": "元",
                "direction": "up",
                "source": "aggregate:result",
            },
            {
                "finding_id": "f2",
                "metric": "Profit",
                "period": "2024-02",
                "value": 200.5,
                "unit": "元",
                "direction": "down",
                "source": "aggregate:result2",
            },
            {
                "finding_id": "f3",
                "metric": "Quantity",
                "period": None,
                "value": 50,
                "unit": None,
                "direction": None,
                "source": "agg",
            },
        ],
        "data_interpretation": "",
        "recommendations": [],
        "limitations": "",
    }
    at = _run(explanation)

    assert at.exception == [], f"不应有异常: {at.exception}"
    assert len(at.dataframe) == 1, f"应有 1 个 dataframe，实际: {len(at.dataframe)}"

    df = at.dataframe[0].value
    # 行数等于 key_findings_ref 长度
    assert len(df) == 3, f"dataframe 应有 3 行，实际: {len(df)}"

    # 字段映射独立验证（不调用待测函数生成 expected）
    # 第一行: value=1000, unit="元" -> "1000 元"
    assert df.iloc[0]["Finding ID"] == "f1"
    assert df.iloc[0]["指标"] == "Sales"
    assert df.iloc[0]["周期"] == "2024-01"
    assert df.iloc[0]["值"] == "1000 元"
    assert df.iloc[0]["方向"] == "up"
    assert df.iloc[0]["来源"] == "aggregate:result"

    # 第二行: value=200.5, unit="元" -> "200.5 元"
    assert df.iloc[1]["Finding ID"] == "f2"
    assert df.iloc[1]["值"] == "200.5 元"
    assert df.iloc[1]["方向"] == "down"

    # 第三行: value=50, unit=None -> "50"（strip 后无尾空格）
    # direction=None -> ref.get("direction", "") 返回 None（key 存在，.get 不用默认值）
    assert df.iloc[2]["Finding ID"] == "f3"
    assert df.iloc[2]["值"] == "50"
    assert df.iloc[2]["方向"] is None


# ============================================================
# 场景 3: 多条 recommendations 的编号及类型标签
# ============================================================


def test_multiple_recommendations_numbering_and_type_labels():
    """多条 recommendations 编号从 1 递增，类型标签正确映射。"""
    explanation = {
        "conclusion": "",
        "key_findings_ref": [],
        "data_interpretation": "",
        "recommendations": [
            {
                "type": "data_supported",
                "content": "建议一：查看明细",
                "basis": ["f1"],
                "referenced_columns": [],
            },
            {
                "type": "hypothesis_to_verify",
                "content": "建议二：核查异常",
                "basis": ["f2"],
                "referenced_columns": [],
            },
            {
                "type": "data_supported",
                "content": "建议三：拆分数据",
                "basis": ["f3"],
                "referenced_columns": [],
            },
        ],
        "limitations": "",
    }
    at = _run(explanation)

    assert at.exception == [], f"不应有异常: {at.exception}"
    md_values = _markdown_values(at)

    # 建议标题
    assert _contains(md_values, "**建议**")

    # 编号 1: data_supported -> 数据支持的建议
    assert _contains(md_values, "1. **[数据支持的建议]** 建议一：查看明细")
    # 编号 2: hypothesis_to_verify -> 待验证的假设
    assert _contains(md_values, "2. **[待验证的假设]** 建议二：核查异常")
    # 编号 3: data_supported -> 数据支持的建议
    assert _contains(md_values, "3. **[数据支持的建议]** 建议三：拆分数据")


# ============================================================
# 场景 4: limitations 正常展示
# ============================================================


def test_limitations_displayed_normally():
    """limitations 非空时正常展示。"""
    explanation = {
        "conclusion": "",
        "key_findings_ref": [],
        "data_interpretation": "",
        "recommendations": [],
        "limitations": "有 2 个周期因基期数据异常无法计算变化率",
    }
    at = _run(explanation)

    assert at.exception == [], f"不应有异常: {at.exception}"
    md_values = _markdown_values(at)
    assert _contains(md_values, "**局限性**")
    assert _contains(md_values, "有 2 个周期因基期数据异常无法计算变化率")


# ============================================================
# 场景 5: explanation=None
# ============================================================


def test_explanation_none_skipped_safely():
    """explanation=None 时安全跳过，不渲染 expander，不崩溃。"""
    at = _run(None)

    assert at.exception == [], f"不应有异常: {at.exception}"
    assert len(at.expander) == 0, f"不应有 expander，实际: {len(at.expander)}"
    assert len(at.markdown) == 0, f"不应有 markdown，实际: {len(at.markdown)}"
    assert len(at.dataframe) == 0, f"不应有 dataframe，实际: {len(at.dataframe)}"


# ============================================================
# 场景 6: explanation={}
# ============================================================


def test_explanation_empty_dict_skipped_safely():
    """explanation={} 时安全跳过，不渲染 expander，不崩溃。

    原逻辑 `if explanation and isinstance(explanation, dict)` 对空 dict 返回 False，
    render_explanation 保持一致行为。
    """
    at = _run({})

    assert at.exception == [], f"不应有异常: {at.exception}"
    assert len(at.expander) == 0, f"空 dict 不应渲染 expander，实际: {len(at.expander)}"
    assert len(at.markdown) == 0
    assert len(at.dataframe) == 0


# ============================================================
# 场景 7: explanation 非 dict
# ============================================================


def test_explanation_non_dict_skipped_safely():
    """explanation 非 dict（字符串）时安全跳过，不崩溃。"""
    at = _run("not a dict")

    assert at.exception == [], f"不应有异常: {at.exception}"
    assert len(at.expander) == 0, f"非 dict 不应渲染 expander，实际: {len(at.expander)}"
    assert len(at.markdown) == 0
    assert len(at.dataframe) == 0


def test_explanation_list_skipped_safely():
    """explanation 为 list 时安全跳过，不崩溃。"""
    at = _run([{"conclusion": "x"}])

    assert at.exception == [], f"不应有异常: {at.exception}"
    assert len(at.expander) == 0


def test_explanation_int_skipped_safely():
    """explanation 为 int 时安全跳过，不崩溃。"""
    at = _run(42)

    assert at.exception == [], f"不应有异常: {at.exception}"
    assert len(at.expander) == 0


# ============================================================
# 场景 8: 缺少可选字段
# ============================================================


def test_missing_optional_fields_no_crash():
    """缺少可选字段（无 conclusion/key_findings_ref/data_interpretation/limitations）不崩溃。"""
    explanation = {
        "recommendations": [
            {"type": "data_supported", "content": "仅建议"},
        ],
    }
    at = _run(explanation)

    assert at.exception == [], f"不应有异常: {at.exception}"
    assert len(at.expander) == 1, f"应有 expander，实际: {len(at.expander)}"
    md_values = _markdown_values(at)

    # 缺少 conclusion -> 不展示结论
    assert not _contains(md_values, "**结论**")
    # 缺少 key_findings_ref -> 不展示关键发现
    assert not _contains(md_values, "**关键发现**")
    assert len(at.dataframe) == 0
    # 缺少 data_interpretation -> 不展示数据解读
    assert not _contains(md_values, "**数据解读**")
    # 有 recommendations -> 展示建议
    assert _contains(md_values, "**建议**")
    assert _contains(md_values, "**[数据支持的建议]** 仅建议")
    # 缺少 limitations -> 不展示局限性
    assert not _contains(md_values, "**局限性**")


# ============================================================
# 场景 9: 可选字段为空列表或空字符串
# ============================================================


def test_optional_fields_empty_list_or_empty_string():
    """可选字段为空列表或空字符串时不展示对应区域，不崩溃。"""
    explanation = {
        "conclusion": "",
        "key_findings_ref": [],
        "data_interpretation": "",
        "recommendations": [],
        "limitations": "",
    }
    at = _run(explanation)

    assert at.exception == [], f"不应有异常: {at.exception}"
    # 空 dict 的 falsy 检查在 render_explanation 入口：explanation 非空 dict 为 truthy
    assert len(at.expander) == 1, f"非空 dict 应渲染 expander，实际: {len(at.expander)}"
    md_values = _markdown_values(at)

    # 所有区域内容为空，均不展示
    assert not _contains(md_values, "**结论**")
    assert not _contains(md_values, "**关键发现**")
    assert not _contains(md_values, "**数据解读**")
    assert not _contains(md_values, "**建议**")
    assert not _contains(md_values, "**局限性**")
    assert len(at.dataframe) == 0


# ============================================================
# 场景 10: Finding.value=None
# ============================================================


def test_finding_value_none_displays_dash():
    """Finding.value=None 时值显示为 "—"，不崩溃。"""
    explanation = {
        "conclusion": "",
        "key_findings_ref": [
            {
                "finding_id": "f1",
                "metric": "Sales",
                "period": None,
                "value": None,
                "unit": "元",
                "direction": None,
                "source": "agg",
            },
        ],
        "data_interpretation": "",
        "recommendations": [],
        "limitations": "",
    }
    at = _run(explanation)

    assert at.exception == [], f"不应有异常: {at.exception}"
    assert len(at.dataframe) == 1
    df = at.dataframe[0].value
    # value=None -> val_str="—" -> "— 元".strip() == "— 元"
    assert df.iloc[0]["值"] == "— 元"


# ============================================================
# 场景 11: Finding.unit=None
# ============================================================


def test_finding_unit_none_displays_value_only():
    """Finding.unit=None 时值仅显示 value，无尾空格。"""
    explanation = {
        "conclusion": "",
        "key_findings_ref": [
            {
                "finding_id": "f1",
                "metric": "Sales",
                "period": None,
                "value": 1000,
                "unit": None,
                "direction": None,
                "source": "agg",
            },
        ],
        "data_interpretation": "",
        "recommendations": [],
        "limitations": "",
    }
    at = _run(explanation)

    assert at.exception == [], f"不应有异常: {at.exception}"
    assert len(at.dataframe) == 1
    df = at.dataframe[0].value
    # unit=None -> unit="" -> f"{val_str} {unit}".strip() == "1000"
    assert df.iloc[0]["值"] == "1000"


# ============================================================
# 场景 12: Finding 缺少可选字段
# ============================================================


def test_finding_missing_optional_fields_uses_defaults():
    """Finding 缺少可选字段（metric/period/direction/source 等）时使用默认空值。"""
    explanation = {
        "conclusion": "",
        "key_findings_ref": [
            # 仅含 finding_id 和 value，其他字段缺失
            {"finding_id": "f1", "value": 100},
        ],
        "data_interpretation": "",
        "recommendations": [],
        "limitations": "",
    }
    at = _run(explanation)

    assert at.exception == [], f"不应有异常: {at.exception}"
    assert len(at.dataframe) == 1
    df = at.dataframe[0].value
    # 缺省字段使用 .get(key, "") 返回空字符串
    assert df.iloc[0]["Finding ID"] == "f1"
    assert df.iloc[0]["指标"] == ""
    assert df.iloc[0]["周期"] == ""
    assert df.iloc[0]["方向"] == ""
    assert df.iloc[0]["来源"] == ""
    # value=100, unit 缺失 -> unit="" -> "100"
    assert df.iloc[0]["值"] == "100"


# ============================================================
# 场景 13: Recommendation 缺少可选字段
# ============================================================


def test_recommendation_missing_optional_fields_uses_defaults():
    """Recommendation 缺少 type/content 时使用默认空值，不崩溃。"""
    explanation = {
        "conclusion": "",
        "key_findings_ref": [],
        "data_interpretation": "",
        "recommendations": [
            # 空 dict，仅含 basis
            {"basis": ["f1"]},
        ],
        "limitations": "",
    }
    at = _run(explanation)

    assert at.exception == [], f"不应有异常: {at.exception}"
    md_values = _markdown_values(at)
    assert _contains(md_values, "**建议**")
    # type 缺失 -> rec_type="" -> type_label="待验证的假设"（非 data_supported 分支）
    # content 缺失 -> content=""，Streamlit markdown 去除尾部空格
    assert _contains(md_values, "1. **[待验证的假设]**")


# ============================================================
# 场景 14: key_findings_ref 非列表
# ============================================================


def test_key_findings_ref_non_list_skipped_other_areas_shown():
    """key_findings_ref 非列表时跳过关键发现区域，其他正常区域仍展示。"""
    explanation = {
        "conclusion": "结论仍展示",
        "key_findings_ref": "not_a_list",  # 字符串非列表
        "data_interpretation": "数据解读仍展示",
        "recommendations": [
            {"type": "data_supported", "content": "建议仍展示"},
        ],
        "limitations": "局限性仍展示",
    }
    at = _run(explanation)

    assert at.exception == [], f"不应有异常: {at.exception}"
    md_values = _markdown_values(at)

    # 关键发现区域跳过
    assert not _contains(md_values, "**关键发现**")
    assert len(at.dataframe) == 0, "key_findings_ref 非列表不应渲染 dataframe"

    # 其他正常区域仍展示
    assert _contains(md_values, "**结论**")
    assert _contains(md_values, "结论仍展示")
    assert _contains(md_values, "**数据解读**")
    assert _contains(md_values, "数据解读仍展示")
    assert _contains(md_values, "**建议**")
    assert _contains(md_values, "**[数据支持的建议]** 建议仍展示")
    assert _contains(md_values, "**局限性**")
    assert _contains(md_values, "局限性仍展示")


def test_key_findings_ref_int_skipped_other_areas_shown():
    """key_findings_ref 为 int 时跳过关键发现区域，其他正常区域仍展示。"""
    explanation = {
        "conclusion": "结论",
        "key_findings_ref": 12345,
        "data_interpretation": "",
        "recommendations": [],
        "limitations": "局限性",
    }
    at = _run(explanation)

    assert at.exception == [], f"不应有异常: {at.exception}"
    md_values = _markdown_values(at)
    assert not _contains(md_values, "**关键发现**")
    assert len(at.dataframe) == 0
    # 其他区域仍展示
    assert _contains(md_values, "**结论**")
    assert _contains(md_values, "**局限性**")


def test_key_findings_ref_dict_skipped_other_areas_shown():
    """key_findings_ref 为 dict 时跳过关键发现区域，其他正常区域仍展示。"""
    explanation = {
        "conclusion": "结论",
        "key_findings_ref": {"f1": "something"},
        "data_interpretation": "",
        "recommendations": [],
        "limitations": "局限性",
    }
    at = _run(explanation)

    assert at.exception == [], f"不应有异常: {at.exception}"
    md_values = _markdown_values(at)
    assert not _contains(md_values, "**关键发现**")
    assert len(at.dataframe) == 0
    assert _contains(md_values, "**结论**")
    assert _contains(md_values, "**局限性**")


# ============================================================
# 场景 15: Finding 元素非 dict
# ============================================================


def test_finding_element_non_dict_skipped_others_shown():
    """Finding 元素非 dict 时跳过该元素，其他正常 Finding 仍展示。"""
    explanation = {
        "conclusion": "",
        "key_findings_ref": [
            "not_a_dict",  # 非 dict，跳过
            123,  # 非 dict，跳过
            {
                "finding_id": "f3",
                "metric": "Sales",
                "period": None,
                "value": 500,
                "unit": "元",
                "direction": "up",
                "source": "agg",
            },
            None,  # 非 dict，跳过
        ],
        "data_interpretation": "",
        "recommendations": [],
        "limitations": "",
    }
    at = _run(explanation)

    assert at.exception == [], f"不应有异常: {at.exception}"
    assert len(at.dataframe) == 1
    df = at.dataframe[0].value
    # 仅 1 个有效 Finding（f3）
    assert len(df) == 1, f"应仅有 1 行有效数据，实际: {len(df)}"
    assert df.iloc[0]["Finding ID"] == "f3"
    assert df.iloc[0]["值"] == "500 元"


def test_finding_all_elements_non_dict_no_dataframe():
    """所有 Finding 元素均非 dict 时不渲染 dataframe，不崩溃。"""
    explanation = {
        "conclusion": "结论仍展示",
        "key_findings_ref": ["x", 123, None, [1, 2]],
        "data_interpretation": "",
        "recommendations": [],
        "limitations": "局限性仍展示",
    }
    at = _run(explanation)

    assert at.exception == [], f"不应有异常: {at.exception}"
    md_values = _markdown_values(at)
    # 所有无效 Finding -> ref_rows 为空 -> 不渲染 dataframe
    assert len(at.dataframe) == 0
    # 关键发现标题也不展示（ref_rows 为空时跳过）
    assert not _contains(md_values, "**关键发现**")
    # 其他区域仍展示
    assert _contains(md_values, "**结论**")
    assert _contains(md_values, "**局限性**")


# ============================================================
# 场景 16: recommendations 非列表
# ============================================================


def test_recommendations_non_list_skipped_other_areas_shown():
    """recommendations 非列表时跳过建议区域，其他正常区域仍展示。"""
    explanation = {
        "conclusion": "结论仍展示",
        "key_findings_ref": [
            {
                "finding_id": "f1",
                "metric": "Sales",
                "period": None,
                "value": 100,
                "unit": "元",
                "direction": None,
                "source": "agg",
            },
        ],
        "data_interpretation": "数据解读仍展示",
        "recommendations": "not_a_list",  # 字符串非列表
        "limitations": "局限性仍展示",
    }
    at = _run(explanation)

    assert at.exception == [], f"不应有异常: {at.exception}"
    md_values = _markdown_values(at)

    # 建议区域跳过
    assert not _contains(md_values, "**建议**")

    # 其他正常区域仍展示
    assert _contains(md_values, "**结论**")
    assert _contains(md_values, "结论仍展示")
    assert _contains(md_values, "**关键发现**")
    assert len(at.dataframe) == 1, "key_findings_ref 正常应渲染 dataframe"
    assert _contains(md_values, "**数据解读**")
    assert _contains(md_values, "数据解读仍展示")
    assert _contains(md_values, "**局限性**")
    assert _contains(md_values, "局限性仍展示")


def test_recommendations_int_skipped_other_areas_shown():
    """recommendations 为 int 时跳过建议区域，其他正常区域仍展示。"""
    explanation = {
        "conclusion": "结论",
        "key_findings_ref": [],
        "data_interpretation": "",
        "recommendations": 999,
        "limitations": "局限性",
    }
    at = _run(explanation)

    assert at.exception == [], f"不应有异常: {at.exception}"
    md_values = _markdown_values(at)
    assert not _contains(md_values, "**建议**")
    assert _contains(md_values, "**结论**")
    assert _contains(md_values, "**局限性**")


def test_recommendations_dict_skipped_other_areas_shown():
    """recommendations 为 dict 时跳过建议区域，其他正常区域仍展示。"""
    explanation = {
        "conclusion": "结论",
        "key_findings_ref": [],
        "data_interpretation": "",
        "recommendations": {"type": "data_supported"},
        "limitations": "局限性",
    }
    at = _run(explanation)

    assert at.exception == [], f"不应有异常: {at.exception}"
    md_values = _markdown_values(at)
    assert not _contains(md_values, "**建议**")
    assert _contains(md_values, "**结论**")
    assert _contains(md_values, "**局限性**")


# ============================================================
# 场景 17: Recommendation 元素非 dict
# ============================================================


def test_recommendation_element_non_dict_skipped_others_shown():
    """Recommendation 元素非 dict 时跳过该元素，其他正常 Recommendation 仍展示。"""
    explanation = {
        "conclusion": "",
        "key_findings_ref": [],
        "data_interpretation": "",
        "recommendations": [
            "not_a_dict",  # 非 dict，跳过
            123,  # 非 dict，跳过
            {
                "type": "data_supported",
                "content": "有效建议一",
            },
            None,  # 非 dict，跳过
            {
                "type": "hypothesis_to_verify",
                "content": "有效建议二",
            },
        ],
        "limitations": "",
    }
    at = _run(explanation)

    assert at.exception == [], f"不应有异常: {at.exception}"
    md_values = _markdown_values(at)
    assert _contains(md_values, "**建议**")

    # 仅 2 个有效 Recommendation
    # 注意：编号基于 enumerate(recs, 1) 的原始位置，非 dict 元素也占用编号
    # recs[0]="not_a_dict" -> 编号 1，跳过
    # recs[1]=123 -> 编号 2，跳过
    # recs[2]=dict -> 编号 3，展示
    # recs[3]=None -> 编号 4，跳过
    # recs[4]=dict -> 编号 5，展示
    assert _contains(md_values, "3. **[数据支持的建议]** 有效建议一")
    assert _contains(md_values, "5. **[待验证的假设]** 有效建议二")

    # 不应出现编号 1、2、4 的建议
    assert not _contains(md_values, "1. **[")
    assert not _contains(md_values, "2. **[")
    assert not _contains(md_values, "4. **[")


def test_recommendation_all_elements_non_dict_only_title():
    """所有 Recommendation 元素均非 dict 时仅展示建议标题，不展示具体建议。"""
    explanation = {
        "conclusion": "结论仍展示",
        "key_findings_ref": [],
        "data_interpretation": "",
        "recommendations": ["x", 123, None, [1, 2]],
        "limitations": "局限性仍展示",
    }
    at = _run(explanation)

    assert at.exception == [], f"不应有异常: {at.exception}"
    md_values = _markdown_values(at)
    # 建议标题仍展示（recs 非空 list）
    assert _contains(md_values, "**建议**")
    # 但无任何具体建议内容（所有元素均非 dict，全部跳过）
    assert not _contains(md_values, "**[数据支持的建议]**")
    assert not _contains(md_values, "**[待验证的假设]**")
    # 其他区域仍展示
    assert _contains(md_values, "**结论**")
    assert _contains(md_values, "**局限性**")


# ============================================================
# 综合异常安全测试：多区域同时异常
# ============================================================


def test_multiple_abnormal_areas_simultaneously_no_crash():
    """key_findings_ref 和 recommendations 同时异常时仍不崩溃，正常区域仍展示。"""
    explanation = {
        "conclusion": "结论正常",
        "key_findings_ref": "not_a_list",
        "data_interpretation": "数据解读正常",
        "recommendations": 12345,
        "limitations": "局限性正常",
    }
    at = _run(explanation)

    assert at.exception == [], f"不应有异常: {at.exception}"
    md_values = _markdown_values(at)

    # 异常区域跳过
    assert not _contains(md_values, "**关键发现**")
    assert not _contains(md_values, "**建议**")
    assert len(at.dataframe) == 0

    # 正常区域仍展示
    assert _contains(md_values, "**结论**")
    assert _contains(md_values, "结论正常")
    assert _contains(md_values, "**数据解读**")
    assert _contains(md_values, "数据解读正常")
    assert _contains(md_values, "**局限性**")
    assert _contains(md_values, "局限性正常")


def test_mixed_valid_and_invalid_findings_and_recs():
    """Finding 和 Recommendation 混合有效与无效元素，仅展示有效项，不崩溃。"""
    explanation = {
        "conclusion": "结论",
        "key_findings_ref": [
            {
                "finding_id": "f1",
                "metric": "Sales",
                "period": None,
                "value": 100,
                "unit": "元",
                "direction": None,
                "source": "agg",
            },
            "invalid_finding",
            {
                "finding_id": "f2",
                "metric": "Profit",
                "period": "2024-01",
                "value": 50,
                "unit": None,
                "direction": "up",
                "source": "agg2",
            },
        ],
        "data_interpretation": "解读",
        "recommendations": [
            "invalid_rec",
            {"type": "hypothesis_to_verify", "content": "有效建议"},
            999,
        ],
        "limitations": "局限",
    }
    at = _run(explanation)

    assert at.exception == [], f"不应有异常: {at.exception}"
    md_values = _markdown_values(at)

    # 关键发现：2 个有效 Finding
    assert len(at.dataframe) == 1
    df = at.dataframe[0].value
    assert len(df) == 2
    assert df.iloc[0]["Finding ID"] == "f1"
    assert df.iloc[1]["Finding ID"] == "f2"

    # 建议：编号 2 为有效建议（recs[1]）
    assert _contains(md_values, "**建议**")
    assert _contains(md_values, "2. **[待验证的假设]** 有效建议")
    assert not _contains(md_values, "1. **[")
    assert not _contains(md_values, "3. **[")

    # 其他正常区域
    assert _contains(md_values, "**结论**")
    assert _contains(md_values, "**数据解读**")
    assert _contains(md_values, "**局限性**")