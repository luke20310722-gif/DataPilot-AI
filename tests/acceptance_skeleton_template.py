"""核心能力集中验收测试骨架。

基于 docs/acceptance_test_plan.md 设计，覆盖 10 类能力、49 个场景。
本文件仅包含测试框架和 docstring，断言以 TODO 注释标记，待填充实现。

测试数据集：非 Superstore 结构，中性字段名，20 行 × 8 列。
详见 acceptance_test_plan.md 第 1 节。

Mock 边界：
- 真实 execute_plan 场景：直接构造 ValidatedPlan，不 Mock LLM
- Agent 链路场景：Mock get_llm + rewrite_question，走完整 ask_data_agent
"""
import json
import pandas as pd
import pytest
from unittest.mock import MagicMock

from src.agent import ask_data_agent
from src.validators import ValidatedPlan, AskResult, ValidationError, validate_response
from src.whitelist import execute_plan, ResultLimitError
from src.field_profile import generate_field_profile


# ============================================================================
# 共享 Fixture
# ============================================================================

@pytest.fixture
def df_acceptance():
    """验收测试数据集：20 行 × 8 列，中性字段名。

    字段：记录日期(str) 发货日期(str) 业务类别 区域 客户编号 订单编号 指标值 数量
    记录日期范围：2022-03-15 ~ 2023-12-28（年份 2022-2023）
    发货日期范围：2022-03-20 ~ 2024-02-05（年份 2022-2024）
    指标值含 4 个 NaN（行 4, 7, 12, 17）
    """
    return pd.DataFrame({
        "记录日期": [
            "2022-03-15", "2022-06-10", "2022-09-05", "2022-12-20",
            "2023-01-15", "2023-03-10", "2023-06-05", "2023-09-20",
            "2023-12-15", "2023-12-28", "2023-11-10", "2023-08-22",
            "2022-04-01", "2023-02-14", "2023-07-07", "2023-10-30",
            "2023-05-18", "2022-11-11", "2023-10-03", "2023-09-15",
        ],
        "发货日期": [
            "2022-03-20", "2022-06-15", "2022-09-10", "2022-12-25",
            "2023-01-20", "2023-03-15", "2023-06-10", "2023-09-25",
            "2023-12-20", "2024-02-05", "2023-11-15", "2023-08-27",
            "2022-04-06", "2023-02-19", "2023-07-12", "2024-01-15",
            "2023-05-23", "2022-11-16", "2023-10-08", "2023-09-20",
        ],
        "业务类别": [
            "类别A", "类别B", "类别A", "类别C",
            "类别A", "类别B", "类别C", "类别A",
            "类别B", "类别C", "类别A", "类别B",
            "类别B", "类别A", "类别C", "类别A",
            "类别C", "类别C", "类别B", "类别B",
        ],
        "区域": [
            "华东", "华南", "华北", "华东",
            "华南", "华东", "华北", "华东",
            "华南", "华北", "华东", "华南",
            "华北", "华南", "华东", "华北",
            "华南", "华南", "华东", "华北",
        ],
        "客户编号": [
            "C001", "C002", "C001", "C003",
            "C002", "C001", "C004", "C003",
            "C002", "C004", "C001", "C003",
            "C004", "C002", "C001", "C003",
            "C004", "C002", "C001", "C003",
        ],
        "订单编号": [f"ORD-{i:03d}" for i in range(1, 21)],
        "指标值": [
            100.0, 200.0, 150.0, None,
            300.0, 250.0, None, 180.0,
            220.0, 350.0, 280.0, None,
            170.0, 190.0, 310.0, 260.0,
            None, 140.0, 230.0, 290.0,
        ],
        "数量": [
            5, 3, 4, 2, 6, 3, 4, 5, 2, 7,
            4, 3, 5, 2, 6, 3, 4, 2, 5, 3,
        ],
    })


@pytest.fixture
def df_acceptance_typed(df_acceptance):
    """带类型转换的验收数据集：日期列转为 datetime64。"""
    df = df_acceptance.copy()
    df["记录日期"] = pd.to_datetime(df["记录日期"])
    df["发货日期"] = pd.to_datetime(df["发货日期"])
    return df


# ============================================================================
# 辅助函数
# ============================================================================

def _make_plan(operation, params, output_type="number", output_format="json"):
    """构造 ValidatedPlan。"""
    return ValidatedPlan(
        plan_id="test-plan-id",
        operation=operation,
        params=params,
        output_type=output_type,
        output_format=output_format,
    )


def _plan_json(operation, params, output_type="number", output_format="json"):
    """构造 plan JSON 字符串（供 validate_response 解析）。"""
    return json.dumps({
        "type": "plan",
        "operation": operation,
        "params": params,
        "output": {"type": output_type, "format": output_format},
    }, ensure_ascii=False)


def _make_mock_llm(responses):
    """构造 Mock LLM，支持单次或多次 invoke 返回。"""
    llm = MagicMock()
    if isinstance(responses, str):
        llm.invoke.return_value = MagicMock(content=responses)
    else:
        llm.invoke.side_effect = [MagicMock(content=r) for r in responses]
    return llm


def _run_agent(question, rewritten, plan_json, df, monkeypatch):
    """运行完整 agent 链路（Mock LLM）。"""
    llm = _make_mock_llm([rewritten, plan_json])
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    monkeypatch.setattr("src.agent.retrieve_context", lambda q, df=None, k=5: ("", []))
    return ask_data_agent(question, df, history=[])


# ============================================================================
# 1. 基础聚合
# ============================================================================

class Test基础聚合:
    """AC-01 ~ AC-05：全表聚合，无分组无筛选。"""

    def test_AC01_sum(self, df_acceptance_typed):
        """AC-01：全表 sum 聚合，指标值总和预期 3620.0。"""
        plan = _make_plan("aggregate", {"agg": "sum", "column": "指标值"})
        result = execute_plan(plan, df_acceptance_typed)
        # TODO: assert result["data"] == pytest.approx(3620.0)

    def test_AC02_mean(self, df_acceptance_typed):
        """AC-02：全表 mean 聚合，预期 3620/16 = 226.25。"""
        plan = _make_plan("aggregate", {"agg": "mean", "column": "指标值"})
        result = execute_plan(plan, df_acceptance_typed)
        # TODO: assert result["data"] == pytest.approx(226.25)

    def test_AC03_count(self, df_acceptance_typed):
        """AC-03：全表 count 聚合，非空值计数预期 16。"""
        plan = _make_plan("aggregate", {"agg": "count", "column": "指标值"})
        result = execute_plan(plan, df_acceptance_typed)
        # TODO: assert result["data"] == 16

    def test_AC04_max(self, df_acceptance_typed):
        """AC-04：全表 max 聚合，预期 350.0。"""
        plan = _make_plan("aggregate", {"agg": "max", "column": "指标值"})
        result = execute_plan(plan, df_acceptance_typed)
        # TODO: assert result["data"] == pytest.approx(350.0)

    def test_AC05_median(self, df_acceptance_typed):
        """AC-05：全表 median 聚合，预期 215.0。"""
        plan = _make_plan("aggregate", {"agg": "median", "column": "指标值"})
        result = execute_plan(plan, df_acceptance_typed)
        # TODO: assert result["data"] == pytest.approx(215.0)


# ============================================================================
# 2. 多字段分组
# ============================================================================

class Test多字段分组:
    """AC-06 ~ AC-09：分组聚合，1~3 个分组字段。"""

    def test_AC06_single_groupby_sum(self, df_acceptance_typed):
        """AC-06：单字段分组 sum，按业务类别，预期 A:1460 B:1360 C:800。"""
        plan = _make_plan("groupby_agg", {
            "group_by": ["业务类别"], "agg": "sum", "column": "指标值"
        }, "table", "dataframe")
        result = execute_plan(plan, df_acceptance_typed)
        # TODO: 验证 3 组，A=1460, B=1360, C=800

    def test_AC07_two_field_groupby_sum(self, df_acceptance_typed):
        """AC-07：双字段分组 sum，按业务类别+区域，预期 9 组。"""
        plan = _make_plan("groupby_agg", {
            "group_by": ["业务类别", "区域"], "agg": "sum", "column": "指标值"
        }, "table", "dataframe")
        result = execute_plan(plan, df_acceptance_typed)
        # TODO: 验证 9 组，各组 sum 正确

    def test_AC08_three_field_groupby_sum(self, df_acceptance_typed):
        """AC-08：三字段分组（上限），按业务类别+区域+客户编号。"""
        plan = _make_plan("groupby_agg", {
            "group_by": ["业务类别", "区域", "客户编号"], "agg": "sum", "column": "指标值"
        }, "table", "dataframe")
        result = execute_plan(plan, df_acceptance_typed)
        # TODO: 验证多组结果正确

    def test_AC09_groupby_count(self, df_acceptance_typed):
        """AC-09：分组 count，按业务类别 count 指标值，预期 A:7 B:6 C:7。"""
        plan = _make_plan("groupby_agg", {
            "group_by": ["业务类别"], "agg": "count", "column": "指标值"
        }, "table", "dataframe")
        result = execute_plan(plan, df_acceptance_typed)
        # TODO: 验证 A=7, B=6, C=7


# ============================================================================
# 3. 排序（关键验证）
# ============================================================================

class Test排序:
    """AC-10 ~ AC-13：排序行为验证。

    关键发现：
    - groupby_agg 无显式排序，按 group_by 列排序（非聚合结果列）
    - date_groupby_agg 按时间升序
    - groupby_nunique_topn 按计数降序
    - groupby_agg schema 无 sort 参数，无法按聚合结果排序
    """

    def test_AC10_groupby_agg_sort_by_group_column(self, df_acceptance_typed):
        """AC-10：groupby_agg 结果按 group_by 列排序（当前行为）。

        验证：结果按业务类别排序（类别A < 类别B < 类别C），
        而非按指标值 sum 排序（800 < 1360 < 1460）。
        """
        plan = _make_plan("groupby_agg", {
            "group_by": ["业务类别"], "agg": "sum", "column": "指标值"
        }, "table", "dataframe")
        result = execute_plan(plan, df_acceptance_typed)
        data = result["data"]
        # TODO: 验证 data 按业务类别排序，而非按指标值排序
        # TODO: assert data["业务类别"].tolist() == ["类别A", "类别B", "类别C"]

    def test_AC11_date_groupby_sort_ascending(self, df_acceptance_typed):
        """AC-11：date_groupby_agg 按时间粒度升序排序。"""
        plan = _make_plan("date_groupby_agg", {
            "date_column": "记录日期", "granularity": "year",
            "agg": "sum", "column": "指标值"
        }, "table", "dataframe")
        result = execute_plan(plan, df_acceptance_typed)
        data = result["data"]
        # TODO: 验证 year 列升序 [2022, 2023]

    def test_AC12_nunique_topn_sort_descending(self, df_acceptance_typed):
        """AC-12：groupby_nunique_topn 按计数降序排序。"""
        plan = _make_plan("groupby_nunique_topn", {
            "group_by": ["客户编号"], "count_column": "订单编号", "top_n": 10
        }, "table", "dataframe")
        result = execute_plan(plan, df_acceptance_typed)
        data = result["data"]
        # TODO: 验证计数降序 [6, 5, 5, 4]

    def test_AC13_groupby_agg_cannot_sort_by_aggregate(self, df_acceptance_typed):
        """AC-13：GAP — groupby_agg schema 无 sort 参数。

        验证：在 params 中添加 sort 参数 → validators L2 拒绝
        （GROUPBY_AGG_SCHEMA additionalProperties: false）。
        这标记了"按聚合结果排序"能力的缺失。
        """
        plan_json = _plan_json("groupby_agg", {
            "group_by": ["业务类别"], "agg": "sum", "column": "指标值",
            "sort": {"by": "指标值", "order": "desc"}
        }, "table", "dataframe")
        result = validate_response(plan_json, df_acceptance_typed)
        # TODO: assert isinstance(result, ValidationError)
        # TODO: assert result.layer == "L2"


# ============================================================================
# 4. Top N
# ============================================================================

class TestTopN:
    """AC-14 ~ AC-16：分组去重计数取 Top N。"""

    def test_AC14_customer_order_top10(self, df_acceptance_typed):
        """AC-14：客户订单数 Top 10，预期 C001:6 C002:5 C003:5 C004:4。"""
        plan = _make_plan("groupby_nunique_topn", {
            "group_by": ["客户编号"], "count_column": "订单编号", "top_n": 10
        }, "table", "dataframe")
        result = execute_plan(plan, df_acceptance_typed)
        # TODO: 验证 4 行，C001=6, C002=5, C003=5, C004=4

    def test_AC15_top2_truncation(self, df_acceptance_typed):
        """AC-15：Top 2 截断，仅返回 2 行。"""
        plan = _make_plan("groupby_nunique_topn", {
            "group_by": ["客户编号"], "count_column": "订单编号", "top_n": 2
        }, "table", "dataframe")
        result = execute_plan(plan, df_acceptance_typed)
        # TODO: assert len(result["data"]) == 2

    def test_AC16_topn_with_filter(self, df_acceptance_typed):
        """AC-16：带筛选的 Top N，先筛选再计数。"""
        plan = _make_plan("groupby_nunique_topn", {
            "group_by": ["客户编号"], "count_column": "订单编号", "top_n": 10,
            "filters": [{"field": "区域", "operator": "eq", "value": "华东"}]
        }, "table", "dataframe")
        result = execute_plan(plan, df_acceptance_typed)
        # TODO: 验证仅华东区客户的订单数


# ============================================================================
# 5. 多条件筛选
# ============================================================================

class Test多条件筛选:
    """AC-17 ~ AC-21：多 filter 组合，AND 逻辑。"""

    def test_AC17_date_between_plus_category_eq(self, df_acceptance_typed):
        """AC-17：日期 between + 类别 eq，2023年类别A 的指标值 sum。"""
        plan = _make_plan("aggregate", {
            "agg": "sum", "column": "指标值",
            "filters": [
                {"field": "记录日期", "operator": "between", "value": ["2023-01-01", "2023-12-31"]},
                {"field": "业务类别", "operator": "eq", "value": "类别A"},
            ]
        })
        result = execute_plan(plan, df_acceptance_typed)
        # TODO: 验证 2023年类别A 的 sum

    def test_AC18_three_filters(self, df_acceptance_typed):
        """AC-18：三条件 AND，日期 + 类别 + 区域。"""
        plan = _make_plan("aggregate", {
            "agg": "sum", "column": "指标值",
            "filters": [
                {"field": "记录日期", "operator": "between", "value": ["2023-01-01", "2023-12-31"]},
                {"field": "业务类别", "operator": "eq", "value": "类别A"},
                {"field": "区域", "operator": "eq", "value": "华东"},
            ]
        })
        result = execute_plan(plan, df_acceptance_typed)
        # TODO: 验证三条件 AND 结果

    def test_AC19_in_operator(self, df_acceptance_typed):
        """AC-19：in 操作符，类别 in [类别A, 类别B]。"""
        plan = _make_plan("aggregate", {
            "agg": "sum", "column": "指标值",
            "filters": [{"field": "业务类别", "operator": "in", "value": ["类别A", "类别B"]}]
        })
        result = execute_plan(plan, df_acceptance_typed)
        # TODO: 验证 A+B 的 sum = 1460 + 1360 = 2820

    def test_AC20_ne_operator(self, df_acceptance_typed):
        """AC-20：ne 操作符，类别 != 类别A。"""
        plan = _make_plan("aggregate", {
            "agg": "sum", "column": "指标值",
            "filters": [{"field": "业务类别", "operator": "ne", "value": "类别A"}]
        })
        result = execute_plan(plan, df_acceptance_typed)
        # TODO: 验证 B+C 的 sum = 1360 + 800 = 2160

    def test_AC21_numeric_range_gt_lt(self, df_acceptance_typed):
        """AC-21：数值范围 gt + lt，指标值 > 200 且 < 300。"""
        plan = _make_plan("aggregate", {
            "agg": "sum", "column": "指标值",
            "filters": [
                {"field": "指标值", "operator": "gt", "value": 200},
                {"field": "指标值", "operator": "lt", "value": 300},
            ]
        })
        result = execute_plan(plan, df_acceptance_typed)
        # TODO: 验证 200 < 指标值 < 300 的 sum


# ============================================================================
# 6. 日期范围筛选和分组
# ============================================================================

class Test日期范围:
    """AC-22 ~ AC-28：日期筛选、日期分组、年份超范围检查。"""

    def test_AC22_year_filter_sum(self, df_acceptance_typed):
        """AC-22：2023年 between 筛选 + sum，预期 2860.0。"""
        plan = _make_plan("aggregate", {
            "agg": "sum", "column": "指标值",
            "filters": [{"field": "记录日期", "operator": "between", "value": ["2023-01-01", "2023-12-31"]}]
        })
        result = execute_plan(plan, df_acceptance_typed)
        # TODO: assert result["data"] == pytest.approx(2860.0)

    def test_AC23_date_groupby_year(self, df_acceptance_typed):
        """AC-23：按年分组，预期 2022:760 2023:2860。"""
        plan = _make_plan("date_groupby_agg", {
            "date_column": "记录日期", "granularity": "year",
            "agg": "sum", "column": "指标值"
        }, "table", "dataframe")
        result = execute_plan(plan, df_acceptance_typed)
        # TODO: 验证 2022=760, 2023=2860

    def test_AC24_date_groupby_month(self, df_acceptance_typed):
        """AC-24：按月分组，验证多个月份。"""
        plan = _make_plan("date_groupby_agg", {
            "date_column": "记录日期", "granularity": "month",
            "agg": "sum", "column": "指标值"
        }, "table", "dataframe")
        result = execute_plan(plan, df_acceptance_typed)
        # TODO: 验证月份分组结果

    def test_AC25_date_groupby_quarter(self, df_acceptance_typed):
        """AC-25：按季度分组。"""
        plan = _make_plan("date_groupby_agg", {
            "date_column": "记录日期", "granularity": "quarter",
            "agg": "sum", "column": "指标值"
        }, "table", "dataframe")
        result = execute_plan(plan, df_acceptance_typed)
        # TODO: 验证季度分组结果

    def test_AC26_year_out_of_range_coarse(self, df_acceptance, monkeypatch):
        """AC-26：查询 2025年，超出并集范围（2022-2024），粗筛拦截。

        预期 status="ask"，message 含"超出日期范围"。
        """
        # TODO: 构造 Mock LLM，运行 agent，验证 status="ask"

    def test_AC27_year_out_of_range_plan_level(self, df_acceptance, monkeypatch):
        """AC-27：查询 2024年，粗筛通过（并集 2022-2024），但计划筛 记录日期 → 精筛拦截。

        记录日期 max 2023，2024 超出该字段范围。
        预期 status="ask"，message 含"记录日期"。
        """
        # TODO: 构造 Mock LLM 返回筛 记录日期 的计划，验证精筛拦截

    def test_AC28_year_filter_completeness(self, df_acceptance, monkeypatch):
        """AC-28：问 2023年但计划无 filter → 完整性检查拦截。

        预期 status="ask"，message 含"未包含该年份的日期筛选"。
        """
        # TODO: 构造 Mock LLM 返回无 filter 的计划，验证拦截


# ============================================================================
# 7. 缺失值处理
# ============================================================================

class Test缺失值处理:
    """AC-29 ~ AC-33：NaN 值在聚合和分组中的处理。"""

    def test_AC29_sum_skips_nan(self, df_acceptance_typed):
        """AC-29：sum 跳过 NaN，预期 3620.0（4 个 NaN 被跳过）。"""
        plan = _make_plan("aggregate", {"agg": "sum", "column": "指标值"})
        result = execute_plan(plan, df_acceptance_typed)
        # TODO: assert result["data"] == pytest.approx(3620.0)

    def test_AC30_all_nan_column_sum(self, df_acceptance_typed):
        """AC-30：全 NaN 列 sum，预期返回 NaN。"""
        df = df_acceptance_typed.copy()
        df["全空列"] = float("nan")
        plan = _make_plan("aggregate", {"agg": "sum", "column": "全空列"})
        result = execute_plan(plan, df)
        # TODO: assert pd.isna(result["data"])

    def test_AC31_all_nan_group_sum(self, df_acceptance_typed):
        """AC-31：某组全 NaN 的 sum，该组返回 NaN（mask 机制）。"""
        df = df_acceptance_typed.copy()
        df.loc[df["业务类别"] == "类别A", "指标值"] = float("nan")
        plan = _make_plan("groupby_agg", {
            "group_by": ["业务类别"], "agg": "sum", "column": "指标值"
        }, "table", "dataframe")
        result = execute_plan(plan, df)
        # TODO: 验证类别A 组为 NaN，其他组正常

    def test_AC32_nan_group_key_preserved(self, df_acceptance_typed):
        """AC-32：分组键含 NaN，dropna=False 保留 NaN 键成组。"""
        df = df_acceptance_typed.copy()
        df.loc[0:2, "区域"] = None
        plan = _make_plan("groupby_agg", {
            "group_by": ["区域"], "agg": "sum", "column": "指标值"
        }, "table", "dataframe")
        result = execute_plan(plan, df)
        # TODO: 验证结果含 NaN 区域组

    def test_AC33_count_vs_sum_on_nan(self, df_acceptance_typed):
        """AC-33：count vs sum on NaN 组，count=0 但 sum=NaN。"""
        df = df_acceptance_typed.copy()
        df.loc[df["业务类别"] == "类别C", "指标值"] = float("nan")
        plan_sum = _make_plan("groupby_agg", {
            "group_by": ["业务类别"], "agg": "sum", "column": "指标值"
        }, "table", "dataframe")
        plan_count = _make_plan("groupby_agg", {
            "group_by": ["业务类别"], "agg": "count", "column": "指标值"
        }, "table", "dataframe")
        result_sum = execute_plan(plan_sum, df)
        result_count = execute_plan(plan_count, df)
        # TODO: 验证类别C: sum=NaN, count=0


# ============================================================================
# 8. 字段画像衔接
# ============================================================================

class Test字段画像:
    """AC-34 ~ AC-38：字段画像生成与传入 plan_generator。"""

    def test_AC34_profile_contains_all_columns(self, df_acceptance_typed):
        """AC-34：画像文本包含全部 8 个字段名。"""
        profile = generate_field_profile(df_acceptance_typed)
        # TODO: for col in df_acceptance_typed.columns: assert col in profile

    def test_AC35_date_range_in_profile(self, df_acceptance_typed):
        """AC-35：日期列画像含日期范围。"""
        profile = generate_field_profile(df_acceptance_typed)
        # TODO: assert "日期范围" in profile
        # TODO: assert "2022-03-15" in profile

    def test_AC36_numeric_range_in_profile(self, df_acceptance_typed):
        """AC-36：数值列画像含数值范围。"""
        profile = generate_field_profile(df_acceptance_typed)
        # TODO: assert "数值范围" in profile
        # TODO: assert "100.0" in profile

    def test_AC37_sensitive_field_masked(self, df_acceptance_typed):
        """AC-37：敏感字段（客户编号含"客户"）样例值脱敏。"""
        profile = generate_field_profile(df_acceptance_typed)
        # TODO: assert "已脱敏" in profile
        # TODO: assert "C001" not in profile

    def test_AC38_profile_passed_to_generator(self, df_acceptance, monkeypatch):
        """AC-38：画像非空且被传入 generate_with_retry。"""
        from src.plan_generator import generate_with_retry as _original
        captured = {}

        def _wrapper(*args, **kwargs):
            captured["field_profile"] = kwargs.get("field_profile", "")
            return _original(*args, **kwargs)

        monkeypatch.setattr("src.agent.generate_with_retry", _wrapper)
        plan_json = _plan_json("aggregate", {"agg": "sum", "column": "指标值"})
        _run_agent("查询指标值总和", "查询指标值总和", plan_json, df_acceptance, monkeypatch)
        # TODO: assert captured["field_profile"] != ""
        # TODO: assert "记录日期" in captured["field_profile"]


# ============================================================================
# 9. 追问异常处理
# ============================================================================

class Test追问异常:
    """AC-39 ~ AC-46：LLM 追问、错误处理、边界结果。"""

    def test_AC39_llm_returns_ask(self, df_acceptance, monkeypatch):
        """AC-39：LLM 返回 ask 类型 → status="ask"。"""
        ask_json = json.dumps({"type": "ask", "message": "请问您想查询哪个类别？"}, ensure_ascii=False)
        _run_agent("查询数据", "查询数据", ask_json, df_acceptance, monkeypatch)
        # TODO: 验证 status="ask", message="请问您想查询哪个类别？"

    def test_AC40_rewrite_failure(self, df_acceptance, monkeypatch):
        """AC-40：问题改写失败 → status="internal_error"。

        注意：当前无降级回退（P1-3 问题）。
        """
        llm = MagicMock()
        llm.invoke.side_effect = RuntimeError("API timeout")
        monkeypatch.setattr("src.agent.get_llm", lambda: llm)
        monkeypatch.setattr("src.agent.retrieve_context", lambda q, df=None, k=5: ("", []))
        response = ask_data_agent("查询数据", df_acceptance, history=[])
        # TODO: assert response["status"] == "internal_error"
        # TODO: assert "问题改写失败" in response["message"]
        # TODO: assert response["error_detail"] is not None

    def test_AC41_llm_invocation_error(self, df_acceptance, monkeypatch):
        """AC-41：LLM 调用失败 → status="llm_error"。"""
        llm = _make_mock_llm(["重写后问题", None])
        llm.invoke.side_effect = [
            MagicMock(content="重写后问题"),
            RuntimeError("API error"),
        ]
        monkeypatch.setattr("src.agent.get_llm", lambda: llm)
        monkeypatch.setattr("src.agent.retrieve_context", lambda q, df=None, k=5: ("", []))
        response = ask_data_agent("查询数据", df_acceptance, history=[])
        # TODO: assert response["status"] == "llm_error"

    def test_AC42_l2_schema_validation_error(self, df_acceptance, monkeypatch):
        """AC-42：L2 Schema 校验失败（JSON 格式错误）→ status="validation_error"。"""
        _run_agent("查询数据", "查询数据", "not-json", df_acceptance, monkeypatch)
        # TODO: 验证 status="validation_error"

    def test_AC43_l4_field_not_exist(self, df_acceptance, monkeypatch):
        """AC-43：L4 字段不存在 → status="validation_error"。"""
        plan_json = _plan_json("aggregate", {"agg": "sum", "column": "不存在的列"})
        _run_agent("查询数据", "查询数据", plan_json, df_acceptance, monkeypatch)
        # TODO: 验证 status="validation_error", error_detail.layer="L4"

    def test_AC44_year_out_of_range_ask(self, df_acceptance, monkeypatch):
        """AC-44：查询 2025年超出范围 → status="ask"。"""
        plan_json = _plan_json("aggregate", {"agg": "sum", "column": "指标值"})
        _run_agent("查询2025年指标值", "查询2025年指标值", plan_json, df_acceptance, monkeypatch)
        # TODO: 验证 status="ask", message 含"超出"

    def test_AC45_empty_result_after_filter(self, df_acceptance, monkeypatch):
        """AC-45：筛选无匹配 → status="success", data="未查询到匹配数据"。"""
        plan_json = _plan_json("aggregate", {
            "agg": "sum", "column": "指标值",
            "filters": [{"field": "区域", "operator": "eq", "value": "不存在的区域"}]
        })
        _run_agent("查询不存在区域", "查询不存在区域", plan_json, df_acceptance, monkeypatch)
        # TODO: 验证 status="success", data 含"未查询到匹配数据"

    def test_AC46_nan_only_result(self, df_acceptance, monkeypatch):
        """AC-46：全 NaN 聚合结果 → status="success", data="没有有效数值"。"""
        df = df_acceptance.copy()
        df["指标值"] = float("nan")
        plan_json = _plan_json("aggregate", {"agg": "sum", "column": "指标值"})
        _run_agent("查询指标值", "查询指标值", plan_json, df, monkeypatch)
        # TODO: 验证 status="success", data 含"没有有效数值"


# ============================================================================
# 10. 多轮对话
# ============================================================================

class Test多轮对话:
    """AC-47 ~ AC-49：多轮对话历史传入与实体补全。"""

    def test_AC47_history_passed_to_rewrite(self, df_acceptance, monkeypatch):
        """AC-47：history 非空时，rewrite_question 的 prompt 含历史文本。"""
        captured = {}
        llm = MagicMock()

        def invoke_side_effect(prompt):
            captured["prompt"] = prompt
            mock_resp = MagicMock()
            if "改写" in prompt:
                mock_resp.content = "查询指标值总和"
            else:
                mock_resp.content = _plan_json("aggregate", {"agg": "sum", "column": "指标值"})
            return mock_resp

        llm.invoke = invoke_side_effect
        monkeypatch.setattr("src.agent.get_llm", lambda: llm)
        monkeypatch.setattr("src.agent.retrieve_context", lambda q, df=None, k=5: ("", []))
        history = [{"user": "查询2023年指标值", "assistant": "2023年指标值总和为2860"}]
        ask_data_agent("那总和呢", df_acceptance, history=history)
        # TODO: assert "查询2023年指标值" in captured["prompt"]

    def test_AC48_history_fills_entity(self, df_acceptance, monkeypatch):
        """AC-48：历史补全实体，"那华南区呢" + 历史含"指标值"。

        验证 rewrite_question prompt 含历史上下文。
        实际补全效果依赖 LLM，测试仅验证 prompt 含历史。
        """
        captured = {}
        llm = MagicMock()

        def invoke_side_effect(prompt):
            captured["prompt"] = prompt
            mock_resp = MagicMock()
            mock_resp.content = "查询华南区的指标值总和"
            return mock_resp

        llm.invoke = invoke_side_effect
        monkeypatch.setattr("src.agent.get_llm", lambda: llm)
        monkeypatch.setattr("src.agent.retrieve_context", lambda q, df=None, k=5: ("", []))
        history = [{"user": "查询指标值总和", "assistant": "指标值总和为3620"}]
        ask_data_agent("那华南区呢", df_acceptance, history=history)
        # TODO: assert "查询指标值总和" in captured["prompt"]
        # TODO: assert "华南" in captured["prompt"]

    def test_AC49_history_text_not_dataframe(self):
        """AC-49：history 中 assistant 为字符串而非 DataFrame。

        验证 app.py 构建 history 时将 DataFrame 转为 text。
        """
        messages = [
            {"role": "user", "content": "问题1"},
            {"role": "assistant", "content": pd.DataFrame({"A": [1]}), "text": "返回1行", "figure": None},
        ]
        history = []
        for msg in messages:
            if msg["role"] == "user":
                history.append({"user": msg["content"], "assistant": ""})
            elif msg["role"] == "assistant" and history:
                history[-1]["assistant"] = msg.get("text", str(msg["content"]))
        # TODO: assert isinstance(history[0]["assistant"], str)
        # TODO: assert history[0]["assistant"] == "返回1行"