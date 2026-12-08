"""证据记录机制测试。

验证 ask_data_agent 返回值中的 _evidence 和 _plan 字段，
覆盖成功、失败、跳过等多种场景。
"""

import pandas as pd
import pytest
from unittest.mock import MagicMock

from src.agent import ask_data_agent, rewrite_question
from src.plan_generator import generate_with_retry
from src.validators import ValidatedPlan, AskResult, ValidationError


VALID_AGGREGATE_JSON = '{"type":"plan","operation":"aggregate","params":{"agg":"sum","column":"Sales"},"output":{"type":"number","format":"json"}}'
ASK_JSON = '{"type":"ask","message":"请明确统计指标"}'
INVALID_JSON = '{"type":"plan","operation":"aggregate","params":{"agg":"sum","column":"hacked"},"output":{"type":"number","format":"json"}}'


def _make_mock_llm(responses):
    llm = MagicMock()
    if isinstance(responses, str):
        llm.invoke.return_value = MagicMock(content=responses)
    else:
        llm.invoke.side_effect = [MagicMock(content=r) for r in responses]
    return llm


def _make_df():
    return pd.DataFrame({"Sales": [100, 200, 300], "Region": ["A", "B", "A"]})


def _setup_mocks(monkeypatch, llm, rag_context=("",)):
    monkeypatch.setattr("src.agent.get_llm", lambda: llm)
    if len(rag_context) == 1:
        monkeypatch.setattr(
            "src.agent.retrieve_context",
            lambda q, df=None, k=5: (rag_context[0], [])
        )
    else:
        monkeypatch.setattr(
            "src.agent.retrieve_context",
            lambda q, df=None, k=5: (rag_context[0], rag_context[1])
        )


# ── 返回值结构测试 ──

class TestReturnStructure:
    def test_success_returns_evidence_and_plan(self, monkeypatch):
        df = _make_df()
        llm = _make_mock_llm(["总销售额是多少", VALID_AGGREGATE_JSON])
        _setup_mocks(monkeypatch, llm)
        result = ask_data_agent("总销售额是多少", df, history=[], _evidence={})
        assert "_evidence" in result
        assert "_plan" in result
        assert result["status"] == "success"

    def test_ask_returns_evidence_and_plan_none(self, monkeypatch):
        df = _make_df()
        llm = _make_mock_llm(["帮我分析一下", ASK_JSON])
        _setup_mocks(monkeypatch, llm)
        result = ask_data_agent("帮我分析一下", df, history=[], _evidence={})
        assert "_evidence" in result
        assert "_plan" in result
        assert result["_plan"] is None

    def test_validation_error_returns_evidence_and_plan_none(self, monkeypatch):
        df = _make_df()
        llm = _make_mock_llm(["问题", INVALID_JSON, INVALID_JSON, INVALID_JSON])
        _setup_mocks(monkeypatch, llm)
        result = ask_data_agent("问题", df, history=[], _evidence={})
        assert "_evidence" in result
        assert "_plan" in result
        assert result["_plan"] is None
        assert result["status"] == "validation_error"

    def test_llm_error_returns_evidence(self, monkeypatch):
        df = _make_df()
        llm = MagicMock()
        llm.invoke.side_effect = [MagicMock(content="改写"), RuntimeError("API down")]
        _setup_mocks(monkeypatch, llm)
        result = ask_data_agent("总销售额", df, history=[], _evidence={})
        assert "_evidence" in result
        assert "_plan" in result
        assert result["status"] == "llm_error"

    def test_rewrite_error_returns_evidence(self, monkeypatch):
        df = _make_df()
        llm = MagicMock()
        llm.invoke.side_effect = RuntimeError("rewrite failed")
        _setup_mocks(monkeypatch, llm)
        result = ask_data_agent("总销售额", df, history=[], _evidence={})
        assert "_evidence" in result
        assert "rewrite" in result["_evidence"]
        assert result["_evidence"]["rewrite"]["status"] == "failed"


# ── _plan 测试 ──

class TestPlan:
    def test_plan_present_for_validated_plan(self, monkeypatch):
        df = _make_df()
        llm = _make_mock_llm(["总销售额是多少", VALID_AGGREGATE_JSON])
        _setup_mocks(monkeypatch, llm)
        result = ask_data_agent("总销售额是多少", df, history=[], _evidence={})
        assert result["_plan"] is not None
        assert result["_plan"]["operation"] == "aggregate"
        assert "params" in result["_plan"]
        assert "plan_id" in result["_plan"]

    def test_plan_none_for_ask_result(self, monkeypatch):
        df = _make_df()
        llm = _make_mock_llm(["帮我分析", ASK_JSON])
        _setup_mocks(monkeypatch, llm)
        result = ask_data_agent("帮我分析", df, history=[], _evidence={})
        assert result["_plan"] is None

    def test_plan_none_for_validation_error(self, monkeypatch):
        df = _make_df()
        llm = _make_mock_llm(["问题", INVALID_JSON, INVALID_JSON, INVALID_JSON])
        _setup_mocks(monkeypatch, llm)
        result = ask_data_agent("问题", df, history=[], _evidence={})
        assert result["_plan"] is None


# ── rewrite_question 证据测试 ──

class TestRewriteEvidence:
    def test_rewrite_success_evidence(self):
        llm = _make_mock_llm("改写后的问题")
        ev = {}
        result = rewrite_question("问题", llm, [], _evidence=ev)
        assert result == "改写后的问题"
        assert ev["status"] == "success"
        assert ev["duration_s"] is not None
        assert ev["duration_s"] >= 0

    def test_rewrite_failure_evidence(self):
        llm = MagicMock()
        llm.invoke.side_effect = RuntimeError("fail")
        ev = {}
        with pytest.raises(RuntimeError):
            rewrite_question("问题", llm, [], _evidence=ev)
        assert ev["status"] == "failed"
        assert ev["duration_s"] is not None

    def test_rewrite_no_evidence_param_compat(self):
        llm = _make_mock_llm("改写后的问题")
        result = rewrite_question("问题", llm, [])
        assert result == "改写后的问题"
        assert isinstance(result, str)


# ── generate_with_retry 证据测试 ──

class TestPlanGenerationEvidence:
    def test_retry_count_zero(self):
        df = _make_df()
        llm = _make_mock_llm([VALID_AGGREGATE_JSON])
        ev = {}
        result = generate_with_retry("总销售额", df, llm=llm, _evidence=ev)
        assert isinstance(result, ValidatedPlan)
        assert ev["retry_count"] == 0
        assert ev["total_llm_calls"] == 1
        assert ev["status"] == "success"
        assert len(ev["reflect_calls"]) == 0

    def test_retry_count_with_reflect(self):
        df = _make_df()
        llm = _make_mock_llm([INVALID_JSON, VALID_AGGREGATE_JSON])
        ev = {}
        result = generate_with_retry("总销售额", df, llm=llm, _evidence=ev)
        assert isinstance(result, ValidatedPlan)
        assert ev["retry_count"] == 1
        assert ev["total_llm_calls"] == 2
        assert len(ev["reflect_calls"]) == 1

    def test_all_retries_exhausted(self):
        df = _make_df()
        llm = _make_mock_llm([INVALID_JSON, INVALID_JSON, INVALID_JSON])
        ev = {}
        result = generate_with_retry("总销售额", df, llm=llm, _evidence=ev)
        assert isinstance(result, ValidationError)
        assert ev["retry_count"] == 2
        assert ev["total_llm_calls"] == 3
        assert ev["status"] == "validation_failed"

    def test_no_evidence_param_compat(self):
        df = _make_df()
        llm = _make_mock_llm([VALID_AGGREGATE_JSON])
        result = generate_with_retry("总销售额", df, llm=llm)
        assert isinstance(result, ValidatedPlan)

    def test_initial_call_has_duration(self):
        df = _make_df()
        llm = _make_mock_llm([VALID_AGGREGATE_JSON])
        ev = {}
        generate_with_retry("总销售额", df, llm=llm, _evidence=ev)
        assert "duration_s" in ev["initial_call"]
        assert ev["initial_call"]["duration_s"] >= 0


# ── RAG 证据测试 ──

class TestRagEvidence:
    def test_rag_evidence_structure(self, monkeypatch):
        df = _make_df()
        llm = _make_mock_llm(["总销售额是多少", VALID_AGGREGATE_JSON])
        _setup_mocks(monkeypatch, llm, rag_context=("字段说明：Sales是销售额",))
        result = ask_data_agent("总销售额是多少", df, history=[], _evidence={})
        rag_ev = result["_evidence"].get("rag", {})
        assert "context_len" in rag_ev
        assert "sources_count" in rag_ev
        assert "sources" in rag_ev
        assert "entered_prompt" in rag_ev
        assert isinstance(rag_ev["entered_prompt"], bool)

    def test_rag_sources_no_matched_content(self, monkeypatch):
        df = _make_df()
        llm = _make_mock_llm(["总销售额是多少", VALID_AGGREGATE_JSON])
        _setup_mocks(monkeypatch, llm, rag_context=("字段说明：Sales是销售额",))
        result = ask_data_agent("总销售额是多少", df, history=[], _evidence={})
        rag_ev = result["_evidence"].get("rag", {})
        for src in rag_ev.get("sources", []):
            assert "matched_content" not in src
            assert "file" in src
            assert "type" in src


# ── 执行证据测试 ──

class TestExecutionEvidence:
    def test_execution_success_evidence(self, monkeypatch):
        df = _make_df()
        llm = _make_mock_llm(["总销售额是多少", VALID_AGGREGATE_JSON])
        _setup_mocks(monkeypatch, llm)
        result = ask_data_agent("总销售额是多少", df, history=[], _evidence={})
        exec_ev = result["_evidence"].get("execution", {})
        assert exec_ev["status"] == "success"
        assert exec_ev["duration_s"] is not None
        assert "result_type" in exec_ev

    def test_execution_result_type_scalar(self, monkeypatch):
        df = _make_df()
        llm = _make_mock_llm(["总销售额是多少", VALID_AGGREGATE_JSON])
        _setup_mocks(monkeypatch, llm)
        result = ask_data_agent("总销售额是多少", df, history=[], _evidence={})
        assert result["_evidence"]["execution"]["result_type"] == "scalar"


# ── 解释证据测试 ──

class TestExplanationEvidence:
    def test_explanation_skipped_empty_data(self, monkeypatch):
        df = pd.DataFrame({"Sales": [], "Region": []})
        llm = _make_mock_llm(["总销售额是多少", VALID_AGGREGATE_JSON])
        _setup_mocks(monkeypatch, llm)
        result = ask_data_agent("总销售额是多少", df, history=[], _evidence={})
        expl_ev = result["_evidence"].get("explanation", {})
        assert expl_ev["status"] == "skipped"
        assert expl_ev["attempted"] is False

    def test_explanation_evidence_present_on_success(self, monkeypatch):
        df = _make_df()
        llm = _make_mock_llm(["总销售额是多少", VALID_AGGREGATE_JSON])
        _setup_mocks(monkeypatch, llm)
        result = ask_data_agent("总销售额是多少", df, history=[], _evidence={})
        expl_ev = result["_evidence"].get("explanation", {})
        assert "attempted" in expl_ev
        assert "status" in expl_ev

    def test_main_success_explanation_failed_independent(self, monkeypatch):
        df = _make_df()
        llm = MagicMock()
        llm.invoke.side_effect = [
            MagicMock(content="总销售额是多少"),
            MagicMock(content=VALID_AGGREGATE_JSON),
            RuntimeError("explain failed"),
        ]
        _setup_mocks(monkeypatch, llm)
        result = ask_data_agent("总销售额是多少", df, history=[], _evidence={})
        assert result["status"] == "success"
        assert result["explanation"] is None
        expl_ev = result["_evidence"]["explanation"]
        assert expl_ev["status"] == "llm_failed"


# ── 安全测试 ──

class TestSecurity:
    def test_no_api_key_in_evidence(self, monkeypatch):
        df = _make_df()
        llm = _make_mock_llm(["总销售额是多少", VALID_AGGREGATE_JSON])
        _setup_mocks(monkeypatch, llm)
        result = ask_data_agent("总销售额是多少", df, history=[], _evidence={})
        import json
        ev_str = json.dumps(result["_evidence"], default=str)
        assert "api_key" not in ev_str.lower()
        assert "DEEPSEEK_API_KEY" not in ev_str

    def test_no_prompt_in_evidence(self, monkeypatch):
        df = _make_df()
        llm = _make_mock_llm(["总销售额是多少", VALID_AGGREGATE_JSON])
        _setup_mocks(monkeypatch, llm)
        result = ask_data_agent("总销售额是多少", df, history=[], _evidence={})
        import json
        ev_str = json.dumps(result["_evidence"], default=str)
        assert "数据列名" not in ev_str
        assert "字段说明与知识" not in ev_str

    def test_mock_metadata_safely_ignored(self, monkeypatch):
        df = _make_df()
        llm = _make_mock_llm(["总销售额是多少", VALID_AGGREGATE_JSON])
        _setup_mocks(monkeypatch, llm)
        result = ask_data_agent("总销售额是多少", df, history=[], _evidence={})
        rewrite_ev = result["_evidence"]["rewrite"]
        assert "response_metadata" not in rewrite_ev or rewrite_ev["response_metadata"] == {}


# ── 向后兼容测试 ──

class TestBackwardCompat:
    def test_generate_with_retry_no_evidence(self):
        df = _make_df()
        llm = _make_mock_llm([VALID_AGGREGATE_JSON])
        result = generate_with_retry("总销售额", df, llm=llm)
        assert isinstance(result, ValidatedPlan)

    def test_rewrite_question_no_evidence(self):
        llm = _make_mock_llm("改写后的问题")
        result = rewrite_question("问题", llm, [])
        assert isinstance(result, str)

    def test_ask_data_agent_no_evidence_no_extra_keys(self, monkeypatch):
        df = _make_df()
        llm = _make_mock_llm(["总销售额是多少", VALID_AGGREGATE_JSON])
        _setup_mocks(monkeypatch, llm)
        result = ask_data_agent("总销售额是多少", df, history=[])
        assert "_evidence" not in result
        assert "_plan" not in result

    def test_all_return_branches_have_evidence_and_plan(self, monkeypatch):
        df = _make_df()
        llm = _make_mock_llm(["总销售额是多少", VALID_AGGREGATE_JSON])
        _setup_mocks(monkeypatch, llm)
        result = ask_data_agent("总销售额是多少", df, history=[], _evidence={})
        assert "_evidence" in result
        assert "_plan" in result