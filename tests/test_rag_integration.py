import pytest
import pandas as pd
from unittest.mock import MagicMock

from src.rag import (
    retrieve_context,
    check_dataset_applicable,
    _extract_field_names,
    _normalize_col,
    _DATASET_KNOWLEDGE_FILE,
    _GENERAL_KNOWLEDGE_FILE,
    _APPLICABILITY_THRESHOLD,
)


SUPERSTORE_COLUMNS = [
    "Row ID", "Order ID", "Order Date", "Ship Date", "Ship Mode",
    "Customer ID", "Customer Name", "Segment", "City", "State",
    "Country", "Postal Code", "Market", "Region", "Product ID",
    "Category", "Sub-Category", "Product Name", "Sales", "Quantity",
    "Discount", "Profit", "Shipping Cost", "Order Priority",
]


def _make_superstore_df():
    return pd.DataFrame({col: [1] for col in SUPERSTORE_COLUMNS})


def _make_mock_doc(content, source="general_rules.txt"):
    return MagicMock(page_content=content, metadata={"source": source})


class TestGeneralRulesFile:
    """通用知识文件 general_rules.txt 完整性测试。"""

    def test_general_rules_file_exists(self):
        import os
        assert os.path.exists(_GENERAL_KNOWLEDGE_FILE)

    def test_general_rules_has_content(self):
        from src.rag import _load_and_split
        chunks = _load_and_split(_GENERAL_KNOWLEDGE_FILE)
        assert len(chunks) >= 8

    def test_general_rules_contains_size_rule(self):
        from src.rag import _load_and_split
        chunks = _load_and_split(_GENERAL_KNOWLEDGE_FILE)
        joined = "\n\n".join(chunks)
        assert "记录数语义" in joined
        assert "size" in joined

    def test_general_rules_contains_no_entity_inference_rule(self):
        from src.rag import _load_and_split
        chunks = _load_and_split(_GENERAL_KNOWLEDGE_FILE)
        joined = "\n\n".join(chunks)
        assert "禁止业务实体推断" in joined


class TestExtractFieldNames:
    """_extract_field_names 字段名提取测试。"""

    def test_extract_field_names_from_data_dict(self):
        fields = _extract_field_names(_DATASET_KNOWLEDGE_FILE)
        assert len(fields) == 24
        assert "Sales" in fields
        assert "Order Date" in fields
        assert "Sub-Category" in fields

    def test_extract_field_names_nonexistent_file(self):
        fields = _extract_field_names("knowledge/nonexistent.txt")
        assert fields == set()

    def test_extract_field_names_strips_whitespace(self):
        import tempfile, os
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f:
            f.write("字段名：  带空格  \n字段名：正常\n")
            tmp_path = f.name
        try:
            fields = _extract_field_names(tmp_path)
            assert "带空格" in fields
            assert "正常" in fields
        finally:
            os.unlink(tmp_path)


class TestNormalizeCol:
    """_normalize_col 列名规范化测试。"""

    def test_normalize_lowercases(self):
        assert _normalize_col("Sales") == "sales"

    def test_normalize_strips_whitespace(self):
        assert _normalize_col("  Sales  ") == "sales"

    def test_normalize_handles_non_string(self):
        assert _normalize_col(123) == "123"


class TestCheckDatasetApplicable:
    """check_dataset_applicable 数据集适用性判断测试。"""

    def test_applicable_superstore_full_match(self):
        df = _make_superstore_df()
        applicable, ratio, matched = check_dataset_applicable(df)
        assert applicable is True
        assert ratio == 1.0
        assert len(matched) == 24

    def test_not_applicable_completely_different(self):
        df = pd.DataFrame({"姓名": [1], "年龄": [2], "部门": [3]})
        applicable, ratio, matched = check_dataset_applicable(df)
        assert applicable is False
        assert ratio == 0.0

    def test_not_applicable_partial_overlap_below_threshold(self):
        partial_cols = SUPERSTORE_COLUMNS[:5]
        df = pd.DataFrame({col: [1] for col in partial_cols})
        applicable, ratio, matched = check_dataset_applicable(df)
        assert applicable is False
        assert ratio < _APPLICABILITY_THRESHOLD

    def test_applicable_partial_overlap_above_threshold(self):
        partial_cols = SUPERSTORE_COLUMNS[:20]
        df = pd.DataFrame({col: [1] for col in partial_cols})
        applicable, ratio, matched = check_dataset_applicable(df)
        assert applicable is True
        assert ratio >= _APPLICABILITY_THRESHOLD

    def test_applicable_case_insensitive(self):
        lower_cols = [c.lower() for c in SUPERSTORE_COLUMNS]
        df = pd.DataFrame({col: [1] for col in lower_cols})
        applicable, ratio, matched = check_dataset_applicable(df)
        assert applicable is True
        assert ratio == 1.0

    def test_not_applicable_empty_df(self):
        df = pd.DataFrame()
        applicable, ratio, matched = check_dataset_applicable(df)
        assert applicable is False

    def test_not_applicable_non_dataframe(self):
        applicable, ratio, matched = check_dataset_applicable("not a df")
        assert applicable is False
        assert ratio == 0.0

    def test_not_applicable_none(self):
        applicable, ratio, matched = check_dataset_applicable(None)
        assert applicable is False

    def test_custom_threshold(self):
        partial_cols = SUPERSTORE_COLUMNS[:5]
        df = pd.DataFrame({col: [1] for col in partial_cols})
        applicable, ratio, matched = check_dataset_applicable(df, threshold=0.1)
        assert applicable is True


class TestRetrieveContextReturnType:
    """retrieve_context 返回类型和结构测试。"""

    def test_returns_tuple(self, monkeypatch):
        mock_vs = MagicMock()
        mock_vs.similarity_search.return_value = [_make_mock_doc("测试内容")]
        monkeypatch.setattr("src.rag._build_general_vectorstore", lambda: mock_vs)

        result = retrieve_context("问题")
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_returns_string_and_list(self, monkeypatch):
        mock_vs = MagicMock()
        mock_vs.similarity_search.return_value = [_make_mock_doc("测试内容")]
        monkeypatch.setattr("src.rag._build_general_vectorstore", lambda: mock_vs)

        context, sources = retrieve_context("问题")
        assert isinstance(context, str)
        assert isinstance(sources, list)

    def test_empty_results_return_empty_string_and_list(self, monkeypatch):
        mock_vs = MagicMock()
        mock_vs.similarity_search.return_value = []
        monkeypatch.setattr("src.rag._build_general_vectorstore", lambda: mock_vs)

        context, sources = retrieve_context("不相关")
        assert context == ""
        assert sources == []


class TestRetrieveContextGeneralOnly:
    """df=None 时仅检索通用知识。"""

    def test_general_only_no_df(self, monkeypatch):
        general_vs = MagicMock()
        general_vs.similarity_search.return_value = [
            _make_mock_doc("规则名：记录数语义\n内容：size", source="general_rules.txt"),
        ]
        monkeypatch.setattr("src.rag._build_general_vectorstore", lambda: general_vs)

        context, sources = retrieve_context("记录数", df=None)
        assert "记录数语义" in context
        assert "【通用业务知识】" in context
        assert "【数据集字段说明】" not in context
        assert len(sources) == 1
        assert sources[0]["type"] == "general"

    def test_general_only_non_applicable_df(self, monkeypatch):
        general_vs = MagicMock()
        general_vs.similarity_search.return_value = [
            _make_mock_doc("规则名：记录数语义", source="general_rules.txt"),
        ]
        dataset_vs = MagicMock()
        dataset_vs.similarity_search.return_value = []

        monkeypatch.setattr("src.rag._build_general_vectorstore", lambda: general_vs)
        monkeypatch.setattr("src.rag._build_dataset_vectorstore", lambda: dataset_vs)

        df = pd.DataFrame({"姓名": [1], "年龄": [2]})
        context, sources = retrieve_context("记录数", df=df)
        assert "【通用业务知识】" in context
        assert "【数据集字段说明】" not in context
        assert all(s["type"] == "general" for s in sources)


class TestRetrieveContextBothTypes:
    """df 匹配 Superstore 时同时检索通用和专属知识。"""

    def test_both_general_and_dataset(self, monkeypatch):
        general_vs = MagicMock()
        general_vs.similarity_search.return_value = [
            _make_mock_doc("规则名：记录数语义", source="general_rules.txt"),
        ]
        dataset_vs = MagicMock()
        dataset_vs.similarity_search.return_value = [
            _make_mock_doc("字段名：Sales\n含义：销售额", source="data_dict.txt"),
        ]

        monkeypatch.setattr("src.rag._build_general_vectorstore", lambda: general_vs)
        monkeypatch.setattr("src.rag._build_dataset_vectorstore", lambda: dataset_vs)

        df = _make_superstore_df()
        context, sources = retrieve_context("销售额", df=df)
        assert "【通用业务知识】" in context
        assert "【数据集字段说明】" in context
        assert "记录数语义" in context
        assert "销售额" in context
        assert len(sources) == 2
        types = {s["type"] for s in sources}
        assert types == {"general", "dataset_specific"}

    def test_dataset_sources_have_correct_file(self, monkeypatch):
        general_vs = MagicMock()
        general_vs.similarity_search.return_value = []
        dataset_vs = MagicMock()
        dataset_vs.similarity_search.return_value = [
            _make_mock_doc("字段名：Sales\n含义：销售额", source="data_dict.txt"),
        ]

        monkeypatch.setattr("src.rag._build_general_vectorstore", lambda: general_vs)
        monkeypatch.setattr("src.rag._build_dataset_vectorstore", lambda: dataset_vs)

        df = _make_superstore_df()
        context, sources = retrieve_context("销售额", df=df)
        dataset_sources = [s for s in sources if s["type"] == "dataset_specific"]
        assert len(dataset_sources) == 1
        assert dataset_sources[0]["file"] == "data_dict.txt"


class TestRetrieveContextDedup:
    """跨集合去重测试。"""

    def test_dedup_within_general(self, monkeypatch):
        general_vs = MagicMock()
        general_vs.similarity_search.return_value = [
            _make_mock_doc("重复内容"),
            _make_mock_doc("重复内容"),
        ]
        monkeypatch.setattr("src.rag._build_general_vectorstore", lambda: general_vs)

        context, sources = retrieve_context("问题")
        assert context.count("重复内容") == 1

    def test_dedup_across_collections(self, monkeypatch):
        shared_content = "字段名：Sales\n含义：销售额"
        general_vs = MagicMock()
        general_vs.similarity_search.return_value = [
            _make_mock_doc(shared_content, source="general_rules.txt"),
        ]
        dataset_vs = MagicMock()
        dataset_vs.similarity_search.return_value = [
            _make_mock_doc(shared_content, source="data_dict.txt"),
        ]

        monkeypatch.setattr("src.rag._build_general_vectorstore", lambda: general_vs)
        monkeypatch.setattr("src.rag._build_dataset_vectorstore", lambda: dataset_vs)

        df = _make_superstore_df()
        context, sources = retrieve_context("销售额", df=df)
        assert context.count("字段名：Sales") == 1


class TestRetrieveContextExceptionHandling:
    """异常降级测试。"""

    def test_general_exception_returns_empty(self, monkeypatch):
        def raise_exc():
            raise RuntimeError("general failed")
        monkeypatch.setattr("src.rag._build_general_vectorstore", raise_exc)

        context, sources = retrieve_context("问题")
        assert context == ""
        assert sources == []

    def test_dataset_exception_general_still_works(self, monkeypatch):
        general_vs = MagicMock()
        general_vs.similarity_search.return_value = [
            _make_mock_doc("规则名：记录数语义", source="general_rules.txt"),
        ]
        def raise_exc():
            raise RuntimeError("dataset failed")

        monkeypatch.setattr("src.rag._build_general_vectorstore", lambda: general_vs)
        monkeypatch.setattr("src.rag._build_dataset_vectorstore", raise_exc)

        df = _make_superstore_df()
        context, sources = retrieve_context("记录数", df=df)
        assert "记录数语义" in context
        assert len(sources) == 1
        assert sources[0]["type"] == "general"

    def test_similarity_search_exception_graceful(self, monkeypatch):
        general_vs = MagicMock()
        general_vs.similarity_search.side_effect = RuntimeError("search failed")
        monkeypatch.setattr("src.rag._build_general_vectorstore", lambda: general_vs)

        context, sources = retrieve_context("问题")
        assert context == ""
        assert sources == []


class TestRetrieveContextSourcesStructure:
    """sources 列表结构测试。"""

    def test_source_has_required_keys(self, monkeypatch):
        general_vs = MagicMock()
        general_vs.similarity_search.return_value = [
            _make_mock_doc("测试内容", source="general_rules.txt"),
        ]
        monkeypatch.setattr("src.rag._build_general_vectorstore", lambda: general_vs)

        context, sources = retrieve_context("问题")
        assert len(sources) == 1
        s = sources[0]
        assert "file" in s
        assert "type" in s
        assert "matched_content" in s

    def test_matched_content_truncated_to_100(self, monkeypatch):
        long_content = "A" * 200
        general_vs = MagicMock()
        general_vs.similarity_search.return_value = [
            _make_mock_doc(long_content, source="general_rules.txt"),
        ]
        monkeypatch.setattr("src.rag._build_general_vectorstore", lambda: general_vs)

        context, sources = retrieve_context("问题")
        assert len(sources[0]["matched_content"]) == 100