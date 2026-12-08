"""真实 Chroma 向量检索集成测试。

使用独立临时 persist_directory，真实 HuggingFaceEmbeddings，真实 similarity_search。
不 mock 任何向量检索环节。不访问正式 chroma_db/。
"""
import os
import pandas as pd
import pytest

from src.rag import (
    retrieve_context,
    check_dataset_applicable,
    _build_general_vectorstore,
    _build_dataset_vectorstore,
    _load_and_split,
    _GENERAL_KNOWLEDGE_FILE,
    _DATASET_KNOWLEDGE_FILE,
)


SUPERSTORE_COLUMNS = [
    "Row ID", "Order ID", "Order Date", "Ship Date", "Ship Mode",
    "Customer ID", "Customer Name", "Segment", "City", "State",
    "Country", "Postal Code", "Market", "Region", "Product ID",
    "Category", "Sub-Category", "Product Name", "Sales", "Quantity",
    "Discount", "Profit", "Shipping Cost", "Order Priority",
]


@pytest.fixture
def temp_chroma_dir(tmp_path, monkeypatch):
    """将 _PERSIST_DIR 指向独立临时目录，隔离正式数据库。"""
    monkeypatch.setattr("src.rag._PERSIST_DIR", str(tmp_path))
    return tmp_path


class TestRealGeneralKnowledge:
    """真实向量检索通用知识。"""

    def test_general_vectorstore_creates_collection(self, temp_chroma_dir):
        """_build_general_vectorstore 在临时目录创建真实 Chroma collection。"""
        vs = _build_general_vectorstore()
        assert vs is not None
        assert vs._collection.count() > 0

    def test_general_retrieves_relevant_rule(self, temp_chroma_dir):
        """检索"记录数"应返回包含记录数语义的通用规则。"""
        context, sources = retrieve_context("记录数是什么意思", df=None, k=3)
        assert len(context) > 0
        assert "记录数" in context or "size" in context
        assert "【通用业务知识】" in context
        assert len(sources) > 0
        for s in sources:
            assert s["type"] == "general"
            assert "file" in s
            assert "matched_content" in s

    def test_general_retrieves_filter_rule(self, temp_chroma_dir):
        """检索"筛选条件"应返回包含筛选条件保留的通用规则。"""
        context, sources = retrieve_context("筛选条件必须保留", df=None, k=3)
        assert len(context) > 0
        assert "筛选" in context

    def test_general_sources_have_correct_file(self, temp_chroma_dir):
        """通用知识来源文件名为 general_rules.txt。"""
        context, sources = retrieve_context("聚合", df=None, k=2)
        assert len(sources) > 0
        for s in sources:
            assert s["file"] == "general_rules.txt"

    def test_general_metadata_has_source_and_type(self, temp_chroma_dir):
        """真实 Chroma 文档 metadata 包含 source 和 type 键。"""
        vs = _build_general_vectorstore()
        results = vs.similarity_search("记录数", k=1)
        assert len(results) > 0
        doc = results[0]
        assert "source" in doc.metadata
        assert "type" in doc.metadata
        assert doc.metadata["source"] == "general_rules.txt"
        assert doc.metadata["type"] == "general"


class TestRealDatasetKnowledge:
    """真实向量检索数据集专属知识。"""

    def test_dataset_vectorstore_creates_collection(self, temp_chroma_dir):
        """_build_dataset_vectorstore 在临时目录创建真实 Chroma collection。"""
        vs = _build_dataset_vectorstore()
        assert vs is not None
        assert vs._collection.count() > 0

    def test_applicable_df_retrieves_dataset_knowledge(self, temp_chroma_dir):
        """Superstore 结构 df 应同时检索到通用和专属知识。"""
        df = pd.DataFrame({col: [1] for col in SUPERSTORE_COLUMNS})
        context, sources = retrieve_context("销售额", df=df, k=3)
        assert "【数据集字段说明】" in context
        assert "【通用业务知识】" in context
        assert "Sales" in context or "销售额" in context
        source_types = {s["type"] for s in sources}
        assert "dataset_specific" in source_types
        assert "general" in source_types

    def test_non_applicable_df_no_dataset_knowledge(self, temp_chroma_dir):
        """非 Superstore 结构 df 不应检索到专属知识。"""
        df = pd.DataFrame({"姓名": [1], "年龄": [2], "部门": [3]})
        context, sources = retrieve_context("统计人数", df=df, k=3)
        assert "【数据集字段说明】" not in context
        for s in sources:
            assert s["type"] == "general"

    def test_dataset_sources_have_correct_file(self, temp_chroma_dir):
        """数据集专属知识来源文件名为 data_dict.txt。"""
        df = pd.DataFrame({col: [1] for col in SUPERSTORE_COLUMNS})
        context, sources = retrieve_context("销售额", df=df, k=2)
        dataset_sources = [s for s in sources if s["type"] == "dataset_specific"]
        assert len(dataset_sources) > 0
        for s in dataset_sources:
            assert s["file"] == "data_dict.txt"

    def test_dataset_metadata_has_source_and_type(self, temp_chroma_dir):
        """真实 Chroma 数据集文档 metadata 包含 source 和 type 键。"""
        vs = _build_dataset_vectorstore()
        results = vs.similarity_search("Sales", k=1)
        assert len(results) > 0
        doc = results[0]
        assert "source" in doc.metadata
        assert "type" in doc.metadata
        assert doc.metadata["source"] == "data_dict.txt"
        assert doc.metadata["type"] == "dataset_specific"


class TestRealDedupAndInit:
    """真实去重和重复初始化测试。"""

    def test_duplicate_init_no_duplicate_docs(self, temp_chroma_dir):
        """重复调用 _build_general_vectorstore 不重复写入文档。"""
        vs1 = _build_general_vectorstore()
        count1 = vs1._collection.count()

        vs2 = _build_general_vectorstore()
        count2 = vs2._collection.count()

        assert count1 == count2
        assert count1 > 0

    def test_general_doc_count_matches_file(self, temp_chroma_dir):
        """通用知识 embedding 数量等于 general_rules.txt 的 chunk 数。"""
        vs = _build_general_vectorstore()
        chunks = _load_and_split(_GENERAL_KNOWLEDGE_FILE)
        assert vs._collection.count() == len(chunks)

    def test_dataset_doc_count_matches_file(self, temp_chroma_dir):
        """数据集知识 embedding 数量等于 data_dict.txt 的 chunk 数。"""
        vs = _build_dataset_vectorstore()
        chunks = _load_and_split(_DATASET_KNOWLEDGE_FILE)
        assert vs._collection.count() == len(chunks)

    def test_dedup_across_collections(self, temp_chroma_dir):
        """同一内容在通用和专属集合中不重复出现在 context 中。"""
        df = pd.DataFrame({col: [1] for col in SUPERSTORE_COLUMNS})
        context, sources = retrieve_context("字段名", df=df, k=5)
        lines = context.split("\n")
        all_content = [l for l in lines if l.strip() and not l.startswith("【")]
        unique_content = set(all_content)
        assert len(all_content) == len(unique_content)


class TestRealApplicability:
    """真实适用性判断与检索联动测试。"""

    def test_superstore_full_match_applicable(self, temp_chroma_dir):
        """Superstore 全字段匹配，适用性为 True。"""
        df = pd.DataFrame({col: [1] for col in SUPERSTORE_COLUMNS})
        applicable, ratio, matched = check_dataset_applicable(df)
        assert applicable is True
        assert ratio == 1.0
        assert len(matched) == 24

    def test_partial_20_cols_applicable(self, temp_chroma_dir):
        """20/24 字段匹配（0.833 >= 0.8），适用性为 True。"""
        df = pd.DataFrame({col: [1] for col in SUPERSTORE_COLUMNS[:20]})
        applicable, ratio, matched = check_dataset_applicable(df)
        assert applicable is True

    def test_partial_5_cols_not_applicable(self, temp_chroma_dir):
        """5/24 字段匹配（0.208 < 0.8），适用性为 False。"""
        df = pd.DataFrame({col: [1] for col in SUPERSTORE_COLUMNS[:5]})
        applicable, ratio, matched = check_dataset_applicable(df)
        assert applicable is False

    def test_different_cols_not_applicable(self, temp_chroma_dir):
        """完全不同字段，适用性为 False。"""
        df = pd.DataFrame({"姓名": [1], "年龄": [2], "部门": [3]})
        applicable, ratio, matched = check_dataset_applicable(df)
        assert applicable is False
        assert ratio == 0.0

    def test_case_insensitive_match(self, temp_chroma_dir):
        """大小写不敏感匹配。"""
        lower_cols = [c.lower() for c in SUPERSTORE_COLUMNS]
        df = pd.DataFrame({col: [1] for col in lower_cols})
        applicable, ratio, matched = check_dataset_applicable(df)
        assert applicable is True
        assert ratio == 1.0