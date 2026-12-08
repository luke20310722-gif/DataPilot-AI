import pytest
import pandas as pd
from unittest.mock import MagicMock


def _read_dict():
    with open("knowledge/data_dict.txt", "r", encoding="utf-8") as f:
        return f.read()


def test_data_dict_readable():
    text = _read_dict()
    assert len(text) > 0
    assert "字段名：" in text


def test_data_dict_split_24_fields():
    text = _read_dict()
    chunks = [c for c in text.split("\n\n") if c.strip()]
    assert len(chunks) == 24


def test_data_dict_covers_all_csv_columns():
    df = pd.read_csv("data/superstore_clean.csv", encoding="utf-8-sig")
    text = _read_dict()
    for col in df.columns:
        assert f"字段名：{col}" in text, f"字段 '{col}' 未在数据字典中定义"


def test_data_dict_no_typo():
    text = _read_dict()
    assert "Customer Nmae" not in text
    assert "Customer Name" in text
    assert "Sub_Category" not in text
    assert "Sub-Category" in text


def test_data_dict_has_shipping_cost():
    text = _read_dict()
    assert "字段名：Shipping Cost" in text
    assert "运费" in text


def test_data_dict_has_order_priority():
    text = _read_dict()
    assert "字段名：Order Priority" in text
    assert "Critical" in text


def test_data_dict_has_postal_code_warning():
    text = _read_dict()
    assert "字段名：Postal Code" in text
    assert "80.5%" in text
    assert "标识符" in text


def test_data_dict_has_profit_negative():
    text = _read_dict()
    assert "字段名：Profit" in text
    assert "负值" in text
    assert "亏损" in text


def test_data_dict_has_market_values():
    text = _read_dict()
    assert "US" in text
    assert "APAC" in text
    assert "EMEA" in text
    assert "LATAM" in text


def test_data_dict_has_segment_values():
    text = _read_dict()
    assert "Consumer" in text
    assert "Corporate" in text
    assert "Home Office" in text


def test_data_dict_region_not_market():
    text = _read_dict()
    assert "与Market不是同一个地理层级" in text


def test_retrieve_context_with_mock(monkeypatch):
    mock_vs = MagicMock()
    mock_vs.similarity_search.return_value = [
        MagicMock(page_content="字段名：Sales\n含义：销售额", metadata={"source": "general_rules.txt"}),
        MagicMock(page_content="字段名：Profit\n含义：利润", metadata={"source": "general_rules.txt"}),
    ]
    monkeypatch.setattr("src.rag._build_general_vectorstore", lambda: mock_vs)

    from src.rag import retrieve_context

    result, sources = retrieve_context("销售额")
    assert "销售额" in result
    assert "利润" in result
    assert len(sources) == 2


def test_retrieve_context_dedup(monkeypatch):
    mock_vs = MagicMock()
    mock_vs.similarity_search.return_value = [
        MagicMock(page_content="字段名：Sales\n含义：销售额", metadata={"source": "general_rules.txt"}),
        MagicMock(page_content="字段名：Sales\n含义：销售额", metadata={"source": "general_rules.txt"}),
    ]
    monkeypatch.setattr("src.rag._build_general_vectorstore", lambda: mock_vs)

    from src.rag import retrieve_context

    result, sources = retrieve_context("销售额")
    assert result.count("字段名：Sales") == 1


def test_retrieve_context_empty_results(monkeypatch):
    mock_vs = MagicMock()
    mock_vs.similarity_search.return_value = []
    monkeypatch.setattr("src.rag._build_general_vectorstore", lambda: mock_vs)

    from src.rag import retrieve_context

    result, sources = retrieve_context("不相关的问题")
    assert result == ""
    assert sources == []


def test_rag_embeddings_lazy_loading(monkeypatch):
    import importlib
    import src.rag

    call_count = {"n": 0}
    mock_instance = MagicMock(name="mock_embeddings")

    def fake_ctor(*args, **kwargs):
        call_count["n"] += 1
        return mock_instance

    original_embeddings = src.rag._embeddings

    try:
        importlib.reload(src.rag)
        assert src.rag._embeddings is None, "导入后 _embeddings 应为 None"
        assert call_count["n"] == 0, "导入时不应调用 HuggingFaceEmbeddings"

        monkeypatch.setattr(src.rag, "HuggingFaceEmbeddings", fake_ctor)

        result1 = src.rag._get_embeddings()
        assert call_count["n"] == 1, "首次调用应初始化一次"
        assert result1 is mock_instance, "应返回 mock 实例"
        assert src.rag._embeddings is mock_instance, "_embeddings 应被设置"

        result2 = src.rag._get_embeddings()
        assert call_count["n"] == 1, "重复调用不应再次初始化"
        assert result2 is result1, "应返回同一实例"
    finally:
        importlib.reload(src.rag)
        src.rag._embeddings = original_embeddings