import os
import re
import time

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
import pandas as pd

_embeddings = None

_PERF_ENABLED = os.environ.get("DATAPILOT_PERF") == "1"


def _perf_log(stage, duration_s, **extra):
    if not _PERF_ENABLED:
        return
    parts = ["[PERF] {}: {:.3f}s".format(stage, duration_s)]
    for k, v in extra.items():
        parts.append("{}={}".format(k, v))
    print(" ".join(parts))

_PERSIST_DIR = "chroma_db"
_GENERAL_COLLECTION = "general"
_DATASET_COLLECTION = "langchain"
_GENERAL_KNOWLEDGE_FILE = "knowledge/general_rules.txt"
_DATASET_KNOWLEDGE_FILE = "knowledge/data_dict.txt"
_APPLICABILITY_THRESHOLD = 0.8


def _get_embeddings():
    global _embeddings
    if _embeddings is None:
        _t0 = time.perf_counter()
        _embeddings = HuggingFaceEmbeddings(model_name="shibing624/text2vec-base-chinese")
        _perf_log("rag.get_embeddings", time.perf_counter() - _t0, cached=False)
    else:
        _perf_log("rag.get_embeddings", 0.0, cached=True)
    return _embeddings


def _load_and_split(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()
    return [chunk for chunk in text.split("\n\n") if chunk.strip()]


def _build_collection(collection_name, knowledge_file, knowledge_type):
    embeddings = _get_embeddings()
    _t0 = time.perf_counter()
    vs = Chroma(
        persist_directory=_PERSIST_DIR,
        embedding_function=embeddings,
        collection_name=collection_name,
    )
    _perf_log("rag.chroma_ctor", time.perf_counter() - _t0, collection=collection_name)
    _t0 = time.perf_counter()
    _count = vs._collection.count()
    _perf_log("rag.chroma_count", time.perf_counter() - _t0, collection=collection_name, count=_count)
    if _count > 0:
        return vs
    chunks = _load_and_split(knowledge_file)
    docs = [
        Document(
            page_content=chunk,
            metadata={
                "source": os.path.basename(knowledge_file),
                "type": knowledge_type,
            },
        )
        for chunk in chunks
    ]
    vs = Chroma.from_documents(
        docs,
        embeddings,
        persist_directory=_PERSIST_DIR,
        collection_name=collection_name,
    )
    return vs


def _build_general_vectorstore():
    return _build_collection(
        _GENERAL_COLLECTION, _GENERAL_KNOWLEDGE_FILE, "general"
    )


def _build_dataset_vectorstore():
    return _build_collection(
        _DATASET_COLLECTION, _DATASET_KNOWLEDGE_FILE, "dataset_specific"
    )


def build_vectorstore():
    return _build_dataset_vectorstore()


def _extract_field_names(knowledge_file):
    try:
        with open(knowledge_file, "r", encoding="utf-8") as f:
            text = f.read()
    except (FileNotFoundError, OSError):
        return set()
    fields = set()
    for line in text.split("\n"):
        m = re.match(r"字段名：(.+)", line.strip())
        if m:
            fields.add(m.group(1).strip())
    return fields


def _normalize_col(name):
    return str(name).strip().lower()


def check_dataset_applicable(df, threshold=None):
    if threshold is None:
        threshold = _APPLICABILITY_THRESHOLD
    if not isinstance(df, pd.DataFrame):
        return False, 0.0, set()
    knowledge_fields = _extract_field_names(_DATASET_KNOWLEDGE_FILE)
    if not knowledge_fields:
        return False, 0.0, set()
    knowledge_fields_norm = {_normalize_col(f) for f in knowledge_fields}
    df_columns_norm = {_normalize_col(c) for c in df.columns}
    matched = knowledge_fields_norm & df_columns_norm
    overlap_ratio = len(matched) / len(knowledge_fields_norm)
    return overlap_ratio >= threshold, overlap_ratio, matched


def retrieve_context(question: str, df: pd.DataFrame = None, k: int = 5):
    """检索知识上下文。

    Args:
        question: 用户问题（建议传入改写后的问题）
        df: 当前 DataFrame，用于判断数据集专属知识适用性
        k: 每类知识检索的 top-k

    Returns:
        (context_text, sources)
        context_text: 拼接的知识文本，用于 Prompt 注入
        sources: [{"file": ..., "type": ..., "matched_content": ...}, ...]
    """
    all_results = []
    sources = []

    _rag_t0 = time.perf_counter() if _PERF_ENABLED else 0.0

    try:
        general_vs = _build_general_vectorstore()
        general_results = general_vs.similarity_search(question, k=k)
        for r in general_results:
            content = r.page_content
            source = r.metadata.get("source", "general_rules.txt")
            all_results.append(("general", content))
            sources.append({
                "file": source,
                "type": "general",
                "matched_content": content[:100],
            })
    except Exception:
        pass

    if df is not None:
        try:
            applicable, overlap_ratio, matched = check_dataset_applicable(df)
            if applicable:
                dataset_vs = _build_dataset_vectorstore()
                dataset_results = dataset_vs.similarity_search(question, k=k)
                for r in dataset_results:
                    content = r.page_content
                    source = r.metadata.get("source", "data_dict.txt")
                    all_results.append(("dataset_specific", content))
                    sources.append({
                        "file": source,
                        "type": "dataset_specific",
                        "matched_content": content[:100],
                    })
        except Exception:
            pass

    seen = set()
    general_parts = []
    dataset_parts = []
    for knowledge_type, content in all_results:
        if content not in seen:
            seen.add(content)
            if knowledge_type == "general":
                general_parts.append(content)
            else:
                dataset_parts.append(content)

    sections = []
    if dataset_parts:
        sections.append("【数据集字段说明】\n" + "\n\n".join(dataset_parts))
    if general_parts:
        sections.append("【通用业务知识】\n" + "\n\n".join(general_parts))

    context_text = "\n\n".join(sections)
    if _PERF_ENABLED:
        _perf_log("rag.retrieve_context_total", time.perf_counter() - _rag_t0,
                  sources=len(sources))
    return context_text, sources