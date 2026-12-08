"""CSV 上传解析辅助函数测试。

app.py 是 Streamlit 脚本，导入即执行 UI 命令，无法直接在 pytest 中导入。
本测试通过 AST 提取 _parse_uploaded_csv 函数定义，在不触发 Streamlit 的情况下测试其逻辑。
"""
import ast
import io
import pandas as pd
import pytest


def _load_parse_function():
    """从 app.py 提取 _parse_uploaded_csv 函数，避免触发 Streamlit 执行。"""
    with open("app.py", "r", encoding="utf-8") as f:
        source = f.read()
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_parse_uploaded_csv":
            func_code = ast.get_source_segment(source, node)
            ns = {"io": io, "pd": pd}
            exec(func_code, ns)
            return ns["_parse_uploaded_csv"]
    raise RuntimeError("_parse_uploaded_csv not found in app.py")


_parse_uploaded_csv = _load_parse_function()


def test_valid_csv():
    """正常 CSV：返回 DataFrame 和 None。"""
    content = b"a,b\n1,2\n3,4\n"
    df, error = _parse_uploaded_csv(content)
    assert error is None
    assert isinstance(df, pd.DataFrame)
    assert df.shape == (2, 2)
    assert df["a"].tolist() == [1, 3]


def test_empty_file():
    """空文件：返回 None 和包含'空'的友好提示。"""
    content = b""
    df, error = _parse_uploaded_csv(content)
    assert df is None
    assert error is not None
    assert "空" in error


def test_bad_encoding():
    """GBK 编码内容：返回 None 和包含'编码'的友好提示。"""
    content = "a,b\n1,测试\n".encode("gbk")
    df, error = _parse_uploaded_csv(content)
    assert df is None
    assert error is not None
    assert "编码" in error


def test_binary_garbage():
    """二进制垃圾数据：返回 None 和友好提示，不抛异常。"""
    content = b"\xff\xfe\xfd\xfc\xfb\xfa"
    df, error = _parse_uploaded_csv(content)
    assert df is None
    assert error is not None


def test_valid_csv_with_chinese():
    """含中文的 UTF-8-sig CSV：正常解析。"""
    content = "日期,指标\n2023-01-01,100\n".encode("utf-8-sig")
    df, error = _parse_uploaded_csv(content)
    assert error is None
    assert isinstance(df, pd.DataFrame)
    assert df.shape == (1, 2)
    assert "日期" in df.columns


def test_input_not_mutated():
    """解析函数不修改输入内容。"""
    content = b"a,b\n1,2\n"
    original = bytes(content)
    _parse_uploaded_csv(content)
    assert content == original


def test_error_message_no_traceback():
    """错误提示不包含 Python 异常堆栈或内部路径。"""
    content = b""
    df, error = _parse_uploaded_csv(content)
    assert df is None
    assert "Traceback" not in error
    assert ".py" not in error
    assert "line" not in error.lower()