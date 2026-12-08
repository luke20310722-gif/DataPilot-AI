import os
import io
import hashlib
import uuid
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from src.agent import ask_data_agent
from src.data_quality import check_data_quality
from src.explanation_display import render_explanation
from src.dashboard import render_dynamic_kpis, render_field_distribution, render_data_preview


def _parse_uploaded_csv(content: bytes):
    """解析上传的 CSV 内容，返回 (df, error_message)。

    成功时 error_message 为 None，失败时 df 为 None。
    """
    try:
        df = pd.read_csv(io.BytesIO(content), encoding="utf-8-sig")
        return df, None
    except pd.errors.EmptyDataError:
        return None, "上传的文件为空，请检查文件内容后重新上传。"
    except UnicodeDecodeError:
        return None, "文件编码无法识别，请使用 UTF-8 编码的 CSV 文件后重新上传。"
    except pd.errors.ParserError:
        return None, "文件解析失败，请确认上传的是有效的 CSV 格式文件后重新上传。"
    except Exception:
        return None, "文件读取失败，请检查文件内容后重新上传。"


st.set_page_config(page_title="智能数据分析 Agent", page_icon="📊", layout="wide")


@st.cache_data
def _parse_csv(content: bytes):
    return pd.read_csv(io.BytesIO(content), encoding="utf-8-sig")


def _render_result_content(content, figure=None):
    """统一渲染分析结果内容，新结果和历史消息共用此函数。

    Args:
        content: DataFrame / Series / Figure / scalar / str
        figure: plt.Figure | None，独立图表（与 content 分开展示）
    """
    if isinstance(content, pd.DataFrame):
        if figure is not None:
            left, right = st.columns([2, 3])
            with left:
                st.dataframe(content)
            with right:
                st.pyplot(figure)
        else:
            st.dataframe(content, use_container_width=True)
        return

    if isinstance(content, pd.Series):
        st.table(content)
        if figure is not None:
            st.pyplot(figure)
        return

    if isinstance(content, plt.Figure):
        st.pyplot(content)
        return

    if not isinstance(content, (str, bool)) and pd.api.types.is_scalar(content):
        try:
            if pd.isna(content):
                st.info("结果为空值")
                return
        except (TypeError, ValueError):
            pass
        try:
            num = float(content)
            if num == int(num):
                st.metric("分析结果", f"{int(num):,}")
            else:
                st.metric("分析结果", f"{num:,.2f}")
        except (TypeError, ValueError, OverflowError):
            st.metric("分析结果", str(content))
        if figure is not None:
            st.pyplot(figure)
        return

    st.markdown(str(content))
    if figure is not None:
        st.pyplot(figure)


st.markdown(
    """
    <style>
    /* 隐藏顶部 header 和底部 footer */
    header[data-testid="stHeader"] { visibility: hidden; }
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }

    /* 主页面背景 */
    .stApp { background-color: #F5F7FA; }

    /* 侧边栏背景 */
    section[data-testid="stSidebar"] {
        background-color: #1E293B;
    }

    /* 侧边栏通用文字 */
    section[data-testid="stSidebar"] .stMarkdown,
    section[data-testid="stSidebar"] .stMarkdown p,
    section[data-testid="stSidebar"] .stMarkdown h1,
    section[data-testid="stSidebar"] .stMarkdown h2,
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #E2E8F0 !important;
    }

    /* 侧边栏 selectbox label */
    section[data-testid="stSidebar"] .stSelectbox label,
    section[data-testid="stSidebar"] label {
        color: #CBD5E1 !important;
    }

    /* 侧边栏 selectbox 输入框 */
    section[data-testid="stSidebar"] .stSelectbox [data-baseweb="select"] > div {
        background-color: #334155 !important;
        color: #FFFFFF !important;
    }
    section[data-testid="stSidebar"] [data-baseweb="select"] span {
        color: #FFFFFF !important;
    }

    /* 侧边栏下拉菜单弹出层 */
    [data-baseweb="popover"] [role="listbox"] {
        background-color: #1E293B !important;
    }
    [data-baseweb="popover"] [role="option"] {
        color: #E2E8F0 !important;
    }
    [data-baseweb="popover"] [role="option"]:hover {
        background-color: #334155 !important;
    }

    /* 侧边栏按钮 */
    section[data-testid="stSidebar"] .stButton button {
        background-color: #334155 !important;
        color: #E2E8F0 !important;
        border-color: #475569 !important;
    }

    /* 侧边栏分隔线 */
    section[data-testid="stSidebar"] hr {
        border-color: #475569 !important;
    }

    /* 侧边栏滚动条 */
    section[data-testid="stSidebar"]::-webkit-scrollbar {
        width: 6px;
    }
    section[data-testid="stSidebar"]::-webkit-scrollbar-thumb {
        background-color: #475569;
        border-radius: 3px;
    }

    /* KPI 卡片样式 */
    [data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 12px 16px !important;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    }
    [data-testid="stMetric"] label {
        font-size: 0.85rem !important;
        font-weight: 600 !important;
        color: #64748B !important;
    }
    [data-testid="stMetric"] [data-testid="stMetricValue"] {
        font-size: 1.5rem !important;
        font-weight: 700 !important;
        color: #1E293B !important;
    }
    [data-testid="stMetric"] [data-testid="stMetricDelta"] {
        font-size: 0.8rem !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if "conversations" not in st.session_state:
    _init_conv_id = str(uuid.uuid4())
    st.session_state.conversations = {
        _init_conv_id: {"name": "对话 1", "messages": []}
    }
    st.session_state.current_conversation_id = _init_conv_id

_current_conv_id = st.session_state.current_conversation_id
st.session_state.messages = st.session_state.conversations[_current_conv_id]["messages"]

with st.sidebar:
    if os.getenv("DEEPSEEK_API_KEY"):
        st.markdown('<p style="color: green;">🟢 系统已就绪</p>', unsafe_allow_html=True)
    else:
        st.markdown('<p style="color: red;">🔴 未配置密钥</p>', unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("## 关于本工具")
    st.markdown("用自然语言提问，自动生成分析计划、执行查询并解读结果。")
    st.markdown("### 支持的分析能力")
    st.markdown(
        "1. **全表聚合**：求总和、均值、最大最小、计数\n"
        "2. **分组聚合**：按类别、地区等维度分组统计\n"
        "3. **日期趋势**：按年、月、季度查看趋势并绘图\n"
        "4. **去重计数 Top N**：如订单最多的客户\n"
        "5. **同比/环比**：与去年同期或上一期对比\n"
        "6. **异常检测**：自动识别突增突降周期"
    )
    st.markdown("---")
    view_mode = st.selectbox(
        "选择视图模式",
        options=["表格视图", "图表视图"],
        index=0,
    )
    st.markdown("---")
    st.markdown("## 对话管理")
    if st.button("➕ 新建对话", key="new_conv_btn"):
        _new_conv_id = str(uuid.uuid4())
        _new_name = f"对话 {len(st.session_state.conversations) + 1}"
        st.session_state.conversations[_new_conv_id] = {
            "name": _new_name,
            "messages": []
        }
        st.session_state.current_conversation_id = _new_conv_id
        st.session_state.pop("pending_prompt", None)
        st.rerun()

    for _conv_id, _conv_data in list(st.session_state.conversations.items()):
        _is_current = _conv_id == st.session_state.current_conversation_id
        _conv_cols = st.columns([4, 1])
        with _conv_cols[0]:
            _prefix = "👉 " if _is_current else "　　"
            if st.button(f"{_prefix}{_conv_data['name']}", key=f"switch_{_conv_id}"):
                if not _is_current:
                    st.session_state.current_conversation_id = _conv_id
                    st.session_state.pop("pending_prompt", None)
                    st.rerun()
        with _conv_cols[1]:
            if st.button("🗑", key=f"delete_{_conv_id}"):
                del st.session_state.conversations[_conv_id]
                if not st.session_state.conversations:
                    _fallback_id = str(uuid.uuid4())
                    st.session_state.conversations[_fallback_id] = {
                        "name": "对话 1",
                        "messages": []
                    }
                    st.session_state.current_conversation_id = _fallback_id
                elif _is_current:
                    st.session_state.current_conversation_id = next(
                        iter(st.session_state.conversations)
                    )
                st.session_state.pop("pending_prompt", None)
                st.rerun()


st.title("📊 智能数据分析 Agent")
st.caption("用自然语言提问，自动完成聚合、分组、趋势、同比环比与异常检测")

uploaded_file = st.file_uploader("上传 CSV 文件", type=["csv"], key=f"uploader_{_current_conv_id}")

if uploaded_file is not None:
    content = uploaded_file.getvalue()
    df, error_msg = _parse_uploaded_csv(content)
    if error_msg is not None:
        st.error(error_msg)
        st.stop()
    else:
        df_signature = hashlib.sha256(content).hexdigest()
        st.session_state.conversations[_current_conv_id]["file_content"] = content
        st.session_state.conversations[_current_conv_id]["file_name"] = uploaded_file.name
        st.session_state.conversations[_current_conv_id]["df_signature"] = df_signature
        st.success(
            f"数据上传成功：{uploaded_file.name}，"
            f"{len(df):,} 行 × {len(df.columns)} 列，可以开始提问了"
        )
else:
    _conv = st.session_state.conversations[_current_conv_id]
    if _conv.get("file_content") is not None:
        content = _conv["file_content"]
        df, error_msg = _parse_uploaded_csv(content)
        if error_msg is not None:
            df = None
        else:
            df_signature = hashlib.sha256(content).hexdigest()
    else:
        df = None

if df is None:
    with open("data/superstore_clean.csv", "rb") as f:
        content = f.read()
    df_signature = hashlib.sha256(content).hexdigest()
    df = _parse_csv(content)

_conv = st.session_state.conversations[_current_conv_id]
_file_name = _conv.get("file_name")
if _file_name is not None:
    st.caption(f"📂 当前数据：{_file_name}（{len(df):,} 行 × {len(df.columns)} 列）")
else:
    st.caption(f"📂 当前数据：内置示例数据集 Superstore（{len(df):,} 行 × {len(df.columns)} 列）")

st.subheader("📈 核心指标看板")
render_dynamic_kpis(df)

st.markdown("---")

st.subheader("数据预览")
render_data_preview(df, view_mode)

render_field_distribution(df)

_conv = st.session_state.conversations[_current_conv_id]
if _conv.get("dq_signature") != df_signature:
    try:
        _conv["dq_report"] = check_data_quality(df)
    except Exception:
        _conv["dq_report"] = {
            "summary": {},
            "columns": [],
            "warnings": [],
            "status": "error",
            "message": "数据质量检查出错，已跳过，数据分析功能仍可正常使用",
        }
    _conv["dq_signature"] = df_signature
dq_report = _conv["dq_report"]

with st.expander("📋 数据质量报告", expanded=False):
    if dq_report["status"] == "empty":
        st.warning("数据为空，无法生成质量报告")
    elif dq_report["status"] == "error":
        st.error(dq_report.get("message", "数据质量检查出错"))
    else:
        s = dq_report["summary"]
        m_cols = st.columns(4)
        m_cols[0].metric("数据行数", f"{s['row_count']:,}")
        m_cols[1].metric("字段数量", s["column_count"])
        m_cols[2].metric("完全重复记录", s["duplicate_row_count"])
        rid_dup = s["row_id_duplicate_count"]
        m_cols[3].metric("Row ID 重复", rid_dup if rid_dup is not None else "N/A")
        st.markdown("**字段缺失情况：**")
        st.dataframe(pd.DataFrame(dq_report["columns"]), use_container_width=True)
        if dq_report["warnings"]:
            st.markdown("**警告与提示：**")
            for w in dq_report["warnings"]:
                label = w["field"] if w["field"] else "（全表）"
                text = f"[{label}] {w['message']}"
                if w["level"] == "warning":
                    st.warning(text)
                else:
                    st.info(text)
        else:
            st.success("未发现数据质量问题")


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        _render_result_content(message["content"], message.get("figure"))

if not st.session_state.messages:
    if uploaded_file is None:
        st.subheader("💡 试试这些问题")
        st.caption("选择一个问题立即体验，或在下方输入你的问题")
        ex_cols = st.columns(3)
        examples = [
            "总销售额是多少",
            "按地区统计销售额",
            "月度销售额趋势",
            "订单最多的客户",
            "各地区销售额同比",
            "检测销售额异常波动",
        ]
        for i, label in enumerate(examples):
            with ex_cols[i % 3]:
                if st.button(label):
                    st.session_state["pending_prompt"] = label
    else:
        st.subheader("💡 开始提问")
        st.info(
            "输入你的问题即可开始分析，例如：按某列分组统计、某列的总和、"
            "某日期列的趋势、同比环比或异常检测。"
        )

_chat_placeholder = (
    "请输入你的问题，例如：月度销售额趋势"
    if uploaded_file is None
    else "请输入你的数据分析问题"
)
prompt = st.chat_input(_chat_placeholder)
if not prompt and "pending_prompt" in st.session_state:
    prompt = st.session_state.pop("pending_prompt")

if prompt:
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        with st.spinner("正在分析数据..."):
            history = []
            for msg in st.session_state.messages[:-1]:
                if msg["role"] == "user":
                    history.append({"user": msg["content"], "assistant": ""})
                elif msg["role"] == "assistant" and history:
                    history[-1]["assistant"] = msg.get("text", str(msg["content"]))

            response = ask_data_agent(prompt, df, history)

            rewritten = response["rewritten_question"]
            context = response.get("context", "")
            context_sources = response.get("context_sources", [])
            status = response["status"]

            st.info(f"🔍 我理解你的问题是：{rewritten}")

            display_content = None
            figure = response.get("figure")

            if status == "success":
                result = response["data"]

                if isinstance(result, pd.DataFrame) and "is_anomaly" in result.columns:
                    n_anomaly = int(result["is_anomaly"].sum())
                    if n_anomaly > 0:
                        st.warning(f"⚠️ 检测到 {n_anomaly} 个异常周期")
                    else:
                        st.info("未检测到异常")

                _render_result_content(result, figure)

                if isinstance(result, pd.DataFrame):
                    display_content = result
                    summary = f"返回 DataFrame，{len(result)} 行 × {len(result.columns)} 列"
                elif isinstance(result, pd.Series):
                    display_content = result
                    summary = f"返回 Series，{len(result)} 个值"
                elif isinstance(result, plt.Figure):
                    display_content = result
                    summary = "返回图表"
                elif not isinstance(result, str) and pd.api.types.is_scalar(result):
                    display_content = result
                    summary = str(result)[:200]
                else:
                    display_content = str(result)
                    summary = str(result)[:200]

                success_msg = response.get("message")
                if success_msg:
                    st.info(success_msg)

                explanation = response.get("explanation")
                render_explanation(explanation)
            elif status == "ask":
                msg_text = response["message"]
                st.markdown(msg_text)
                display_content = msg_text
                summary = f"追问用户：{msg_text}"
            else:
                msg_text = response.get("message", "分析失败，请稍后重试。")
                st.error(msg_text)
                display_content = msg_text
                summary = msg_text

            if context_sources:
                source_names = sorted({s["file"] for s in context_sources})
                with st.expander("📚 知识参考"):
                    st.markdown(
                        "本次分析参考知识：" + "、".join(source_names)
                    )

            st.session_state.messages.append({
                "role": "assistant",
                "content": display_content,
                "text": summary,
                "figure": figure,
            })