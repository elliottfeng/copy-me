from __future__ import annotations

import time
from pathlib import Path

import streamlit as st

from rag.answering import (
    build_messages,
    fallback_text,
    make_client,
    rewrite_query,
    stream_answer,
)
from rag.config import Settings
from rag.knowledge import load_entries
from rag.retrieval import HybridIndex

st.set_page_config(
    page_title="冯宇洋の Chatbot",
    page_icon="💬",
    layout="centered",
    initial_sidebar_state="expanded",
)

try:
    secrets = st.secrets
except Exception:
    secrets = None

settings = Settings.from_sources(secrets)

st.markdown(
    """
    <style>
      .stChatMessage { border-radius: 18px; }
      .block-container { padding-top: 2.2rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("💬 冯宇洋の Chatbot")
st.caption(
    "回答只基于我的个人知识库。知识库没有记录的问题，我会直接告诉你，而不是编造。"
)

if settings.missing_llm_credentials:
    st.error(
        "还没有配置对话模型的 API Key。请在 Streamlit Cloud 的 **Settings → Secrets** "
        "（或本地 `.streamlit/secrets.toml`）中添加：\n\n"
        "```toml\nLLM_API_KEY = \"sk-...\"\nLLM_BASE_URL = \"https://api.deepseek.com/v1\"\n"
        "LLM_MODEL = \"deepseek-chat\"\n```"
    )
    st.stop()


def _knowledge_version() -> str:
    files = list(Path(settings.knowledge_dir).glob("*.md"))
    latest = max((path.stat().st_mtime for path in files), default=0.0)
    return f"{len(files)}:{latest}"


@st.cache_resource(show_spinner="正在加载知识库与向量索引…")
def build_resources(resource_key: str):
    del resource_key  # only used as a cache key
    entries = load_entries(settings.knowledge_dir)
    index = HybridIndex.build(entries, settings)
    return entries, index


@st.cache_resource(show_spinner=False)
def get_client(client_key: str):
    del client_key  # only used as a cache key
    return make_client(settings)


resource_key = (
    f"{settings.embedding_backend}|{settings.embedding_model}|"
    f"{settings.knowledge_dir}|{_knowledge_version()}"
)
client_key = f"{settings.llm_api_key}|{settings.llm_base_url}|{settings.llm_model}"

entries, index = build_resources(resource_key)
client = get_client(client_key)

if not entries:
    st.error(
        "知识库为空。请检查 `knowledge/` 目录下的 Markdown 文件（文件名不要以 `_` 开头）。"
    )
    st.stop()


SUGGESTIONS = [
    "你在微软 Azure 的主要工作是什么？",
    "你在嘀嘀科技担任过什么职位？",
    "你在迅销（优衣库母公司）负责哪些系统？",
    "你熟悉哪些技术栈？",
    "怎么联系你？",
]


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander("参考知识"):
        for i, source in enumerate(sources, start=1):
            st.markdown(
                f"**{i}. {source['title']}** · `{source['id']}` · 匹配度 {source['score']:.2f}"
            )
            if source.get("snippet"):
                st.caption(source["snippet"])


def render_history() -> None:
    for message in st.session_state.history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                render_sources(message.get("sources", []))


def ask(question: str) -> None:
    question = question.strip()
    if not question:
        return

    prior_history = list(st.session_state.history)

    with st.chat_message("user"):
        st.markdown(question)

    sources_payload: list[dict] = []
    response = ""

    with st.chat_message("assistant"):
        try:
            retrieval_query = rewrite_query(client, question, prior_history, settings)
            results = index.search(retrieval_query, settings.top_k)
        except Exception:
            results = []

        if not results:
            response = fallback_text(settings)
            st.markdown(response)
        else:
            messages = build_messages(question, prior_history, results, settings)
            placeholder = st.empty()
            chunks: list[str] = []
            try:
                for chunk in stream_answer(client, settings, messages):
                    chunks.append(chunk)
                    placeholder.markdown("".join(chunks) + "▌")
                response = "".join(chunks).strip()
                if not response:
                    response = fallback_text(settings)
                placeholder.markdown(response)
            except Exception:
                response = fallback_text(settings)
                placeholder.markdown(response)
                st.caption("模型暂时不可用，已返回兜底回复。")

            sources_payload = [
                {
                    "id": result.entry.id,
                    "title": result.entry.title,
                    "score": result.score,
                    "snippet": result.snippet,
                }
                for result in results
            ]
            render_sources(sources_payload)

    st.session_state.history.append({"role": "user", "content": question})
    st.session_state.history.append(
        {"role": "assistant", "content": response, "sources": sources_payload}
    )


with st.sidebar:
    st.markdown("### 冯宇洋 · Elliott Feng")
    st.caption(f"知识库条目：{len(entries)}")
    st.markdown(
        "回答仅基于我的个人知识库；未记录的内容会明确说明。"
    )
    st.divider()
    st.markdown("**你可以试着问：**")
    for i, suggestion in enumerate(SUGGESTIONS[:4]):
        if st.button(suggestion, key=f"side_suggestion_{i}", use_container_width=True):
            st.session_state.pending_prompt = suggestion
            st.rerun()
    st.divider()
    if st.button("清空对话", use_container_width=True):
        st.session_state.history = []
        st.session_state.pending_prompt = None
        st.rerun()
    if st.button("重建知识库索引", use_container_width=True):
        build_resources.clear()
        st.rerun()
    st.divider()
    st.caption(f"联系我：{settings.contact_email}")
    if secrets is not None:
        portfolio_url = None
        try:
            portfolio_url = secrets["PORTFOLIO_URL"]
        except Exception:
            portfolio_url = None
        if portfolio_url:
            st.link_button("个人主页", str(portfolio_url), use_container_width=True)

if "history" not in st.session_state:
    st.session_state.history = []
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

pending = st.session_state.pop("pending_prompt", None)
prompt = st.chat_input("问我任何关于冯宇洋的问题…") or pending

if not st.session_state.history:
    st.markdown("#### 你可以问我：")
    columns = st.columns(3)
    for i, suggestion in enumerate(SUGGESTIONS[:3]):
        with columns[i]:
            if st.button(suggestion, key=f"main_suggestion_{i}", use_container_width=True):
                st.session_state.pending_prompt = suggestion
                st.rerun()

render_history()

if prompt:
    ask(prompt)

st.divider()
st.caption(
    "说明：机器人只回答知识库中记录的内容。若你问的是知识库尚未覆盖的经历，"
    "它会直接说明没有公开记录，而不会编造。"
)
