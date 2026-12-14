import streamlit as st

from lawrag import rag
from lawrag.config import settings

st.set_page_config(page_title="KZ Banking Law RAG", page_icon="⚖️", layout="wide")
st.title("⚖️ Kazakhstan Banking Law Assistant")
st.caption("Ask about Kazakhstan's banking, payments, currency, deposit-guarantee and bankruptcy laws.")

with st.sidebar:
    top_k = st.slider("Chunks to retrieve (top-k)", 1, 10, settings.top_k)
    st.markdown(f"**Retriever:** `{settings.retriever}`  \n**Embeddings:** `{settings.embed_model}`  \n**LLM:** `{settings.llm_model}`  \n**DB:** PostgreSQL + pgvector")

if "history" not in st.session_state:
    st.session_state.history = []


def show_sources(sources: list[dict]) -> None:
    with st.expander(f"Retrieved chunks ({len(sources)})"):
        for i, s in enumerate(sources, 1):
            st.markdown(f"**[{i}] {s['title']} № {s['number']}, {s['article']}** "
                        f"· [adilet.zan.kz]({s['url']})" + ("" if s["status"] == "in force" else f" · ⚠️ {s['status']}"))
            st.text(s["text"][:1200])


for turn in st.session_state.history:
    st.chat_message("user").write(turn["question"])
    with st.chat_message("assistant"):
        st.markdown(turn["answer"])
        show_sources(turn["sources"])

if question := st.chat_input("Например: Какая сумма депозита гарантируется?"):
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the laws and asking the LLM..."):
            result = rag.answer(question, top_k)
        st.markdown(result.text)
        show_sources(result.sources)
    st.session_state.history.append({"question": question, "answer": result.text, "sources": result.sources})
