import os
import time

import streamlit as st
from dotenv import load_dotenv

from src.rag.contextual_retriever import build_contextual_hybrid_rerank_retriever
from src.rag.generator import AutoDamageGenerator

load_dotenv()

st.set_page_config(
    page_title="AutoDamageRAG: HDFC ERGO Motor Policy Q&A",
    page_icon="🚗",
    layout="wide",
)

try:
    secret_key = st.secrets.get("GOOGLE_API_KEY")
    if secret_key and not os.getenv("GOOGLE_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = secret_key
except Exception:
    pass  # No secrets.toml locally; rely on .env

GITHUB_URL = "https://github.com/vivek-bhave/AutoDamageRAG"
COOLDOWN_SEC = 5

SAMPLES = {
    "✅ Answerable: Total loss": "When is a private car considered a Constructive Total Loss (CTL)?",
    "✅ Answerable: Drink-driving": "Does the Private Car Standalone Own-Damage policy cover damage caused while driving under the influence of alcohol?",
    "🟡 Partial: EV battery cover": "What does the EV Battery, Charger and Accessories Cover insure, is damage from power surges covered, and what premium percentage of battery value is charged for it?",
    "⛔ Unanswerable: Helmet fine": "What is the traffic police challan amount for riding a two-wheeler without a helmet under the Motor Vehicles Act?",
}

st.session_state.setdefault("query_text", "")
st.session_state.setdefault("auto_run", False)
st.session_state.setdefault("result", None)
st.session_state.setdefault("last_call", 0.0)


class CooldownError(Exception):
    pass


@st.cache_resource(show_spinner="Loading the policy index and reranker (first run only)...")
def load_rag_pipeline() -> AutoDamageGenerator:
    retriever = build_contextual_hybrid_rerank_retriever(
        candidate_k=20,
        top_n=7,
        bm25_weight=0.4,
        dense_weight=0.6,
        rrf_c=60,
    )
    return AutoDamageGenerator(retriever=retriever, min_interval_sec=0.0)


@st.cache_data(ttl=3600, max_entries=200, show_spinner=False)
def answer_question(query: str, _generator: AutoDamageGenerator) -> dict:
    # Runs only for new questions, so repeats cost no API quota
    if time.time() - st.session_state["last_call"] < COOLDOWN_SEC:
        raise CooldownError
    st.session_state["last_call"] = time.time()

    start = time.perf_counter()
    result = _generator.generate(query)
    return {
        "question": query,
        "answer": result.answer,
        "sources": list(result.sources),
        "contexts": list(result.contexts),
        "seconds": time.perf_counter() - start,
    }


def select_sample(question: str) -> None:
    st.session_state["query_text"] = question
    st.session_state["auto_run"] = True


with st.sidebar:
    st.title("🚗 AutoDamageRAG")
    st.write("Cited answers from 14 HDFC ERGO motor policy and add-on documents.")
    st.link_button("View code on GitHub", GITHUB_URL, use_container_width=True)
    st.divider()
    st.subheader("Try a question")
    for label, question in SAMPLES.items():
        st.button(
            label,
            help=question,
            use_container_width=True,
            on_click=select_sample,
            args=(question,),
        )

st.title("Ask your HDFC ERGO motor policy")
st.write("Cars, two-wheelers, commercial vehicles and trailers: check Own-Damage cover, depreciation, deductibles, exclusions and add-ons.")
st.caption("Unofficial demo. Verify answers against your policy wording or with your insurer.")

ask_tab, how_tab, eval_tab = st.tabs(["Ask", "How it works", "Evaluation"])

with ask_tab:
    with st.form(key="query_form"):
        user_query = st.text_input(
            "Your question",
            key="query_text",
            placeholder="What is the depreciation on plastic and nylon parts?",
        )
        submitted = st.form_submit_button("Ask", type="primary")

    auto_run = st.session_state.pop("auto_run", False)

    if submitted or auto_run:
        query = user_query.strip()
        st.session_state["result"] = None
        if not query:
            st.warning("Enter a question first.")
        else:
            try:
                generator = load_rag_pipeline()
                with st.spinner("Searching the policies and writing a cited answer..."):
                    st.session_state["result"] = answer_question(query, generator)
            except CooldownError:
                st.info(f"Please wait {COOLDOWN_SEC} seconds between new questions.")
            except Exception as e:
                print(f"Question failed: {e}")
                st.error("Couldn't generate an answer right now. Please try again shortly.")

    result = st.session_state["result"]
    if result:
        with st.container(border=True):
            st.markdown(f"**{result['question']}**")
            st.markdown(result["answer"])
            st.caption(f"Generated in {result['seconds']:.1f} s")

        st.subheader("Retrieved sources")
        for src, text in zip(result["sources"], result["contexts"]):
            label = f"Source {src['source_index']}: {src['source']}, page {src['page_number']}"
            if src.get("section"):
                label += f" ({src['section']})"
            with st.expander(label):
                st.write(text)

with how_tab:
    st.markdown(
        """
1. **Search** the policy chunks two ways: BM25 for keywords and BGE embeddings for meaning.
2. **Fuse** both result lists with Reciprocal Rank Fusion.
3. **Rerank** the candidates with `bge-reranker-base`, quantised to OpenVINO int8 for CPU.
4. **Generate** an answer with `gemini-3.5-flash-lite` from the top 7 chunks, citing sources.

If the documents don't support an answer, the assistant is instructed to say so.
"""
    )

with eval_tab:
    st.write("Offline results, not measured live in this app.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Contextual Recall pass rate", "82.9%", help="35 queries")
    c2.metric("Faithfulness score of 1.0", "32 / 32", help="DeepEval, 32 end-to-end cases")
    c3.metric("Answer Relevancy pass rate", "93.8%", help="32 cases, 0.50 threshold")
    c4, c5, c6 = st.columns(3)
    c4.metric("Median reranking time", "2.3 s", help="CPU, down from 9.0 s")
    c5.metric("End-to-end p50", "3.0 s", help="Warm, 10-query benchmark")
    c6.metric("End-to-end p95", "3.4 s", help="Warm, 10-query benchmark")