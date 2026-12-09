import re
from typing import List
from pydantic import PrivateAttr
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from src.rag.retriever import load_policies, chunk_policies, load_store
RERANK_MODEL = "BAAI/bge-reranker-base"


def _tokenize(text: str) -> List[str]:
    # Keeps alphanumeric tokens + dots/hyphens so codes like IMT.32 or Rs.100 stay intact
    return re.findall(r"[a-z0-9]+(?:[.-][a-z0-9]+)*", text.lower())


class HybridRRFRerankRetriever(BaseRetriever):
    candidate_k: int = 15
    top_n: int = 5
    bm25_weight: float = 0.4
    dense_weight: float = 0.6
    rrf_c: int = 60
    rerank_model_name: str = RERANK_MODEL

    _chunks: List[Document] = PrivateAttr()
    _bm25: BM25Okapi = PrivateAttr()
    _dense_retriever: BaseRetriever = PrivateAttr()
    _cross_encoder: CrossEncoder = PrivateAttr()

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        vectorstore = load_store()
        pages = load_policies()
        self._chunks = chunk_policies(pages, chunk_size=1000, chunk_overlap=150)

        tokenized_corpus = [_tokenize(doc.page_content) for doc in self._chunks]
        self._bm25 = BM25Okapi(tokenized_corpus)
        self._dense_retriever = vectorstore.as_retriever(search_kwargs={"k": self.candidate_k})
        self._cross_encoder = CrossEncoder(self.rerank_model_name)

    def _bm25_search(self, query: str) -> List[Document]:
        scores = self._bm25.get_scores(_tokenize(query))
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[: self.candidate_k]
        return [self._chunks[i] for i in top_indices]

    def _reciprocal_rank_fusion(
        self, bm25_docs: List[Document], dense_docs: List[Document]
    ) -> List[Document]:
        scores = {}
        doc_map = {}

        for rank, doc in enumerate(bm25_docs, start=1):
            key = doc.page_content
            doc_map[key] = doc
            scores[key] = scores.get(key, 0.0) + self.bm25_weight / (self.rrf_c + rank)

        for rank, doc in enumerate(dense_docs, start=1):
            key = doc.page_content
            doc_map[key] = doc
            scores[key] = scores.get(key, 0.0) + self.dense_weight / (self.rrf_c + rank)

        ranked_keys = sorted(scores.keys(), key=lambda k: scores[k], reverse=True)
        return [doc_map[k] for k in ranked_keys[: self.candidate_k]]

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        bm25_docs = self._bm25_search(query)
        dense_docs = self._dense_retriever.invoke(query)

        fused_docs = self._reciprocal_rank_fusion(bm25_docs, dense_docs)
        if not fused_docs:
            return []

        pairs = [(query, doc.page_content) for doc in fused_docs]
        rerank_scores = self._cross_encoder.predict(pairs)

        reranked = sorted(
            zip(fused_docs, rerank_scores),
            key=lambda x: float(x[1]),
            reverse=True,
        )
        return [doc for doc, _ in reranked[: self.top_n]]


def build_hybrid_rerank_retriever(
    candidate_k: int = 15,
    top_n: int = 5,
    bm25_weight: float = 0.4,
    dense_weight: float = 0.6,
    rrf_c: int = 60,
) -> HybridRRFRerankRetriever:
    return HybridRRFRerankRetriever(
        candidate_k=candidate_k,
        top_n=top_n,
        bm25_weight=bm25_weight,
        dense_weight=dense_weight,
        rrf_c=rrf_c,
    )


if __name__ == "__main__":
    retriever = build_hybrid_rerank_retriever()
    docs = retriever.invoke("What protection and cost does Endorsement IMT.32 provide?")
    for i, d in enumerate(docs, 1):
        print(f"[{i}] ({d.metadata.get('source')} p.{d.metadata.get('page_number')}) {d.page_content[:180]!r}")