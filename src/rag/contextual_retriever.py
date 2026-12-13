import os
import re
import glob
import logging
from typing import Dict, List
from pydantic import PrivateAttr
from pypdf import PdfReader
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
import time
from pathlib import Path
logging.getLogger("pypdf").setLevel(logging.ERROR)

DATA_DIR = "data/documents"
DB_DIR = "chroma_store_contextual"
EMBED_MODEL = "BAAI/bge-base-en-v1.5"
RERANK_MODEL = "BAAI/bge-reranker-base"
ROOT_DIR = Path(__file__).resolve().parents[2]
OV_RERANKER_DIR = ROOT_DIR / "models" / "bge-reranker-base-ov"
OV_INT8_DIR = ROOT_DIR / "models" / "bge-reranker-base-ov-int8"
OV_INT8_FILE = "openvino/openvino_model_qint8_quantized.xml"

def classify_document(filename: str, first_page_text: str = "") -> Dict[str, str]:
    """
    Classifies an HDFC ERGO motor PDF using both its filename and the header text
    on page 1 (which carries the official product title even when filenames are cryptic).
    """
    header_sample = f"{filename} {first_page_text[:1200]}".lower()
    header_sample = re.sub(r"\s+", " ", header_sample)

    # 1. Coverage layer: Base Policy vs. Add-On Cover
    if any(k in header_sample for k in ["add-on", "addon", "add on", "add_on"]):
        doc_type = "Add-On Cover"
    else:
        doc_type = "Base Policy"

    # 2. Vehicle category (ordered from most specific to broadest)
    if re.search(r"\bev\b|electric vehicle", header_sample):
        policy_category = "Electric Vehicle"
    elif "commercial vehicle" in header_sample or "commercial-vehicle" in header_sample:
        policy_category = "Commercial Vehicles"
    elif "goods carrying" in header_sample or re.search(r"\bgcv\b", header_sample):
        policy_category = "Goods Carrying Vehicle"
    elif "passenger carrying" in header_sample or re.search(r"\bpcv\b", header_sample):
        policy_category = "Passenger Carrying Vehicle"
    elif "misc-d" in header_sample or "miscellaneous" in header_sample or "special type of vehicle" in header_sample:
        policy_category = "Miscellaneous & Special Vehicles"
    elif "trailer" in header_sample:
        policy_category = "Trailers"
    elif "motor trade" in header_sample:
        policy_category = "Motor Trade"
    elif "two wheeler" in header_sample or "two-wheeler" in header_sample:
        policy_category = "Two-Wheeler"
    elif "private car" in header_sample or "private-car" in header_sample or "pcipolicy" in header_sample:
        policy_category = "Private Car"
    else:
        policy_category = "Motor Insurance"

    return {
        "policy_category": policy_category,
        "doc_type": doc_type,
    }


def load_policies() -> List[Document]:
    documents = []
    pdf_paths = sorted(glob.glob(os.path.join(DATA_DIR, "*.pdf")))

    for path in pdf_paths:
        filename = os.path.basename(path)
        reader = PdfReader(path)
        page_texts = [(page.extract_text() or "") for page in reader.pages]
        first_page_text = page_texts[0] if page_texts else ""

        doc_info = classify_document(filename, first_page_text)
        print(
            f"[Ingest] {filename} -> "
            f"policy_category={doc_info['policy_category']!r}, doc_type={doc_info['doc_type']!r}"
        )

        for page_index, text in enumerate(page_texts):
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": filename,
                        "page": page_index,
                        "page_number": page_index + 1,
                        "policy_category": doc_info["policy_category"],
                        "doc_type": doc_info["doc_type"],
                    },
                )
            )

    return documents


def chunk_policies(
    documents: List[Document], chunk_size: int = 1000, chunk_overlap: int = 150
) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    raw_chunks = splitter.split_documents(documents)

    contextual_chunks = []
    for chunk in raw_chunks:
        meta = chunk.metadata
        header = f"Policy: HDFC ERGO {meta['policy_category']} ({meta['doc_type']})"
        contextual_text = f"{header}\n{chunk.page_content.strip()}"

        contextual_chunks.append(
            Document(page_content=contextual_text, metadata=dict(meta))
        )

    return contextual_chunks


def load_contextual_store(chunks: List[Document]) -> Chroma:
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )

    if os.path.exists(DB_DIR):
        return Chroma(persist_directory=DB_DIR, embedding_function=embeddings)

    print(f"Embedding {len(chunks)} contextual chunks into {DB_DIR}...")
    return Chroma.from_documents(chunks, embeddings, persist_directory=DB_DIR)


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+(?:[.-][a-z0-9]+)*", text.lower())


class ContextualHybridRRFRerankRetriever(BaseRetriever):
    candidate_k: int = 20
    top_n: int = 7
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
        pages = load_policies()
        self._chunks = chunk_policies(pages, chunk_size=1000, chunk_overlap=150)
        vectorstore = load_contextual_store(self._chunks)

        tokenized_corpus = [_tokenize(doc.page_content) for doc in self._chunks]
        self._bm25 = BM25Okapi(tokenized_corpus)
        self._dense_retriever = vectorstore.as_retriever(
            search_kwargs={"k": self.candidate_k}
        )
        if (OV_INT8_DIR / OV_INT8_FILE).exists():
            self._cross_encoder = CrossEncoder(
                str(OV_INT8_DIR),
                backend="openvino",
                max_length=384,
                model_kwargs={"file_name": OV_INT8_FILE, "export": False},
                local_files_only=True,
            )
        elif (OV_RERANKER_DIR / "openvino" / "openvino_model.xml").exists():
            self._cross_encoder = CrossEncoder(
                str(OV_RERANKER_DIR),
                backend="openvino",
                max_length=384,
                model_kwargs={"file_name": "openvino/openvino_model.xml", "export": False},
                local_files_only=True,
            )
        else:
            self._cross_encoder = CrossEncoder(
                self.rerank_model_name,
                backend="openvino",
                max_length=384,
            )
            self._cross_encoder.save_pretrained(str(OV_RERANKER_DIR))

    def _bm25_search(self, query: str) -> List[Document]:
        scores = self._bm25.get_scores(_tokenize(query))
        top_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[: self.candidate_k]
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
        rerank_scores = self._cross_encoder.predict(
    pairs, batch_size=8, show_progress_bar=False
)

        reranked = sorted(
            zip(fused_docs, rerank_scores),
            key=lambda x: float(x[1]),
            reverse=True,
        )
        return [doc for doc, _ in reranked[: self.top_n]]

    def retrieve_first_stage_with_timings(
            self, query: str
        ) -> tuple[List[Document], Dict[str, float]]:
            """Run BM25 + Dense + RRF (excluding cross-encoder reranking) with per-step ms."""
            t0 = time.perf_counter()

            t_bm25 = time.perf_counter()
            bm25_docs = self._bm25_search(query)
            bm25_ms = (time.perf_counter() - t_bm25) * 1000

            t_dense = time.perf_counter()
            dense_docs = self._dense_retriever.invoke(query)
            dense_ms = (time.perf_counter() - t_dense) * 1000

            t_rrf = time.perf_counter()
            fused_docs = self._reciprocal_rank_fusion(bm25_docs, dense_docs)
            rrf_ms = (time.perf_counter() - t_rrf) * 1000

            first_stage_ms = (time.perf_counter() - t0) * 1000
            return fused_docs, {
                "bm25_ms": round(bm25_ms, 3),
                "dense_ms": round(dense_ms, 3),
                "rrf_ms": round(rrf_ms, 3),
                "first_stage_ms": round(first_stage_ms, 3),
            }
    def rerank_with_timings(
        self, query: str, candidate_docs: List[Document]
    ) -> tuple[List[Document], float]:
        """Score candidate pairs with the cross-encoder and return top_n docs + rerank_ms."""
        if not candidate_docs:
            return [], 0.0

        t0 = time.perf_counter()
        pairs = [(query, doc.page_content) for doc in candidate_docs]
        rerank_scores = self._cross_encoder.predict(pairs)
        reranked = sorted(
            zip(candidate_docs, rerank_scores),
            key=lambda x: float(x[1]),
            reverse=True,
        )
        top_docs = [doc for doc, _ in reranked[: self.top_n]]
        rerank_ms = round((time.perf_counter() - t0) * 1000, 3)
        return top_docs, rerank_ms
def build_contextual_hybrid_rerank_retriever(
    candidate_k: int = 20,
    top_n: int = 7,
    bm25_weight: float = 0.4,
    dense_weight: float = 0.6,
    rrf_c: int = 60,
) -> ContextualHybridRRFRerankRetriever:
    return ContextualHybridRRFRerankRetriever(
        candidate_k=candidate_k,
        top_n=top_n,
        bm25_weight=bm25_weight,
        dense_weight=dense_weight,
        rrf_c=rrf_c,
    )


if __name__ == "__main__":
    retriever = build_contextual_hybrid_rerank_retriever()
    docs = retriever.invoke("What protection and cost does Endorsement IMT.32 provide?")
    for i, d in enumerate(docs, 1):
        print(
            f"[{i}] ({d.metadata.get('source')} | {d.metadata.get('policy_category')} | p.{d.metadata.get('page_number')}) "
            f"{d.page_content[:200]!r}"
        )