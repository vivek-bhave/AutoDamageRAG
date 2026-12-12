import os
import re
import glob
import logging
from typing import Dict, List, Optional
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

logging.getLogger("pypdf").setLevel(logging.ERROR)

DATA_DIR = "data/documents"
DEFAULT_CHUNK_SIZE = 850
DEFAULT_CHUNK_OVERLAP = 120
EMBED_MODEL = "BAAI/bge-base-en-v1.5"
RERANK_MODEL = "BAAI/bge-reranker-base"


def get_db_dir(chunk_size: int, chunk_overlap: int) -> str:
    # Keeps your original 1000/150 directory untouched while isolating new experiments
    if chunk_size == 1000 and chunk_overlap == 150:
        return "chroma_store_contextual"
    return f"chroma_store_contextual_{chunk_size}_{chunk_overlap}"


def classify_document(filename: str, first_page_text: str = "") -> Dict[str, str]:
    header_sample = f"{filename} {first_page_text[:1200]}".lower()
    header_sample = re.sub(r"\s+", " ", header_sample)

    if any(k in header_sample for k in ["add-on", "addon", "add on", "add_on"]):
        doc_type = "Add-On Cover"
    else:
        doc_type = "Base Policy"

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
    documents: List[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    raw_chunks = splitter.split_documents(documents)

    contextual_chunks = []
    for idx, chunk in enumerate(raw_chunks):
        meta = dict(chunk.metadata)
        meta["chunk_index"] = idx
        body = chunk.page_content.strip()
        meta["raw_body"] = body

        header = f"Policy: HDFC ERGO {meta['policy_category']} ({meta['doc_type']})"
        contextual_text = f"{header}\n{body}"

        contextual_chunks.append(
            Document(page_content=contextual_text, metadata=meta)
        )

    return contextual_chunks


def load_contextual_store(chunks: List[Document], db_dir: str) -> Chroma:
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )

    if os.path.exists(db_dir):
        print(f"Loading existing Chroma store from {db_dir}...")
        return Chroma(persist_directory=db_dir, embedding_function=embeddings)

    # Strip temporary 'raw_body' from Chroma metadata so storage stays lean
    clean_chunks = [
        Document(
            page_content=c.page_content,
            metadata={k: v for k, v in c.metadata.items() if k != "raw_body"},
        )
        for c in chunks
    ]
    print(f"Embedding {len(clean_chunks)} contextual chunks into {db_dir}...")
    return Chroma.from_documents(clean_chunks, embeddings, persist_directory=db_dir)


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+(?:[.-][a-z0-9]+)*", text.lower())


class ContextualHybridRRFRerankRetriever(BaseRetriever):
    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    candidate_k: int = 20
    top_n: int = 6
    min_n: int = 4
    score_threshold: Optional[float] = -1.5  # Set None to always return fixed top_n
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
        self._chunks = chunk_policies(
            pages,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        db_dir = get_db_dir(self.chunk_size, self.chunk_overlap)
        vectorstore = load_contextual_store(self._chunks, db_dir=db_dir)

        # Index raw body in BM25 so repeated "Policy: HDFC ERGO..." headers don't dilute lexical scores
        tokenized_corpus = [
            _tokenize(doc.metadata.get("raw_body", doc.page_content))
            for doc in self._chunks
        ]
        self._bm25 = BM25Okapi(tokenized_corpus)
        self._dense_retriever = vectorstore.as_retriever(
            search_kwargs={"k": self.candidate_k}
        )
        self._cross_encoder = CrossEncoder(self.rerank_model_name)

    def _bm25_search(self, query: str) -> List[Document]:
        scores = self._bm25.get_scores(_tokenize(query))
        top_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[: self.candidate_k]
        return [self._chunks[i] for i in top_indices]

    @staticmethod
    def _doc_key(doc: Document) -> tuple:
        meta = doc.metadata
        if "chunk_index" in meta:
            return (meta.get("source"), meta.get("page"), meta["chunk_index"])
        return (meta.get("source"), meta.get("page"), doc.page_content)

    def _reciprocal_rank_fusion(
        self, bm25_docs: List[Document], dense_docs: List[Document]
    ) -> List[Document]:
        scores = {}
        doc_map = {}

        for rank, doc in enumerate(bm25_docs, start=1):
            key = self._doc_key(doc)
            doc_map[key] = doc
            scores[key] = scores.get(key, 0.0) + self.bm25_weight / (self.rrf_c + rank)

        for rank, doc in enumerate(dense_docs, start=1):
            key = self._doc_key(doc)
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
        )[: self.top_n]

        if self.score_threshold is None:
            return [doc for doc, _ in reranked]

        return [
            doc
            for idx, (doc, score) in enumerate(reranked)
            if idx < self.min_n or float(score) >= self.score_threshold
        ]


def build_contextual_hybrid_rerank_retriever(
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    candidate_k: int = 20,
    top_n: int = 6,
    min_n: int = 4,
    score_threshold: Optional[float] = -1.5,
    bm25_weight: float = 0.4,
    dense_weight: float = 0.6,
    rrf_c: int = 60,
) -> ContextualHybridRRFRerankRetriever:
    return ContextualHybridRRFRerankRetriever(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        candidate_k=candidate_k,
        top_n=top_n,
        min_n=min_n,
        score_threshold=score_threshold,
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