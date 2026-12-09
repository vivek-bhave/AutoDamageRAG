import os
import glob
import logging
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

logging.getLogger("pypdf").setLevel(logging.ERROR)

DATA_DIR = "data/documents"
DB_DIR = "chroma_store"
EMBED_MODEL = "BAAI/bge-base-en-v1.5"


def load_policies():
    documents = []
    pdf_paths = sorted(glob.glob(os.path.join(DATA_DIR, "*.pdf")))

    for path in pdf_paths:
        filename = os.path.basename(path)
        reader = PdfReader(path)

        for page_index, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": filename,
                        "page": page_index,
                        "page_number": page_index + 1,
                    },
                )
            )

    return documents


def chunk_policies(documents, chunk_size: int = 1000, chunk_overlap: int = 150):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(documents)


def load_store():
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )

    if os.path.exists(DB_DIR):
        return Chroma(persist_directory=DB_DIR, embedding_function=embeddings)

    pages = load_policies()
    chunks = chunk_policies(pages)
    print(f"Embedding {len(chunks)} chunks into {DB_DIR}...")
    return Chroma.from_documents(chunks, embeddings, persist_directory=DB_DIR)


def build_retriever():
    return load_store().as_retriever(search_kwargs={"k": 5})


# 3. TRY IT ---- python src/retriever.py
if __name__ == "__main__":

    retriever = build_retriever()