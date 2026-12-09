# AutoDamageRAG — Vehicle Damage & Own-Damage Insurance Policy Retrieval Pipeline

A domain-specific Retrieval-Augmented Generation (RAG) retrieval engine tailored for **vehicle damage, Own-Damage (OD) claims, and automotive repair coverage** across Indian vehicle insurance policy wordings (Private Car, Two-Wheeler, Goods Carrying Vehicles, Misc-D, and `IMT` endorsements). Built with dense semantic embeddings (`BAAI/bge-base-en-v1.5`), lexical `BM25Okapi` matching, **Reciprocal Rank Fusion (RRF)**, and local cross-encoder reranking (`BAAI/bge-reranker-base`), benchmarked on a curated 35-query golden dataset (`dev_35.json`) using **DeepEval**.

---

## Architecture Overview

```text
Vehicle Damage Policy PDFs (data/documents/*.pdf)
        │
        ▼
PyPDF Page Extraction + Recursive Character Chunking (1000 chars, 150 overlap)
        │
        ├──────────────────────────────┐
        ▼                              ▼
Chroma Vector Store              BM25Okapi Index
(BAAI/bge-base-en-v1.5)          (Regex tokenizer preserving IMT.xx / Rs.xxx)
        │                              │
        └──────────────┬───────────────┘
                       ▼
        Reciprocal Rank Fusion (RRF, c=60, 0.6 Dense / 0.4 BM25)
                       │
                       ▼
        Cross-Encoder Reranker (BAAI/bge-reranker-base, top_n=5)
                       │
                       ▼
        Top-5 Ranked Damage Policy Clauses + Source/Page Metadata
```

### Key Design Decisions
* **Code-Aware Lexical Tokenization:** Custom regex tokenization (`[a-z0-9]+(?:[.-][a-z0-9]+)*`) preserves exact vehicle damage and endorsement identifiers like `IMT.32`, `IMT.28`, `IDV`, and `Rs.100` intact for BM25 matching rather than splitting on punctuation.
* **Score-Free Rank Fusion (RRF):** Combines Chroma cosine similarity and BM25 lexical scores via rank positions ($k_{\text{RRF}} = 60$), avoiding brittle score normalization across heterogeneous retrievers.
* **Local Cross-Encoder Reranking:** Reranks top-15 fused candidates down to `top_n = 5` locally on CPU/GPU without incurring external reranker API costs.
* **Resilient LLM-as-a-Judge Evaluation:** Custom `ResilientGeminiJudge` wrapper around `gemini-3.5-flash-lite` with exponential backoff for transient `429`/`503` responses and structured JSON schema enforcement.

---

## Benchmark Results (`dev_35.json`, Threshold = `0.70`)

Evaluated across **35 vehicle damage and repair claim test cases** covering part-wise depreciation schedules (rubber, plastic, glass, fiber, metal), Insured's Declared Value (IDV), Constructive Total Loss (CTL), compulsory deductibles, add-on covers (Zero Depreciation, Engine Protect, Consumables), exclusions, and `IMT` endorsements:

| Retriever Configuration | Contextual Recall (Pass Rate) | Contextual Precision (Pass Rate) | Notes |
| :--- | :---: | :---: | :--- |
| **Baseline** (`Dense k=5`, `bge-base-en-v1.5`) | 71.43% (25/35) | 77.14% (27/35) | Pure semantic retrieval |
| **Hybrid + RRF + Reranker** (`BM25 + Dense`, `bge-reranker-base`, `top_n=5`) | **71.43%** (25/35) | **80.00%** (28/35) | **+2.86% precision** gain; surfaces exact `IMT` & damage clauses at rank #1 |

### Engineering Takeaways & Error Analysis
* **Precision Gain from Cross-Encoder Reranking:** Reranking the top-15 RRF candidates lifted Contextual Precision from **77.14% to 80.00%**, filtering out near-duplicate damage clauses across different vehicle categories (e.g., Private Car vs. Commercial Vehicle wordings).
* **Recall Bottleneck (`candidate_k = 15`):** Because cross-encoder reranking only reorders candidates surfaced by the first-stage pool, queries requiring clauses ranked outside the initial top-15 or spanning split multi-page depreciation tables accounted for the remaining recall misses.

---

## Project Structure

```text
AutoDamageRAG/
├── data/
│   ├── documents/                  # Source vehicle damage & OD policy PDFs
│   └── goldendataset/
│       ├── golden.json             # Full golden QA dataset
│       └── dev_35.json             # 35-query evaluation benchmark
├── evals/
│   ├── eval_baseline.py            # DeepEval benchmark for dense baseline
│   ├── eval_hybrid_rerank.py       # DeepEval benchmark for Hybrid + RRF + Reranker
│   ├── make_dev_35.py              # Golden subset sampling script
│   └── results/                    # Timestamped JSON evaluation logs
├── src/
│   └── rag/
│       ├── retriever.py            # PDF ingestion, chunking, Chroma vector store & dense retriever
│       └── hybrid_rerank_retriever.py  # BM25 + Dense RRF + CrossEncoder reranker
├── .env                            # API keys (gitignored)
├── .env.example                    # Safe environment variable template
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Setup & Usage

### 1. Environment Setup
```bash
git clone [https://github.com/](https://github.com/)<your-username>/AutoDamageRAG.git
cd AutoDamageRAG

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure API Key (Required Only for DeepEval Judge)
Copy `.env.example` to `.env` and add your key:
```env
GOOGLE_API_KEY=your_gemini_api_key_here
```

### 3. Run Retrieval Locally (Zero API Calls)
```bash
# Dense baseline smoke test
python -m src.rag.retriever

# Hybrid (BM25 + Dense) + RRF + Cross-Encoder Reranker smoke test
python -m src.rag.hybrid_rerank_retriever
```

### 4. Run DeepEval Benchmarks
```powershell
# Baseline evaluation
$env:PYTHONUTF8=1; python evals/eval_baseline.py

# Hybrid + RRF + Reranker evaluation
$env:PYTHONUTF8=1; python evals/eval_hybrid_rerank.py | Tee-Object -FilePath evals/results/hybrid_rerank_terminal.txt
```

---

## Roadmap
* [x] Vehicle damage policy PDF ingestion, recursive chunking (`1000/150`), and Chroma persistence (`BAAI/bge-base-en-v1.5`)
* [x] Golden evaluation pipeline (`dev_35.json`) with DeepEval Contextual Recall & Precision
* [x] Hybrid retrieval (`BM25Okapi` + Dense) with Reciprocal Rank Fusion (`RRF`) and `BAAI/bge-reranker-base`
* [ ] Grounded damage-claim answer generator with inline PDF + page citations and DeepEval `Faithfulness` / `AnswerRelevancy` evaluation
* [ ] Streamlit / FastAPI interactive vehicle damage policy Q&A interface