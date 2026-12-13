## RAG Latency Optimization Notes (`AutoDamageRAG`)

### 1. Problem & Bottleneck Identification

* **Initial Baseline:** End-to-end query latency was dominated by the second-stage cross-encoder reranker (`BAAI/bge-reranker-base`, ~278M parameters) running in unquantized PyTorch FP32 on CPU.
* **Baseline Numbers:**
* **First-stage retrieval** (BM25 + Dense ChromaDB + RRF): ~90–108 ms (negligible bottleneck).
* **Cross-encoder reranking** (20 candidate chunks $\rightarrow$ top 7): **8,893.65 ms Mean / 8,997.69 ms p50** (~9.0 seconds per query).


* **Goal:** Cut CPU reranking latency dramatically so local execution and CPU-only cloud deployments feel responsive without paying for expensive GPU instances or losing retrieval precision.

---

### 2. Optimization Steps Implemented

#### Step 1: Switch Inference Runtime from PyTorch to OpenVINO (FP32)

* **What we did:** Exported `BAAI/bge-reranker-base` to OpenVINO Intermediate Representation (`openvino_model.xml` + `.bin`) and loaded it via `CrossEncoder(..., backend="openvino")` with `max_length=384` and `batch_size=8`.
* **Why it helped:** OpenVINO fuses transformer graph operations (LayerNorm, MatMul, GeLU) and optimizes SIMD/AVX execution specifically for CPU architectures, eliminating PyTorch eager-mode overhead.
* **Impact:** Dropped `rerank_ms` from **8,997.69 ms $\rightarrow$ 6,903.78 ms (p50)** — a **~23–25% speedup** with exact 32-bit weight parity (zero quality change).

#### Step 2: Static `int8` Quantization (`openvino-qint8`)

* **What we did:** Applied OpenVINO NNCF post-training static quantization (`export_static_quantized_openvino_model`) to compress model weights and activations from 32-bit floating point (`FP32`) down to 8-bit integers (`int8`), saving the artifact to `models/bge-reranker-base-ov-int8` alongside its Hugging Face tokenizer and `config.json`.
* **Why it helped:** `int8` arithmetic cuts memory bandwidth requirements by **4x** and utilizes CPU vector integer instructions (VNNI/AVX2), drastically accelerating matrix multiplications across all 20 `(query, chunk)` pairs.
* **Impact:**
* In the standalone retriever benchmark (`eval_rerank_latency.py`), `rerank_ms` dropped from **6,903.78 ms $\rightarrow$ 2,343.09 ms (p50)** (**-74.0%** vs. PyTorch baseline).
* In warm end-to-end execution (`eval_e2e_latency.py`), `rerank_ms` reached **1,491.24 ms Mean / 1,474.94 ms p50** (**~6x faster** than the original 9.0s baseline).



#### Step 3: Local Caching, Offline Loading & Clean Artifact Management

* **What we did:**
* Added automatic local detection in `ContextualHybridRRFRerankRetriever` (`if (OV_INT8_DIR / OV_INT8_FILE).exists()`) with fallback to FP32 OpenVINO and auto-export if missing.
* Used `local_files_only=True` so queries execute 100% locally with zero network round-trips to Hugging Face Hub.
* Added `models/`, `chroma_store/`, and `chroma_store_contextual/` to `.gitignore` so large binary artifacts stay out of Git history while remaining reproducible from source PDFs and export scripts.



---

### 3. Benchmark Progression Summary

| Stage / Metric | PyTorch FP32 Baseline | OpenVINO FP32 (`max_len=384`) | OpenVINO `int8` (Standalone Eval) | OpenVINO `int8` (Warm E2E Eval) |
| --- | --- | --- | --- | --- |
| **`first_stage_ms` (p50)** | ~108 ms | 80.23 ms | 87.89 ms | **38.93 ms** |
| **`rerank_ms` (p50)** | 8,997.69 ms | 6,903.78 ms | 2,343.09 ms | **1,474.94 ms** |
| **`generation_ms` (p50)** | — | — | — | **1,489.70 ms** |
| **`e2e_total_ms` (p50)** | ~10,500+ ms (est.) | ~8,400+ ms (est.) | — | **3,020.91 ms** |

---

### 4. Key Takeaways for Interviews & System Design

* **Don't guess—profile per stage:** Timing `first_stage_ms`, `rerank_ms`, and `generation_ms` separately proved that BM25 + ChromaDB took <100 ms (~1.4% of runtime), whereas cross-encoder reranking was 98% of retrieval latency.
* **Balanced Production Architecture:** After OpenVINO `int8` optimization, local retrieval + reranking (~1.51s) and Gemini LLM generation (~1.49s) are balanced nearly **50% / 50%**, achieving a **3.02s median end-to-end response** (`3.38s` p95) on CPU without requiring GPU instances.