import json
import sys
import time
from pathlib import Path
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.rag.contextual_retriever import build_contextual_hybrid_rerank_retriever


def summarize(values: list[float]) -> dict[str, float]:
    arr = np.array(values, dtype=float)
    return {
        "mean_ms": round(float(np.mean(arr)), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "min_ms": round(float(np.min(arr)), 2),
        "max_ms": round(float(np.max(arr)), 2),
    }


def main() -> None:
    retriever = build_contextual_hybrid_rerank_retriever(
        candidate_k=20,
        top_n=7,
        bm25_weight=0.4,
        dense_weight=0.6,
        rrf_c=60,
    )

    # Warm-up pass
    warm_fused, _ = retriever.retrieve_first_stage_with_timings(
        "What depreciation rates apply to replaced glass and fibre-glass parts?"
    )
    _, warmup_rerank_ms = retriever.rerank_with_timings(
        "What depreciation rates apply to replaced glass and fibre-glass parts?",
        warm_fused,
    )

    dataset_path = ROOT_DIR / "data" / "goldendataset" / "dev_35.json"
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))

    per_query = []
    for idx, item in enumerate(dataset, start=1):
        qid = item.get("id", f"g{idx:03d}")
        query = item["query"]

        fused_docs, first_timings = retriever.retrieve_first_stage_with_timings(query)
        top_docs, rerank_ms = retriever.rerank_with_timings(query, fused_docs)
        retrieval_total_ms = round(first_timings["first_stage_ms"] + rerank_ms, 3)

        per_query.append(
            {
                "id": qid,
                "query": query,
                "num_fused_docs": len(fused_docs),
                "num_top_docs": len(top_docs),
                **first_timings,
                "rerank_ms": rerank_ms,
                "retrieval_total_ms": retrieval_total_ms,
            }
        )

    summary = {
        "dataset": str(dataset_path.relative_to(ROOT_DIR)),
        "num_queries": len(per_query),
        "warmup_rerank_ms": warmup_rerank_ms,
        "first_stage_ms": summarize([r["first_stage_ms"] for r in per_query]),
        "rerank_ms": summarize([r["rerank_ms"] for r in per_query]),
        "retrieval_total_ms": summarize([r["retrieval_total_ms"] for r in per_query]),
    }

    print(f"\nWarm-up Rerank: {warmup_rerank_ms} ms\n")
    print("| Step | Mean (ms) | p50 (ms) | p95 (ms) | Min (ms) | Max (ms) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for step in ("first_stage_ms", "rerank_ms", "retrieval_total_ms"):
        s = summary[step]
        print(
            f"| `{step}` | {s['mean_ms']} | {s['p50_ms']} | {s['p95_ms']} | {s['min_ms']} | {s['max_ms']} |"
        )

    out_path = ROOT_DIR / "evals" / "results" / "rerank_latency.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"summary": summary, "per_query": per_query}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved detailed results to {out_path}")


if __name__ == "__main__":
    main()