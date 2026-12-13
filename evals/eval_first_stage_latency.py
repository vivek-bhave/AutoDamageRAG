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
    t_init = time.perf_counter()
    retriever = build_contextual_hybrid_rerank_retriever(
        candidate_k=20,
        top_n=7,
        bm25_weight=0.4,
        dense_weight=0.6,
        rrf_c=60,
    )
    cold_start_ms = round((time.perf_counter() - t_init) * 1000, 2)

    _, warmup_timings = retriever.retrieve_first_stage_with_timings(
        "What depreciation rates apply to replaced glass and fibre-glass parts?"
    )

    dataset_path = ROOT_DIR / "data" / "goldendataset" / "dev_35.json"
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))

    per_query = []
    for idx, item in enumerate(dataset, start=1):
        qid = item.get("id", f"g{idx:03d}")
        query = item["query"]
        fused_docs, timings = retriever.retrieve_first_stage_with_timings(query)
        per_query.append(
            {
                "id": qid,
                "query": query,
                "num_fused_docs": len(fused_docs),
                **timings,
            }
        )

    summary = {
        "dataset": str(dataset_path.relative_to(ROOT_DIR)),
        "num_queries": len(per_query),
        "cold_start_ms": cold_start_ms,
        "warmup_first_stage_ms": warmup_timings["first_stage_ms"],
        "bm25_ms": summarize([r["bm25_ms"] for r in per_query]),
        "dense_ms": summarize([r["dense_ms"] for r in per_query]),
        "rrf_ms": summarize([r["rrf_ms"] for r in per_query]),
        "first_stage_ms": summarize([r["first_stage_ms"] for r in per_query]),
    }

    print(
        f"\nDataset: {summary['dataset']} (n={summary['num_queries']}) | "
        f"Cold Start: {cold_start_ms} ms | Warm-up: {warmup_timings['first_stage_ms']} ms\n"
    )
    print("| Step | Mean (ms) | p50 (ms) | p95 (ms) | Min (ms) | Max (ms) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for step in ("bm25_ms", "dense_ms", "rrf_ms", "first_stage_ms"):
        s = summary[step]
        print(
            f"| `{step}` | {s['mean_ms']} | {s['p50_ms']} | {s['p95_ms']} | {s['min_ms']} | {s['max_ms']} |"
        )

    out_path = ROOT_DIR / "evals" / "results" / "first_stage_latency.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"summary": summary, "per_query": per_query}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved detailed results to {out_path}")


if __name__ == "__main__":
    main()