import json
import statistics
import time
from pathlib import Path

from src.rag.contextual_retriever import build_contextual_hybrid_rerank_retriever
from src.rag.generator import AutoDamageGenerator

DATASET_PATH = Path("data/goldendataset/dev_35.json")
OUT_PATH = Path("evals/results/e2e_latency.json")
SAMPLE_SIZE = 10  # Uses 11 Gemini calls total (1 warm-up + 10 measured)


def summarize(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    p95_idx = max(0, int(0.95 * len(ordered)) - 1)
    return {
        "mean": round(statistics.mean(ordered), 2),
        "p50": round(statistics.median(ordered), 2),
        "p95": round(ordered[p95_idx], 2),
        "min": round(ordered[0], 2),
        "max": round(ordered[-1], 2),
    }


def main():
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        queries = [row["query"] for row in json.load(f)[:SAMPLE_SIZE]]

    retriever = build_contextual_hybrid_rerank_retriever(
        candidate_k=20, top_n=7, bm25_weight=0.4, dense_weight=0.6, rrf_c=60
    )
    generator = AutoDamageGenerator(
        skip_retriever=True,
        min_interval_sec=0.0,  # Disable artificial 4.2s sleep so we measure true API latency
    )

    # Warm-up query (not recorded)
    cands, _ = retriever.retrieve_first_stage_with_timings(queries[0])
    docs, _ = retriever.rerank_with_timings(queries[0], cands)
    _ = generator.generate_from_contexts(queries[0], docs)

    timings = {
        "first_stage_ms": [],
        "rerank_ms": [],
        "generation_ms": [],
        "e2e_total_ms": [],
    }

    for q in queries:
        t_start = time.perf_counter()

        candidates, stage1 = retriever.retrieve_first_stage_with_timings(q)
        top_docs, rerank_ms = retriever.rerank_with_timings(q, candidates)

        t_gen = time.perf_counter()
        _ = generator.generate_from_contexts(q, top_docs)
        generation_ms = round((time.perf_counter() - t_gen) * 1000, 3)

        e2e_total_ms = round((time.perf_counter() - t_start) * 1000, 3)

        timings["first_stage_ms"].append(stage1["first_stage_ms"])
        timings["rerank_ms"].append(rerank_ms)
        timings["generation_ms"].append(generation_ms)
        timings["e2e_total_ms"].append(e2e_total_ms)

    summary = {k: summarize(v) for k, v in timings.items()}
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("| Step | Mean (ms) | p50 (ms) | p95 (ms) | Min (ms) | Max (ms) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for step, stats in summary.items():
        print(
            f"| `{step}` | {stats['mean']} | {stats['p50']} | "
            f"{stats['p95']} | {stats['min']} | {stats['max']} |"
        )


if __name__ == "__main__":
    main()