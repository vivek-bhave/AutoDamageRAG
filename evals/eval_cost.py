import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rag.contextual_retriever import build_contextual_hybrid_rerank_retriever
from src.rag.generator import AutoDamageGenerator

DATASET_PATH = Path("data/goldendataset/dev_35.json")
OUT_PATH = Path("evals/results/cost_eval.json")
SAMPLE_SIZE = 10

# Gemini 3.5 Flash-Lite standard API rates (USD per 1M tokens)
INPUT_RATE_PER_M = 0.30
OUTPUT_RATE_PER_M = 2.50  # Includes thinking tokens if any


def main():
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        queries = [row["query"] for row in json.load(f)[:SAMPLE_SIZE]]

    retriever = build_contextual_hybrid_rerank_retriever(
        candidate_k=20, top_n=7, bm25_weight=0.4, dense_weight=0.6, rrf_c=60
    )
    generator = AutoDamageGenerator(skip_retriever=True, min_interval_sec=0.0)

    # Invoke prompt | llm directly so we capture exact usage_metadata
    raw_chain = generator.prompt | generator.llm

    input_tokens_list = []
    output_tokens_list = []
    costs_usd = []

    for q in queries:
        docs = retriever.invoke(q)
        context_str, _, _ = generator._format_context(docs)
        ai_msg = raw_chain.invoke(
            {
                "system_instruction": generator.system_instruction,
                "context": context_str,
                "question": q,
            }
        )
        usage = getattr(ai_msg, "usage_metadata", None) or {}
        in_tok = usage.get("input_tokens", 0)
        out_tok = usage.get("output_tokens", 0)
        cost = (in_tok / 1_000_000) * INPUT_RATE_PER_M + (out_tok / 1_000_000) * OUTPUT_RATE_PER_M

        input_tokens_list.append(in_tok)
        output_tokens_list.append(out_tok)
        costs_usd.append(cost)

    mean_in = round(statistics.mean(input_tokens_list), 1)
    mean_out = round(statistics.mean(output_tokens_list), 1)
    mean_cost = statistics.mean(costs_usd)

    summary = {
        "model": generator.model_name,
        "sample_size": SAMPLE_SIZE,
        "mean_input_tokens": mean_in,
        "mean_output_tokens": mean_out,
        "mean_total_tokens": round(mean_in + mean_out, 1),
        "cost_per_query_usd": round(mean_cost, 6),
        "cost_per_1k_queries_usd": round(mean_cost * 1000, 4),
        "local_retrieval_rerank_cost_usd": 0.0,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Mean Input Tokens:       {mean_in}")
    print(f"Mean Output Tokens:      {mean_out}")
    print(f"Cost / Query (USD):      ${summary['cost_per_query_usd']:.6f}")
    print(f"Cost / 1K Queries (USD): ${summary['cost_per_1k_queries_usd']:.4f}")


if __name__ == "__main__":
    main()