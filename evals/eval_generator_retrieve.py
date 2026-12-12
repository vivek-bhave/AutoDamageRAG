import os
import sys
import json
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.contextual_retriever import build_contextual_hybrid_rerank_retriever
from src.rag.generator import AutoDamageGenerator

load_dotenv(override=True)

gen_api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
if not gen_api_key:
    raise RuntimeError("GOOGLE_API_KEY (or GEMINI_API_KEY) is missing from .env")

DATASET_PATH = "data/goldendataset/golden_generator_isolation_dataset.json"
CACHE_PATH = "evals/results/eval_generator_retrieve_cache.json"

GEN_MODEL_NAME = "gemini-3.5-flash-lite"
MIN_INTERVAL_SEC = 4.5
START_IDX = 0
END_IDX = 35


def main() -> None:
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    batch = dataset[START_IDX:END_IDX]
    cache_file = Path(CACHE_PATH)
    cache_file.parent.mkdir(parents=True, exist_ok=True)

    cache: dict[str, dict] = {}
    if cache_file.exists():
        with cache_file.open("r", encoding="utf-8") as f:
            cache = json.load(f)

    retriever = None
    generator = None
    newly_generated = 0

    for item in batch:
        item_id = str(item["id"])
        if item_id in cache:
            continue

        if generator is None:
            retriever = build_contextual_hybrid_rerank_retriever(
                candidate_k=20,
                top_n=7,
                bm25_weight=0.4,
                dense_weight=0.6,
                rrf_c=60,
            )
            generator = AutoDamageGenerator(
                model_name=GEN_MODEL_NAME,
                api_key=gen_api_key,
                min_interval_sec=MIN_INTERVAL_SEC,
                retriever=retriever,
            )

        print(f"[Generating {item_id}] {item['question'][:75]}...")
        retrieved_docs = retriever.invoke(item["question"])
        res = generator.generate_from_contexts(item["question"], retrieved_docs)

        cache[item_id] = {
            "id": item_id,
            "question": item["question"],
            "ideal_answer": item["ideal_answer"],
            "answer_type": item.get("answer_type", "unknown"),
            "actual_output": res.answer,
            "retrieval_context": res.contexts,
            "sources": res.sources,
        }
        newly_generated += 1

        with cache_file.open("w", encoding="utf-8") as f:
            json.dump(cache, f, indent=2, ensure_ascii=False)

    print(f"\nDone. Newly generated: {newly_generated} | Total cached: {len(cache)} -> {CACHE_PATH}")


if __name__ == "__main__":
    main()
