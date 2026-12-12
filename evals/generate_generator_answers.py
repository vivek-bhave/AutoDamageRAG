import json
import random
from pathlib import Path
from dotenv import load_dotenv

from src.rag.generator import AutoDamageGenerator

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT_DIR / "data" / "goldendataset" / "golden_generator_isolation_dataset.json"
OUTPUT_PATH = ROOT_DIR / "evals" / "results" / "generator_predictions.json"

# Initialize generator without loading ChromaDB/BM25 retriever
generator = AutoDamageGenerator(skip_retriever=True)


def main() -> None:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATASET_PATH}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    rng = random.Random(42)
    predictions = []

    for idx, item in enumerate(dataset, start=1):
        chunks = list(item["retrieval_context"])
        rng.shuffle(chunks)

        # AutoDamageGenerator already handles rate-limit pacing internally (min_interval_sec=4.2)
        result = generator.generate_from_contexts(item["question"], chunks)

        predictions.append({
            "id": item["id"],
            "answer_type": item["answer_type"],
            "question": item["question"],
            "retrieval_context": chunks,
            "ideal_answer": item["ideal_answer"],
            "actual_output": result.answer,
        })
        print(f"[{idx}/{len(dataset)}] {item['id']} ({item['answer_type']}) -> done")

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(predictions, f, indent=2, ensure_ascii=False)

    print(f"\nSaved {len(predictions)} predictions to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()