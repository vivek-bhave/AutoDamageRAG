import json
import os
import random

SEED = 42
SAMPLE_SIZE = 35
INPUT_PATH = "data/goldendataset/golden.json"
OUTPUT_PATH = "data/goldendataset/dev_35.json"

def main():
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        goldens = json.load(f)

    if len(goldens) < SAMPLE_SIZE:
        raise ValueError(f"golden.json only has {len(goldens)} items; cannot sample {SAMPLE_SIZE}.")

    rng = random.Random(SEED)
    subset = rng.sample(goldens, SAMPLE_SIZE)

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(subset, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(subset)} items to {OUTPUT_PATH} using seed={SEED}.")

if __name__ == "__main__":
    main()