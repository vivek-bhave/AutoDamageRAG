import os
import sys
import json
import asyncio
import time
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types
from deepeval import evaluate
from deepeval.evaluate import AsyncConfig, ErrorConfig
from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase
from deepeval.metrics import ContextualRecallMetric, ContextualPrecisionMetric

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.contextual_retriever_850_120 import (
    build_contextual_hybrid_rerank_retriever,
    RERANK_MODEL,
)

load_dotenv(override=True)

google_api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
if not google_api_key:
    raise RuntimeError("GOOGLE_API_KEY (or GEMINI_API_KEY) is missing from .env")

GOLDEN_PATH = "data/goldendataset/dev_35.json"
JUDGE_MODEL_NAME = "gemini-3.5-flash-lite"
THRESHOLD = 0.7
START_IDX = 0
END_IDX = 35

# Experiment parameters
CHUNK_SIZE = 850
CHUNK_OVERLAP = 120
CANDIDATE_K = 20
TOP_N = 6
MIN_N = 4
SCORE_THRESHOLD = -1.5


class ResilientGeminiJudge(DeepEvalBaseLLM):
    def __init__(self, model_name: str, api_key: str, max_retries: int = 5):
        self.model_name = model_name
        self.api_key = api_key
        self.max_retries = max_retries
        self._client = genai.Client(
            api_key=self.api_key,
            http_options=types.HttpOptions(timeout=60_000),
        )
        super().__init__(model_name)

    def load_model(self):
        return self._client

    def _build_config(self, schema=None):
        if schema is not None:
            return types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=schema,
            )
        return types.GenerateContentConfig()

    def _parse_output(self, text: str, schema=None):
        text = (text or "").strip()
        if schema is None:
            return text
        if hasattr(schema, "model_validate_json"):
            return schema.model_validate_json(text)
        return schema(**json.loads(text))

    def generate(self, prompt: str, schema=None):
        config = self._build_config(schema)
        # 4.5s delay keeps throughput <= ~13 RPM (under Gemini 3.5 Flash Lite's 15 RPM free-tier cap)
        time.sleep(4.5)
        for attempt in range(self.max_retries):
            try:
                resp = self._client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=config,
                )
                return self._parse_output(resp.text, schema=schema)
            except Exception as e:
                code = getattr(e, "code", None)
                if (code in (429, 500, 503) or isinstance(e, TimeoutError)) and attempt < self.max_retries - 1:
                    wait_s = max(15, 2 ** (attempt + 2)) if code == 429 else 2 ** (attempt + 1)
                    time.sleep(wait_s)
                    continue
                raise

    async def a_generate(self, prompt: str, schema=None):
        config = self._build_config(schema)
        await asyncio.sleep(4.5)
        for attempt in range(self.max_retries):
            try:
                resp = await asyncio.wait_for(
                    self._client.aio.models.generate_content(
                        model=self.model_name,
                        contents=prompt,
                        config=config,
                    ),
                    timeout=75.0,
                )
                return self._parse_output(resp.text, schema=schema)
            except Exception as e:
                code = getattr(e, "code", None)
                if (
                    code in (429, 500, 503)
                    or isinstance(e, (asyncio.TimeoutError, TimeoutError))
                ) and attempt < self.max_retries - 1:
                    wait_s = max(15, 2 ** (attempt + 2)) if code == 429 else 2 ** (attempt + 1)
                    await asyncio.sleep(wait_s)
                    continue
                raise

    def get_model_name(self) -> str:
        return self.model_name


judge_model = ResilientGeminiJudge(model_name=JUDGE_MODEL_NAME, api_key=google_api_key)

with open(GOLDEN_PATH, "r", encoding="utf-8") as f:
    goldens = json.load(f)

batch = goldens[START_IDX:END_IDX]
retriever = build_contextual_hybrid_rerank_retriever(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    candidate_k=CANDIDATE_K,
    top_n=TOP_N,
    min_n=MIN_N,
    score_threshold=SCORE_THRESHOLD,
    bm25_weight=0.4,
    dense_weight=0.6,
    rrf_c=60,
)

test_cases = []
retrieved_counts = []
for g in batch:
    retrieved_docs = retriever.invoke(g["query"])
    retrieved_counts.append(len(retrieved_docs))
    retrieval_context = [doc.page_content for doc in retrieved_docs]

    test_cases.append(
        LLMTestCase(
            input=g["query"],
            expected_output=g["ideal_answer"],
            retrieval_context=retrieval_context,
            actual_output="(generator not evaluated in this run)",
        )
    )

metrics = [
    ContextualRecallMetric(threshold=THRESHOLD, model=judge_model, include_reason=False),
    ContextualPrecisionMetric(threshold=THRESHOLD, model=judge_model, include_reason=False),
]

eval_result = evaluate(
    test_cases=test_cases,
    metrics=metrics,
    async_config=AsyncConfig(run_async=False),
    error_config=ErrorConfig(ignore_errors=True),
    hyperparameters={
        "retriever": f"contextual_hybrid_rrf_rerank_{CHUNK_SIZE}_{CHUNK_OVERLAP}_k{MIN_N}_to_{TOP_N}",
        "embedding_model": "BAAI/bge-base-en-v1.5",
        "rerank_model": RERANK_MODEL,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "candidate_k": CANDIDATE_K,
        "top_n": TOP_N,
        "min_n": MIN_N,
        "score_threshold": SCORE_THRESHOLD,
        "bm25_weight": 0.4,
        "dense_weight": 0.6,
        "rrf_c": 60,
        "judge_model": JUDGE_MODEL_NAME,
        "golden_set": GOLDEN_PATH,
        "batch_range": f"{START_IDX}:{END_IDX}",
    },
)

os.makedirs("evals/results", exist_ok=True)
out_file = (
    f"evals/results/contextual_hybrid_rerank_{CHUNK_SIZE}_{CHUNK_OVERLAP}_"
    f"k{MIN_N}to{TOP_N}_dev35_{START_IDX}_{END_IDX}_"
    f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
)

serialized = []
for idx, tr in enumerate(getattr(eval_result, "test_results", [])):
    serialized.append({
        "input": tr.input,
        "expected_output": tr.expected_output,
        "retrieved_chunks": retrieved_counts[idx] if idx < len(retrieved_counts) else None,
        "metrics": [
            {
                "name": m.name,
                "score": m.score,
                "threshold": m.threshold,
                "success": m.success,
                "reason": m.reason,
                "error": m.error,
            }
            for m in (tr.metrics_data or [])
        ],
    })

recall_scores = [
    m["score"]
    for tr in serialized
    for m in tr["metrics"]
    if m["name"] == "Contextual Recall" and m["score"] is not None
]
precision_scores = [
    m["score"]
    for tr in serialized
    for m in tr["metrics"]
    if m["name"] == "Contextual Precision" and m["score"] is not None
]

summary = {
    "mean_contextual_recall": round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 0.0,
    "mean_contextual_precision": round(sum(precision_scores) / len(precision_scores), 4) if precision_scores else 0.0,
    "recall_pass_rate": round(
        sum(1 for tr in serialized for m in tr["metrics"] if m["name"] == "Contextual Recall" and m["success"]) / len(serialized), 4
    ) if serialized else 0.0,
    "precision_pass_rate": round(
        sum(1 for tr in serialized for m in tr["metrics"] if m["name"] == "Contextual Precision" and m["success"]) / len(serialized), 4
    ) if serialized else 0.0,
    "avg_retrieved_chunks": round(sum(retrieved_counts) / len(retrieved_counts), 2) if retrieved_counts else 0.0,
    "results": serialized,
}

with open(out_file, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

print(f"\nSaved evaluation results to {out_file}")
print(
    f"Mean Recall: {summary['mean_contextual_recall']} | "
    f"Mean Precision: {summary['mean_contextual_precision']} | "
    f"Avg Chunks: {summary['avg_retrieved_chunks']}"
)