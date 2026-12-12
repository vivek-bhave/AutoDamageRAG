import json
import os
import time
from pathlib import Path
from typing import Optional

from openai import AsyncOpenAI, OpenAI, RateLimitError
from pydantic import BaseModel

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
)
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase

BASE_DIR = Path(__file__).resolve().parent


def load_dotenv_files():
    for env_path in (BASE_DIR / ".env", BASE_DIR.parent / ".env"):
        if env_path.exists():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ[k.strip()] = v.strip().strip('"').strip("'")


load_dotenv_files()

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
JUDGE_MODEL = "gemini-3-flash-preview"
QUOTAS = {
    "full": 20,
    "partial": 8,
    "nothing": 4,
}

MAX_CONTEXT_CHUNKS = 2
MAX_CHARS_PER_CHUNK = 1000
MAX_RATE_LIMIT_WAITS_PER_ITEM = 2

INPUT_FILE = BASE_DIR / "results" / "eval_generator_retrieve_cache.json"
OUTPUT_FILE = BASE_DIR / "results" / "deepeval_rag_triad_results.json"


def trim_context(chunks: Optional[list[str]]) -> list[str]:
    if not chunks:
        return []
    trimmed = []
    for chunk in chunks[:MAX_CONTEXT_CHUNKS]:
        text = chunk if isinstance(chunk, str) else str(chunk)
        trimmed.append(text[:MAX_CHARS_PER_CHUNK])
    return trimmed


class GeminiJudge(DeepEvalBaseLLM):
    def __init__(self, model_name: str = JUDGE_MODEL):
        self.model_name = model_name
        api_key = os.environ["GEMINI_API_KEY"]
        self.client = OpenAI(
            api_key=api_key,
            base_url=GEMINI_BASE_URL,
            max_retries=3,
        )
        self.async_client = AsyncOpenAI(
            api_key=api_key,
            base_url=GEMINI_BASE_URL,
            max_retries=3,
        )

    def load_model(self):
        return self.client

    def get_model_name(self) -> str:
        return self.model_name

    def _build_schema_prompt(self, prompt: str, schema: type[BaseModel]) -> str:
        fields = list(schema.model_fields.keys())
        return (
            f"{prompt}\n\n"
            f"IMPORTANT: Return valid JSON matching the schema with ALL required fields populated "
            f"(including {fields})."
        )

    def generate(self, prompt: str, schema: Optional[type[BaseModel]] = None):
        if schema is not None:
            current_prompt = prompt
            last_err: Optional[Exception] = None
            for _ in range(3):
                try:
                    resp = self.client.beta.chat.completions.parse(
                        model=self.model_name,
                        messages=[{"role": "user", "content": current_prompt}],
                        response_format=schema,
                        temperature=0,
                    )
                    parsed = resp.choices[0].message.parsed
                    if parsed is not None:
                        return parsed
                except RateLimitError:
                    raise
                except Exception as e:
                    last_err = e
                    current_prompt = self._build_schema_prompt(prompt, schema)
                    time.sleep(1)

            fallback_prompt = (
                f"{self._build_schema_prompt(prompt, schema)}\n"
                f"JSON Schema:\n{json.dumps(schema.model_json_schema())}"
            )
            resp = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": fallback_prompt}],
                response_format={"type": "json_object"},
                temperature=0,
            )
            raw = resp.choices[0].message.content or "{}"
            try:
                return schema.model_validate_json(raw)
            except Exception:
                if last_err is not None:
                    raise last_err
                raise ValueError(f"Failed to parse {schema.__name__}")

        resp = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        return resp.choices[0].message.content or ""

    async def a_generate(self, prompt: str, schema: Optional[type[BaseModel]] = None):
        if schema is not None:
            current_prompt = prompt
            last_err: Optional[Exception] = None
            for _ in range(3):
                try:
                    resp = await self.async_client.beta.chat.completions.parse(
                        model=self.model_name,
                        messages=[{"role": "user", "content": current_prompt}],
                        response_format=schema,
                        temperature=0,
                    )
                    parsed = resp.choices[0].message.parsed
                    if parsed is not None:
                        return parsed
                except RateLimitError:
                    raise
                except Exception as e:
                    last_err = e
                    current_prompt = self._build_schema_prompt(prompt, schema)
                    time.sleep(1)

            fallback_prompt = (
                f"{self._build_schema_prompt(prompt, schema)}\n"
                f"JSON Schema:\n{json.dumps(schema.model_json_schema())}"
            )
            resp = await self.async_client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": fallback_prompt}],
                response_format={"type": "json_object"},
                temperature=0,
            )
            raw = resp.choices[0].message.content or "{}"
            try:
                return schema.model_validate_json(raw)
            except Exception:
                if last_err is not None:
                    raise last_err
                raise ValueError(f"Failed to parse {schema.__name__}")

        resp = await self.async_client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        return resp.choices[0].message.content or ""


def quotas_met(results: dict, quotas: dict[str, int]) -> bool:
    for ans_type, target in quotas.items():
        count = sum(1 for v in results.values() if v.get("answer_type") == ans_type)
        if count < target:
            return False
    return True


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        cache_data = json.load(f)

    if OUTPUT_FILE.exists():
        with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
            results = json.load(f)
    else:
        OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
        results = {}

    judge = GeminiJudge(model_name=JUDGE_MODEL)

    contextual_relevancy = ContextualRelevancyMetric(
        threshold=0.5, model=judge, include_reason=False, async_mode=False
    )
    faithfulness = FaithfulnessMetric(
        threshold=0.5, model=judge, include_reason=False, async_mode=False
    )
    answer_relevancy = AnswerRelevancyMetric(
        threshold=0.5, model=judge, include_reason=False, async_mode=False
    )

    stop_run = False

    for item_id, item in cache_data.items():
        if item_id in results:
            print(f"Skipping {item_id} (already evaluated)")
            continue

        if quotas_met(results, QUOTAS):
            print("Target quotas met (10 full, 2 partial, 2 nothing); stopping.")
            break

        ans_type = item.get("answer_type")
        if ans_type in QUOTAS:
            current_count = sum(
                1 for v in results.values() if v.get("answer_type") == ans_type
            )
            if current_count >= QUOTAS[ans_type]:
                continue

        test_case = LLMTestCase(
            input=item["question"],
            actual_output=item["actual_output"],
            expected_output=item.get("ideal_answer"),
            retrieval_context=trim_context(item.get("retrieval_context")),
        )

        waits = 0
        completed_item = False

        while not stop_run:
            try:
                contextual_relevancy.measure(test_case)
                time.sleep(3)

                faithfulness.measure(test_case)
                time.sleep(3)

                answer_relevancy.measure(test_case)
                time.sleep(3)

                completed_item = True
                break
            except RateLimitError as e:
                print(f"Rate limit hit on {JUDGE_MODEL}: {e}")
                waits += 1
                if waits > MAX_RATE_LIMIT_WAITS_PER_ITEM:
                    print(
                        f"Exceeded {MAX_RATE_LIMIT_WAITS_PER_ITEM} rate-limit waits on {item_id}; "
                        f"stopping cleanly and keeping saved results."
                    )
                    stop_run = True
                    break
                print("Sleeping 65s before retrying...")
                time.sleep(65)

        if stop_run or not completed_item:
            break

        results[item_id] = {
            "id": item_id,
            "answer_type": ans_type,
            "judge_model": JUDGE_MODEL,
            "contextual_relevancy": contextual_relevancy.score,
            "faithfulness": faithfulness.score,
            "answer_relevancy": answer_relevancy.score,
        }

        with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        print(
            f"{item_id} [{JUDGE_MODEL}] ({ans_type}): "
            f"CR={contextual_relevancy.score:.2f} | "
            f"F={faithfulness.score:.2f} | "
            f"AR={answer_relevancy.score:.2f}"
        )

    vals = list(results.values())
    n = len(vals)
    if n:
        avg_cr = sum(v["contextual_relevancy"] for v in vals) / n
        avg_f = sum(v["faithfulness"] for v in vals) / n
        avg_ar = sum(v["answer_relevancy"] for v in vals) / n
        print(
            f"\nSaved {n} items -> "
            f"Contextual Relevancy: {avg_cr:.3f} | "
            f"Faithfulness: {avg_f:.3f} | "
            f"Answer Relevancy: {avg_ar:.3f}"
        )


if __name__ == "__main__":
    main()