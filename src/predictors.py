"""Teacher (Gemini / OpenAI) and Student (HuggingFace / Naive) predictor wrappers.

All predictors expose the same callable interface:
    predict(example: EvalExample) -> list[str]

Optional JSONL caching avoids paying twice for API calls or repeating slow CPU runs.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable, Sequence

from eval_harness import EvalExample
from persian_text import starts_with_prefix
from prompts import SYSTEM_PROMPT, build_user_prompt, parse_suggestions


class CachedPredictor:
    """Wrap any predictor with a simple disk-backed JSONL cache keyed by example.id."""

    def __init__(
        self,
        inner_fn: Callable[[EvalExample], tuple[list[str], str, bool]],
        cache_path: str | Path | None = None,
    ) -> None:
        self.inner_fn = inner_fn
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache: dict[str, dict] = {}
        self.json_valid_count = 0
        self.total_calls = 0

        if self.cache_path and self.cache_path.exists():
            with self.cache_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    self.cache[row["id"]] = row

    def __call__(self, ex: EvalExample) -> list[str]:
        self.total_calls += 1
        if ex.id in self.cache:
            row = self.cache[ex.id]
            if row.get("valid_json", True):
                self.json_valid_count += 1
            return list(row["predictions"])

        preds, raw_text, valid_json = self.inner_fn(ex)
        if valid_json:
            self.json_valid_count += 1

        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            row = {
                "id": ex.id,
                "predictions": preds,
                "valid_json": valid_json,
                "raw": raw_text,
            }
            self.cache[ex.id] = row
            with self.cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        return preds

    @property
    def json_valid_rate(self) -> float:
        return self.json_valid_count / self.total_calls if self.total_calls else 0.0


def make_naive_predictor() -> Callable[[EvalExample], list[str]]:
    """Baseline #0: tiny static frequency + 5-word Pinglish map."""
    common_persian = [
        "سلام", "خوبی", "چطوری", "می‌خوام", "می‌گم", "خونه", "الان",
        "مرسی", "ممنون", "فردا", "امروز", "بخیر", "بفرست", "شدم", "هستم",
    ]
    tiny_pinglish = {
        "salam": ["سلام"],
        "khoobi": ["خوبی"],
        "mersi": ["مرسی"],
        "mamnoon": ["ممنون"],
        "farda": ["فردا"],
    }

    def _predict(ex: EvalExample) -> list[str]:
        if ex.task == "pinglish_to_persian":
            return tiny_pinglish.get(ex.prefix.lower(), ["سلام", "خوبی", "مرسی"])
        if ex.task == "prefix_completion":
            matches = [w for w in common_persian if starts_with_prefix(w, ex.prefix)]
            return (matches + common_persian)[:3]
        return common_persian[:3]

    return _predict


def make_gemini_predictor(
    model: str = "gemini-2.5-flash",
    api_key: str | None = None,
    cache_path: str | Path | None = None,
) -> CachedPredictor:
    """Create a Gemini Teacher predictor using the official google-genai SDK."""
    from google import genai
    from google.genai import types

    key = api_key or os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Export GEMINI_API_KEY or pass api_key=..."
        )
    client = genai.Client(api_key=key)

    def _call(ex: EvalExample) -> tuple[list[str], str, bool]:
        response = client.models.generate_content(
            model=model,
            contents=build_user_prompt(ex),
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.0,
                response_mime_type="application/json",
            ),
        )
        raw = response.text or ""
        preds, ok = parse_suggestions(raw, k=3)
        return preds, raw, ok

    return CachedPredictor(_call, cache_path=cache_path)


def make_openai_predictor(
    model: str = "gpt-4o-mini",
    api_key: str | None = None,
    cache_path: str | Path | None = None,
) -> CachedPredictor:
    """Create an OpenAI Teacher predictor using the official openai SDK."""
    from openai import OpenAI

    key = api_key or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Export OPENAI_API_KEY or pass api_key=..."
        )
    client = OpenAI(api_key=key)

    def _call(ex: EvalExample) -> tuple[list[str], str, bool]:
        resp = client.chat.completions.create(
            model=model,
            temperature=0.0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(ex)},
            ],
        )
        raw = resp.choices[0].message.content or ""
        preds, ok = parse_suggestions(raw, k=3)
        return preds, raw, ok

    return CachedPredictor(_call, cache_path=cache_path)


class HFStudentPredictor:
    """Zero-shot (or fine-tuned) HuggingFace causal LM student predictor."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-0.5B-Instruct",
        device: str | None = None,
        max_new_tokens: int = 48,
        cache_path: str | Path | None = None,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device

        dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
        self.model.to(device)
        self.model.eval()

        # Actual in-memory weight footprint in MB
        total_bytes = sum(p.numel() * p.element_size() for p in self.model.parameters())
        self.model_size_mb = total_bytes / (1024 * 1024)
        self._cached = CachedPredictor(self._call, cache_path=cache_path)

    def _call(self, ex: EvalExample) -> tuple[list[str], str, bool]:
        import torch

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(ex)},
        ]
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            prompt_text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt_text = f"{SYSTEM_PROMPT}\n\n{build_user_prompt(ex)}\nAnswer:"

        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        gen_ids = out_ids[0][inputs["input_ids"].shape[1] :]
        raw = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        preds, ok = parse_suggestions(raw, k=3)
        return preds, raw, ok

    def __call__(self, ex: EvalExample) -> list[str]:
        return self._cached(ex)

    @property
    def json_valid_rate(self) -> float:
        return self._cached.json_valid_rate


def format_leaderboard(reports: Sequence[dict]) -> str:
    """Format a side-by-side comparison leaderboard from saved report summary dicts."""
    header = (
        f"{'Model':<34} | {'Size':>8} | {'Top-1':>6} | {'Top-3':>6} | "
        f"{'Len@3':>6} | {'MRR@3':>6} | {'PrefV':>6} | {'p50 ms':>7}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for r in reports:
        size = f"{r['model_size_mb']:5.1f}MB" if r.get("model_size_mb") is not None else "    API"
        pref = f"{r['prefix_validity']*100:5.1f}%" if r.get("prefix_validity") is not None else "   N/A"
        lines.append(
            f"{r['model_name'][:34]:<34} | {size:>8} | "
            f"{r['top1_accuracy']*100:5.1f}% | {r['top3_hit_rate']*100:5.1f}% | "
            f"{r['top3_lenient_hit_rate']*100:5.1f}% | {r['mrr_at_3']:6.3f} | "
            f"{pref:>6} | {r['p50_latency_ms']:7.1f}"
        )
    return "\n".join(lines)
