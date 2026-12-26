"""Shared prompt templates and robust output parser for Stage 2+ keyboard predictors.

Keeping prompts and parsing identical across Teacher (Gemini/OpenAI) and Student (HF)
ensures a fair, apples-to-apples comparison on our eval harness.
"""

from __future__ import annotations

import json
import re
from typing import Any

from eval_harness import EvalExample

SYSTEM_PROMPT = (
    "You are a Persian mobile keyboard next-word and autocomplete engine. "
    "Given what the user has typed so far, predict the top 3 most likely single-word "
    "suggestions in natural everyday Persian (matching colloquial or formal tone). "
    "Use standard Persian characters (ی, ک) and proper Persian half-space (ZWNJ / نیم‌فاصله) "
    "when appropriate (e.g. می‌خوام, می‌گم, نمی‌دونم, کتاب‌ها). "
    'Respond ONLY with valid JSON of the form: {"suggestions": ["word1", "word2", "word3"]}.'
)


def build_user_prompt(ex: EvalExample) -> str:
    """Build a concise, unambiguous user prompt for one keyboard prediction example."""
    if ex.task == "next_word":
        return (
            f"Task: Predict the next Persian word.\n"
            f"Typed so far: {ex.context}\n"
            f'Return JSON: {{"suggestions": ["w1", "w2", "w3"]}}'
        )
    if ex.task == "prefix_completion":
        ctx = f"Previous words: {ex.context}\n" if ex.context else ""
        return (
            f"Task: Complete the partial Persian word.\n"
            f"{ctx}"
            f"Current partial word: {ex.prefix}\n"
            f"Every suggestion must complete this partial word.\n"
            f'Return JSON: {{"suggestions": ["w1", "w2", "w3"]}}'
        )
    if ex.task == "pinglish_to_persian":
        ctx = f"Previous words: {ex.context}\n" if ex.context else ""
        return (
            f"Task: Convert the Pinglish (Latin-script Persian) word into natural Persian script.\n"
            f"{ctx}"
            f"Pinglish word: {ex.prefix}\n"
            f'Return JSON: {{"suggestions": ["w1", "w2", "w3"]}}'
        )
    raise ValueError(f"Unsupported task: {ex.task}")


_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")


def _extract_list_from_json(obj: Any) -> list[str] | None:
    if isinstance(obj, list):
        return [str(x).strip() for x in obj if str(x).strip()]
    if isinstance(obj, dict):
        for key in ("suggestions", "predictions", "words", "top3", "candidates"):
            val = obj.get(key)
            if isinstance(val, list):
                return [str(x).strip() for x in val if str(x).strip()]
    return None


def parse_suggestions(raw_text: str, k: int = 3) -> tuple[list[str], bool]:
    """Parse up to k suggestions from raw model output.

    Returns:
        (suggestions, valid_json) where valid_json indicates whether the model
        cleanly followed the JSON contract (a useful secondary diagnostic!).
    """
    if not raw_text or not raw_text.strip():
        return [], False

    text = raw_text.strip()
    fence = _FENCE_RE.search(text)
    if fence:
        text = fence.group(1).strip()

    # 1. Direct JSON parse
    try:
        parsed = json.loads(text)
        items = _extract_list_from_json(parsed)
        if items is not None:
            return items[:k], True
    except json.JSONDecodeError:
        pass

    # 2. Try locating the first JSON object or array embedded in prose
    for start_ch, end_ch in (("{", "}"), ("[", "]")):
        start = text.find(start_ch)
        end = text.rfind(end_ch)
        if start != -1 and end > start:
            try:
                parsed = json.loads(text[start : end + 1])
                items = _extract_list_from_json(parsed)
                if items is not None:
                    return items[:k], True
            except json.JSONDecodeError:
                pass

    # 3. Lenient fallback for tiny zero-shot models that output plain lines/bullets
    candidates: list[str] = []
    for line in text.splitlines():
        cleaned = _BULLET_RE.sub("", line).strip().strip("\"'`.,؛،")
        if not cleaned:
            continue
        # If comma-separated on one line, split it
        if "," in cleaned or "،" in cleaned:
            parts = re.split(r"[,،]", cleaned)
            for part in parts:
                w = part.strip().strip("\"'`")
                if w:
                    candidates.append(w)
        else:
            candidates.append(cleaned)
        if len(candidates) >= k:
            break

    return candidates[:k], False
