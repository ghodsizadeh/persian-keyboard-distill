"""Evaluation harness for Persian + Pinglish mobile keyboard prediction.

Measures what actually matters for a real mobile keyboard:
- Top-1 Accuracy: rank-1 suggestion is an acceptable target
- Top-3 Hit Rate (Recall@3): an acceptable target appears in the top 3 chips
- MRR@3: Mean Reciprocal Rank over top-3 suggestions (1.0, 0.5, 0.333, or 0.0)
- Lenient Top-3 Hit Rate: ignores ZWNJ differences (separates language skill from half-space polish)
- Prefix Validity: for partial-word completions, fraction of suggestions matching the typed prefix
- Slice Breakdown: metrics grouped by task type (next_word, prefix_completion, pinglish) and tags
- Latency (p50 / p95 ms) and Model Size (MB)
"""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

from persian_text import normalize_persian, starts_with_prefix

VALID_TASKS = {"next_word", "prefix_completion", "pinglish_to_persian"}


@dataclass(frozen=True)
class EvalExample:
    """A single keyboard prediction test case."""

    id: str
    task: str  # "next_word" | "prefix_completion" | "pinglish_to_persian"
    context: str  # Already typed text before the current word/slot
    prefix: str  # Partial Persian prefix or Pinglish token currently being typed ("" for pure next_word)
    acceptable: tuple[str, ...]  # Valid target completions/words (order doesn't penalize)
    tags: tuple[str, ...] = ()  # e.g. ("colloquial", "zwnj")
    notes: str = ""

    @property
    def full_input(self) -> str:
        """Render the exact string the user sees in the input box."""
        if self.context and self.prefix:
            return f"{self.context} {self.prefix}"
        return self.context or self.prefix


@dataclass
class ExampleResult:
    """Per-example evaluation result for error analysis."""

    example: EvalExample
    predictions: list[str]
    top1_strict: bool
    top3_strict: bool
    top3_lenient: bool
    mrr_strict: float
    prefix_valid_rate: float
    latency_ms: float


@dataclass
class EvalReport:
    """Aggregated evaluation report for one model."""

    model_name: str
    model_size_mb: float | None
    num_examples: int
    top1_accuracy: float
    top3_hit_rate: float
    top3_lenient_hit_rate: float
    mrr_at_3: float
    prefix_validity: float | None
    p50_latency_ms: float
    p95_latency_ms: float
    by_task: dict[str, dict[str, float]] = field(default_factory=dict)
    by_tag: dict[str, dict[str, float]] = field(default_factory=dict)
    results: list[ExampleResult] = field(default_factory=list, repr=False)

    def to_summary_dict(self) -> dict:
        return {
            "model_name": self.model_name,
            "model_size_mb": self.model_size_mb,
            "num_examples": self.num_examples,
            "top1_accuracy": round(self.top1_accuracy, 4),
            "top3_hit_rate": round(self.top3_hit_rate, 4),
            "top3_lenient_hit_rate": round(self.top3_lenient_hit_rate, 4),
            "mrr_at_3": round(self.mrr_at_3, 4),
            "prefix_validity": round(self.prefix_validity, 4)
            if self.prefix_validity is not None
            else None,
            "p50_latency_ms": round(self.p50_latency_ms, 2),
            "p95_latency_ms": round(self.p95_latency_ms, 2),
            "by_task": self.by_task,
            "by_tag": self.by_tag,
        }


def load_benchmark(path: str | Path) -> list[EvalExample]:
    """Load and validate a JSONL benchmark file."""
    examples: list[EvalExample] = []
    seen_ids: set[str] = set()
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            raw = raw.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            ex_id = obj["id"]
            if ex_id in seen_ids:
                raise ValueError(f"Duplicate example id '{ex_id}' at line {line_no}")
            seen_ids.add(ex_id)

            task = obj["task"]
            if task not in VALID_TASKS:
                raise ValueError(f"Invalid task '{task}' at line {line_no}")

            acceptable = tuple(obj["acceptable"])
            if not acceptable:
                raise ValueError(f"Empty acceptable list for '{ex_id}'")

            examples.append(
                EvalExample(
                    id=ex_id,
                    task=task,
                    context=obj.get("context", ""),
                    prefix=obj.get("prefix", ""),
                    acceptable=acceptable,
                    tags=tuple(obj.get("tags", [])),
                    notes=obj.get("notes", ""),
                )
            )
    return examples


def _dedupe_top_k(preds: Sequence[str], k: int = 3) -> list[str]:
    """Keep up to k unique non-empty predictions while preserving rank order."""
    seen: set[str] = set()
    cleaned: list[str] = []
    for p in preds:
        norm = normalize_persian(p, preserve_zwnj=True)
        if not norm or norm in seen:
            continue
        seen.add(norm)
        cleaned.append(norm)
        if len(cleaned) == k:
            break
    return cleaned


def score_example(
    example: EvalExample, raw_predictions: Sequence[str], latency_ms: float = 0.0
) -> ExampleResult:
    """Score a model's top-3 predictions for a single example."""
    preds = _dedupe_top_k(raw_predictions, k=3)
    strict_targets = {normalize_persian(t, preserve_zwnj=True) for t in example.acceptable}
    lenient_targets = {normalize_persian(t, preserve_zwnj=False) for t in example.acceptable}

    top1_strict = bool(preds) and preds[0] in strict_targets

    mrr_strict = 0.0
    for rank, pred in enumerate(preds, start=1):
        if pred in strict_targets:
            mrr_strict = 1.0 / rank
            break

    top3_strict = mrr_strict > 0.0
    top3_lenient = any(
        normalize_persian(p, preserve_zwnj=False) in lenient_targets for p in preds
    )

    if example.task == "prefix_completion" and example.prefix:
        if preds:
            prefix_valid_rate = sum(
                1 for p in preds if starts_with_prefix(p, example.prefix)
            ) / len(preds)
        else:
            prefix_valid_rate = 0.0
    else:
        prefix_valid_rate = 1.0

    return ExampleResult(
        example=example,
        predictions=preds,
        top1_strict=top1_strict,
        top3_strict=top3_strict,
        top3_lenient=top3_lenient,
        mrr_strict=mrr_strict,
        prefix_valid_rate=prefix_valid_rate,
        latency_ms=latency_ms,
    )


def _aggregate_slice(items: Sequence[ExampleResult]) -> dict[str, float]:
    n = len(items)
    if n == 0:
        return {"n": 0, "top1": 0.0, "top3": 0.0, "top3_lenient": 0.0, "mrr3": 0.0}
    return {
        "n": n,
        "top1": round(sum(r.top1_strict for r in items) / n, 4),
        "top3": round(sum(r.top3_strict for r in items) / n, 4),
        "top3_lenient": round(sum(r.top3_lenient for r in items) / n, 4),
        "mrr3": round(sum(r.mrr_strict for r in items) / n, 4),
    }


def evaluate_predictor(
    model_name: str,
    predict_fn: Callable[[EvalExample], Sequence[str]],
    examples: Iterable[EvalExample],
    *,
    model_size_mb: float | None = None,
) -> EvalReport:
    """Run a predictor function across all eval examples and compute metrics."""
    results: list[ExampleResult] = []
    for ex in examples:
        t0 = time.perf_counter()
        preds = predict_fn(ex)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        results.append(score_example(ex, preds, latency_ms=elapsed_ms))

    n = len(results)
    if n == 0:
        raise ValueError("Cannot evaluate on an empty benchmark")

    latencies = sorted(r.latency_ms for r in results)
    p50 = statistics.median(latencies)
    p95 = latencies[min(n - 1, int(0.95 * (n - 1)))]

    prefix_results = [r for r in results if r.example.task == "prefix_completion"]
    prefix_validity = (
        sum(r.prefix_valid_rate for r in prefix_results) / len(prefix_results)
        if prefix_results
        else None
    )

    by_task: dict[str, dict[str, float]] = {}
    for task in sorted({r.example.task for r in results}):
        by_task[task] = _aggregate_slice([r for r in results if r.example.task == task])

    by_tag: dict[str, dict[str, float]] = {}
    all_tags = sorted({tag for r in results for tag in r.example.tags})
    for tag in all_tags:
        by_tag[tag] = _aggregate_slice([r for r in results if tag in r.example.tags])

    return EvalReport(
        model_name=model_name,
        model_size_mb=model_size_mb,
        num_examples=n,
        top1_accuracy=sum(r.top1_strict for r in results) / n,
        top3_hit_rate=sum(r.top3_strict for r in results) / n,
        top3_lenient_hit_rate=sum(r.top3_lenient for r in results) / n,
        mrr_at_3=sum(r.mrr_strict for r in results) / n,
        prefix_validity=prefix_validity,
        p50_latency_ms=p50,
        p95_latency_ms=p95,
        by_task=by_task,
        by_tag=by_tag,
        results=results,
    )


def format_report(report: EvalReport) -> str:
    """Format a human-readable summary table for terminal or Colab output."""
    size_str = f"{report.model_size_mb:.1f} MB" if report.model_size_mb is not None else "N/A (API)"
    lines = [
        f"=== Eval Report: {report.model_name} (size: {size_str}, n={report.num_examples}) ===",
        f"  Top-1 Accuracy        : {report.top1_accuracy * 100:5.1f}%",
        f"  Top-3 Hit Rate        : {report.top3_hit_rate * 100:5.1f}%",
        f"  Top-3 Lenient (noZWNJ): {report.top3_lenient_hit_rate * 100:5.1f}%",
        f"  MRR@3                 : {report.mrr_at_3:5.3f}",
    ]
    if report.prefix_validity is not None:
        lines.append(f"  Prefix Validity       : {report.prefix_validity * 100:5.1f}%")
    lines.append(
        f"  Latency (p50 / p95)   : {report.p50_latency_ms:.1f} ms / {report.p95_latency_ms:.1f} ms"
    )
    lines.append("  --- By Task ---")
    for task, m in report.by_task.items():
        lines.append(
            f"    {task:<20} (n={int(m['n']):>2}) | Top-1: {m['top1']*100:5.1f}% | Top-3: {m['top3']*100:5.1f}% | MRR@3: {m['mrr3']:.3f}"
        )
    if report.by_tag:
        lines.append("  --- By Tag ---")
        for tag, m in report.by_tag.items():
            lines.append(
                f"    {tag:<20} (n={int(m['n']):>2}) | Top-1: {m['top1']*100:5.1f}% | Top-3: {m['top3']*100:5.1f}% | Lenient@3: {m['top3_lenient']*100:5.1f}%"
            )
    return "\n".join(lines)


def get_failures(report: EvalReport, limit: int = 10) -> list[ExampleResult]:
    """Return missed examples (where Top-3 strict failed) for error analysis."""
    return [r for r in report.results if not r.top3_strict][:limit]
