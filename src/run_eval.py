"""CLI runner to evaluate any Teacher or Student model locally or in Colab.

Examples:
    python src/run_eval.py --backend naive
    python src/run_eval.py --backend gemini --model gemini-2.5-flash
    python src/run_eval.py --backend openai --model gpt-4o-mini
    python src/run_eval.py --backend hf --model Qwen/Qwen2.5-0.5B-Instruct
    python src/run_eval.py --compare results/*.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eval_harness import evaluate_predictor, format_report, get_failures, load_benchmark  # noqa: E402
from predictors import (  # noqa: E402
    HFStudentPredictor,
    format_leaderboard,
    make_gemini_predictor,
    make_naive_predictor,
    make_openai_predictor,
)


def _slug(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("_")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Persian keyboard prediction evals.")
    parser.add_argument(
        "--backend",
        choices=["naive", "gemini", "openai", "hf"],
        help="Model backend to evaluate.",
    )
    parser.add_argument("--model", default="", help="Model name or HuggingFace model ID.")
    parser.add_argument(
        "--benchmark",
        default=str(ROOT / "data" / "eval_benchmark.jsonl"),
        help="Path to JSONL eval benchmark.",
    )
    parser.add_argument("--limit", type=int, default=0, help="Optional limit for quick smoke tests.")
    parser.add_argument(
        "--results-dir",
        default=str(ROOT / "results"),
        help="Directory to save eval summary JSON and prediction cache.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable disk caching of model predictions.",
    )
    parser.add_argument(
        "--compare",
        nargs="+",
        help="Compare one or more saved result JSON files in a leaderboard table.",
    )
    args = parser.parse_args()

    if args.compare:
        reports = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.compare]
        print(format_leaderboard(reports))
        return

    if not args.backend:
        parser.error("Provide either --backend or --compare.")

    examples = load_benchmark(args.benchmark)
    if args.limit > 0:
        examples = examples[: args.limit]

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    model_size_mb: float | None = None
    json_valid_rate: float | None = None

    if args.backend == "naive":
        label = "Baseline-0 (Naive)"
        predictor = make_naive_predictor()
        model_size_mb = 0.01
    elif args.backend == "gemini":
        model_name = args.model or "gemini-2.5-flash"
        label = f"Teacher: {model_name}"
        cache = None if args.no_cache else results_dir / "cache" / f"{_slug(label)}.jsonl"
        predictor = make_gemini_predictor(model=model_name, cache_path=cache)
    elif args.backend == "openai":
        model_name = args.model or "gpt-4o-mini"
        label = f"Teacher: {model_name}"
        cache = None if args.no_cache else results_dir / "cache" / f"{_slug(label)}.jsonl"
        predictor = make_openai_predictor(model=model_name, cache_path=cache)
    elif args.backend == "hf":
        model_name = args.model or "Qwen/Qwen2.5-0.5B-Instruct"
        label = f"Student (0-shot): {model_name.split('/')[-1]}"
        cache = None if args.no_cache else results_dir / "cache" / f"{_slug(label)}.jsonl"
        predictor = HFStudentPredictor(model_id=model_name, cache_path=cache)
        model_size_mb = predictor.model_size_mb
    else:
        raise ValueError(f"Unknown backend: {args.backend}")

    report = evaluate_predictor(label, predictor, examples, model_size_mb=model_size_mb)
    if hasattr(predictor, "json_valid_rate"):
        json_valid_rate = predictor.json_valid_rate

    print(format_report(report))
    if json_valid_rate is not None:
        print(f"  JSON Format Adherence : {json_valid_rate * 100:5.1f}%")

    summary = report.to_summary_dict()
    if json_valid_rate is not None:
        summary["json_valid_rate"] = round(json_valid_rate, 4)

    out_file = results_dir / f"{_slug(label)}.json"
    out_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved summary -> {out_file}")

    failures = get_failures(report, limit=5)
    if failures:
        print("\nTop 5 misses for error analysis:")
        for r in failures:
            print(
                f"  [{r.example.id}] ({r.example.task}) input='{r.example.full_input}' "
                f"| pred={r.predictions} | expected={list(r.example.acceptable)}"
            )


if __name__ == "__main__":
    main()
