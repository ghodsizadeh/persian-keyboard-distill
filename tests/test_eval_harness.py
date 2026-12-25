"""Unit tests for Persian normalization, eval harness, benchmark integrity, and model budget."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eval_harness import (  # noqa: E402
    EvalExample,
    evaluate_predictor,
    load_benchmark,
    score_example,
)
from model_budget import ModelSpec, estimate_budget  # noqa: E402
from persian_text import normalize_persian, starts_with_prefix  # noqa: E402


def test_normalize_persian_arabic_variants_and_zwnj():
    # Arabic Yeh and Kaf -> Persian Yeh and Kaf
    assert normalize_persian("كتاب عربي") == "کتاب عربی"
    # Strict preserves ZWNJ, lenient collapses it
    assert normalize_persian("می‌خوام", preserve_zwnj=True) == "می\u200cخوام"
    assert normalize_persian("می‌خوام", preserve_zwnj=False) == "میخوام"


def test_starts_with_prefix_handles_missing_zwnj():
    assert starts_with_prefix("می‌خوام", "میخو") is True
    assert starts_with_prefix("چطوری", "چط") is True
    assert starts_with_prefix("سلام", "چط") is False


def test_score_example_mrr_and_lenient_zwnj():
    ex = EvalExample(
        id="t1",
        task="prefix_completion",
        context="الان",
        prefix="میخو",
        acceptable=("می‌خوام", "می‌خوای"),
        tags=("colloquial", "zwnj"),
    )
    # Missed strict ZWNJ at rank 1, matched leniently, matched strict at rank 2
    res = score_example(ex, ["میخوام", "می‌خوام", "می‌خوابم"])
    assert res.top1_strict is False
    assert res.top3_strict is True
    assert res.top3_lenient is True
    assert abs(res.mrr_strict - 0.5) < 1e-6
    assert res.prefix_valid_rate == 1.0


def test_benchmark_loads_cleanly_and_runs_dummy_eval():
    examples = load_benchmark(ROOT / "data" / "eval_benchmark.jsonl")
    assert len(examples) == 60
    tasks = {ex.task for ex in examples}
    assert tasks == {"next_word", "prefix_completion", "pinglish_to_persian"}

    report = evaluate_predictor(
        "dummy-constant",
        lambda ex: ["سلام", "خوبی", "چطوری"],
        examples,
        model_size_mb=0.0,
    )
    assert report.num_examples == 60
    assert 0.0 <= report.top1_accuracy <= report.top3_hit_rate <= 1.0


def test_model_budget_30mb_target():
    tiny_persian = ModelSpec(
        name="PersianKey-25M (12k vocab)",
        vocab_size=12_000,
        d_model=384,
        n_layers=8,
        d_ff=1024,
        n_heads=6,
        tie_embeddings=True,
    )
    b = estimate_budget(tiny_persian)
    assert b.int8_mb < 30.0
    assert b.int4_mb < 20.0
