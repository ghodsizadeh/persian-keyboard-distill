"""Unit tests for Stage 2 prompt formatting, suggestion parsing, caching, and leaderboard."""

from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eval_harness import EvalExample  # noqa: E402
from predictors import CachedPredictor, format_leaderboard  # noqa: E402
from prompts import build_user_prompt, parse_suggestions  # noqa: E402


def test_parse_suggestions_valid_json_and_fences():
    preds, ok = parse_suggestions('{"suggestions": ["چطوری", "چطور", "چطوره"]}')
    assert ok is True
    assert preds == ["چطوری", "چطور", "چطوره"]

    fenced = '```json\n{"suggestions": ["می‌خوام", "می‌خوای"]}\n```'
    preds2, ok2 = parse_suggestions(fenced)
    assert ok2 is True
    assert preds2 == ["می‌خوام", "می‌خوای"]


def test_parse_suggestions_fallback_for_tiny_students():
    messy = "1. سلام\n2. خوبی\n3. چطوری"
    preds, ok = parse_suggestions(messy)
    assert ok is False
    assert preds == ["سلام", "خوبی", "چطوری"]


def test_build_user_prompt_all_tasks():
    ex_nw = EvalExample("1", "next_word", "سلام خوبی", "", ("چطوری",))
    ex_pc = EvalExample("2", "prefix_completion", "الان", "میخو", ("می‌خوام",))
    ex_pg = EvalExample("3", "pinglish_to_persian", "", "salam", ("سلام",))
    assert "سلام خوبی" in build_user_prompt(ex_nw)
    assert "میخو" in build_user_prompt(ex_pc)
    assert "salam" in build_user_prompt(ex_pg)


def test_cached_predictor_reuses_disk_cache():
    calls = {"count": 0}
    ex = EvalExample("c1", "pinglish_to_persian", "", "salam", ("سلام",))

    def fake_inner(_ex):
        calls["count"] += 1
        return ["سلام"], '{"suggestions": ["سلام"]}', True

    with tempfile.TemporaryDirectory() as tmp:
        cache_file = Path(tmp) / "cache.jsonl"
        p1 = CachedPredictor(fake_inner, cache_path=cache_file)
        assert p1(ex) == ["سلام"]
        assert calls["count"] == 1

        # Second instance reading same cache file should not call inner_fn
        p2 = CachedPredictor(fake_inner, cache_path=cache_file)
        assert p2(ex) == ["سلام"]
        assert calls["count"] == 1
        assert p2.json_valid_rate == 1.0


def test_format_leaderboard_renders_rows():
    table = format_leaderboard(
        [
            {
                "model_name": "Teacher: gemini-2.5-flash",
                "model_size_mb": None,
                "top1_accuracy": 0.75,
                "top3_hit_rate": 0.90,
                "top3_lenient_hit_rate": 0.95,
                "mrr_at_3": 0.812,
                "prefix_validity": 0.98,
                "p50_latency_ms": 420.0,
            }
        ]
    )
    assert "Teacher: gemini-2.5-flash" in table
    assert "API" in table
    assert "90.0%" in table
