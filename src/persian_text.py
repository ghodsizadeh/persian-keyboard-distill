"""Persian text normalization and matching utilities for keyboard prediction evals.

Why this exists:
In real mobile typing data, Persian text often has invisible character inconsistencies:
- Arabic Yeh (ي, U+064A) vs Persian Yeh (ی, U+06CC)
- Arabic Kaf (ك, U+0643) vs Persian Kaf (ک, U+06A9)
- Extra spaces or inconsistent Zero-Width Non-Joiner (ZWNJ / نیم‌فاصله, U+200C)

Good evals normalize *accidental* encoding differences (like Arabic vs Persian Kaf/Yeh)
while letting us explicitly measure *meaningful* orthographic quality (like ZWNJ).
"""

from __future__ import annotations

import re

ZWNJ = "\u200c"

# Map Arabic variants and presentation forms to standard Persian characters
_CHAR_MAP = str.maketrans(
    {
        "\u064a": "\u06cc",  # Arabic Yeh -> Persian Yeh (ي -> ی)
        "\u0649": "\u06cc",  # Alef Maksura -> Persian Yeh (ى -> ی)
        "\u0643": "\u06a9",  # Arabic Kaf -> Persian Kaf (ك -> ک)
        "\u06c0": "\u0647\u200c\u06cc",  # Heh with Yeh above -> ه‌ی
        "\u200d": "",  # Remove ZWJ
        "\ufeff": "",  # Remove BOM
    }
)

# Remove Arabic diacritics (harakat) if accidentally present
_DIACRITICS_RE = re.compile(r"[\u064b-\u065f\u0670]")
_MULTI_SPACE_RE = re.compile(r"\s+")
_MULTI_ZWNJ_RE = re.compile(r"\u200c+")


def normalize_persian(text: str, *, preserve_zwnj: bool = True) -> str:
    """Normalize Persian text for fair evaluation.

    Args:
        text: Raw input or predicted suggestion.
        preserve_zwnj: If True, keep ZWNJ (strict orthographic matching).
            If False, collapse ZWNJ and spaces around it for lenient matching.
    """
    if not text:
        return ""
    out = text.strip().translate(_CHAR_MAP)
    out = _DIACRITICS_RE.sub("", out)
    out = _MULTI_ZWNJ_RE.sub(ZWNJ, out)
    if preserve_zwnj:
        # Remove spaces immediately adjacent to ZWNJ
        out = re.sub(r"\s*\u200c\s*", ZWNJ, out)
    else:
        # Treat ZWNJ as empty for lenient comparison (e.g. می‌خوام == میخوام)
        out = out.replace(ZWNJ, "")
    out = _MULTI_SPACE_RE.sub(" ", out).strip()
    return out


def starts_with_prefix(suggestion: str, prefix: str) -> bool:
    """Check whether a completion suggestion validly starts with the typed prefix.

    Uses lenient ZWNJ normalization so typing 'میخ' validly matches 'می‌خوام'.
    """
    norm_sugg = normalize_persian(suggestion, preserve_zwnj=False)
    norm_pref = normalize_persian(prefix, preserve_zwnj=False)
    if not norm_pref:
        return True
    return norm_sugg.startswith(norm_pref)


def has_zwnj(text: str) -> bool:
    """Return True if the text contains a Persian half-space (ZWNJ)."""
    return ZWNJ in text
