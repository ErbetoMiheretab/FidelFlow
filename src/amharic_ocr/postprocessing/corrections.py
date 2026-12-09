"""
Post-processing and conservative corrections for Amharic text and Ethiopic
numerals.

The original OCR text is always kept by the pipeline. Corrections in this
module are context-limited and, where a change is ambiguous, the preferred
behaviour is to leave the text unchanged and add a review flag.
"""

from __future__ import annotations

import re

from ..constants import (
    ALL_ETHIOPIC_NUMERALS,
    ETHIOPIC_NUMERALS,
    LATIN_TO_ETHIOPIC_LOOKALIKES,
    VISUAL_CONFUSIONS,
)

_NUMERAL_SET = set(ALL_ETHIOPIC_NUMERALS)


def _contextual_visual_confusions(text: str) -> tuple[str, int]:
    """Apply visual-confusion substitutions only next to a real numeral."""
    chars = list(text)
    changed = 0
    for index, char in enumerate(chars):
        replacement = VISUAL_CONFUSIONS.get(char)
        if not replacement:
            continue
        left = next((c for c in reversed(chars[max(0, index - 3) : index]) if not c.isspace()), "")
        right = next((c for c in chars[index + 1 : index + 4] if not c.isspace()), "")
        if left in _NUMERAL_SET or right in _NUMERAL_SET:
            chars[index] = replacement
            changed += 1
    return "".join(chars), changed


def correct_visual_confusions(text: str) -> str:
    """
    Fix Ethiopic punctuation/numerals only when adjacent to a real numeral.

    For example, ``፨`` is valid Ethiopic punctuation and is left untouched in
    normal prose. It is only treated as a misread ``፰`` when it sits next to
    other Ethiopic numerals. Ambiguous cases are preserved.
    """
    corrected, _ = _contextual_visual_confusions(text)
    return corrected


def correct_latin_lookalikes(text: str) -> str:
    """
    Repair Latin look-alikes inside numeral zones.

    A numeral zone must already contain at least one genuine Ethiopic numeral.
    Normal Amharic words and English abbreviations are therefore not rewritten.
    """
    latin_lookalikes = "".join(re.escape(c) for c in LATIN_TO_ETHIOPIC_LOOKALIKES)
    numeral_zone_pattern = re.compile(
        rf"[{re.escape(ALL_ETHIOPIC_NUMERALS)}{latin_lookalikes}]*"
        rf"[{re.escape(ALL_ETHIOPIC_NUMERALS)}]"
        rf"[{re.escape(ALL_ETHIOPIC_NUMERALS)}{latin_lookalikes}]*"
    )

    def fix_token(match: re.Match) -> str:
        token = match.group(0)
        for wrong, correct in LATIN_TO_ETHIOPIC_LOOKALIKES.items():
            token = token.replace(wrong, correct)
        return token

    return numeral_zone_pattern.sub(fix_token, text)


def correct_common_errors(text: str) -> str:
    """Backwards-compatible combination of the two contextual corrections."""
    return correct_latin_lookalikes(correct_visual_confusions(text))


def find_suspicious_numeral_runs(text: str, min_run: int = 3) -> list[str]:
    """Return repeated identical numeral runs that may be OCR looping artifacts.

    A run is reported, not automatically changed. Ethiopic numerals can
    legitimately repeat (for example ``፼፼፼``), so deleting characters would
    alter a real value.
    """
    pattern = re.compile(rf"([{re.escape(ALL_ETHIOPIC_NUMERALS)}])\1{{{min_run - 1},}}")
    return [m.group(0) for m in pattern.finditer(text)]


def deduplicate_numeral_loops(text: str) -> str:
    """
    Collapse ``3+`` repeated identical numeral characters to two.

    .. warning::
       This can change a genuine numeral. It is opt-in and is not part of the
       default correction pass; use :func:`find_suspicious_numeral_runs` to
       flag suspicious runs for human review instead.
    """
    dedup_pattern = re.compile(rf"([{re.escape(ALL_ETHIOPIC_NUMERALS)}])\1{{2,}}")
    return dedup_pattern.sub(r"\1\1", text)


# Alias for backwards compatibility
_deduplicate_numeral = deduplicate_numeral_loops


def _int_to_ethiopic(value: int) -> str:
    """Convert a positive integer into positional Ethiopic numeral notation."""
    if value <= 0:
        return str(value)
    if value >= 10000:
        myriads, rem = divmod(value, 10000)
        prefix = "" if myriads == 1 else _int_to_ethiopic(myriads)
        suffix = _int_to_ethiopic(rem) if rem else ""
        return f"{prefix}፼{suffix}"
    if value >= 100:
        hundreds, rem = divmod(value, 100)
        prefix = "" if hundreds == 1 else _int_to_ethiopic(hundreds)
        suffix = _int_to_ethiopic(rem) if rem else ""
        return f"{prefix}፻{suffix}"
    tens = (value // 10) * 10
    ones = value % 10
    return (
        ETHIOPIC_NUMERALS.get(str(tens), "")
        + ETHIOPIC_NUMERALS.get(str(ones), "")
    )


def convert_digits_to_ethiopic(text: str) -> str:
    """
    Convert standalone Latin digit runs to proper Ethiopic numerals.

    .. warning::
       This is opt-in. It can change dates, page numbers, measurements and
       mixed-script identifiers. The function only touches standalone positive
       integer runs that are not embedded inside an alphanumeric token.
    """

    def convert_run(match: re.Match) -> str:
        raw = match.group(0)
        num = int(raw)
        if num <= 0:
            return raw
        return _int_to_ethiopic(num)

    return re.sub(r"(?<![A-Za-z0-9])\d+(?![A-Za-z0-9])", convert_run, text)


def extract_ethiopic_numerals(text: str) -> list[str]:
    """Extract all runs of Ethiopic numerals from text."""
    pattern = rf"[{re.escape(ALL_ETHIOPIC_NUMERALS)}]+"
    return re.findall(pattern, text)


# Alias
extract_numerals = extract_ethiopic_numerals


def clean_margin_artifacts(
    text: str,
    strip_edges: bool = False,
) -> tuple[str, int]:
    """
    Remove lines that consist only of scanner noise.

    By default this does **not** strip leading/trailing dashes or punctuation
    because those can be meaningful (lists, dialogue, ranges). Set
    ``strip_edges=True`` to opt into the older aggressive behaviour.

    Returns ``(cleaned_text, removed_line_count)``.
    """
    lines = text.split("\n")
    cleaned_lines: list[str] = []
    removed = 0
    for line in lines:
        stripped = line.strip()
        # Remove only lines that contain actual scanner-noise characters and
        # no letters/digits. A line of ordinary punctuation such as "..." is
        # preserved because it may be meaningful text.
        noise_only = re.fullmatch(r"[|~^\\_`<>{}•\s\-—.:]+", stripped)
        has_scanner_noise = re.search(r"[|~^\\_`<>{}•]", stripped)
        if stripped and noise_only and has_scanner_noise:
            removed += 1
            continue
        if strip_edges:
            stripped = re.sub(r"^[|~^\\_`<>{}—\-•]+\s*", "", stripped)
            stripped = re.sub(r"\s*[|~^\\_`<>{}—\-•]+$", "", stripped)
        cleaned_lines.append(stripped)

    result = "\n".join(cleaned_lines)
    return re.sub(r"\n{3,}", "\n\n", result).strip(), removed


_FIDEL_LETTER_RE = r"[\u1200-\u135A]"
_MIXED_TOKEN_RE = re.compile(r"(?:[A-Za-z][\u1200-\u137f]|[\u1200-\u137f][A-Za-z])")
_ISOLATED_CAPS_RE = re.compile(r"\b[A-Z]{2}\b")


def normalize_ethiopic_punctuation_text(text: str) -> tuple[str, int]:
    """
    Conservatively repair unambiguous wordspace/punctuation corruptions.

    Fixes duplicate ``፡፤``/``፤፡``/``፡:`` collisions, ASCII colons ``:`` sitting
    directly between Ethiopic Fidel letters, and isolated ``|`` or ``+`` scanner
    glyphs between Fidel words. Genuine ``፤`` semicolons are left untouched.
    """
    if not text:
        return text, 0

    changes = 0
    updated = text

    # Collapse obvious double-read wordspace collisions when hulet-neteb is present.
    if "፡" in updated:
        for bad in ("፤፡", "፡፤", "፡:", ":፡"):
            count = updated.count(bad)
            if count:
                updated = updated.replace(bad, "፡")
                changes += count

    uses_hulet_neteb = updated.count("፡") >= 3 or (
        updated.count("፡") >= 1 and len(updated.split()) <= 20
    )

    # ASCII ':' directly between two Fidel letters is a misread '፡'.
    colon_pat = re.compile(rf"({_FIDEL_LETTER_RE})\s*:\s*({_FIDEL_LETTER_RE})")
    if uses_hulet_neteb or len(colon_pat.findall(updated)) >= 2:
        updated, n = colon_pat.subn(r"\1 ፡ \2", updated)
        changes += n
        if n > 0:
            uses_hulet_neteb = True

    # Isolated '|' or '+' flanked by whitespace between Fidel words.
    sep_pat = re.compile(rf"({_FIDEL_LETTER_RE})\s+[|+]\s+({_FIDEL_LETTER_RE})")
    replacement = r"\1 ፡ \2" if uses_hulet_neteb else r"\1 \2"
    updated, n = sep_pat.subn(replacement, updated)
    changes += n

    return updated, changes


def _remove_margin_region_noise(
    text: str,
    regions: list[dict] | None,
    image_shape: tuple[int, ...] | None,
) -> tuple[str, int]:
    """Remove tiny 1-2 char non-Ethiopic/non-digit edge dust using bbox geometry."""
    if not regions or not image_shape or len(image_shape) < 2:
        return text, 0

    h, w = int(image_shape[0]), int(image_shape[1])
    if h <= 0 or w <= 0:
        return text, 0

    body_boxes = [
        r["bbox"]
        for r in regions
        if r.get("bbox")
        and len(r["bbox"]) == 4
        and len(str(r.get("text", "")).strip()) >= 8
    ]
    if len(body_boxes) < 3:
        return text, 0

    lefts = sorted(int(b[0]) for b in body_boxes)
    rights = sorted(int(b[0]) + int(b[2]) for b in body_boxes)
    body_x0 = lefts[max(0, len(lefts) // 10)]
    body_x1 = rights[min(len(rights) - 1, (len(rights) * 9) // 10)]

    noise_texts: set[str] = set()
    for r in regions:
        t = str(r.get("text", "")).strip()
        if not t or len(t) > 2:
            continue
        # Never drop Ethiopic letters/numerals or standalone Arabic digits (page nums).
        if any("\u1200" <= c <= "\u137f" or c.isdigit() for c in t):
            continue
        bbox = r.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        bx, by, bw, bh = [int(v) for v in bbox]
        conf = r.get("confidence")
        outside_x = (bx + bw) < (body_x0 - 8) or bx > (body_x1 + 8)
        extreme_y = by < int(h * 0.03) or (by + bh) > int(h * 0.97)
        low_conf = conf is None or float(conf) < 0.72
        if (outside_x or extreme_y) and low_conf:
            noise_texts.add(t)

    if not noise_texts:
        return text, 0

    removed = 0
    kept_lines: list[str] = []
    for line in text.split("\n"):
        if line.strip() in noise_texts:
            removed += 1
            continue
        kept_lines.append(line)
    return "\n".join(kept_lines), removed


def post_process_text_with_report(
    text: str,
    is_numeral_heavy: bool = False,
    *,
    apply_numeral_corrections: bool = True,
    convert_latin_digits: bool = False,
    deduplicate_numeral_runs: bool = False,
    normalize_ethiopic_punctuation: bool = True,
    clean_margin_artifacts_enabled: bool = True,
    strip_margin_noise_edges: bool = False,
    regions: list[dict] | None = None,
    image_shape: tuple[int, ...] | None = None,
) -> dict:
    """
    Apply conservative cleanup and return both cleaned text and an audit trail.

    The returned dictionary contains ``raw_text`` (the original input),
    ``text`` (cleaned), ``changes``, and ``review_flags``.
    """
    original = text
    changes: list[dict] = []
    review_flags: list[str] = []

    corrected, visual_count = _contextual_visual_confusions(text)
    if visual_count:
        changes.append(
            {
                "type": "visual_confusion",
                "count": visual_count,
                "detail": "Substitution only next to an Ethiopic numeral.",
            }
        )
    text = corrected

    has_ethiopic_numeral = any(c in _NUMERAL_SET for c in text)
    if apply_numeral_corrections and (is_numeral_heavy or has_ethiopic_numeral):
        before = text
        text = correct_latin_lookalikes(text)
        if text != before:
            changes.append(
                {
                    "type": "latin_lookalike",
                    "count": sum(1 for a, b in zip(before, text, strict=False) if a != b),
                    "detail": "Repair limited to tokens containing an Ethiopic numeral.",
                }
            )

    if is_numeral_heavy and convert_latin_digits:
        before = text
        text = convert_digits_to_ethiopic(text)
        if text != before:
            changes.append(
                {
                    "type": "latin_digits_to_ethiopic",
                    "count": sum(1 for a, b in zip(before, text, strict=False) if a != b),
                    "detail": "Opt-in conversion of standalone digit runs.",
                }
            )

    if normalize_ethiopic_punctuation:
        text, punct_count = normalize_ethiopic_punctuation_text(text)
        if punct_count:
            changes.append(
                {
                    "type": "ethiopic_punctuation_normalized",
                    "count": punct_count,
                    "detail": "Repaired unambiguous ':' / '|' / '+' or collided hulet-neteb punctuation.",
                }
            )

    suspicious_runs = find_suspicious_numeral_runs(text)
    if suspicious_runs:
        review_flags.append(
            "Suspicious repeated Ethiopic numeral run(s): "
            + ", ".join(repr(run) for run in suspicious_runs[:5])
        )
        if deduplicate_numeral_runs:
            before = text
            text = deduplicate_numeral_loops(text)
            changes.append(
                {
                    "type": "numeral_deduplication",
                    "count": len(suspicious_runs),
                    "detail": "Opt-in; repeated numeral runs were shortened.",
                }
            )
            if text == before:
                review_flags.append("Numeral de-duplication was requested but made no change.")

    if clean_margin_artifacts_enabled:
        text, region_removed = _remove_margin_region_noise(text, regions, image_shape)
        if region_removed:
            changes.append(
                {
                    "type": "margin_region_noise_removed",
                    "count": region_removed,
                    "detail": "Tiny low-confidence margin specks outside the text body were removed.",
                }
            )
        text, removed_lines = clean_margin_artifacts(
            text, strip_edges=strip_margin_noise_edges
        )
        if removed_lines:
            changes.append(
                {
                    "type": "noise_only_lines_removed",
                    "count": removed_lines,
                    "detail": "Lines containing only scanner-noise characters were removed.",
                }
            )

    # Non-destructive review flags for mixed-script or Latin-noise bursts.
    mixed_hits = _MIXED_TOKEN_RE.findall(text)
    if len(mixed_hits) >= 3:
        review_flags.append(f"Mixed-script tokens detected ({len(mixed_hits)})")
    eth_count = sum(1 for c in text if "\u1200" <= c <= "\u137f")
    caps_noise = _ISOLATED_CAPS_RE.findall(text)
    if eth_count > 100 and len(caps_noise) >= 5:
        review_flags.append(
            f"Isolated 2-letter uppercase Latin tokens in Amharic text ({len(caps_noise)})"
        )

    return {
        "raw_text": original,
        "text": text,
        "changes": changes,
        "review_flags": review_flags,
    }


def post_process_text(
    text: str,
    is_numeral_heavy: bool = False,
    *,
    apply_numeral_corrections: bool = True,
    convert_latin_digits: bool = False,
    deduplicate_numeral_runs: bool = False,
    normalize_ethiopic_punctuation: bool = True,
    clean_margin_artifacts_enabled: bool = True,
    strip_margin_noise_edges: bool = False,
) -> str:
    """Backwards-compatible wrapper returning only the cleaned text."""
    return post_process_text_with_report(
        text,
        is_numeral_heavy=is_numeral_heavy,
        apply_numeral_corrections=apply_numeral_corrections,
        convert_latin_digits=convert_latin_digits,
        deduplicate_numeral_runs=deduplicate_numeral_runs,
        normalize_ethiopic_punctuation=normalize_ethiopic_punctuation,
        clean_margin_artifacts_enabled=clean_margin_artifacts_enabled,
        strip_margin_noise_edges=strip_margin_noise_edges,
    )["text"]
