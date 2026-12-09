"""
Candidate scoring and engine fusion.

Scoring is a ranking heuristic, not a correctness measure. Tesseract confidence
can be high on repeated garbage, and Ethiopic character density can be high on
hallucinated Fidel text. The score therefore combines several weak signals and
explicitly penalises unknown symbols, garbage characters and numeral-only
candidates competing as full-page text.
"""

from __future__ import annotations

import difflib
import math
import re
import statistics

from ..engines.base import OCRResult

_GARBAGE_CHARS = set("|~^\\_`<>{}[]")
_ALLOWED_PUNCTUATION = set(".,;:!?()[]{}<>«»'\"“”‘’\\/-—–•…°©®™+")
_MIXED_ALPHA_ETH_RE = re.compile(
    r"(?:[A-Za-z][\u1200-\u137f]|[\u1200-\u137f][A-Za-z]|[\u1200-\u137f]\d+[\u1200-\u137f])"
)
_SHORT_CAPS_LATIN_RE = re.compile(r"^[A-Za-z]{1,2}$")


def _is_ethiopic_char(ch: str) -> bool:
    return "\u1200" <= ch <= "\u137f"


def _ethiopic_ratio(text: str) -> float:
    """Fraction of characters in the Ethiopic Unicode block (U+1200-U+137F)."""
    if not text:
        return 0.0
    ethiopic = sum(1 for c in text if _is_ethiopic_char(c))
    return ethiopic / len(text)


def _unknown_ratio(text: str) -> float:
    """Fraction of characters outside common Ethiopic/Latin/punctuation sets."""
    if not text:
        return 0.0
    unknown = 0
    for c in text:
        if c.isspace():
            continue
        if _is_ethiopic_char(c):
            continue
        if c.isalnum() or c in _ALLOWED_PUNCTUATION:
            continue
        unknown += 1
    return unknown / len(text)


def _token_quality_metrics(text: str) -> dict:
    """Compute script-consistency and fragmentation signals on OCR text."""
    tokens = text.split()
    if not tokens:
        return {
            "valid_script_ratio": 0.0,
            "mixed_script_ratio": 0.0,
            "isolated_latin_noise_ratio": 0.0,
            "avg_token_len": 0.0,
            "fragmentation_penalty": 0.0,
        }

    eth_tokens = sum(1 for t in tokens if any(_is_ethiopic_char(c) for c in t))
    mostly_eth = eth_tokens >= len(tokens) * 0.4

    mixed_tokens = sum(1 for t in tokens if _MIXED_ALPHA_ETH_RE.search(t))
    short_latin_tokens = (
        sum(1 for t in tokens if _SHORT_CAPS_LATIN_RE.match(t))
        if mostly_eth
        else 0
    )

    non_space = [c for c in text if not c.isspace()]
    if non_space:
        valid_chars = 0
        for t in tokens:
            t_has_eth = any(_is_ethiopic_char(c) for c in t)
            t_is_real_latin = sum(1 for c in t if c.isascii() and c.isalpha()) >= 3
            for c in t:
                if _is_ethiopic_char(c) or c.isdigit() or c in _ALLOWED_PUNCTUATION:
                    if c not in _GARBAGE_CHARS:
                        valid_chars += 1
                elif (
                    (c.isascii() and c.isalpha() and (t_is_real_latin or not mostly_eth))
                    or (t_has_eth and c.isalnum() and c not in _GARBAGE_CHARS)
                ):
                    valid_chars += 1
        # Deduplicate double-counting by clamping to 1.0
        valid_script_ratio = min(1.0, valid_chars / len(non_space))
    else:
        valid_script_ratio = 0.0

    avg_tok_len = sum(len(t) for t in tokens) / len(tokens)
    frag_penalty = (
        max(0.0, (1.8 - avg_tok_len) * 0.12)
        if len(tokens) >= 8 and avg_tok_len < 1.8
        else 0.0
    )

    return {
        "valid_script_ratio": valid_script_ratio,
        "mixed_script_ratio": mixed_tokens / len(tokens),
        "isolated_latin_noise_ratio": short_latin_tokens / len(tokens),
        "avg_token_len": avg_tok_len,
        "fragmentation_penalty": frag_penalty,
    }


def score_ocr_result_detailed(result: OCRResult) -> dict:
    """Return a candidate score plus the components used to compute it."""
    text = result.text.strip()
    if not text:
        return {
            "score": -1.0,
            "components": {"empty": True},
        }

    confidence = (
        max(result.confidence, 0.0) if result.confidence != -1.0 else 0.5
    )
    eth_ratio = _ethiopic_ratio(text)
    unknown_ratio = _unknown_ratio(text)
    garbage_ratio = sum(1 for c in text if c in _GARBAGE_CHARS) / len(text)
    tok_metrics = _token_quality_metrics(text)

    # Logarithmic length factor up to 2500 chars so normal 1200-1800 char pages
    # still reward completeness over truncated variants.
    length_factor = min(math.log1p(len(text)) / math.log1p(2500), 1.0)

    scope_penalty = 0.15 if (result.metadata or {}).get("scope") == "numerals" else 0.0

    score = (
        (confidence * 0.35)
        + (tok_metrics["valid_script_ratio"] * 0.20)
        + (length_factor * 0.25)
        - (garbage_ratio * 0.45)
        - (unknown_ratio * 0.25)
        - (tok_metrics["mixed_script_ratio"] * 0.20)
        - (tok_metrics["isolated_latin_noise_ratio"] * 0.15)
        - tok_metrics["fragmentation_penalty"]
        - scope_penalty
    )
    return {
        "score": round(float(score), 6),
        "components": {
            "confidence": round(float(confidence), 4),
            "ethiopic_ratio": round(float(eth_ratio), 4),
            "valid_script_ratio": round(float(tok_metrics["valid_script_ratio"]), 4),
            "length_factor": round(float(length_factor), 4),
            "garbage_ratio": round(float(garbage_ratio), 5),
            "unknown_ratio": round(float(unknown_ratio), 5),
            "mixed_script_ratio": round(float(tok_metrics["mixed_script_ratio"]), 5),
            "isolated_latin_noise_ratio": round(
                float(tok_metrics["isolated_latin_noise_ratio"]), 5
            ),
            "fragmentation_penalty": round(float(tok_metrics["fragmentation_penalty"]), 5),
            "scope_penalty": scope_penalty,
            "chars": len(text),
        },
    }


def score_ocr_result(result: OCRResult) -> float:
    """Composite ranking score for an OCR candidate (higher is better)."""
    return float(score_ocr_result_detailed(result)["score"])


def _score_line(text: str, conf: float | None) -> float:
    """Score a single aligned text line for multi-variant fusion."""
    stripped = text.strip()
    if not stripped:
        return -1.0
    c = float(conf) if conf is not None and conf >= 0 else 0.5
    metrics = _token_quality_metrics(stripped)
    garbage_ratio = sum(1 for ch in stripped if ch in _GARBAGE_CHARS) / len(stripped)
    unknown_ratio = _unknown_ratio(stripped)
    return (
        (c * 0.48)
        + (metrics["valid_script_ratio"] * 0.27)
        + (min(len(stripped) / 40.0, 1.0) * 0.10)
        - (garbage_ratio * 0.50)
        - (unknown_ratio * 0.30)
        - (metrics["mixed_script_ratio"] * 0.25)
        - (metrics["isolated_latin_noise_ratio"] * 0.20)
        - metrics["fragmentation_penalty"]
    )


def _has_applied_deskew(result: OCRResult) -> bool:
    for tr in (result.metadata or {}).get("transformations", []) or []:
        if tr.get("name") == "deskew" and tr.get("applied"):
            return True
    return False


def _vertical_overlap(b1: list[int], b2: list[int]) -> float:
    y1_a, h_a = int(b1[1]), max(int(b1[3]), 1)
    y1_b, h_b = int(b2[1]), max(int(b2[3]), 1)
    y2_a, y2_b = y1_a + h_a, y1_b + h_b
    inter = max(0, min(y2_a, y2_b) - max(y1_a, y1_b))
    return inter / min(h_a, h_b)


def _horizontal_compatible(b1: list[int], b2: list[int]) -> bool:
    x1_a, w_a = int(b1[0]), max(int(b1[2]), 1)
    x1_b, w_b = int(b2[0]), max(int(b2[2]), 1)
    x2_a, x2_b = x1_a + w_a, x1_b + w_b
    inter = max(0, min(x2_a, x2_b) - max(x1_a, x1_b))
    if inter > 0:
        return True
    # Also allow short line shifts within the same page band if close
    return abs((x1_a + x2_a) - (x1_b + x2_b)) * 0.5 <= max(w_a, w_b, 80)


def fuse_variant_results(results: list[OCRResult]) -> OCRResult | None:
    """
    Combine same-geometry preprocessing candidates at the line level.

    Aligns bounding-box line regions across variants, upgrades degraded lines
    only when an aligned sibling scores clearly higher, and recovers isolated
    lines missed by the top single-page candidate.
    """
    valid = [
        r
        for r in results
        if (r.metadata or {}).get("scope", "page") == "page"
        and r.text.strip()
        and not r.text.startswith("[ERROR")
        and not r.text.startswith("[Tesseract Error")
        and not r.text.startswith("[EasyOCR Error")
        and (r.metadata or {}).get("regions")
    ]
    if len(valid) < 2:
        return None

    best = max(valid, key=score_ocr_result)
    best_deskewed = _has_applied_deskew(best)
    # Only align candidates that share the same pixel coordinate frame.
    siblings = [
        r for r in valid if r is not best and _has_applied_deskew(r) == best_deskewed
    ]
    if not siblings:
        return None

    best_regions = [dict(r) for r in (best.metadata or {}).get("regions", [])]
    if not best_regions:
        return None

    fused_regions: list[dict] = []
    upgraded_lines = 0
    recovered_lines = 0
    source_counts: dict[str, int] = {}
    best_name = str((best.metadata or {}).get("variant", best.engine_name))

    for region in best_regions:
        bbox = region.get("bbox")
        if not bbox or len(bbox) != 4:
            fused_regions.append(region)
            continue

        cur_text = str(region.get("text", ""))
        cur_conf = region.get("confidence")

        # Collect all 1-to-1 aligned line candidates (including best itself) and
        # add a consensus bonus when multiple variants produce the exact same line.
        options: list[tuple[str, str, float | None, float]] = [
            (best_name, cur_text, cur_conf, _score_line(cur_text, cur_conf))
        ]
        for sib in siblings:
            sib_name = str((sib.metadata or {}).get("variant", sib.engine_name))
            sib_regions = (sib.metadata or {}).get("regions", []) or []
            matches = [
                sr
                for sr in sib_regions
                if sr.get("bbox")
                and len(sr["bbox"]) == 4
                and _vertical_overlap(bbox, sr["bbox"]) >= 0.45
                and _horizontal_compatible(bbox, sr["bbox"])
            ]
            # Require strict 1-to-1 correspondence so column/table blocks don't merge.
            if len(matches) != 1:
                continue
            cand = matches[0]
            cand_text = str(cand.get("text", ""))
            cand_conf = cand.get("confidence")
            options.append(
                (sib_name, cand_text, cand_conf, _score_line(cand_text, cand_conf))
            )

        text_counts: dict[str, int] = {}
        for _, opt_text, _, _ in options:
            key = opt_text.strip()
            text_counts[key] = text_counts.get(key, 0) + 1

        def _option_rank(
            opt: tuple[str, str, float | None, float],
            counts: dict[str, int] = text_counts,
        ) -> float:
            opt_name, opt_text, _, base_sc = opt
            agree = counts.get(opt_text.strip(), 1) - 1
            tie_break = 0.015 if opt_name == best_name else 0.0
            return base_sc + (0.06 * agree) + tie_break

        chosen_variant, chosen_text, chosen_conf, _ = max(options, key=_option_rank)
        chosen = dict(region)
        # Do not replace a line fragment with a line that duplicates an immediate neighbor.
        neighbor_texts: list[str] = []
        if fused_regions:
            neighbor_texts.append(str(fused_regions[-1].get("text", "")).strip())
        cur_idx = len(fused_regions)
        if cur_idx + 1 < len(best_regions):
            neighbor_texts.append(str(best_regions[cur_idx + 1].get("text", "")).strip())
        dup_neighbor = any(
            nt
            and len(nt) >= 8
            and len(chosen_text.strip()) >= 8
            and difflib.SequenceMatcher(None, chosen_text.strip(), nt).ratio() >= 0.72
            for nt in neighbor_texts
        )
        if (
            chosen_variant != best_name
            and chosen_text.strip() != cur_text.strip()
            and not dup_neighbor
        ):
            chosen["text"] = chosen_text
            chosen["confidence"] = chosen_conf
            chosen["source_variant"] = chosen_variant
            upgraded_lines += 1
        else:
            chosen_variant = best_name
        source_counts[chosen_variant] = source_counts.get(chosen_variant, 0) + 1
        fused_regions.append(chosen)

    # Recover clean lines that appear in a sibling's vertical band completely missed by best.
    for sib in siblings:
        sib_name = str((sib.metadata or {}).get("variant", sib.engine_name))
        for sr in (sib.metadata or {}).get("regions", []) or []:
            sb = sr.get("bbox")
            if not sb or len(sb) != 4:
                continue
            stext = str(sr.get("text", "")).strip()
            sconf = sr.get("confidence")
            if len(stext) < 3 or (sconf is not None and float(sconf) < 0.62):
                continue
            if _score_line(stext, sconf) < 0.45:
                continue
            # Prevent duplicate lines when curved/fragmented blocks shift y slightly.
            sy_center = int(sb[1]) + int(sb[3]) * 0.5
            duplicate = False
            for fr in fused_regions:
                fb = fr.get("bbox")
                if not fb or len(fb) != 4:
                    continue
                fy_center = int(fb[1]) + int(fb[3]) * 0.5
                y_close = abs(sy_center - fy_center) <= max(16.0, max(int(sb[3]), int(fb[3])) * 0.75)
                if _vertical_overlap(sb, fb) >= 0.15 or y_close:
                    duplicate = True
                    break
                ftext = str(fr.get("text", "")).strip()
                if ftext and len(stext) >= 8 and len(ftext) >= 8 and (
                    stext in ftext
                    or ftext in stext
                    or difflib.SequenceMatcher(None, stext, ftext).ratio() >= 0.80
                ):
                    duplicate = True
                    break
            if not duplicate:
                rec = dict(sr)
                rec["source_variant"] = sib_name
                fused_regions.append(rec)
                recovered_lines += 1
                source_counts[sib_name] = source_counts.get(sib_name, 0) + 1

    if upgraded_lines == 0 and recovered_lines == 0:
        return None

    # Sort cleanly if lines were recovered while preserving block/column order if untouched.
    if recovered_lines > 0:
        fused_regions.sort(
            key=lambda r: (
                int((r.get("bbox") or [0, 0, 0, 0])[1]),
                int((r.get("bbox") or [0, 0, 0, 0])[0]),
            )
        )

    heights = [
        r["bbox"][3]
        for r in fused_regions
        if r.get("bbox") and len(r["bbox"]) == 4 and r["bbox"][3] > 0
    ]
    median_lh = float(statistics.median(heights)) if heights else 20.0
    lines_out: list[str] = []
    prev_bp: tuple[int, int] | None = None
    prev_bottom: int | None = None
    for idx, r in enumerate(fused_regions):
        r["order"] = idx
        bp = (int(r.get("block", 0)), int(r.get("paragraph", 0)))
        bbox = r.get("bbox", [0, 0, 0, 0])
        top, bottom = int(bbox[1]), int(bbox[1] + bbox[3])
        if prev_bp is not None:
            gap = (top - prev_bottom) if prev_bottom is not None else 0
            if bp != prev_bp or gap > max(8.0, median_lh * 0.85):
                lines_out.append("")
        lines_out.append(str(r.get("text", "")))
        prev_bp = bp
        prev_bottom = bottom

    fused_text = "\n".join(lines_out).strip()
    weighted_confs = [
        (float(r["confidence"]), max(1, len(str(r.get("text", "")))))
        for r in fused_regions
        if r.get("confidence") is not None
    ]
    fused_conf = (
        float(sum(c * wt for c, wt in weighted_confs) / sum(wt for _, wt in weighted_confs))
        if weighted_confs
        else float(best.confidence)
    )

    fused_result = OCRResult(
        text=fused_text,
        confidence=fused_conf,
        engine_name=f"{best.engine_name}_fused",
        metadata={
            "variant": "fused",
            "scope": "page",
            "lang": (best.metadata or {}).get("lang"),
            "preprocessing": "line_fusion",
            "description": "Line-level multi-variant fusion across compatible candidates.",
            "transformations": (best.metadata or {}).get("transformations", []),
            "language_notes": (best.metadata or {}).get("language_notes", []),
            "amharic_model_available": (best.metadata or {}).get("amharic_model_available"),
            "regions": fused_regions,
            "fused_base_variant": best_name,
            "fused_upgraded_lines": upgraded_lines,
            "fused_recovered_lines": recovered_lines,
            "fused_sources": source_counts,
        },
    )
    if score_ocr_result(fused_result) < score_ocr_result(best):
        return None
    return fused_result


class OCRResultCombiner:
    @staticmethod
    def combine(results: list[OCRResult], strategy: str = "confidence") -> OCRResult:
        """
        Combine OCR results from multiple engines.

        Supported strategies:
        - "confidence"/"score": composite ranking (default)
        - "longest": longest non-error text
        """
        if not results:
            return OCRResult(text="", confidence=0.0, engine_name="combiner")

        valid_results = [
            r
            for r in results
            if r.text.strip()
            and not r.text.startswith("[ERROR")
            and not r.text.startswith("[Tesseract Error")
            and not r.text.startswith("[EasyOCR Error")
        ]

        if not valid_results:
            return results[0]

        if strategy == "longest":
            return max(valid_results, key=lambda r: len(r.text))
        return max(valid_results, key=score_ocr_result)
