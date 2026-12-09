"""
Tesseract OCR engine with conservative multi-variant recognition.

The engine intentionally does **not** use a character whitelist for its default
page recognition. Whitelists can silently delete valid characters (extended
Ethiopic, punctuation, Latin abbreviations) and make output look cleaner while
losing text. Numeral-only whitelisting remains available as a separate,
diagnostic candidate.
"""

from __future__ import annotations

import os
import re
import tempfile

import cv2
import numpy as np
import pytesseract
from PIL import Image

from ..constants import ALL_ETHIOPIC_NUMERALS, ALLOWED_EXTRA_CHARS, AMHARIC_FIDEL
from ..preprocessing.image_prep import preprocess_for_numerals, preprocess_for_text
from ..preprocessing.variants import (
    PreprocessedVariant,
    build_preprocessing_variants,
)
from .base import OCREngine, OCRResult

_CACHED_TESSERACT_LANGS: list[str] | None = None
_MIXED_NOISE_RE = re.compile(r"[\[\]\\=<>]|(?:\d+[\u1200-\u137F])|(?:[\u1200-\u137F]\d+)")
_GENUINE_LATIN_WORD_RE = re.compile(r"[A-Za-z]{3,}|[©®™]")
_NUMERAL_REGION_RE = re.compile(rf"[{re.escape(ALL_ETHIOPIC_NUMERALS)}]")


def get_available_tesseract_languages(refresh: bool = False) -> list[str]:
    """Return cached Tesseract languages to avoid spawning a subprocess per page."""
    global _CACHED_TESSERACT_LANGS
    if _CACHED_TESSERACT_LANGS is None or refresh:
        try:
            _CACHED_TESSERACT_LANGS = list(pytesseract.get_languages())
        except Exception:  # noqa: BLE001
            _CACHED_TESSERACT_LANGS = []
    return list(_CACHED_TESSERACT_LANGS)


class TesseractEngine(OCREngine):
    def __init__(self, refresh_langs: bool = False):
        self.available_langs = get_available_tesseract_languages(refresh=refresh_langs)

    @property
    def amharic_available(self) -> bool:
        return "amh" in self.available_langs

    def model_status(self) -> dict:
        return {
            "tesseract_amh_available": self.amharic_available,
            "available_languages": list(self.available_langs),
            "amharic_model": "amh" if self.amharic_available else None,
        }

    def _get_confidence(self, pil_img: Image.Image, lang: str, config_str: str) -> float:
        """Calculate mean confidence for recognized words (legacy helper)."""
        try:
            data = pytesseract.image_to_data(
                pil_img,
                lang=lang,
                config=config_str,
                output_type=pytesseract.Output.DICT,
            )
            confidences = [
                int(c)
                for c, text in zip(data["conf"], data["text"], strict=False)
                if c not in (-1, "-1") and str(text).strip()
            ]
            if confidences:
                return float(np.mean(confidences)) / 100.0
            return 0.0
        except Exception:  # noqa: BLE001
            return -1.0

    def _build_config_file(
        self,
        psm: int,
        oem: int,
        whitelist: str | None,
        dpi: int | None = 300,
    ) -> tuple[str, str | None]:
        """
        Write Tesseract options to a temp config file to avoid quoting issues
        with special characters in a whitelist.
        """
        parts = [f"--psm {psm}", f"--oem {oem}"]
        if dpi is not None and dpi > 0:
            parts.append(f"--dpi {int(dpi)}")
        base_config = " ".join(parts)
        if not whitelist:
            return base_config, None

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".cfg", delete=False, encoding="utf-8"
        ) as tmp:
            tmp.write(f"tessedit_char_whitelist {whitelist}\n")
            path = tmp.name
        return f"{base_config} {path}", path

    @staticmethod
    def _reconstruct_text_and_regions(
        data: dict,
        scale_factor: float = 1.0,
    ) -> tuple[str, list[dict]]:
        """Rebuild reading-order text (with paragraph breaks) and line regions."""
        line_words: dict[tuple[int, int, int], list[dict]] = {}

        for i, raw_text in enumerate(data.get("text", [])):
            text = str(raw_text).strip()
            if not text:
                continue
            try:
                conf = float(data["conf"][i])
            except (TypeError, ValueError):
                conf = -1.0
            key = (
                int(data["block_num"][i]),
                int(data["par_num"][i]),
                int(data["line_num"][i]),
            )
            line_words.setdefault(key, []).append(
                {
                    "text": text,
                    "conf": conf,
                    "left": int(data["left"][i]),
                    "top": int(data["top"][i]),
                    "width": int(data["width"][i]),
                    "height": int(data["height"][i]),
                    "word_num": int(data["word_num"][i]),
                }
            )

        if not line_words:
            return "", []

        sorted_keys = sorted(line_words)
        raw_boxes: list[tuple[tuple[int, int, int], list[dict], int, int, int, int]] = []
        line_heights: list[int] = []
        for key in sorted_keys:
            words = sorted(line_words[key], key=lambda w: w["word_num"])
            left = min(w["left"] for w in words)
            top = min(w["top"] for w in words)
            right = max(w["left"] + w["width"] for w in words)
            bottom = max(w["top"] + w["height"] for w in words)
            raw_boxes.append((key, words, left, top, right, bottom))
            if bottom > top:
                line_heights.append(bottom - top)

        median_lh = float(np.median(line_heights)) if line_heights else 20.0
        inv_scale = 1.0 / scale_factor if scale_factor and scale_factor != 1.0 else 1.0

        lines_out: list[str] = []
        regions: list[dict] = []
        prev_block_par: tuple[int, int] | None = None
        prev_bottom: int | None = None

        for order, (key, words, left, top, right, bottom) in enumerate(raw_boxes):
            block_par = (key[0], key[1])
            if prev_block_par is not None:
                vertical_gap = (top - prev_bottom) if prev_bottom is not None else 0
                if block_par != prev_block_par or vertical_gap > max(8.0, median_lh * 0.85):
                    lines_out.append("")

            line_text = " ".join(w["text"] for w in words)
            lines_out.append(line_text)

            weighted_pairs = [
                (w["conf"], max(1, len(w["text"]))) for w in words if w["conf"] >= 0
            ]
            if weighted_pairs:
                total_w = sum(weight for _, weight in weighted_pairs)
                line_conf = round(
                    sum(c * weight for c, weight in weighted_pairs) / (100.0 * total_w),
                    4,
                )
            else:
                line_conf = None

            bx = round(left * inv_scale)
            by = round(top * inv_scale)
            bw = max(1, round((right - left) * inv_scale))
            bh = max(1, round((bottom - top) * inv_scale))
            regions.append(
                {
                    "order": order,
                    "text": line_text,
                    "bbox": [bx, by, bw, bh],
                    "block": key[0],
                    "paragraph": key[1],
                    "line": key[2],
                    "confidence": line_conf,
                }
            )
            prev_block_par = block_par
            prev_bottom = bottom

        return "\n".join(lines_out).strip(), regions

    def _run_tesseract(
        self,
        image: np.ndarray,
        whitelist: str | None,
        lang: str,
        psm: int,
        oem: int,
        dpi: int | None = 300,
        scale_factor: float = 1.0,
    ) -> OCRResult:
        pil_img = Image.fromarray(image)
        config_str, tmp_path = self._build_config_file(psm, oem, whitelist, dpi=dpi)
        try:
            data = pytesseract.image_to_data(
                pil_img,
                lang=lang,
                config=config_str,
                output_type=pytesseract.Output.DICT,
            )
            text, regions = self._reconstruct_text_and_regions(
                data, scale_factor=scale_factor
            )
            weighted_confs = [
                (float(c), max(1, len(str(t).strip())))
                for c, t in zip(data["conf"], data["text"], strict=False)
                if float(c) >= 0 and str(t).strip()
            ]
            if weighted_confs:
                total_weight = sum(w for _, w in weighted_confs)
                confidence = float(sum(c * w for c, w in weighted_confs) / (100.0 * total_weight))
            else:
                confidence = 0.0
            return OCRResult(
                text=text,
                confidence=confidence,
                engine_name=f"tesseract_{lang}_psm{psm}",
                metadata={
                    "psm": psm,
                    "oem": oem,
                    "lang": lang,
                    "dpi": dpi,
                    "scale_factor": scale_factor,
                    "has_whitelist": bool(whitelist),
                    "regions": regions,
                },
            )
        except Exception as e:  # noqa: BLE001
            return OCRResult(
                text=f"[Tesseract Error: {e}]",
                confidence=0.0,
                engine_name="tesseract_error",
                metadata={"error": str(e)},
            )
        finally:
            if tmp_path:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def _resolve_language(self, config) -> tuple[str, list[str]]:
        notes: list[str] = []
        requested = list(getattr(config, "languages", ["amh"]))
        usable = [lang for lang in requested if lang in self.available_langs]
        if "amh" in requested and "amh" not in self.available_langs:
            notes.append(
                "Amharic Tesseract model ('amh') is not installed; falling back "
                "to English. Amharic recognition will be poor."
            )
        if not usable:
            usable = ["eng"] if "eng" in self.available_langs else []
            if not usable and self.available_langs:
                usable = [self.available_langs[0]]
        return "+".join(usable) if usable else "eng", notes

    def _resolve_psm(self, config) -> int:
        mode = getattr(config, "layout_mode", "auto")
        if mode == "block":
            return 6
        if mode == "line":
            return 7
        return int(getattr(config, "tesseract_psm", 3))

    def ocr_with_whitelist(
        self,
        image: np.ndarray,
        whitelist: str | None = None,
        lang: str = "amh",
        psm: int = 6,
        oem: int = 1,
        dpi: int | None = 300,
    ) -> OCRResult:
        """Run OCR with an optional character whitelist and PSM."""
        return self._run_tesseract(image, whitelist, lang, psm, oem, dpi=dpi)

    def _extract_numeral_line_crops(self, binary_or_gray: np.ndarray, max_lines: int = 12) -> list[np.ndarray]:
        """Split a multi-line numeral image into horizontal line crops."""
        h, w = binary_or_gray.shape[:2]
        if h <= 140 or h <= w * 0.55:
            return [binary_or_gray]
        _, inv = cv2.threshold(
            binary_or_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        row_has_ink = np.count_nonzero(inv, axis=1) > max(2, int(w * 0.003))
        crops: list[np.ndarray] = []
        in_run = False
        y0 = 0
        for y, flag in enumerate(row_has_ink):
            if flag and not in_run:
                y0 = y
                in_run = True
            elif not flag and in_run:
                if y - y0 >= 6:
                    pad = 8
                    crops.append(binary_or_gray[max(0, y0 - pad) : min(h, y + pad), :])
                in_run = False
        if in_run and h - y0 >= 6:
            crops.append(binary_or_gray[max(0, y0 - 8) : h, :])
        return crops[:max_lines] or [binary_or_gray]

    def ocr_numerals_only(self, image: np.ndarray, use_sauvola: bool = False) -> OCRResult:
        """
        OCR focused on Ethiopic numerals from a cropped numeral region or line.

        Avoids applying single-character PSM 10 to multi-line pages and
        compares unwhitelisted ``amh`` alongside whitelisted passes so LSTM
        does not return empty output when a numeral shape is borderline.
        """
        whitelist = ALL_ETHIOPIC_NUMERALS
        processed = preprocess_for_numerals(image, use_sauvola=use_sauvola)
        lang = "amh" if self.amharic_available else "eng"
        h, w = processed.shape[:2]

        # Multi-line inputs are split into line crops instead of forced through PSM 7/10.
        if h > 160 and h > w * 0.6:
            line_crops = self._extract_numeral_line_crops(processed)
            if len(line_crops) > 1:
                line_texts: list[str] = []
                line_confs: list[float] = []
                for crop in line_crops:
                    res = self.ocr_numerals_only(crop, use_sauvola=False)
                    if res.text.strip():
                        line_texts.append(res.text.strip())
                        if res.confidence >= 0:
                            line_confs.append(res.confidence)
                return OCRResult(
                    text="\n".join(line_texts),
                    confidence=float(np.mean(line_confs)) if line_confs else 0.0,
                    engine_name=f"tesseract_{lang}_numeral_lines",
                    metadata={
                        "variant": "numeral_whitelist",
                        "scope": "numerals",
                        "preprocessing": "numeral_whitelist",
                        "description": "Line-cropped Ethiopic numeral candidate.",
                    },
                )

        # Only attempt single-character PSM 10 when aspect genuinely looks like 1 glyph.
        psms = (10, 7, 8) if (max(h, w) <= 180 and w <= h * 1.8) else (7, 8)

        results: list[OCRResult] = []
        for psm in psms:
            for wl in (whitelist, None):
                result = self.ocr_with_whitelist(
                    processed, whitelist=wl, lang=lang, psm=psm
                )
                result.metadata.update(
                    {
                        "variant": "numeral_whitelist" if wl else "numeral_unwhitelisted",
                        "scope": "numerals",
                        "preprocessing": "numeral_whitelist" if wl else "numeral_clean",
                        "description": "Ethiopic numeral-region recognition candidate.",
                    }
                )
                results.append(result)

        valid_results = [
            r for r in results if r.text.strip() and not r.text.startswith("[Tesseract Error")
        ]
        if valid_results:
            num_set = set(ALL_ETHIOPIC_NUMERALS)

            def _numeral_score(res: OCRResult) -> float:
                t = res.text.strip()
                num_chars = sum(1 for c in t if c in num_set)
                num_ratio = num_chars / max(len(t.replace(" ", "").replace("\n", "")), 1)
                return (num_ratio * 0.65) + (max(res.confidence, 0.0) * 0.35)

            return max(valid_results, key=_numeral_score)
        return (
            results[0]
            if results
            else OCRResult(text="", confidence=0.0, engine_name="tesseract_numerals")
        )

    def ocr_numeral_regions(
        self,
        image: np.ndarray,
        regions: list[dict],
        use_sauvola: bool = False,
        max_regions: int = 12,
    ) -> OCRResult | None:
        """Run numeral-focused OCR on cropped regions likely to hold numerals."""
        if not regions:
            return None
        h, w = image.shape[:2]
        selected: list[dict] = []
        for region in regions:
            txt = region.get("text", "")
            if _NUMERAL_REGION_RE.search(txt) or (
                re.search(r"\d", txt) and len(txt.strip()) <= 20
            ):
                selected.append(region)
            if len(selected) >= max_regions:
                break

        if not selected:
            return None

        texts: list[str] = []
        confs: list[float] = []
        for region in selected:
            bbox = region.get("bbox")
            if not bbox or len(bbox) != 4:
                continue
            x, y, rw, rh = [int(v) for v in bbox]
            pad = 8
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(w, x + rw + pad), min(h, y + rh + pad)
            if x1 <= x0 + 4 or y1 <= y0 + 4:
                continue
            crop = image[y0:y1, x0:x1]
            res = self.ocr_numerals_only(crop, use_sauvola=use_sauvola)
            if res.text.strip() and not res.text.startswith("[Tesseract Error"):
                texts.append(res.text.strip())
                if res.confidence >= 0:
                    confs.append(res.confidence)

        if not texts:
            return None
        return OCRResult(
            text="\n".join(texts),
            confidence=float(np.mean(confs)) if confs else 0.0,
            engine_name="tesseract_numeral_regions",
            metadata={
                "variant": "numeral_regions",
                "scope": "numerals",
                "preprocessing": "numeral_regions",
                "description": "Cropped-region Ethiopic numeral recognition.",
                "regions_checked": len(selected),
            },
        )

    def ocr_mixed_content(
        self, image: np.ndarray, lang: str = "amh+eng", psm: int = 6, use_sauvola: bool = False
    ) -> OCRResult:
        """
        Legacy mixed-content pass with a Fidel whitelist.

        Kept for API compatibility. The default page workflow does not use it
        because whitelisting can remove valid characters.
        """
        whitelist = AMHARIC_FIDEL + ALL_ETHIOPIC_NUMERALS + ALLOWED_EXTRA_CHARS
        processed = preprocess_for_text(image, use_sauvola=use_sauvola)
        if "amh" not in self.available_langs:
            lang = "eng"
        return self.ocr_with_whitelist(
            processed, whitelist=whitelist, lang=lang, psm=psm
        )

    @staticmethod
    def _needs_mixed_english_check(region: dict) -> bool:
        text = str(region.get("text", "")).strip()
        if len(text) < 2:
            return False
        conf = region.get("confidence")
        if _MIXED_NOISE_RE.search(text):
            return True
        if conf is not None and float(conf) < 0.72:
            non_space = [c for c in text if not c.isspace()]
            eth_words = [
                tok for tok in text.split()
                if len(tok) >= 2 and all("\u1200" <= c <= "\u137f" for c in tok)
            ]
            ascii_ratio = sum(1 for c in non_space if c.isascii()) / max(len(non_space), 1)
            if ascii_ratio > 0.30 or len(eth_words) < 2:
                return True
        return False

    @staticmethod
    def _is_valid_mixed_english_upgrade(
        amh_text: str,
        amh_conf: float | None,
        eng_text: str,
        eng_conf: float,
    ) -> bool:
        eng_stripped = eng_text.strip()
        if not eng_stripped or eng_stripped == amh_text.strip():
            return False

        # Allow repairing obvious digit-Ethiopic collisions (e.g. '19ፀ6' -> '1996').
        amh_digit_collision = bool(
            re.search(r"(?:\d[\u1200-\u135A]|[\u1200-\u135A]\d)", amh_text)
        )
        eng_digit_collision = bool(
            re.search(r"(?:\d[\u1200-\u135A]|[\u1200-\u135A]\d)", eng_stripped)
        )
        digit_repair = (
            amh_digit_collision
            and not eng_digit_collision
            and bool(re.search(r"\d{2,}", eng_stripped))
        )

        latin_tokens = re.findall(r"[A-Za-z]+", eng_stripped)
        long_latin = [t for t in latin_tokens if len(t) >= 3]
        short_caps = [t for t in latin_tokens if len(t) <= 2 and t.isupper()]

        if not digit_repair:
            if not _GENUINE_LATIN_WORD_RE.search(eng_stripped):
                return False
            if not long_latin and "©" not in eng_stripped:
                return False

        if len(short_caps) > len(long_latin) + 1:
            return False

        garbage_chars = set("|~^\\_`<>{}[]")
        amh_garbage = sum(1 for c in amh_text if c in garbage_chars)
        eng_garbage = sum(1 for c in eng_stripped if c in garbage_chars)
        if eng_garbage > amh_garbage:
            return False

        base_conf = float(amh_conf) if amh_conf is not None else 0.5
        if digit_repair and eng_conf >= base_conf:
            return True
        # When amh emitted multi-collision garbage (e.g. '568በከር1 ... (78በ15ር8በክ6ዙ'
        # or '(06 |በ5ሀበኋበር9') and amh+eng replaces it with clean English words,
        # prefer the clean English reading even if amh's hallucination had ~0.75 conf.
        multi_collision = len(
            re.findall(r"(?:\d[\u1200-\u135A]|[\u1200-\u135A]\d)", amh_text)
        ) >= 2 or (amh_digit_collision and "(" in amh_text and len(long_latin) >= 1)
        if multi_collision and not eng_digit_collision and long_latin and eng_conf >= max(0.58, base_conf - 0.08):
            return True
        if base_conf < 0.60 and eng_conf >= 0.75:
            return True
        return eng_conf >= base_conf + 0.08

    def refine_mixed_english_lines(
        self,
        image: np.ndarray,
        result: OCRResult,
        config,
        max_lines: int = 12,
    ) -> OCRResult | None:
        """
        Selectively re-OCR suspicious lines with ``amh+eng`` (PSM 7).

        Only lines that look like misread English/ISBN/copyright text are probed,
        and an ``amh+eng`` line replaces the primary ``amh`` line only when it
        shows real multi-letter Latin structure and meaningfully higher confidence.
        """
        if not getattr(config, "auto_mixed_english", True):
            return None
        if "eng" not in self.available_langs or not self.amharic_available:
            return None
        if (result.metadata or {}).get("lang") != "amh":
            return None

        regions = list((result.metadata or {}).get("regions") or [])
        if not regions:
            return None

        h, w = image.shape[:2]
        oem = int(getattr(config, "tesseract_oem", 1))
        updated_regions = [dict(r) for r in regions]
        replacements = 0
        probed = 0

        for idx, region in enumerate(updated_regions):
            if probed >= max_lines:
                break
            if not self._needs_mixed_english_check(region):
                continue
            bbox = region.get("bbox")
            if not bbox or len(bbox) != 4:
                continue
            x, y, rw, rh = [int(v) for v in bbox]
            if rw < 20 or rh < 8:
                continue
            probed += 1
            x0, y0 = max(0, x - 8), max(0, y - 6)
            x1, y1 = min(w, x + rw + 8), min(h, y + rh + 6)
            crop = image[y0:y1, x0:x1]
            # Pad with bright border so LSTM does not clip line edges.
            padded = cv2.copyMakeBorder(
                crop, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255
            )
            eng_res = self._run_tesseract(
                padded, whitelist=None, lang="amh+eng", psm=7, oem=oem, dpi=300
            )
            if eng_res.text.startswith("[Tesseract Error"):
                continue
            eng_line = " ".join(eng_res.text.splitlines()).strip()
            if self._is_valid_mixed_english_upgrade(
                region.get("text", ""),
                region.get("confidence"),
                eng_line,
                eng_res.confidence,
            ):
                region["text"] = eng_line
                region["confidence"] = round(float(eng_res.confidence), 4)
                region["lang_override"] = "amh+eng"
                replacements += 1

        if replacements == 0:
            return None

        # Rebuild full text preserving paragraph breaks from original lines.
        lines_out: list[str] = []
        heights = [
            r["bbox"][3]
            for r in updated_regions
            if r.get("bbox") and len(r["bbox"]) == 4 and r["bbox"][3] > 0
        ]
        median_lh = float(np.median(heights)) if heights else 20.0
        prev_bp: tuple[int, int] | None = None
        prev_bottom: int | None = None
        for r in updated_regions:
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

        confs = [
            (float(r["confidence"]), max(1, len(str(r["text"]))))
            for r in updated_regions
            if r.get("confidence") is not None
        ]
        new_conf = (
            float(sum(c * wt for c, wt in confs) / sum(wt for _, wt in confs))
            if confs
            else float(result.confidence)
        )
        new_meta = dict(result.metadata or {})
        base_variant = str(new_meta.get("variant", "variant"))
        new_meta.update(
            {
                "variant": f"{base_variant}+mixed_eng",
                "regions": updated_regions,
                "mixed_english_lines_refined": replacements,
                "mixed_english_lines_probed": probed,
            }
        )
        return OCRResult(
            text="\n".join(lines_out).strip(),
            confidence=new_conf,
            engine_name=f"{result.engine_name}+mixed_eng",
            metadata=new_meta,
        )

    def recognize_variants(
        self,
        variants: list[PreprocessedVariant],
        config,
        expected_text_rows: int | None = None,
        ink_ratio: float | None = None,
    ) -> list[OCRResult]:
        """Run unwhitelisted Tesseract passes across preprocessing variants."""
        lang, language_notes = self._resolve_language(config)
        psm = self._resolve_psm(config)
        oem = int(getattr(config, "tesseract_oem", 1))
        results: list[OCRResult] = []

        for variant in variants:
            effective_dpi = 300 if variant.scale_factor != 1.0 else max(
                150, min(400, int(getattr(config, "dpi", 300)))
            )
            result = self._run_tesseract(
                variant.image,
                whitelist=None,
                lang=lang,
                psm=psm,
                oem=oem,
                dpi=effective_dpi,
                scale_factor=variant.scale_factor,
            )
            result.metadata.update(
                {
                    "variant": variant.name,
                    "scope": "page",
                    "preprocessing": variant.name,
                    "description": variant.description,
                    "transformations": variant.transformations,
                    "language_notes": language_notes,
                    "amharic_model_available": self.amharic_available,
                }
            )
            results.append(result)

        # Layout fallback: when PSM 3 misses lines or produces sparse/low-confidence
        # text on a text-bearing page, also evaluate PSM 6 on the best variant.
        if (
            getattr(config, "layout_mode", "auto") == "auto"
            and getattr(config, "layout_fallback", True)
            and psm != 6
            and variants
        ):
            from ..fusion.combiner import score_ocr_result

            best_so_far = max(results, key=score_ocr_result)
            best_regions = (best_so_far.metadata or {}).get("regions", []) or []
            covered_height = sum(
                int(r["bbox"][3])
                for r in best_regions
                if r.get("bbox") and len(r["bbox"]) == 4
            )
            low_coverage = (
                expected_text_rows is not None
                and expected_text_rows > 30
                and covered_height < expected_text_rows * 0.45
            )
            too_sparse = len(best_so_far.text.strip()) < 60 and (ink_ratio or 0.0) > 0.008
            low_conf = best_so_far.confidence < 0.78
            # Also trigger PSM 6 if PSM 3 shattered lines into multiple short blocks
            # (common on curved/photographed book pages).
            shattered_blocks = False
            if len(best_regions) >= 6:
                widths = sorted(
                    int(r["bbox"][2])
                    for r in best_regions
                    if r.get("bbox") and len(r["bbox"]) == 4
                )
                blocks = {r.get("block") for r in best_regions}
                if widths and len(blocks) >= 3 and widths[len(widths) // 2] < max(w for w in widths) * 0.55:
                    shattered_blocks = True

            if too_sparse or low_conf or low_coverage or shattered_blocks:
                # Prefer the best cleaned variant for PSM 6 fallback.
                best_clean = None
                clean_pairs = [
                    (v, r)
                    for v, r in zip(variants, results, strict=False)
                    if v.name != "raw"
                ]
                if clean_pairs:
                    best_clean = max(clean_pairs, key=lambda pair: score_ocr_result(pair[1]))[0]
                else:
                    best_clean = variants[0]

                fb_dpi = 300 if best_clean.scale_factor != 1.0 else max(
                    150, min(400, int(getattr(config, "dpi", 300)))
                )
                fb_result = self._run_tesseract(
                    best_clean.image,
                    whitelist=None,
                    lang=lang,
                    psm=6,
                    oem=oem,
                    dpi=fb_dpi,
                    scale_factor=best_clean.scale_factor,
                )
                fb_result.metadata.update(
                    {
                        "variant": f"{best_clean.name}_psm6",
                        "scope": "page",
                        "preprocessing": best_clean.name,
                        "description": f"{best_clean.description} (PSM 6 layout fallback)",
                        "transformations": best_clean.transformations,
                        "language_notes": language_notes,
                        "amharic_model_available": self.amharic_available,
                    }
                )
                results.append(fb_result)

        return results

    def recognize_candidates(
        self,
        image: np.ndarray,
        config,
        include_numeral_pass: bool = False,
    ) -> list[OCRResult]:
        """Return all page candidates (and optionally a numeral-only candidate)."""
        variants = build_preprocessing_variants(image, config)
        results = self.recognize_variants(variants, config)
        if include_numeral_pass:
            numeral_result = self.ocr_numerals_only(
                image, use_sauvola=bool(getattr(config, "use_sauvola", False))
            )
            results.append(numeral_result)
        return results

    def ocr_with_fallback(self, image: np.ndarray, config=None) -> OCRResult:
        """Backwards-compatible wrapper that returns the best page candidate."""
        if config is None:
            from ..config import OCRConfig

            config = OCRConfig()
        from ..fusion.combiner import score_ocr_result

        candidates = self.recognize_candidates(image, config)
        valid = [r for r in candidates if r.text.strip()]
        if valid:
            return max(valid, key=score_ocr_result)
        return OCRResult(text="", confidence=0.0, engine_name="tesseract_fallback")

    def recognize(self, image: np.ndarray, config=None) -> OCRResult:
        """Primary engine interface. Returns the best page-text candidate."""
        return self.ocr_with_fallback(image, config=config)
