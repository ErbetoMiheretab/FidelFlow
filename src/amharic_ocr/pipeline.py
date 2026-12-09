"""
Main execution pipeline for Amharic OCR.

The default workflow is designed for unknown books: it keeps an untouched page
and raw OCR, estimates observable image properties, detects a facing-page
gutter conservatively, compares a few preprocessing variants, and records every
choice per page.
"""

from __future__ import annotations

import multiprocessing as mp
import os
from collections.abc import Callable
from typing import Any

import cv2
import numpy as np
import pytesseract

from .config import OCRConfig
from .constants import ALL_ETHIOPIC_NUMERALS
from .engines.tesseract import TesseractEngine
from .fusion.combiner import (
    OCRResultCombiner,
    fuse_variant_results,
    score_ocr_result,
    score_ocr_result_detailed,
)
from .io.output_writer import generate_review_report, save_json_output, save_text_output
from .io.pdf_reader import get_page_count, render_page_to_numpy
from .postprocessing.corrections import (
    extract_ethiopic_numerals,
    post_process_text_with_report,
)
from .preprocessing.image_prep import (
    deskew_with_info,
    detect_if_numeral_heavy,
    normalize_background,
)
from .preprocessing.page_analysis import (
    estimate_orientation,
    estimate_page_properties,
    estimate_skew,
)
from .preprocessing.page_split import detect_page_gutter
from .preprocessing.variants import build_preprocessing_variants


def _read_image_file(path: str) -> np.ndarray:
    """Read an image file, including non-ASCII paths on Windows/Linux."""
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image


def _write_image_file(path: str, image: np.ndarray) -> None:
    """Write an image to a path that may contain non-ASCII characters."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    extension = os.path.splitext(path)[1] or ".png"
    success, encoded = cv2.imencode(extension, image)
    if not success:
        raise ValueError(f"Could not encode image for {path}")
    encoded.tofile(path)


def _apply_quarter_turn(image: np.ndarray, rotate_ccw_deg: int) -> np.ndarray:
    """Rotate image by 90/180/270 degrees counter-clockwise."""
    deg = rotate_ccw_deg % 360
    if deg == 90:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if deg == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    if deg == 270:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    return image


def _orient_page_image(
    image: np.ndarray,
    config: OCRConfig,
    engine: TesseractEngine | None = None,
) -> tuple[np.ndarray, dict]:
    """Detect and correct 90/180/270-degree sideways scans before page splitting."""
    if not getattr(config, "auto_orient", True):
        return image, {"applied": False, "rotate_ccw_deg": 0, "requested": False}

    info = estimate_orientation(image)
    info["requested"] = True
    info["applied"] = False
    deg = int(info.get("rotate_ccw_deg", 0))

    if deg == 0 and info.get("vertical_text_likely") and engine is not None and config.use_tesseract:
        # Compare 90 vs 270 CCW on a compact normalized copy when OSD was uncertain.
        h, w = image.shape[:2]
        scale = min(1.0, 1100.0 / max(h, w, 1))
        small = (
            cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            if scale < 1.0
            else image
        )
        small_norm = normalize_background(small)
        lang = engine._resolve_language(config)[0]
        base_res = engine._run_tesseract(
            small_norm, whitelist=None, lang=lang, psm=6, oem=1, dpi=300
        )
        base_score = score_ocr_result(base_res)
        best_deg = 0
        best_score = base_score
        for cand_deg in (90, 270):
            rot = _apply_quarter_turn(small_norm, cand_deg)
            res = engine._run_tesseract(
                rot, whitelist=None, lang=lang, psm=6, oem=1, dpi=300
            )
            sc = score_ocr_result(res)
            if sc > best_score + 0.08:
                best_score = sc
                best_deg = cand_deg
        if best_deg:
            deg = best_deg
            info["rotate_ccw_deg"] = deg
            info["method"] = "psm6_rotation_probe"

    if deg in (90, 180, 270):
        image = _apply_quarter_turn(image, deg)
        info["applied"] = True
    return image, info


def _make_segments(
    image: np.ndarray,
    config: OCRConfig,
    orientation_info: dict | None = None,
) -> tuple[list[dict], dict]:
    """Return page segments and a diagnostic description of the split choice."""
    w = image.shape[1]
    gutter = detect_page_gutter(image)
    split_x: int | None = None
    mode = "none"
    warnings: list[str] = []

    if config.split_at is not None:
        fraction = min(max(float(config.split_at), 0.05), 0.95)
        split_x = round(w * fraction)
        mode = "manual_fraction"
    elif config.split_pages:
        detected = gutter.get("split_x")
        split_x = int(detected) if detected else w // 2
        mode = "forced"
        if not detected:
            warnings.append(
                "Forced split at the image centre because no gutter was found; "
                "this may cut through text."
            )
    elif config.auto_split and gutter.get("possible_facing_pages"):
        split_x = int(gutter["split_x"])
        mode = "auto"
        if float(gutter.get("confidence", 0.0)) < 0.55:
            warnings.append(
                "Automatic facing-page split had low confidence; inspect both halves."
            )

    if split_x is None:
        segments = [{"suffix": "", "image": image, "offset": [0, 0]}]
    else:
        split_x = max(1, min(split_x, w - 1))
        left_end = split_x
        right_start = split_x
        band = gutter.get("band")
        if (
            mode in ("auto", "forced")
            and gutter.get("method") == "binding_shadow"
            and isinstance(band, list)
            and len(band) == 2
        ):
            b0, b1 = int(band[0]), int(band[1])
            if 0 < b0 < b1 < w - 1 and (b1 - b0) <= max(10, int(w * 0.06)):
                left_end = b0
                right_start = b1 + 1

        segments = [
            {"suffix": "a", "image": image[:, :left_end], "offset": [0, 0]},
            {"suffix": "b", "image": image[:, right_start:], "offset": [right_start, 0]},
        ]

    segmentation = {
        "mode": mode,
        "split_x": split_x,
        "warnings": warnings + list(gutter.get("warnings", [])),
        "gutter": gutter,
        "orientation": orientation_info or {},
        "segments": [
            {
                "suffix": seg["suffix"],
                "offset": seg["offset"],
                "shape": list(seg["image"].shape),
            }
            for seg in segments
        ],
    }
    return segments, segmentation


def _offset_regions(regions: list[dict], dx: int, dy: int) -> list[dict]:
    """Convert segment-local region boxes to page-image coordinates."""
    shifted = []
    for region in regions:
        item = dict(region)
        bbox = list(item.get("bbox", []))
        if len(bbox) == 4:
            item["bbox"] = [int(bbox[0] + dx), int(bbox[1] + dy), bbox[2], bbox[3]]
        item["page_offset"] = [dx, dy]
        shifted.append(item)
    return shifted


def _candidate_summary(result) -> dict:
    details = score_ocr_result_detailed(result)
    metadata = result.metadata or {}
    return {
        "engine": result.engine_name,
        "variant": metadata.get("variant"),
        "scope": metadata.get("scope", "page"),
        "confidence": float(result.confidence),
        "score": details["score"],
        "score_components": details["components"],
        "character_count": len(result.text),
        "text": result.text,
        "description": metadata.get("description"),
        "transformations": metadata.get("transformations", []),
        "warning": metadata.get("warning"),
        "amharic_model_available": metadata.get("amharic_model_available"),
    }


def _process_segment(
    segment_image: np.ndarray,
    page_id: str,
    config: OCRConfig,
    segmentation: dict,
    segment_info: dict,
    tesseract_engine: TesseractEngine | None = None,
) -> dict:
    original_segment = segment_image
    skew_info = estimate_skew(original_segment, max_angle=config.max_deskew_angle)
    properties = estimate_page_properties(original_segment, skew_info=skew_info)
    numeral_heavy = detect_if_numeral_heavy(original_segment) if config.detect_numerals else False

    working_image, skew_info = deskew_with_info(
        original_segment,
        max_angle=config.max_deskew_angle,
        enabled=config.auto_deskew,
        skew_info=skew_info,
    )
    geometry_transformations: list[dict] = [
        {
            "name": "deskew",
            "requested": config.auto_deskew,
            "applied": bool(skew_info.get("applied")),
            "angle_deg": skew_info.get("angle_deg", 0.0),
            "reliable": bool(skew_info.get("reliable")),
            "notes": skew_info.get("notes", []),
        }
    ]

    variants = build_preprocessing_variants(
        original_segment,
        config,
        working_image=working_image,
        geometry_transformations=geometry_transformations,
    )

    candidates = []
    warnings: list[str] = []
    model_status: dict[str, Any] = {}
    numeral_candidates = []
    engine = tesseract_engine

    if config.use_tesseract:
        if engine is None:
            engine = TesseractEngine()
        model_status["tesseract"] = engine.model_status()
        language_notes = engine._resolve_language(config)[1]
        warnings.extend(language_notes)
        expected_rows = round(
            float(properties.get("text_row_ratio", 0.0)) * properties.get("height", 0)
        )
        candidates.extend(
            engine.recognize_variants(
                variants,
                config,
                expected_text_rows=expected_rows,
                ink_ratio=properties.get("ink_ratio"),
            )
        )

    if config.use_easyocr:
        try:
            from .engines.easyocr_engine import EasyOCREngine

            easy = EasyOCREngine()
            model_status["easyocr"] = easy.model_status()
            easy_result = easy.recognize(working_image, config)
            easy_result.metadata["variant"] = "easyocr"
            if not easy.amharic_supported:
                easy_result.metadata["scope"] = "supplementary"
                warnings.append(
                    "EasyOCR has no Amharic model. Its Latin-model output is kept "
                    "for diagnostics but is not used to outvote Amharic OCR."
                )
            candidates.append(easy_result)
        except Exception as e:  # noqa: BLE001
            warnings.append(f"EasyOCR could not run: {e}")

    if getattr(config, "line_level_fusion", True):
        fused = fuse_variant_results(candidates)
        if fused is not None:
            candidates.append(fused)

    selectable = [
        r
        for r in candidates
        if (r.metadata or {}).get("scope", "page") == "page"
    ]
    if not selectable:
        selectable = candidates

    selected = OCRResultCombiner.combine(selectable)

    # Selective mixed-English refinement only on suspicious lines when amh-primary.
    if (
        config.use_tesseract
        and engine is not None
        and getattr(config, "auto_mixed_english", True)
        and (selected.metadata or {}).get("lang") == "amh"
    ):
        selected_is_deskewed = any(
            tr.get("name") == "deskew" and tr.get("applied")
            for tr in ((selected.metadata or {}).get("transformations") or [])
        )
        ref_base = working_image if selected_is_deskewed else original_segment
        ref_norm = normalize_background(ref_base)
        refined = engine.refine_mixed_english_lines(ref_norm, selected, config)
        if refined is not None:
            candidates.append(refined)
            selected = refined

    selected_metadata = selected.metadata or {}

    if (
        config.use_tesseract
        and engine is not None
        and config.include_numeral_candidate
        and config.detect_numerals
    ):
        region_num = engine.ocr_numeral_regions(
            working_image,
            selected_metadata.get("regions", []) or [],
            use_sauvola=bool(config.use_sauvola),
        )
        if region_num is not None:
            numeral_candidates.append(region_num)
        elif numeral_heavy:
            numeral_candidates.append(
                engine.ocr_numerals_only(
                    working_image, use_sauvola=bool(config.use_sauvola)
                )
            )

    candidates.extend(numeral_candidates)
    raw_text = selected.text

    post = post_process_text_with_report(
        raw_text,
        is_numeral_heavy=numeral_heavy,
        apply_numeral_corrections=config.apply_numeral_corrections,
        convert_latin_digits=config.convert_latin_digits,
        deduplicate_numeral_runs=config.deduplicate_numeral_runs,
        normalize_ethiopic_punctuation=getattr(
            config, "normalize_ethiopic_punctuation", True
        ),
        clean_margin_artifacts_enabled=config.clean_margin_artifacts,
        strip_margin_noise_edges=config.strip_margin_noise_edges,
        regions=selected_metadata.get("regions"),
        image_shape=original_segment.shape,
    )
    final_text = post["text"]
    numerals_found = extract_ethiopic_numerals(final_text)
    numerals_raw = extract_ethiopic_numerals(raw_text)

    numeral_pass = None
    if numeral_candidates:
        best_numeral = OCRResultCombiner.combine(numeral_candidates)
        numeral_pass = {
            "text": best_numeral.text,
            "confidence": float(best_numeral.confidence),
            "numerals_found": extract_ethiopic_numerals(best_numeral.text),
            "candidates": [_candidate_summary(r) for r in numeral_candidates],
        }

    flagged = False
    reasons: list[str] = []

    if selected.confidence != -1.0 and selected.confidence < 0.6:
        flagged = True
        reasons.append(f"Low confidence ({selected.confidence:.2f})")
    if len(final_text.strip()) < config.min_char_threshold:
        flagged = True
        reasons.append(f"Low character count ({len(final_text.strip())} chars)")
    if (
        not final_text.strip()
        or "[ERROR" in final_text
        or "[Tesseract Error" in final_text
        or "[EasyOCR Error" in final_text
    ):
        flagged = True
        reasons.append("Empty output or engine error")
    if post["review_flags"]:
        flagged = True
        reasons.extend(post["review_flags"])

    # Destructive transformations are always visible, whether or not they
    # changed the image, because the user asked for them.
    for transformation in selected_metadata.get("transformations", []) or []:
        if transformation.get("requested"):
            warnings.append(
                f"{transformation.get('name')} was requested "
                f"(applied={transformation.get('applied')})."
                + (
                    " " + transformation["warning"]
                    if transformation.get("warning")
                    else ""
                )
            )

    regions = _offset_regions(
        selected_metadata.get("regions", []) or [],
        segment_info["offset"][0],
        segment_info["offset"][1],
    )

    return {
        "page": page_id,
        "text": final_text,
        "raw_text": raw_text,
        "confidence": float(selected.confidence),
        "engine_name": selected.engine_name,
        "numeral_heavy": bool(numeral_heavy),
        "numerals_found": numerals_found,
        "numerals_found_raw": numerals_raw,
        "numeral_pass": numeral_pass,
        "flagged": flagged,
        "review_reasons": reasons,
        "warnings": warnings,
        "image_properties": properties,
        "skew": skew_info,
        "segmentation": segmentation,
        "segment": {
            "suffix": segment_info["suffix"],
            "offset": segment_info["offset"],
            "shape": list(original_segment.shape),
        },
        "preprocessing": {
            "selected_variant": selected_metadata.get("variant"),
            "description": selected_metadata.get("description"),
            "transformations": selected_metadata.get("transformations", []),
            "variants_compared": [variant.summary() for variant in variants],
        },
        "candidates": [_candidate_summary(r) for r in candidates]
        if config.save_candidates
        else [],
        "corrections": post["changes"],
        "regions": regions,
        "model_status": model_status,
    }


def process_page_image(
    image: np.ndarray,
    page_id: str,
    config: OCRConfig | None = None,
    original_image_path: str | None = None,
) -> list[dict[str, Any]]:
    """Process an already-rendered page image (used by PDF and evaluation paths)."""
    if config is None:
        config = OCRConfig()

    if original_image_path:
        _write_image_file(original_image_path, image)

    tesseract_engine = TesseractEngine() if config.use_tesseract else None
    oriented_image, orientation_info = _orient_page_image(
        image, config, engine=tesseract_engine
    )
    segments, segmentation = _make_segments(
        oriented_image, config, orientation_info=orientation_info
    )
    results: list[dict[str, Any]] = []

    for segment in segments:
        segment_id = f"{page_id}{segment['suffix']}"
        try:
            results.append(
                _process_segment(
                    segment["image"],
                    segment_id,
                    config,
                    segmentation,
                    segment,
                    tesseract_engine=tesseract_engine,
                )
            )
        except Exception as e:  # noqa: BLE001
            results.append(
                {
                    "page": segment_id,
                    "text": f"[ERROR: Page processing failed: {e}]",
                    "raw_text": "",
                    "confidence": 0.0,
                    "engine_name": "pipeline",
                    "numeral_heavy": False,
                    "numerals_found": [],
                    "numerals_found_raw": [],
                    "numeral_pass": None,
                    "flagged": True,
                    "review_reasons": [f"Fatal processing error: {e}"],
                    "warnings": [],
                    "image_properties": {},
                    "skew": {},
                    "segmentation": segmentation,
                    "segment": {
                        "suffix": segment["suffix"],
                        "offset": segment["offset"],
                        "shape": list(segment["image"].shape),
                    },
                    "preprocessing": {},
                    "candidates": [],
                    "corrections": [],
                    "regions": [],
                    "model_status": {},
                }
            )
    return results


def process_image_file(
    image_path: str,
    config: OCRConfig | None = None,
    page_id: str = "1",
) -> list[dict[str, Any]]:
    """Convenience wrapper for evaluating a single image file."""
    image = _read_image_file(image_path)
    return process_page_image(image, page_id, config)


def process_single_page(args) -> list[dict[str, Any]]:
    """
    Worker function to process a single page of a PDF.

    Returns a list of page result dicts (two if the page is split).
    """
    if len(args) == 4:
        page_num, pdf_path, config, image_dir = args
    else:
        page_num, pdf_path, config = args
        image_dir = None

    try:
        image = render_page_to_numpy(pdf_path, page_num, dpi=config.dpi)
    except Exception as e:  # noqa: BLE001
        return [
            {
                "page": str(page_num),
                "text": f"[ERROR: Page rendering failed: {e}]",
                "raw_text": "",
                "confidence": 0.0,
                "engine_name": "pdf_reader",
                "numeral_heavy": False,
                "numerals_found": [],
                "numerals_found_raw": [],
                "numeral_pass": None,
                "flagged": True,
                "review_reasons": [f"PDF rendering error: {e}"],
                "warnings": [],
                "image_properties": {},
                "skew": {},
                "segmentation": {},
                "segment": {},
                "preprocessing": {},
                "candidates": [],
                "corrections": [],
                "regions": [],
                "model_status": {},
            }
        ]

    original_path = None
    if image_dir:
        original_path = os.path.join(image_dir, f"page_{page_num:04d}_original.png")

    return process_page_image(
        image,
        str(page_num),
        config,
        original_image_path=original_path,
    )


def run_pipeline(
    pdf_path: str,
    config: OCRConfig | None = None,
    status_callback: Callable[[int, int], None] | None = None,
) -> list[dict[str, Any]]:
    """Main entry point for running the extraction pipeline on a PDF file."""
    if config is None:
        config = OCRConfig()

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    os.makedirs(config.output_dir, exist_ok=True)

    try:
        langs = pytesseract.get_languages()
        print(f"Available Tesseract languages: {langs}")
        if "amh" not in langs:
            print("⚠️  Warning: 'amh' language pack not found!")
            print("   Install with: sudo apt-get install tesseract-ocr-amh")
    except Exception as e:  # noqa: BLE001
        print(f"Could not check Tesseract languages: {e}")

    if config.use_easyocr:
        from .engines.easyocr_engine import easyocr_supports_amharic

        if not easyocr_supports_amharic():
            print(
                "⚠️  EasyOCR has no Amharic model. It will run as a Latin/digit "
                "diagnostic only and will not be treated as an Amharic improvement."
            )

    num_pages = get_page_count(pdf_path)

    print(f"\nProcessing '{os.path.basename(pdf_path)}' ({num_pages} pages)...")
    print(f"Ethiopic numerals considered: {ALL_ETHIOPIC_NUMERALS}")
    print("-" * 50)

    base_name = os.path.splitext(os.path.basename(pdf_path))[0]
    image_dir = None
    if config.save_page_images:
        image_dir = os.path.join(config.output_dir, f"{base_name}_pages")
        os.makedirs(image_dir, exist_ok=True)

    tasks = [(i + 1, pdf_path, config, image_dir) for i in range(num_pages)]
    all_results = []

    # CPU-only throughput: parallelize across pages/processes and keep each
    # Tesseract invocation single-threaded to avoid core oversubscription.
    # EasyOCR on CPU is much heavier, so keep a lower cap there.
    max_workers = min(mp.cpu_count(), 4) if config.use_easyocr else mp.cpu_count()
    omp_prev = os.environ.get("OMP_THREAD_LIMIT")
    os.environ["OMP_THREAD_LIMIT"] = "1"

    try:
        if num_pages == 1 or max_workers <= 1:
            for idx, task in enumerate(tasks):
                page_results = process_single_page(task)
                all_results.extend(page_results)
                for r in page_results:
                    if num_pages == 1:
                        print(
                            f"  Page {r['page']}: Text length: {len(r['text'])} chars | "
                            f"Raw length: {len(r.get('raw_text', ''))} | "
                            f"Numerals found: {r['numerals_found']}"
                        )
                    else:
                        print(
                            f"  Page {r['page']}/{num_pages}: Text length: "
                            f"{len(r['text'])} chars | Raw length: "
                            f"{len(r.get('raw_text', ''))} | "
                            f"Numerals found: {r['numerals_found']}"
                        )
                if status_callback and num_pages != 1:
                    status_callback(idx + 1, num_pages)
        else:
            with mp.Pool(processes=max_workers) as pool:
                for idx, page_results in enumerate(pool.imap(process_single_page, tasks)):
                    all_results.extend(page_results)
                    for r in page_results:
                        print(
                            f"  Page {r['page']}/{num_pages}: Text length: "
                            f"{len(r['text'])} chars | Raw length: "
                            f"{len(r.get('raw_text', ''))} | "
                            f"Numerals found: {r['numerals_found']}"
                        )
                    if status_callback:
                        status_callback(idx + 1, num_pages)
    finally:
        if omp_prev is None:
            os.environ.pop("OMP_THREAD_LIMIT", None)
        else:
            os.environ["OMP_THREAD_LIMIT"] = omp_prev

    txt_out = os.path.join(config.output_dir, f"{base_name}_output.txt")
    raw_out = os.path.join(config.output_dir, f"{base_name}_raw.txt")
    json_out = os.path.join(config.output_dir, f"{base_name}_output.json")
    report_out = os.path.join(config.output_dir, f"{base_name}_review_report.txt")

    save_text_output(all_results, txt_out)
    save_text_output(
        [
            {
                "page": r["page"],
                "text": r.get("raw_text", r.get("text", "")),
                "numerals_found": r.get("numerals_found_raw", []),
            }
            for r in all_results
        ],
        raw_out,
        header="RAW OCR (before corrections)",
    )
    save_json_output(all_results, json_out)
    generate_review_report(all_results, report_out)

    if config.render_pdf or config.render_epub:
        import threading

        from books.renderer import BookRenderer, safe_slug
        from books.template import BookTemplate, derive_metadata_from_filename

        auto_title, auto_author = derive_metadata_from_filename(os.path.basename(pdf_path))
        template = BookTemplate(
            title=config.book_title or auto_title,
            author=config.book_author or auto_author,
        )
        os.makedirs(config.rendered_dir, exist_ok=True)
        slug = safe_slug(template.title)

        renderer = BookRenderer(template)
        render_jobs: list[tuple[str, str, Callable[[str], str]]] = []
        if config.render_pdf:
            pdf_rendered_out = os.path.join(config.rendered_dir, f"{slug}.pdf")
            render_jobs.append(
                (
                    "PDF",
                    pdf_rendered_out,
                    lambda path, r=renderer: r.render_pdf(all_results, path),
                )
            )
        if config.render_epub:
            epub_rendered_out = os.path.join(config.rendered_dir, f"{slug}.epub")
            render_jobs.append(
                (
                    "EPUB",
                    epub_rendered_out,
                    lambda path, r=renderer: r.render_epub(all_results, path),
                )
            )

        errors: list[Exception] = []
        threads: list[threading.Thread] = []

        def _run_render(label: str, path: str, fn: Callable[[str], str]) -> None:
            try:
                fn(path)
                icon = "📖" if label == "PDF" else "📗"
                print(f"{icon} Rendered Novel {label}: {path}")
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        for label, path, fn in render_jobs:
            t = threading.Thread(target=_run_render, args=(label, path, fn), daemon=True)
            threads.append(t)
            t.start()
        for t in threads:
            t.join()
        if errors:
            raise errors[0]

    total_numerals = sum(len(r["numerals_found"]) for r in all_results)
    flagged = sum(1 for r in all_results if r.get("flagged"))

    print("\n" + "=" * 50)
    print(f"✅ OCR complete: {txt_out}")
    print(f"🧾 Raw OCR: {raw_out}")
    print(f"📊 Total numerals detected: {total_numerals}")
    print(f"🚩 Pages flagged for review: {flagged}")
    print(f"📄 Structured JSON: {json_out}")
    print(f"📋 Review Report: {report_out}")
    if image_dir:
        print(f"🖼  Original page images: {image_dir}")
    print("=" * 50)

    return all_results
