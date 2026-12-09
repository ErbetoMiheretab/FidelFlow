"""
Estimates of observable page properties used for diagnostics and safe defaults.

Nothing in this module is a book/font classifier. It only reports properties
that can be measured from the image itself (skew, contrast, ink density) plus
a conservative facing-page hint from :mod:`page_split`.
"""

from __future__ import annotations

import cv2
import numpy as np


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image


def _fast_illumination_normalize(gray: np.ndarray) -> np.ndarray:
    """Fast illumination flattening for skew/layout analysis."""
    if np.all((gray == 0) | (gray == 255)):
        return gray
    h, w = gray.shape[:2]
    scale = min(0.25, 400.0 / max(h, w, 1))
    sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
    small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
    k = max(9, min(25, (min(sw, sh) // 20) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    bg = cv2.GaussianBlur(bg, (k, k), 0)
    bg_full = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
    norm = (gray.astype(np.float32) / np.maximum(bg_full.astype(np.float32), 1.0)) * 255.0
    return np.clip(norm, 0, 255).astype(np.uint8)


def _strip_border_components(binary_inv: np.ndarray) -> np.ndarray:
    """Mask out scanner border bars/frames that span most of an edge."""
    h, w = binary_inv.shape[:2]
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_inv)
    if num_labels <= 1:
        return binary_inv
    cleaned = binary_inv.copy()
    for i in range(1, num_labels):
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        cw = int(stats[i, cv2.CC_STAT_WIDTH])
        ch = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        # Full-page borders, edge shadows, or very long thin frame rules
        touches_edge = x <= 2 or y <= 2 or (x + cw) >= w - 2 or (y + ch) >= h - 2
        if (cw > w * 0.85 and ch > h * 0.85) or (
            touches_edge and (ch > h * 0.65 or cw > w * 0.85) and max(cw, ch) / max(min(cw, ch), 1) > 8
        ) or (area > w * h * 0.15):
            cleaned[labels == i] = 0
    return cleaned


def estimate_glyph_height(image: np.ndarray) -> float | None:
    """
    Estimate median foreground character height in pixels.

    Used to scale preprocessing kernels and decide whether low-DPI pages need
    upscaling before Tesseract LSTM recognition. Returns ``None`` when fewer
    than 10 character-like components are found.
    """
    gray = _to_gray(image)
    h, w = gray.shape[:2]
    if h < 20 or w < 20:
        return None
    norm = _fast_illumination_normalize(gray)
    _, binary = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    num_labels, _labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    if num_labels <= 10:
        return None

    max_ch = max(48, int(h * 0.08))
    max_cw = max(48, int(w * 0.08))
    heights: list[int] = []
    for i in range(1, num_labels):
        cw = int(stats[i, cv2.CC_STAT_WIDTH])
        ch = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if (
            6 <= ch <= max_ch
            and 3 <= cw <= max_cw
            and area >= 12
            and max(cw, ch) / max(min(cw, ch), 1) <= 5.0
        ):
            heights.append(ch)

    if len(heights) < 10:
        return None
    return float(round(float(np.median(heights)), 2))


def estimate_orientation(image: np.ndarray) -> dict:
    """
    Detect whether text lines appear rotated by 90/270 degrees.

    Compares horizontal vs vertical projection profile variance on normalized
    foreground ink. Upright text produces strong periodic row peaks (`h_var >> v_var`).
    """
    gray = _to_gray(image)
    h, w = gray.shape[:2]
    info: dict = {
        "rotate_ccw_deg": 0,
        "vertical_text_likely": False,
        "h_var": 0.0,
        "v_var": 0.0,
        "method": "projection_ratio",
    }
    if h < 40 or w < 40:
        return info

    scale = min(1.0, 900.0 / max(h, w))
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    norm = _fast_illumination_normalize(small)
    _, binary = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    binary = _strip_border_components(binary)

    if np.count_nonzero(binary) < 80:
        return info

    sh_b, sw_b = binary.shape[:2]
    my, mx = max(2, int(sh_b * 0.05)), max(2, int(sw_b * 0.05))
    inner = binary[my : sh_b - my, mx : sw_b - mx] if sh_b > 20 and sw_b > 20 else binary
    if np.count_nonzero(inner) < 80:
        inner = binary

    row_prof = np.mean(inner > 0, axis=1)
    col_prof = np.mean(inner > 0, axis=0)
    h_var = float(np.var(row_prof))
    v_var = float(np.var(col_prof))
    info["h_var"] = round(h_var, 6)
    info["v_var"] = round(v_var, 6)

    if h_var > 1e-6 and v_var > h_var * 2.2:
        info["vertical_text_likely"] = True
        # Try Tesseract OSD if installed; note Tesseract OSD 'Rotate: D' is
        # counter-clockwise degrees (90 = ROTATE_90_COUNTERCLOCKWISE).
        try:
            import re

            import pytesseract

            osd = pytesseract.image_to_osd(small)
            rot_match = re.search(r"Rotate:\s*(\d+)", osd)
            conf_match = re.search(r"Orientation confidence:\s*([0-9.]+)", osd)
            osd_conf = float(conf_match.group(1)) if conf_match else 0.0
            info["osd_confidence"] = round(osd_conf, 3)
            if rot_match and osd_conf >= 2.0:
                deg = int(rot_match.group(1)) % 360
                if deg in (90, 180, 270):
                    info["rotate_ccw_deg"] = deg
                    info["method"] = "tesseract_osd"
        except Exception as exc:  # noqa: BLE001
            info["osd_error"] = str(exc)

    return info


def estimate_skew(image: np.ndarray, max_angle: float = 20.0) -> dict:
    """
    Estimate text skew using smeared text-line geometry and projection variance.

    Returns an angle in degrees where positive values mean the page should be
    rotated counter-clockwise by ``cv2.getRotationMatrix2D``. ``reliable`` is
    false for near-zero angles, very sparse pages, or implausibly large angles.
    """
    gray = _to_gray(image)
    h, w = gray.shape[:2]
    info: dict = {
        "angle_deg": 0.0,
        "reliable": False,
        "method": "projection_profile",
        "notes": [],
    }
    if h < 20 or w < 20:
        info["notes"].append("Image too small for skew estimation.")
        return info

    # Downscale large pages and normalize uneven lighting before thresholding.
    scale = min(1.0, 1200.0 / max(h, w))
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    norm = _fast_illumination_normalize(small)
    _, binary = cv2.threshold(
        norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    binary = _strip_border_components(binary)

    fg_pixels = int(np.count_nonzero(binary))
    if fg_pixels < 50:
        info["notes"].append("Too few foreground pixels for skew estimation.")
        return info

    # 1) Measure candidate line-blob angles by horizontally smearing Ethiopic
    # glyphs into word/line bars (disconnected Fidel letters defeat plain Canny+Hough).
    sh, sw = binary.shape[:2]
    smear_w = max(13, min(41, sw // 35))
    smear_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (smear_w, 3))
    smeared = cv2.dilate(binary, smear_kernel)
    contours, _ = cv2.findContours(smeared, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    line_angles: list[float] = []
    min_line_len = max(24, sw * 0.04)
    for cnt in contours:
        rect = cv2.minAreaRect(cnt)
        (_, _), (rw, rh), raw_angle = rect
        long_side = max(rw, rh)
        short_side = max(min(rw, rh), 1.0)
        if long_side < min_line_len or long_side / short_side < 3.0:
            continue
        # Convert OpenCV minAreaRect angle to deskew rotation angle around horizontal.
        if rw < rh:
            deskew_a = raw_angle - 90.0 if raw_angle > 0 else raw_angle + 90.0
        else:
            deskew_a = raw_angle
        if deskew_a > 45.0:
            deskew_a -= 90.0
        elif deskew_a < -45.0:
            deskew_a += 90.0
        if abs(deskew_a) <= max_angle:
            line_angles.append(float(deskew_a))

    # 2) Projection-profile variance maximization on a compact binary copy.
    # Text lines produce maximum row-sum variance when baselines are horizontal.
    proj_scale = min(1.0, 640.0 / max(sh, sw))
    proj_bin = (
        cv2.resize(binary, None, fx=proj_scale, fy=proj_scale, interpolation=cv2.INTER_NEAREST)
        if proj_scale < 1.0
        else binary
    )
    ph, pw = proj_bin.shape[:2]
    center = (pw / 2.0, ph / 2.0)
    proj_fg = (proj_bin > 0).astype(np.uint8)

    def _proj_var(ang: float) -> float:
        if abs(ang) < 1e-6:
            return float(np.var(np.sum(proj_fg, axis=1)))
        mat = cv2.getRotationMatrix2D(center, ang, 1.0)
        rot = cv2.warpAffine(proj_fg, mat, (pw, ph), flags=cv2.INTER_NEAREST)
        return float(np.var(np.sum(rot, axis=1)))

    zero_var = _proj_var(0.0)
    coarse_limit = min(float(max_angle), 15.0)
    coarse_angles = list(np.arange(-coarse_limit, coarse_limit + 0.01, 0.5))
    if line_angles:
        median_blob_angle = float(np.median(line_angles))
        coarse_angles.append(median_blob_angle)
    else:
        median_blob_angle = None

    best_coarse = 0.0
    best_var = zero_var
    for ang in coarse_angles:
        val = _proj_var(float(ang))
        if val > best_var:
            best_var = val
            best_coarse = float(ang)

    # Fine refinement around the best coarse angle at 0.1 degree resolution.
    best_angle = best_coarse
    for ang in np.arange(
        max(-max_angle, best_coarse - 0.6),
        min(max_angle, best_coarse + 0.6) + 0.001,
        0.1,
    ):
        val = _proj_var(float(ang))
        if val > best_var:
            best_var = val
            best_angle = float(ang)

    info["angle_deg"] = float(round(best_angle, 3))
    info["line_count"] = len(line_angles)
    if median_blob_angle is not None:
        info["line_blob_median_deg"] = float(round(median_blob_angle, 3))

    if abs(best_angle) < 0.15:
        info["notes"].append("Skew is negligible.")
        return info
    if abs(best_angle) > max_angle:
        info["notes"].append(
            f"Estimated skew {best_angle:.2f}° exceeds safe limit {max_angle:.2f}°."
        )
        return info

    # Confirm the projection peak is meaningfully sharper than unrotated text.
    blob_agrees = (
        median_blob_angle is not None
        and len(line_angles) >= 3
        and abs(best_angle - median_blob_angle) <= 1.2
    )
    min_gain = 1.005 if blob_agrees else 1.015
    if zero_var <= 0.0 or best_var < zero_var * min_gain:
        info["notes"].append("Skew signal was weak compared to unrotated baseline.")
        return info

    info["reliable"] = True
    return info


def estimate_page_properties(
    image: np.ndarray,
    gutter_info: dict | None = None,
    skew_info: dict | None = None,
) -> dict:
    """Return observable image statistics for per-page diagnostics."""
    gray = _to_gray(image)
    h, w = gray.shape[:2]
    norm = _fast_illumination_normalize(gray)
    _, binary = cv2.threshold(
        norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    ink_ratio = float(np.count_nonzero(binary) / max(h * w, 1))

    # Use robust percentiles so a single black scanner edge does not dominate
    # the contrast estimate.
    p05, p95 = np.percentile(gray, [5, 95])
    contrast = float(p95 - p05)
    mean_brightness = float(np.mean(gray))

    # Simple row-profile text density: fraction of rows with meaningful ink.
    row_ink = np.count_nonzero(binary, axis=1) / max(w, 1)
    text_rows = int(np.count_nonzero(row_ink > 0.01))

    skew = skew_info if skew_info is not None else estimate_skew(image)
    glyph_height = estimate_glyph_height(gray)
    props = {
        "width": int(w),
        "height": int(h),
        "aspect_ratio": round(w / max(h, 1), 4),
        "mean_brightness": round(mean_brightness, 2),
        "contrast_p95_minus_p05": round(contrast, 2),
        "ink_ratio": round(ink_ratio, 5),
        "text_row_ratio": round(text_rows / max(h, 1), 4),
        "estimated_glyph_height_px": glyph_height,
        "skew": skew,
        "possible_facing_pages": bool(
            gutter_info.get("possible_facing_pages", False)
        )
        if gutter_info
        else None,
    }
    if gutter_info:
        props["gutter"] = {
            "split_x": gutter_info.get("split_x"),
            "confidence": gutter_info.get("confidence"),
            "warnings": gutter_info.get("warnings", []),
        }
    return props
