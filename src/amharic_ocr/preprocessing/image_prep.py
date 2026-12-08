"""
Image preprocessing routines for Amharic text and Ethiopic numeral OCR.
"""

import cv2
import numpy as np

from .page_analysis import estimate_glyph_height, estimate_skew


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Helper to convert BGR/RGB to Grayscale."""
    if len(image.shape) == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image.copy()


def normalize_background(
    image: np.ndarray,
    glyph_height: float | None = None,
) -> np.ndarray:
    """
    Flat-field background illumination normalization.

    Compensates for uneven lighting, shadows across book spine, and yellowed paper
    using a smooth downscaled closing-plus-blur illumination surface so large
    headers are not hollowed out and salt noise is not dilated.
    """
    gray = to_grayscale(image)
    if gray.size == 0 or np.all((gray == 0) | (gray == 255)):
        return gray

    h, w = gray.shape[:2]
    scale = min(0.25, 600.0 / max(h, w, 1))
    sw = max(1, int(round(w * scale)))
    sh = max(1, int(round(h * scale)))
    small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)

    if glyph_height is not None and glyph_height > 0:
        target_k = int(round(glyph_height * scale * 2.2))
    else:
        target_k = min(sw, sh) // 20
    k = max(9, min(35, target_k | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg_small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    bg_small = cv2.GaussianBlur(bg_small, (k, k), 0)
    bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)

    norm_f = (gray.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0)) * 255.0
    norm = np.clip(norm_f, 0, 255).astype(np.uint8)

    # Rescale very faded foreground ink without stretching blank paper grain.
    p02, p90 = np.percentile(norm, [2, 90])
    if p02 > 60.0 and p90 - p02 >= 25.0:
        stretched = (norm.astype(np.float32) - p02) * (255.0 / (p90 - p02))
        norm = np.clip(stretched, 0, 255).astype(np.uint8)

    return norm


def apply_clahe(image: np.ndarray, clip_limit: float = 2.0, tile_grid_size: tuple[int, int] = (8, 8)) -> np.ndarray:
    """
    Contrast Limited Adaptive Histogram Equalization.
    Enhances faint Fidel characters on faded or aged paper.
    """
    gray = to_grayscale(image)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(gray)


def crop_to_text_content(image: np.ndarray, padding_ratio: float = 0.02) -> np.ndarray:
    """
    Content-aware text block detection and margin cropping.

    .. warning::
       Cropping can delete marginalia, footnotes, page numbers, or text that
       touches an edge. It is opt-in (``--crop``) and every crop is recorded
       in the per-page diagnostics. The untouched page is still retained.
    """
    gray = to_grayscale(image)
    h, w = gray.shape[:2]

    # Otsu thresholding inverted (text foreground is white)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Dynamic kernel size proportional to image dimensions
    k_w = max(int(w * 0.02), 15)
    k_h = max(int(h * 0.01), 10)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_w, k_h))
    dilated = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image

    min_x, min_y = w, h
    max_x, max_y = 0, 0
    min_area = (w * h) * 0.0005  # Filter out tiny speckles/dust

    found_content = False
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > min_area:
            x, y, cw, ch = cv2.boundingRect(cnt)
            # Skip outer boundary frames that span almost the entire image
            if cw > w * 0.98 and ch > h * 0.98:
                continue
            min_x = min(min_x, x)
            min_y = min(min_y, y)
            max_x = max(max_x, x + cw)
            max_y = max(max_y, y + ch)
            found_content = True

    if not found_content or min_x >= max_x or min_y >= max_y:
        return image

    pad_x = int(w * padding_ratio)
    pad_y = int(h * padding_ratio)

    x1 = max(0, min_x - pad_x)
    y1 = max(0, min_y - pad_y)
    x2 = min(w, max_x + pad_x)
    y2 = min(h, max_y + pad_y)

    return image[y1:y2, x1:x2]


def remove_binding_shadow(image: np.ndarray) -> np.ndarray:
    """
    Detect and crop the dark vertical band produced by book spine binding.

    Scans contiguously inward from the outer edges so interior dark boxes or
    illustrations are never mistaken for an outer spine shadow.
    """
    gray = to_grayscale(image)
    w = gray.shape[1]
    if w < 20:
        return image

    col_means = np.mean(gray, axis=0)
    dark_threshold = 80

    # --- Left binding shadow (contiguous from left edge) ---
    left_limit = int(w * 0.20)
    shadow_end_left = 0
    bright_run = 0
    saw_dark_left = False
    for i in range(left_limit):
        if col_means[i] < dark_threshold:
            shadow_end_left = i + 1
            bright_run = 0
            saw_dark_left = True
        else:
            bright_run += 1
            if saw_dark_left and bright_run >= 5:
                break
            if not saw_dark_left and i >= max(5, int(w * 0.02)):
                break

    # --- Right binding shadow (contiguous from right edge) ---
    right_start = int(w * 0.80)
    shadow_start_right = w
    bright_run = 0
    saw_dark_right = False
    for i in range(w - 1, right_start - 1, -1):
        if col_means[i] < dark_threshold:
            shadow_start_right = i
            bright_run = 0
            saw_dark_right = True
        else:
            bright_run += 1
            if saw_dark_right and bright_run >= 5:
                break
            if not saw_dark_right and (w - 1 - i) >= max(5, int(w * 0.02)):
                break

    pad = max(int(w * 0.005), 5)
    crop_left = min(shadow_end_left + pad, left_limit) if saw_dark_left else 0
    crop_right = max(shadow_start_right - pad, right_start) if saw_dark_right else w

    if crop_left < crop_right and (crop_left > 0 or crop_right < w):
        image = image[:, crop_left:crop_right]

    return image


def remove_scan_artifacts(image: np.ndarray) -> np.ndarray:
    """
    Remove an isolated scanner watermark strip from the bottom margin.

    Only trims when a clear blank gap separates the bottom strip from body text
    and the strip contains sparse ink rather than dense text.
    """
    gray = to_grayscale(image)
    h, w = gray.shape[:2]
    if h < 100:
        return image

    norm = normalize_background(gray)
    _, binary = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    row_ink = np.count_nonzero(binary, axis=1) / max(w, 1)

    bottom_start = int(h * 0.92)
    gap_rows = row_ink[max(0, bottom_start - int(h * 0.04)) : bottom_start]
    strip_ink = float(np.mean(row_ink[bottom_start:]))
    has_blank_separator = bool(gap_rows.size > 0 and np.all(gap_rows < 0.002))

    if has_blank_separator and 0.0005 < strip_ink < 0.04:
        image = image[:bottom_start, :]

    return image


def _paper_border_value(image: np.ndarray):
    """Estimate bright paper fill value so deskew never creates dark wedges."""
    if image.ndim == 3:
        pixels = image.reshape(-1, image.shape[2])
        vals = np.percentile(pixels, 90, axis=0)
        return tuple(float(v) for v in vals)
    return float(np.percentile(image, 90))


def deskew_with_info(
    image: np.ndarray,
    max_angle: float = 10.0,
    enabled: bool = True,
    skew_info: dict | None = None,
) -> tuple[np.ndarray, dict]:
    """
    Deskew an image and return both the result and the decision.

    Uses linear interpolation and paper-median constant borders to avoid cubic
    ringing halos and black border triangles.
    """
    info = dict(skew_info) if skew_info is not None else estimate_skew(image, max_angle=max_angle)
    info.setdefault("notes", [])
    info["enabled"] = enabled
    info["applied"] = False

    if not enabled:
        info["notes"].append("Deskew disabled by configuration.")
        return image, info
    if not info.get("reliable"):
        info["notes"].append("Deskew skipped because the estimate was not reliable.")
        return image, info

    angle = float(info["angle_deg"])
    if abs(angle) > max_angle:
        info["notes"].append(
            f"Estimated skew {angle:.2f}° exceeds safe limit {max_angle:.2f}°."
        )
        return image, info

    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    border_value = _paper_border_value(image)
    rotated = cv2.warpAffine(
        image,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )
    info["applied"] = True
    info["applied_angle_deg"] = angle
    return rotated, info


def deskew(image: np.ndarray, max_angle: float = 20.0) -> np.ndarray:
    """
    Fix image skew/rotation for better OCR alignment.

    Backwards-compatible wrapper around :func:`deskew_with_info`.
    """
    rotated, _ = deskew_with_info(image, max_angle=max_angle)
    return rotated


def _choose_sauvola_window(
    shape: tuple[int, int],
    glyph_height: float | None = None,
) -> int:
    h, w = shape[:2]
    if glyph_height is not None and glyph_height > 0:
        win = int(round(glyph_height * 1.25)) | 1
    else:
        win = max(25, (min(h, w) // 30) | 1)
    win = max(15, min(55, win))
    max_allowed = max(3, (min(h, w) - 1) | 1)
    return min(win, max_allowed)


def _remove_tiny_speckles(binary: np.ndarray, max_area: int = 3) -> np.ndarray:
    """Remove 1-3 px isolated noise specks without touching Ethiopic dots."""
    if max_area <= 0 or binary.size == 0:
        return binary
    fg_mask = (binary == 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_mask)
    if num_labels <= 1:
        return binary
    cleaned = binary.copy()
    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        cw = int(stats[i, cv2.CC_STAT_WIDTH])
        ch = int(stats[i, cv2.CC_STAT_HEIGHT])
        if area <= max_area and cw <= 2 and ch <= 2:
            cleaned[labels == i] = 255
    return cleaned


def sauvola_threshold(
    image: np.ndarray,
    window_size: int | None = None,
    k: float = 0.30,
    R: float = 128.0,
    glyph_height: float | None = None,
) -> np.ndarray:
    """
    Apply Sauvola local thresholding to a grayscale image.

    T = m * (1 + k * (s / R - 1))
    When ``window_size`` is omitted, chooses an odd window scaled to the
    estimated glyph height (~1.25x character height, or 25-55 px) and uses
    ``k=0.30`` so paper grain is not binarized as black speckles.
    """
    gray = to_grayscale(image)
    if window_size is None:
        win = _choose_sauvola_window(gray.shape[:2], glyph_height=glyph_height)
    else:
        win = max(3, int(window_size) | 1)

    gray_f = gray.astype(np.float32)
    mean = cv2.boxFilter(gray_f, cv2.CV_32F, (win, win))
    sq_mean = cv2.boxFilter(np.square(gray_f), cv2.CV_32F, (win, win))

    var = np.maximum(sq_mean - np.square(mean), 0.0)
    std = np.sqrt(var)

    threshold = mean * (1.0 + k * (std / R - 1.0))
    binary = np.zeros_like(gray)
    binary[gray > threshold] = 255
    return binary


def preprocess_for_numerals(image: np.ndarray, use_sauvola: bool = False) -> np.ndarray:
    """
    Specialized preprocessing for cropped Ethiopic numeral regions.

    Upscales small crops, flattens illumination when large enough, and avoids
    inverted morphological erosion that previously broke thin horizontal bars.
    """
    gray = to_grayscale(image)
    height, width = gray.shape[:2]
    min_dim = min(height, width)
    if min_dim < 60:
        scale = 120.0 / max(min_dim, 1)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    if min(gray.shape[:2]) >= 40:
        gray = normalize_background(gray)

    if use_sauvola:
        binary = sauvola_threshold(gray, k=0.30)
    else:
        # Gentle Otsu on normalized crop; fall back to adaptive if illumination varies.
        _, otsu_bin = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        ink_ratio = float(np.mean(otsu_bin == 0))
        if 0.005 < ink_ratio < 0.45:
            binary = otsu_bin
        else:
            binary = cv2.adaptiveThreshold(
                gray,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                25,
                10,
            )

    return binary


def preprocess_for_text(
    image: np.ndarray,
    use_sauvola: bool = False,
    enhance_contrast: bool = False,
    glyph_height: float | None = None,
) -> np.ndarray:
    """
    Standard preprocessing for Amharic text:
    - Grayscale conversion and small-image upscaling
    - Smooth illumination normalization
    - Resolution-scaled Sauvola or Otsu binarization without median blur or
      background-amplifying CLAHE
    - Tiny-speckle dust cleanup (<= 3 px)
    """
    gray = to_grayscale(image)

    if min(gray.shape) < 50:
        scale = 100.0 / max(min(gray.shape), 1)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    if glyph_height is None:
        glyph_height = estimate_glyph_height(gray)

    normalized = normalize_background(gray, glyph_height=glyph_height)

    if enhance_contrast:
        normalized = apply_clahe(normalized, clip_limit=1.5)

    if use_sauvola:
        binary = sauvola_threshold(normalized, k=0.30, glyph_height=glyph_height)
    else:
        _, binary = cv2.threshold(normalized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    if glyph_height is None or glyph_height >= 20.0:
        binary = _remove_tiny_speckles(binary, max_area=3)

    return binary


def detect_if_numeral_heavy(image: np.ndarray) -> bool:
    """
    Heuristic to detect if an image contains sparse numerals or tabular numbers.

    Uses background-normalized Otsu and glyph-height-relative bounds instead of
    fixed page-fraction thresholds that trigger on blank/title pages or fail on
    dense TOC/errata tables.
    """
    gray = to_grayscale(image)
    h, w = gray.shape[:2]
    if h < 20 or w < 20:
        return False

    norm = normalize_background(gray)
    _, binary = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    num_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(binary)

    if num_labels <= 5:
        return False

    total_components = num_labels - 1
    ink_ratio = float(np.count_nonzero(binary) / max(h * w, 1))
    if ink_ratio <= 0.0005 or ink_ratio >= 0.08:
        return False

    # Estimate typical glyph height and check for compact isolated digits/numerals
    heights = [
        int(stats[i, cv2.CC_STAT_HEIGHT])
        for i in range(1, num_labels)
        if stats[i, cv2.CC_STAT_AREA] >= 10
    ]
    if len(heights) < 5:
        return False
    med_h = max(float(np.median(heights)), 8.0)

    compact_components = sum(
        1
        for i in range(1, num_labels)
        if stats[i, cv2.CC_STAT_AREA] >= 8
        and stats[i, cv2.CC_STAT_WIDTH] <= med_h * 1.1
        and stats[i, cv2.CC_STAT_HEIGHT] <= med_h * 1.6
    )
    compact_ratio = compact_components / total_components

    return compact_ratio > 0.72 and ink_ratio < 0.06 and total_components >= 8
