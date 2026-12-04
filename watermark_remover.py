"""
Gemini watermark remover — Python implementation.

Removes the visible Gemini diamond-sparkle logo watermark from images
using reverse alpha-blend, and strips C2PA/AI provenance metadata.

Algorithm based on: github.com/froggeric/gemini-watermark-and-synthid-remover
  watermarked = alpha * logo + (1 - alpha) * original
  original = (watermarked - alpha * logo) / (1 - alpha)
"""

import io
import struct
import zlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


# --- Gemini watermark template generation ---
# The Gemini watermark is a semi-transparent diamond/sparkle shape
# placed in the bottom-right corner. We generate a synthetic template
# matching its known geometry since the exact mask is in the C++ repo's assets.

def _create_gemini_diamond_template(size: int = 48) -> np.ndarray:
    """Create a synthetic Gemini diamond-sparkle alpha mask."""
    center = size // 2
    ys, xs = np.mgrid[0:size, 0:size]
    dx = np.abs(xs - center) / center
    dy = np.abs(ys - center) / center
    dist = dx + dy
    safe = np.clip(1.0 - dist, 0.0, 1.0)
    mask = np.where(dist < 1.0, safe ** 1.5, 0.0).astype(np.float32)
    mask = cv2.GaussianBlur(mask, (3, 3), 0.8)
    mask = mask / mask.max() * 0.55
    return mask


def _create_sparkle_template(size: int = 48) -> np.ndarray:
    """Create a 4-pointed sparkle (Gemini logo shape) alpha mask."""
    center = size / 2.0
    ys, xs = np.mgrid[0:size, 0:size]
    dx = (xs - center) / center
    dy = (ys - center) / center
    r = np.sqrt(dx * dx + dy * dy)
    theta = np.arctan2(dy, dx)
    cos4 = np.cos(2 * theta) ** 2
    shape_r = 0.3 + 0.7 * cos4
    ratio = np.clip(1.0 - r / (shape_r + 1e-8), 0.0, 1.0)
    falloff = np.where(r < 0.01, 1.0, np.where(r < shape_r, ratio ** 1.2, 0.0))
    mask = falloff.astype(np.float32)
    mask = cv2.GaussianBlur(mask, (3, 3), 0.7)
    mask = mask / (mask.max() + 1e-8) * 0.5
    return mask


TEMPLATE_SIZES = [36, 48, 96]
_templates = {}


def _get_templates():
    global _templates
    if not _templates:
        for sz in TEMPLATE_SIZES:
            diamond = _create_gemini_diamond_template(sz)
            sparkle = _create_sparkle_template(sz)
            _templates[sz] = [diamond, sparkle]
    return _templates


# --- Detection via NCC (Normalized Cross-Correlation) ---

def _ncc_match(image_gray: np.ndarray, template: np.ndarray) -> tuple[float, tuple[int, int]]:
    """Run template matching and return best score + location."""
    if template.shape[0] > image_gray.shape[0] or template.shape[1] > image_gray.shape[1]:
        return -1.0, (0, 0)
    result = cv2.matchTemplate(image_gray, template, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(result)
    return max_val, max_loc


def _gradient_match(image_gray: np.ndarray, template: np.ndarray) -> tuple[float, tuple[int, int]]:
    """Match on Sobel gradient magnitudes."""
    img_gx = cv2.Sobel(image_gray, cv2.CV_32F, 1, 0, ksize=3)
    img_gy = cv2.Sobel(image_gray, cv2.CV_32F, 0, 1, ksize=3)
    img_grad = cv2.magnitude(img_gx, img_gy)

    t_float = template.astype(np.float32)
    t_gx = cv2.Sobel(t_float, cv2.CV_32F, 1, 0, ksize=3)
    t_gy = cv2.Sobel(t_float, cv2.CV_32F, 0, 1, ksize=3)
    t_grad = cv2.magnitude(t_gx, t_gy)

    return _ncc_match(img_grad, t_grad)


def detect_watermark(image: np.ndarray) -> dict | None:
    """
    Detect Gemini watermark position in an image.
    Returns dict with 'x', 'y', 'size', 'score', 'template_idx' or None.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape

    # Search the bottom-right quadrant (watermark is always there)
    search_region = gray[h // 2:, w // 2:]
    offset_y, offset_x = h // 2, w // 2

    best = None
    templates = _get_templates()

    for sz, tmpls in templates.items():
        for tidx, tmpl in enumerate(tmpls):
            tmpl_gray = (tmpl * 255).astype(np.float32)

            # Spatial NCC
            s_score, s_loc = _ncc_match(search_region, tmpl_gray)
            # Gradient NCC
            g_score, g_loc = _gradient_match(search_region, tmpl_gray)

            # Fused score (spatial 0.5, gradient 0.3, use spatial loc)
            fused = s_score * 0.6 + g_score * 0.4
            loc = s_loc if s_score >= g_score else g_loc

            if fused > 0.15 and (best is None or fused > best["score"]):
                best = {
                    "x": loc[0] + offset_x,
                    "y": loc[1] + offset_y,
                    "size": sz,
                    "score": fused,
                    "template_idx": tidx,
                }

    if best and best["score"] >= 0.15:
        return best
    return None


# --- Alpha-blend reversal ---

def remove_watermark(image: np.ndarray, detection: dict) -> np.ndarray:
    """
    Remove watermark by reversing the alpha blend.
    original = (watermarked - alpha * logo_color) / (1 - alpha)
    """
    result = image.copy().astype(np.float32)
    x, y = detection["x"], detection["y"]
    sz = detection["size"]
    tidx = detection["template_idx"]
    alpha_mask = _get_templates()[sz][tidx]

    h, w = result.shape[:2]
    y1, y2 = max(y, 0), min(y + sz, h)
    x1, x2 = max(x, 0), min(x + sz, w)
    my1, my2 = y1 - y, y2 - y
    mx1, mx2 = x1 - x, x2 - x

    roi = result[y1:y2, x1:x2]
    a = alpha_mask[my1:my2, mx1:mx2, np.newaxis]  # (h, w, 1) for broadcasting
    restored = (roi - a * 255.0) / (1.0 - a + 1e-7)
    # Only apply where alpha is significant
    mask = a > 0.01
    result[y1:y2, x1:x2] = np.where(mask, np.clip(restored, 0, 255), roi)

    return result.astype(np.uint8)


# --- Brute-force watermark removal (fallback) ---

def remove_watermark_bruteforce(image: np.ndarray) -> np.ndarray:
    """
    Fallback: scan bottom-right corner for bright semi-transparent regions
    and inpaint them. Works even without template matching.
    """
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Focus on bottom-right 15% of the image
    roi_y = int(h * 0.82)
    roi_x = int(w * 0.82)
    roi = gray[roi_y:, roi_x:]

    # Detect bright spots that could be watermark
    _, bright_mask = cv2.threshold(roi, 200, 255, cv2.THRESH_BINARY)

    # Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    bright_mask = cv2.morphologyEx(bright_mask, cv2.MORPH_CLOSE, kernel)
    bright_mask = cv2.dilate(bright_mask, kernel, iterations=2)

    # Only proceed if there's a reasonable amount of bright area
    bright_ratio = np.sum(bright_mask > 0) / bright_mask.size
    if bright_ratio < 0.001 or bright_ratio > 0.3:
        return image

    # Create full-size mask
    full_mask = np.zeros((h, w), dtype=np.uint8)
    full_mask[roi_y:, roi_x:] = bright_mask

    # Inpaint
    result = cv2.inpaint(image, full_mask, 3, cv2.INPAINT_TELEA)
    return result


# --- C2PA / metadata stripping ---

def strip_metadata(image_bytes: bytes) -> bytes:
    """Strip C2PA and all EXIF/XMP metadata from JPEG or PNG."""
    if image_bytes[:8] == b'\x89PNG\r\n\x1a\n':
        return _strip_png_metadata(image_bytes)
    elif image_bytes[:2] in (b'\xff\xd8',):
        return _strip_jpeg_metadata(image_bytes)
    return image_bytes


def _strip_png_metadata(data: bytes) -> bytes:
    """Remove all ancillary chunks from PNG (keeps IHDR, IDAT, IEND)."""
    if data[:8] != b'\x89PNG\r\n\x1a\n':
        return data

    keep_types = {b'IHDR', b'PLTE', b'IDAT', b'IEND', b'tRNS', b'cHRM',
                  b'gAMA', b'iCCP', b'sBIT', b'sRGB', b'bKGD', b'pHYs'}

    result = bytearray(data[:8])  # PNG signature
    pos = 8

    while pos < len(data):
        if pos + 8 > len(data):
            break
        length = struct.unpack('>I', data[pos:pos + 4])[0]
        chunk_type = data[pos + 4:pos + 8]
        chunk_end = pos + 12 + length  # 4 len + 4 type + data + 4 crc

        if chunk_end > len(data):
            break

        if chunk_type in keep_types:
            result.extend(data[pos:chunk_end])

        pos = chunk_end

    return bytes(result)


def _strip_jpeg_metadata(data: bytes) -> bytes:
    """Remove EXIF, XMP, and C2PA JUMBF markers from JPEG."""
    if data[:2] != b'\xff\xd8':
        return data

    result = bytearray(b'\xff\xd8')
    pos = 2

    while pos < len(data) - 1:
        if data[pos] != 0xFF:
            result.extend(data[pos:])
            break

        marker = data[pos + 1]

        # Markers without length
        if marker in (0x00, 0x01) or 0xD0 <= marker <= 0xD9:
            result.append(data[pos])
            result.append(data[pos + 1])
            pos += 2
            if marker == 0xD9:  # EOI
                break
            continue

        if pos + 4 > len(data):
            break

        seg_length = struct.unpack('>H', data[pos + 2:pos + 4])[0]
        seg_end = pos + 2 + seg_length

        # Skip APP1 (EXIF, XMP), APP2 (ICC can contain C2PA ref), APP11 (JUMBF/C2PA)
        skip = False
        if marker == 0xE1:  # APP1 — EXIF or XMP
            skip = True
        elif marker == 0xEB:  # APP11 — JUMBF (C2PA)
            skip = True
        elif marker == 0xE2:  # APP2 — may contain C2PA
            if seg_end <= len(data):
                seg_data = data[pos + 4:seg_end]
                if b'c2pa' in seg_data.lower() or b'jumbf' in seg_data.lower():
                    skip = True

        if skip:
            pos = seg_end
        else:
            result.extend(data[pos:seg_end])
            pos = seg_end

    return bytes(result)


# --- Main processing function ---

def process_image(image_bytes: bytes) -> tuple[bytes, str]:
    """
    Process an image: detect and remove watermark, strip metadata.
    Returns (processed_bytes, status_message).
    """
    nparr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if image is None:
        return image_bytes, "❌ Không thể đọc ảnh."

    messages = []

    # Try template-based detection first
    detection = detect_watermark(image)
    if detection:
        image = remove_watermark(image, detection)
        messages.append(
            f"✅ Phát hiện watermark Gemini (score: {detection['score']:.2f}, "
            f"size: {detection['size']}px) → đã xóa bằng reverse alpha-blend."
        )
    else:
        # Fallback to brute-force
        original_hash = image.sum()
        image = remove_watermark_bruteforce(image)
        if image.sum() != original_hash:
            messages.append("✅ Đã xóa vùng watermark bằng inpainting (không tìm thấy template chính xác).")
        else:
            messages.append("ℹ️ Không phát hiện watermark Gemini trong ảnh.")

    # Encode result
    is_png = image_bytes[:8] == b'\x89PNG\r\n\x1a\n'
    if is_png:
        _, buf = cv2.imencode('.png', image)
    else:
        _, buf = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 97])
    result_bytes = buf.tobytes()

    # Strip metadata
    original_meta_size = len(image_bytes)
    result_bytes = strip_metadata(result_bytes)
    meta_stripped = original_meta_size - len(result_bytes)
    if meta_stripped > 100:
        messages.append(f"🧹 Đã xóa metadata/C2PA ({meta_stripped:,} bytes).")
    else:
        messages.append("🧹 Đã xóa C2PA/EXIF metadata (nếu có).")

    return result_bytes, "\n".join(messages)


def process_video_frame(frame: np.ndarray) -> np.ndarray:
    """Process a single video frame."""
    detection = detect_watermark(frame)
    if detection:
        return remove_watermark(frame, detection)
    return remove_watermark_bruteforce(frame)
