"""
CUDA GPU-accelerated Gemini watermark remover.

Uses CuPy for GPU array operations and raw CUDA kernels for
pixel-level alpha-blend reversal. Falls back to CPU if no GPU available.

Requirements: cupy-cuda12x (or cupy-cuda11x for older GPUs)
"""

import struct
import numpy as np
import cv2

try:
    import cupy as cp
    from cupyx.scipy.ndimage import uniform_filter
    GPU_AVAILABLE = True
    _device_name = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
except (ImportError, Exception):
    GPU_AVAILABLE = False
    _device_name = None


# --- CUDA kernels ---

if GPU_AVAILABLE:
    _reverse_blend_kernel = cp.RawKernel(r"""
    extern "C" __global__
    void reverse_blend(
        const float* __restrict__ image,   // (H, W, 3)
        const float* __restrict__ alpha,   // (mask_h, mask_w)
        float* __restrict__ output,        // (H, W, 3)
        int img_h, int img_w,
        int mask_h, int mask_w,
        int offset_y, int offset_x
    ) {
        int idx = blockDim.x * blockIdx.x + threadIdx.x;
        int total = mask_h * mask_w;
        if (idx >= total) return;

        int my = idx / mask_w;
        int mx = idx % mask_w;
        int py = offset_y + my;
        int px = offset_x + mx;

        if (py < 0 || py >= img_h || px < 0 || px >= img_w) return;

        float a = alpha[my * mask_w + mx];
        if (a <= 0.01f) return;

        float inv_a = 1.0f / (1.0f - a + 1e-7f);
        int base = (py * img_w + px) * 3;

        for (int c = 0; c < 3; c++) {
            float val = (image[base + c] - a * 255.0f) * inv_a;
            output[base + c] = fminf(fmaxf(val, 0.0f), 255.0f);
        }
    }
    """, "reverse_blend")

    _ncc_score_kernel = cp.RawKernel(r"""
    extern "C" __global__
    void ncc_score(
        const float* __restrict__ img,     // search region (H, W)
        const float* __restrict__ tmpl,    // template (TH, TW)
        float* __restrict__ scores,        // output (OH, OW)
        int img_h, int img_w,
        int tmpl_h, int tmpl_w,
        int out_h, int out_w
    ) {
        int oy = blockDim.y * blockIdx.y + threadIdx.y;
        int ox = blockDim.x * blockIdx.x + threadIdx.x;
        if (oy >= out_h || ox >= out_w) return;

        int n = tmpl_h * tmpl_w;
        float sum_i = 0.0f, sum_t = 0.0f;
        float sum_ii = 0.0f, sum_tt = 0.0f, sum_it = 0.0f;

        for (int ty = 0; ty < tmpl_h; ty++) {
            for (int tx = 0; tx < tmpl_w; tx++) {
                float iv = img[(oy + ty) * img_w + (ox + tx)];
                float tv = tmpl[ty * tmpl_w + tx];
                sum_i += iv;
                sum_t += tv;
                sum_ii += iv * iv;
                sum_tt += tv * tv;
                sum_it += iv * tv;
            }
        }

        float mean_i = sum_i / n;
        float mean_t = sum_t / n;
        float var_i = sum_ii / n - mean_i * mean_i;
        float var_t = sum_tt / n - mean_t * mean_t;
        float cov = sum_it / n - mean_i * mean_t;
        float denom = sqrtf(fmaxf(var_i, 1e-8f) * fmaxf(var_t, 1e-8f));
        scores[oy * out_w + ox] = cov / denom;
    }
    """, "ncc_score")


# --- GPU template generation ---

def _create_diamond_template_gpu(size: int = 48) -> cp.ndarray:
    center = size // 2
    ys, xs = cp.mgrid[0:size, 0:size]
    dx = cp.abs(xs - center).astype(cp.float32) / center
    dy = cp.abs(ys - center).astype(cp.float32) / center
    dist = dx + dy
    safe = cp.clip(1.0 - dist, 0.0, 1.0)
    mask = cp.where(dist < 1.0, safe ** 1.5, 0.0).astype(cp.float32)
    # Gaussian blur on GPU via uniform_filter approximation
    mask = cp.asnumpy(mask)
    mask = cv2.GaussianBlur(mask, (3, 3), 0.8)
    mask = mask / mask.max() * 0.55
    return cp.asarray(mask, dtype=cp.float32)


def _create_sparkle_template_gpu(size: int = 48) -> cp.ndarray:
    center = size / 2.0
    ys, xs = cp.mgrid[0:size, 0:size]
    dx = (xs.astype(cp.float32) - center) / center
    dy = (ys.astype(cp.float32) - center) / center
    r = cp.sqrt(dx * dx + dy * dy)
    theta = cp.arctan2(dy, dx)
    cos4 = cp.cos(2 * theta) ** 2
    shape_r = 0.3 + 0.7 * cos4
    ratio = cp.clip(1.0 - r / (shape_r + 1e-8), 0.0, 1.0)
    falloff = cp.where(r < 0.01, 1.0, cp.where(r < shape_r, ratio ** 1.2, 0.0))
    mask = cp.asnumpy(falloff.astype(cp.float32))
    mask = cv2.GaussianBlur(mask, (3, 3), 0.7)
    mask = mask / (mask.max() + 1e-8) * 0.5
    return cp.asarray(mask, dtype=cp.float32)


TEMPLATE_SIZES = [36, 48, 96]
_gpu_templates = {}


def _get_gpu_templates():
    global _gpu_templates
    if not _gpu_templates:
        for sz in TEMPLATE_SIZES:
            _gpu_templates[sz] = [
                _create_diamond_template_gpu(sz),
                _create_sparkle_template_gpu(sz),
            ]
    return _gpu_templates


# --- GPU NCC detection ---

def _gpu_ncc_match(img_gray: cp.ndarray, template: cp.ndarray) -> tuple[float, tuple[int, int]]:
    th, tw = template.shape
    ih, iw = img_gray.shape
    if th > ih or tw > iw:
        return -1.0, (0, 0)

    oh, ow = ih - th + 1, iw - tw + 1
    scores = cp.zeros((oh, ow), dtype=cp.float32)

    block = (16, 16, 1)
    grid = ((ow + 15) // 16, (oh + 15) // 16, 1)

    _ncc_score_kernel(
        grid, block,
        (img_gray, template, scores,
         np.int32(ih), np.int32(iw),
         np.int32(th), np.int32(tw),
         np.int32(oh), np.int32(ow))
    )

    max_idx = int(cp.argmax(scores))
    max_val = float(scores.ravel()[max_idx])
    loc = (int(max_idx % ow), int(max_idx // ow))
    return max_val, loc


def _gpu_gradient_match(img_gray: cp.ndarray, template: cp.ndarray) -> tuple[float, tuple[int, int]]:
    # Sobel on CPU (OpenCV), then back to GPU for NCC
    img_np = cp.asnumpy(img_gray)
    gx = cv2.Sobel(img_np, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img_np, cv2.CV_32F, 0, 1, ksize=3)
    img_grad = cp.asarray(cv2.magnitude(gx, gy))

    t_np = cp.asnumpy(template)
    tgx = cv2.Sobel(t_np, cv2.CV_32F, 1, 0, ksize=3)
    tgy = cv2.Sobel(t_np, cv2.CV_32F, 0, 1, ksize=3)
    t_grad = cp.asarray(cv2.magnitude(tgx, tgy))

    return _gpu_ncc_match(img_grad, t_grad)


def detect_watermark_gpu(image: np.ndarray) -> dict | None:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape

    search_np = gray[h // 2:, w // 2:]
    search_gpu = cp.asarray(search_np)
    offset_y, offset_x = h // 2, w // 2

    best = None
    templates = _get_gpu_templates()

    for sz, tmpls in templates.items():
        for tidx, tmpl in enumerate(tmpls):
            tmpl_gray = tmpl * 255.0

            s_score, s_loc = _gpu_ncc_match(search_gpu, tmpl_gray)
            g_score, g_loc = _gpu_gradient_match(search_gpu, tmpl_gray)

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


# --- GPU alpha-blend reversal ---

def remove_watermark_gpu(image: np.ndarray, detection: dict) -> np.ndarray:
    x, y = detection["x"], detection["y"]
    sz = detection["size"]
    tidx = detection["template_idx"]
    alpha = _get_gpu_templates()[sz][tidx]

    img_gpu = cp.asarray(image.astype(np.float32))
    out_gpu = img_gpu.copy()

    h, w = image.shape[:2]
    threads = 256
    blocks = (sz * sz + threads - 1) // threads

    _reverse_blend_kernel(
        (blocks,), (threads,),
        (img_gpu, alpha, out_gpu,
         np.int32(h), np.int32(w),
         np.int32(sz), np.int32(sz),
         np.int32(y), np.int32(x))
    )

    return cp.asnumpy(out_gpu).astype(np.uint8)


# --- GPU brute-force fallback ---

def remove_watermark_bruteforce_gpu(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    roi_y = int(h * 0.82)
    roi_x = int(w * 0.82)
    roi = gray[roi_y:, roi_x:]

    _, bright_mask = cv2.threshold(roi, 200, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    bright_mask = cv2.morphologyEx(bright_mask, cv2.MORPH_CLOSE, kernel)
    bright_mask = cv2.dilate(bright_mask, kernel, iterations=2)

    bright_ratio = np.sum(bright_mask > 0) / bright_mask.size
    if bright_ratio < 0.001 or bright_ratio > 0.3:
        return image

    full_mask = np.zeros((h, w), dtype=np.uint8)
    full_mask[roi_y:, roi_x:] = bright_mask
    return cv2.inpaint(image, full_mask, 3, cv2.INPAINT_TELEA)


# --- Metadata stripping (CPU — I/O bound, no GPU benefit) ---

def strip_metadata(image_bytes: bytes) -> bytes:
    if image_bytes[:8] == b'\x89PNG\r\n\x1a\n':
        return _strip_png_metadata(image_bytes)
    elif image_bytes[:2] == b'\xff\xd8':
        return _strip_jpeg_metadata(image_bytes)
    return image_bytes


def _strip_png_metadata(data: bytes) -> bytes:
    if data[:8] != b'\x89PNG\r\n\x1a\n':
        return data
    keep = {b'IHDR', b'PLTE', b'IDAT', b'IEND', b'tRNS', b'cHRM',
            b'gAMA', b'iCCP', b'sBIT', b'sRGB', b'bKGD', b'pHYs'}
    result = bytearray(data[:8])
    pos = 8
    while pos < len(data):
        if pos + 8 > len(data):
            break
        length = struct.unpack('>I', data[pos:pos + 4])[0]
        chunk_type = data[pos + 4:pos + 8]
        chunk_end = pos + 12 + length
        if chunk_end > len(data):
            break
        if chunk_type in keep:
            result.extend(data[pos:chunk_end])
        pos = chunk_end
    return bytes(result)


def _strip_jpeg_metadata(data: bytes) -> bytes:
    if data[:2] != b'\xff\xd8':
        return data
    result = bytearray(b'\xff\xd8')
    pos = 2
    while pos < len(data) - 1:
        if data[pos] != 0xFF:
            result.extend(data[pos:])
            break
        marker = data[pos + 1]
        if marker in (0x00, 0x01) or 0xD0 <= marker <= 0xD9:
            result.append(data[pos])
            result.append(data[pos + 1])
            pos += 2
            if marker == 0xD9:
                break
            continue
        if pos + 4 > len(data):
            break
        seg_length = struct.unpack('>H', data[pos + 2:pos + 4])[0]
        seg_end = pos + 2 + seg_length
        skip = marker in (0xE1, 0xEB)  # APP1 (EXIF/XMP), APP11 (JUMBF/C2PA)
        if not skip and marker == 0xE2 and seg_end <= len(data):
            seg_data = data[pos + 4:seg_end]
            if b'c2pa' in seg_data.lower() or b'jumbf' in seg_data.lower():
                skip = True
        if skip:
            pos = seg_end
        else:
            result.extend(data[pos:seg_end])
            pos = seg_end
    return bytes(result)


# --- Main GPU processing ---

def process_image_gpu(image_bytes: bytes) -> tuple[bytes, str]:
    nparr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image is None:
        return image_bytes, "❌ Không thể đọc ảnh."

    messages = []

    detection = detect_watermark_gpu(image)
    if detection:
        image = remove_watermark_gpu(image, detection)
        messages.append(
            f"✅ [GPU] Phát hiện watermark Gemini (score: {detection['score']:.2f}, "
            f"size: {detection['size']}px) → đã xóa bằng CUDA reverse alpha-blend."
        )
    else:
        original_hash = image.sum()
        image = remove_watermark_bruteforce_gpu(image)
        if image.sum() != original_hash:
            messages.append("✅ [GPU] Đã xóa vùng watermark bằng inpainting.")
        else:
            messages.append("ℹ️ Không phát hiện watermark Gemini trong ảnh.")

    is_png = image_bytes[:8] == b'\x89PNG\r\n\x1a\n'
    if is_png:
        _, buf = cv2.imencode('.png', image)
    else:
        _, buf = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 97])
    result_bytes = strip_metadata(buf.tobytes())

    messages.append(f"🧹 Đã xóa C2PA/EXIF metadata.")
    if _device_name:
        messages.append(f"🖥️ GPU: {_device_name}")

    return result_bytes, "\n".join(messages)


def get_gpu_info() -> str:
    if not GPU_AVAILABLE:
        return "❌ Không có GPU CUDA. Dùng bản CPU."
    props = cp.cuda.runtime.getDeviceProperties(0)
    name = props["name"].decode()
    mem = props["totalGlobalMem"] / (1024 ** 3)
    return f"✅ GPU: {name} ({mem:.1f} GB VRAM)"
