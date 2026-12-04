"""Benchmark CPU vs CUDA GPU watermark removal."""
import sys
sys.stdout.reconfigure(encoding='utf-8')

import time
import cv2
import numpy as np

# --- CPU backend ---
from watermark_remover import (
    process_image as process_cpu,
    detect_watermark as detect_cpu,
    remove_watermark as remove_cpu,
    remove_watermark_bruteforce as bruteforce_cpu,
    _get_templates,
)

# --- GPU backend ---
from watermark_remover_cuda import (
    process_image_gpu as process_gpu,
    detect_watermark_gpu as detect_gpu,
    remove_watermark_gpu as remove_gpu,
    remove_watermark_bruteforce_gpu as bruteforce_gpu,
    _get_gpu_templates,
    get_gpu_info,
    GPU_AVAILABLE,
)

SIZES = [
    (512, 512),
    (1024, 1024),
    (1920, 1080),
    (2048, 2048),
    (3840, 2160),
    (4096, 4096),
]
WARMUP = 2
RUNS = 5


def make_test_image(w, h):
    img = np.random.randint(80, 200, (h, w, 3), dtype=np.uint8)
    return img


def make_test_jpg(w, h):
    img = make_test_image(w, h)
    _, buf = cv2.imencode('.jpg', img)
    return buf.tobytes()


def bench(fn, *args, label=""):
    # warmup
    for _ in range(WARMUP):
        fn(*args)
    # timed runs
    times = []
    for _ in range(RUNS):
        t0 = time.perf_counter()
        fn(*args)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)
    avg = sum(times) / len(times)
    mn = min(times)
    return avg, mn


def main():
    print("=" * 70)
    print("  BENCHMARK: CPU vs CUDA GPU  —  Gemini Watermark Remover")
    print("=" * 70)
    print()
    print(f"  GPU: {get_gpu_info()}")
    print(f"  Warmup: {WARMUP} runs  |  Timed: {RUNS} runs  |  Best of {RUNS}")
    print()

    # --- 1. Template generation ---
    print("-" * 70)
    print("  1. Template Generation (all 6 templates: 36/48/96 × diamond/sparkle)")
    print("-" * 70)

    from watermark_remover import _create_gemini_diamond_template, _create_sparkle_template
    from watermark_remover_cuda import _create_diamond_template_gpu, _create_sparkle_template_gpu

    def gen_cpu():
        for sz in [36, 48, 96]:
            _create_gemini_diamond_template(sz)
            _create_sparkle_template(sz)

    def gen_gpu():
        for sz in [36, 48, 96]:
            _create_diamond_template_gpu(sz)
            _create_sparkle_template_gpu(sz)

    cpu_avg, cpu_min = bench(gen_cpu, label="CPU templates")
    gpu_avg, gpu_min = bench(gen_gpu, label="GPU templates")
    print(f"  {'CPU':<8}  avg: {cpu_avg:8.2f} ms  |  min: {cpu_min:8.2f} ms")
    print(f"  {'GPU':<8}  avg: {gpu_avg:8.2f} ms  |  min: {gpu_min:8.2f} ms")
    speedup = cpu_min / gpu_min if gpu_min > 0 else 0
    print(f"  → {'GPU' if speedup > 1 else 'CPU'} nhanh hơn {max(speedup, 1/speedup):.1f}x")
    print()

    # --- 2. Detection ---
    print("-" * 70)
    print("  2. Watermark Detection (NCC + Gradient match)")
    print("-" * 70)
    print(f"  {'Size':<12} {'CPU avg':>10} {'CPU min':>10} {'GPU avg':>10} {'GPU min':>10} {'Speedup':>8}")

    for w, h in SIZES:
        img = make_test_image(w, h)
        cpu_avg, cpu_min = bench(detect_cpu, img)
        gpu_avg, gpu_min = bench(detect_gpu, img)
        speedup = cpu_min / gpu_min if gpu_min > 0 else 0
        winner = "GPU" if speedup > 1 else "CPU"
        ratio = max(speedup, 1/speedup)
        print(f"  {w}x{h:<7} {cpu_avg:8.1f}ms {cpu_min:8.1f}ms {gpu_avg:8.1f}ms {gpu_min:8.1f}ms  {winner} {ratio:.1f}x")
    print()

    # --- 3. Full pipeline (process_image) ---
    print("-" * 70)
    print("  3. Full Pipeline (detect + remove + metadata strip)")
    print("-" * 70)
    print(f"  {'Size':<12} {'CPU avg':>10} {'CPU min':>10} {'GPU avg':>10} {'GPU min':>10} {'Speedup':>8}")

    for w, h in SIZES:
        jpg = make_test_jpg(w, h)
        cpu_avg, cpu_min = bench(process_cpu, jpg)
        gpu_avg, gpu_min = bench(process_gpu, jpg)
        speedup = cpu_min / gpu_min if gpu_min > 0 else 0
        winner = "GPU" if speedup > 1 else "CPU"
        ratio = max(speedup, 1/speedup)
        print(f"  {w}x{h:<7} {cpu_avg:8.1f}ms {cpu_min:8.1f}ms {gpu_avg:8.1f}ms {gpu_min:8.1f}ms  {winner} {ratio:.1f}x")
    print()

    # --- 4. Alpha-blend reversal only ---
    print("-" * 70)
    print("  4. Alpha-Blend Reversal Only (remove_watermark)")
    print("-" * 70)

    # Fake detection for benchmarking the removal step
    _get_templates()
    _get_gpu_templates()

    print(f"  {'Size':<12} {'CPU avg':>10} {'CPU min':>10} {'GPU avg':>10} {'GPU min':>10} {'Speedup':>8}")
    for w, h in SIZES:
        img = make_test_image(w, h)
        det = {"x": w - 60, "y": h - 60, "size": 48, "score": 0.5, "template_idx": 0}
        cpu_avg, cpu_min = bench(remove_cpu, img, det)
        gpu_avg, gpu_min = bench(remove_gpu, img, det)
        speedup = cpu_min / gpu_min if gpu_min > 0 else 0
        winner = "GPU" if speedup > 1 else "CPU"
        ratio = max(speedup, 1/speedup)
        print(f"  {w}x{h:<7} {cpu_avg:8.1f}ms {cpu_min:8.1f}ms {gpu_avg:8.1f}ms {gpu_min:8.1f}ms  {winner} {ratio:.1f}x")

    print()
    print("=" * 70)
    print("  Done!")
    print("=" * 70)


if __name__ == "__main__":
    main()
