# Gemini Watermark Remover — Telegram Bot

Telegram bot xoá watermark Gemini (diamond/sparkle logo) từ ảnh và video, xoá C2PA/EXIF metadata.

## Tính năng

- Xoá watermark Gemini bằng **reverse alpha-blend** + NCC template matching
- Hỗ trợ 3 kích thước watermark: 36px, 48px, 96px
- Fallback **inpainting** khi không detect được template
- Xoá **C2PA**, **EXIF**, **XMP** metadata
- Hỗ trợ ảnh (JPEG, PNG, WebP) và video (MP4, MOV, MKV)
- **CUDA GPU acceleration** (tuỳ chọn, tự động fallback CPU)

## Thuật toán

```
watermarked = alpha * logo + (1 - alpha) * original
original = (watermarked - alpha * logo) / (1 - alpha)
```

Dựa trên: [froggeric/gemini-watermark-and-synthid-remover](https://github.com/froggeric/gemini-watermark-and-synthid-remover)

## Cài đặt

```bash
pip install -r requirements.txt
```

GPU (tuỳ chọn):
```bash
pip install cupy-cuda12x    # CUDA 12.x (RTX 30/40/50)
# hoặc
pip install cupy-cuda11x    # CUDA 11.x (GTX 10/16/20)
```

## Chạy bot

1. Tạo bot trên [@BotFather](https://t.me/BotFather) và lấy token
2. Tạo file `.env`:
```
TELEGRAM_BOT_TOKEN=your_token_here
```
3. Chạy:
```bash
python bot.py
```

## Lệnh bot

| Lệnh | Mô tả |
|------|-------|
| `/start` | Hướng dẫn sử dụng |
| `/help` | Trợ giúp |
| `/gpu` | Thông tin GPU |
| `/about` | Thông tin bot |

## Cấu trúc

```
bot.py                    # Telegram bot
watermark_remover.py      # CPU backend
watermark_remover_cuda.py # CUDA GPU backend
benchmark.py              # Benchmark CPU vs GPU
benchmark_colab.ipynb     # Google Colab benchmark
```

## Benchmark

### So sánh tổng quan

![GPU Speedup Comparison](assets/benchmark_comparison.png)

### Google Colab — Tesla T4 (14.6 GB VRAM)

**Detection (NCC + gradient match):**

![Detection Benchmark T4](assets/benchmark_detection_t4.png)

| Kích thước | CPU | GPU T4 | Kết quả |
|------------|-----|--------|---------|
| 512x512 | 23ms | 22ms | Ngang |
| 1024x1024 | 78ms | 44ms | **GPU 1.7x** |
| 1920x1080 | 173ms | 94ms | **GPU 1.8x** |
| 4096x4096 | 1623ms | 966ms | **GPU 1.7x** |

**Full pipeline (detect + remove + encode):**

![Full Pipeline Benchmark T4](assets/benchmark_pipeline_t4.png)

| Kích thước | CPU | GPU T4 | Kết quả |
|------------|-----|--------|---------|
| 512x512 | 23ms | 20ms | GPU 1.1x |
| 1024x1024 | 99ms | 84ms | GPU 1.2x |
| 1920x1080 | 209ms | 158ms | **GPU 1.3x** |
| 4096x4096 | 2226ms | 1613ms | **GPU 1.4x** |

**Batch processing (1024x1024):**

![Batch Processing Benchmark T4](assets/benchmark_batch_t4.png)

| Số ảnh | CPU | GPU T4 | Kết quả |
|--------|-----|--------|---------|
| 10 | 1051ms | 748ms | GPU 1.4x |
| 25 | 3953ms | 2025ms | **GPU 2.0x** |
| 100 | 11788ms | 7676ms | **GPU 1.5x** |

### GTX 1650 Ti (4 GB VRAM)

![GTX 1650 Ti Benchmark](assets/benchmark_1650ti.png)

| Kích thước | CPU | GPU | Kết quả |
|------------|-----|-----|---------|
| 512x512 | 24ms | 27ms | CPU 1.1x |
| 1024x1024 | 100ms | 108ms | CPU 1.1x |
| 1920x1080 | 207ms | 234ms | CPU 1.1x |
| 4096x4096 | 1630ms | 2044ms | CPU 1.3x |

> Card yếu (GTX 1650 Ti): CPU nhanh hơn do overhead transfer lớn hơn lợi ích GPU.
> Card mạnh (T4/A100+): GPU nhanh hơn 1.3-2.0x, đặc biệt khi xử lý batch.

## Giấy phép

**Custom Non-Commercial License with Revenue Sharing**

- Miễn phí cho mục đích cá nhân, học tập, nghiên cứu
- **CẤM** sử dụng thương mại / kinh doanh
- **ĐƯỢC PHÉP** kinh doanh nếu chia sẻ hoa hồng (revenue share) cho chủ repo

Xem chi tiết: [LICENSE](LICENSE)
