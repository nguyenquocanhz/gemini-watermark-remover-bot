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

## Benchmark (GTX 1650 Ti vs CPU)

| Kích thước | CPU | GPU | Kết quả |
|------------|-----|-----|---------|
| 512x512 | 24ms | 27ms | CPU 1.1x |
| 1024x1024 | 100ms | 108ms | CPU 1.1x |
| 1920x1080 | 207ms | 234ms | CPU 1.1x |
| 4096x4096 | 1630ms | 2044ms | CPU 1.3x |

GPU thắng khi xử lý batch lớn trên card mạnh (T4/A100+).

## Giấy phép

MIT
