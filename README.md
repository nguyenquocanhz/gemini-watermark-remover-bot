# Gemini Watermark Remover — Telegram Bot

Telegram bot xoa watermark Gemini (diamond/sparkle logo) tu anh va video, strip C2PA/EXIF metadata.

## Tinh nang

- Xoa watermark Gemini bang **reverse alpha-blend** + NCC template matching
- Ho tro 3 kich thuoc watermark: 36px, 48px, 96px
- Fallback **inpainting** khi khong detect duoc template
- Strip **C2PA**, **EXIF**, **XMP** metadata
- Ho tro anh (JPEG, PNG, WebP) va video (MP4, MOV, MKV)
- **CUDA GPU acceleration** (optional, auto-fallback CPU)

## Thuat toan

```
watermarked = alpha * logo + (1 - alpha) * original
original = (watermarked - alpha * logo) / (1 - alpha)
```

Dua tren: [froggeric/gemini-watermark-and-synthid-remover](https://github.com/froggeric/gemini-watermark-and-synthid-remover)

## Cai dat

```bash
pip install -r requirements.txt
```

GPU (optional):
```bash
pip install cupy-cuda12x    # CUDA 12.x (RTX 30/40/50)
# hoac
pip install cupy-cuda11x    # CUDA 11.x (GTX 10/16/20)
```

## Chay bot

1. Tao bot tren [@BotFather](https://t.me/BotFather) va lay token
2. Tao file `.env`:
```
TELEGRAM_BOT_TOKEN=your_token_here
```
3. Chay:
```bash
python bot.py
```

## Lenh bot

| Lenh | Mo ta |
|------|-------|
| `/start` | Huong dan su dung |
| `/help` | Tro giup |
| `/gpu` | Thong tin GPU |
| `/about` | Thong tin bot |

## Cau truc

```
bot.py                    # Telegram bot
watermark_remover.py      # CPU backend
watermark_remover_cuda.py # CUDA GPU backend
benchmark.py              # Benchmark CPU vs GPU
benchmark_colab.ipynb     # Google Colab benchmark
```

## Benchmark (GTX 1650 Ti vs CPU)

| Size | CPU | GPU | Winner |
|------|-----|-----|--------|
| 512x512 | 24ms | 27ms | CPU 1.1x |
| 1024x1024 | 100ms | 108ms | CPU 1.1x |
| 1920x1080 | 207ms | 234ms | CPU 1.1x |
| 4096x4096 | 1630ms | 2044ms | CPU 1.3x |

GPU thang khi xu ly batch lon tren card manh (T4/A100+).

## License

MIT
