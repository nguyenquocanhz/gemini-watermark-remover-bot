"""
Telegram bot for removing Gemini/AI watermarks from images and videos.

Usage:
  1. Set TELEGRAM_BOT_TOKEN env var or in .env file
  2. python bot.py
  3. Send images/videos to the bot
"""

import io
import logging
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    filters,
)

try:
    from watermark_remover_cuda import process_image_gpu, get_gpu_info, GPU_AVAILABLE
    if GPU_AVAILABLE:
        process_image = process_image_gpu
        BACKEND = "CUDA GPU"
    else:
        raise ImportError("no GPU")
except (ImportError, Exception):
    from watermark_remover import process_image
    GPU_AVAILABLE = False
    BACKEND = "CPU"
    def get_gpu_info():
        return "❌ Không có GPU CUDA. Đang dùng CPU."

from watermark_remover import process_video_frame, strip_metadata

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# --- Bot handlers ---

async def start(update: Update, context) -> None:
    gpu_status = get_gpu_info()
    await update.message.reply_text(
        "🤖 *Gemini Watermark Remover Bot*\n\n"
        "Gửi cho tôi ảnh hoặc video có watermark Gemini, tôi sẽ xóa nó.\n\n"
        f"⚡ Backend: *{BACKEND}*\n"
        f"{gpu_status}\n\n"
        "*Tính năng:*\n"
        "• Xóa watermark Gemini (diamond/sparkle logo)\n"
        "• Xóa C2PA / AI provenance metadata\n"
        "• Xóa EXIF / XMP metadata\n"
        "• Hỗ trợ ảnh (JPEG, PNG) và video\n\n"
        "*Lệnh:*\n"
        "/start — Hiển thị hướng dẫn\n"
        "/help — Trợ giúp\n"
        "/gpu — Thông tin GPU\n"
        "/about — Thông tin về bot\n\n"
        "📸 Gửi ảnh hoặc 🎬 video để bắt đầu!",
        parse_mode="Markdown",
    )


async def help_cmd(update: Update, context) -> None:
    await update.message.reply_text(
        "📖 *Hướng dẫn sử dụng*\n\n"
        "1. Gửi ảnh có watermark Gemini cho bot\n"
        "2. Bot sẽ tự động phát hiện và xóa watermark\n"
        "3. Ảnh đã xử lý sẽ được gửi lại\n\n"
        "*Lưu ý:*\n"
        "• Gửi ảnh dạng file (📎) để giữ chất lượng gốc\n"
        "• Gửi ảnh nén (ảnh thường) cũng được nhưng chất lượng thấp hơn\n"
        "• Video sẽ được xử lý từng frame\n"
        "• Bot xóa cả metadata C2PA/EXIF",
        parse_mode="Markdown",
    )


async def gpu_cmd(update: Update, context) -> None:
    await update.message.reply_text(
        f"🖥️ *GPU Status*\n\n"
        f"Backend: *{BACKEND}*\n"
        f"{get_gpu_info()}",
        parse_mode="Markdown",
    )


async def about(update: Update, context) -> None:
    await update.message.reply_text(
        "ℹ️ *Gemini Watermark Remover*\n\n"
        f"Backend: *{BACKEND}*\n"
        "Thuật toán: Reverse alpha-blend + NCC template matching\n"
        "Dựa trên: froggeric/gemini-watermark-and-synthid-remover\n\n"
        "Công thức:\n"
        "`original = (watermarked - α·logo) / (1 - α)`\n\n"
        "Hỗ trợ:\n"
        "• Gemini diamond watermark (36/48/96px)\n"
        "• CUDA GPU acceleration (nếu có)\n"
        "• C2PA metadata stripping\n"
        "• EXIF/XMP removal\n"
        "• Fallback inpainting",
        parse_mode="Markdown",
    )


async def handle_photo(update: Update, context) -> None:
    """Handle compressed photos sent in chat."""
    msg = await update.message.reply_text("⏳ Đang xử lý ảnh...")

    photo = update.message.photo[-1]  # highest resolution
    file = await context.bot.get_file(photo.file_id)
    buf = io.BytesIO()
    await file.download_to_memory(buf)
    image_bytes = buf.getvalue()

    result_bytes, status = process_image(image_bytes)

    await msg.edit_text(status)
    await update.message.reply_document(
        document=io.BytesIO(result_bytes),
        filename="cleaned.png",
        caption="✨ Ảnh đã xóa watermark",
    )


async def handle_document_image(update: Update, context) -> None:
    """Handle images sent as documents (uncompressed)."""
    doc = update.message.document
    mime = doc.mime_type or ""

    if not mime.startswith("image/"):
        return

    msg = await update.message.reply_text("⏳ Đang xử lý ảnh (chất lượng gốc)...")

    file = await context.bot.get_file(doc.file_id)
    buf = io.BytesIO()
    await file.download_to_memory(buf)
    image_bytes = buf.getvalue()

    result_bytes, status = process_image(image_bytes)

    ext = "png" if mime == "image/png" else "jpg"
    original_name = doc.file_name or f"cleaned.{ext}"
    stem = Path(original_name).stem
    out_name = f"{stem}_cleaned.{ext}"

    await msg.edit_text(status)
    await update.message.reply_document(
        document=io.BytesIO(result_bytes),
        filename=out_name,
        caption="✨ Ảnh đã xóa watermark (chất lượng gốc)",
    )


async def handle_video(update: Update, context) -> None:
    """Handle video files — process each frame."""
    video = update.message.video or update.message.document
    if not video:
        return

    mime = ""
    if hasattr(video, "mime_type") and video.mime_type:
        mime = video.mime_type
    if not mime.startswith("video/"):
        return

    msg = await update.message.reply_text("⏳ Đang tải video...")

    file = await context.bot.get_file(video.file_id)

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_in:
        await file.download_to_drive(tmp_in.name)
        input_path = tmp_in.name

    try:
        await msg.edit_text("🎬 Đang xử lý video (xóa watermark từng frame)...")

        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            await msg.edit_text("❌ Không thể mở video.")
            return

        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        out_path = input_path.replace(".mp4", "_cleaned.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

        frame_idx = 0
        detection_cache = None  # reuse detection across frames

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Detect on first frame or every 30th frame
            if frame_idx % 30 == 0:
                from watermark_remover import detect_watermark, remove_watermark
                det = detect_watermark(frame)
                if det:
                    detection_cache = det

            if detection_cache:
                frame = remove_watermark(frame, detection_cache)

            writer.write(frame)
            frame_idx += 1

            if frame_idx % 100 == 0:
                pct = int(frame_idx / max(total_frames, 1) * 100)
                try:
                    await msg.edit_text(f"🎬 Đang xử lý... {pct}% ({frame_idx}/{total_frames} frames)")
                except Exception:
                    pass

        cap.release()
        writer.release()

        await msg.edit_text(f"✅ Đã xử lý {frame_idx} frames. Đang gửi...")

        file_size = os.path.getsize(out_path)
        if file_size > 50 * 1024 * 1024:  # 50MB Telegram limit
            await msg.edit_text("⚠️ Video đã xử lý quá lớn (>50MB). Hãy gửi video ngắn hơn.")
        else:
            with open(out_path, "rb") as f:
                await update.message.reply_document(
                    document=f,
                    filename="video_cleaned.mp4",
                    caption=f"✨ Video đã xóa watermark ({frame_idx} frames)",
                )
    finally:
        for p in [input_path, input_path.replace(".mp4", "_cleaned.mp4")]:
            try:
                os.unlink(p)
            except OSError:
                pass


async def handle_unknown(update: Update, context) -> None:
    await update.message.reply_text(
        "📸 Gửi ảnh hoặc video để xóa watermark Gemini!\n"
        "Dùng /help để xem hướng dẫn."
    )


def main():
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "")

    if not token:
        # Try loading from .env
        env_path = Path(__file__).parent / ".env"
        if env_path.exists():
            for line in env_path.read_text().splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, val = line.split("=", 1)
                    os.environ[key.strip()] = val.strip()
            token = os.environ.get("TELEGRAM_BOT_TOKEN", "")

    if not token:
        print("❌ Chưa set TELEGRAM_BOT_TOKEN!")
        print("   Tạo file .env với nội dung:")
        print("   TELEGRAM_BOT_TOKEN=your_token_here")
        print("   Hoặc set biến môi trường TELEGRAM_BOT_TOKEN")
        return

    app = Application.builder().token(token).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(CommandHandler("gpu", gpu_cmd))
    app.add_handler(CommandHandler("about", about))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    app.add_handler(MessageHandler(filters.VIDEO, handle_video))
    app.add_handler(MessageHandler(
        filters.Document.MimeType("image/jpeg")
        | filters.Document.MimeType("image/png")
        | filters.Document.MimeType("image/webp"),
        handle_document_image,
    ))
    app.add_handler(MessageHandler(
        filters.Document.MimeType("video/mp4")
        | filters.Document.MimeType("video/quicktime")
        | filters.Document.MimeType("video/x-matroska"),
        handle_video,
    ))
    app.add_handler(MessageHandler(
        filters.TEXT & ~filters.COMMAND,
        handle_unknown,
    ))

    print("🤖 Bot đang chạy... Nhấn Ctrl+C để dừng.")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
