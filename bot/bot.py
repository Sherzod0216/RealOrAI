"""
"Real or AI?" Telegram bot (demo for the Computer Vision project).

Send it a picture (as a photo, as a file, or a screenshot) and it answers whether it looks AI-generated.

How it decides:
  1. CLIP ViT-B/16 (OpenAI, frozen) turns the picture into a 512-number embedding.
  2. A small linear detector (logistic regression, trained in tools/train_detector.py on real MS COCO photos and
     images from SD 2.1, SDXL, SD 3, DALL-E 3 and Midjourney v6, also after simulated Telegram compression,
     forwarding and screenshots) turns the embedding into P(AI).

Run (Python 3.10+):
    pip install -r bot/requirements.txt
    export TELEGRAM_BOT_TOKEN=...        # from @BotFather, never put it in the code or in git
    python bot/bot.py

The detector file bot/detector.npz is made by the GitHub Actions workflow "Train detector".
"""
import io
import logging
import os
import pathlib
import time

import numpy as np
import torch
from PIL import Image
from telegram import Update
from telegram.constants import ChatAction
from telegram.error import InvalidToken
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters
from transformers import CLIPModel, CLIPProcessor

HERE = pathlib.Path(__file__).resolve().parent
logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
log = logging.getLogger("realorai")
logging.getLogger("httpx").setLevel(logging.WARNING)   # its request lines contain the bot token

det = np.load(HERE / "detector.npz", allow_pickle=True)
CLIP_NAME = str(det["clip_model"])
W, B = det["coef"].astype(np.float32), float(det["intercept"])
MEAN, STD = det["mean"].astype(np.float32), det["std"].astype(np.float32)
THRESHOLD = float(det["threshold"])

log.info("loading %s", CLIP_NAME)
model = CLIPModel.from_pretrained(CLIP_NAME).eval()
processor = CLIPProcessor.from_pretrained(CLIP_NAME)


@torch.no_grad()
def p_ai(img: Image.Image) -> float:
    inputs = processor(images=img.convert("RGB"), return_tensors="pt")
    emb = model.get_image_features(**inputs)[0].numpy()
    emb = emb / np.linalg.norm(emb)
    z = float(((emb - MEAN) / STD) @ W + B)
    return 1 / (1 + np.exp(-z))


def verdict(p: float, lang_uz: bool = True) -> str:
    pct = round(p * 100)
    if p >= THRESHOLD:
        sure = "katta ehtimol bilan" if p >= 0.85 else "ehtimol"
        uz = f"🤖 *AI yaratgan* ({sure})\nAI ehtimoli: *{pct}%*"
        en = f"🤖 *AI-generated* ({'very likely' if p >= 0.85 else 'likely'})\nP(AI): *{pct}%*"
    else:
        sure = "katta ehtimol bilan" if p <= 0.15 else "ehtimol"
        uz = f"📷 *Haqiqiy foto* ({sure})\nAI ehtimoli: *{pct}%*"
        en = f"📷 *Real photo* ({'very likely' if p <= 0.15 else 'likely'})\nP(AI): *{pct}%*"
    note_uz = "\n\n_Bu taxmin. Detektor SD, SDXL, SD3, DALL·E 3 va Midjourney rasmlarida o'qitilgan; boshqa generatorlarda xato qilishi mumkin._"
    note_en = "\n\n_This is an estimate. The detector was trained on SD, SDXL, SD3, DALL·E 3 and Midjourney images; it can be wrong on other generators._"
    return (uz + note_uz) if lang_uz else (en + note_en)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    log.info("/start from user %s", update.effective_user.id)
    await update.message.reply_text(
        "Salom! Menga rasm yuboring (foto, fayl yoki skrinshot) — men uni haqiqiy foto yoki AI yaratgan rasm ekanini aytaman.\n\n"
        "Hi! Send me a picture and I'll tell you whether it looks real or AI-generated."
    )


RATE_LIMIT, RATE_WINDOW = 10, 60   # images per user per minute, so nobody can flood the bot
recent: dict[int, list[float]] = {}


def too_many(user_id: int) -> bool:
    now = time.monotonic()
    times = [t for t in recent.get(user_id, []) if now - t < RATE_WINDOW]
    recent[user_id] = times + [now]
    return len(times) >= RATE_LIMIT


async def on_image(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    msg = update.message
    if too_many(msg.from_user.id):
        if len(recent[msg.from_user.id]) == RATE_LIMIT + 1:            # warn once, then stay silent
            await msg.reply_text("Juda ko'p rasm. Bir daqiqadan keyin qayta urinib ko'ring. / Too many images, try again in a minute.")
        return
    if msg.photo:
        tg_file = await msg.photo[-1].get_file()                     # largest size Telegram kept
        source = "photo"
    elif msg.document and (msg.document.mime_type or "").startswith("image/"):
        tg_file = await msg.document.get_file()                      # original file, not recompressed
        source = "file"
    else:
        await msg.reply_text("Iltimos, rasm yuboring. / Please send an image.")
        return
    await context.bot.send_chat_action(msg.chat_id, ChatAction.TYPING)
    data = await tg_file.download_as_bytearray()
    img = Image.open(io.BytesIO(data))
    p = p_ai(img)
    log.info("source=%s size=%s p_ai=%.3f", source, img.size, p)
    uz = (msg.from_user.language_code or "uz") not in ("en",)
    await msg.reply_text(verdict(p, uz), parse_mode="Markdown")


def main() -> None:
    token = "".join(os.environ.get("TELEGRAM_BOT_TOKEN", "").split())   # drop spaces / line breaks from pasting
    if not token:
        raise SystemExit("Set TELEGRAM_BOT_TOKEN first (the token from @BotFather).")
    app = Application.builder().token(token).build()
    private = filters.ChatType.PRIVATE   # ignore groups, so the bot cannot be used to spam them
    app.add_handler(CommandHandler("start", start, filters=private))
    app.add_handler(MessageHandler(private & (filters.PHOTO | filters.Document.IMAGE), on_image))
    log.info("bot is running — press Ctrl+C to stop")
    try:
        app.run_polling()
    except InvalidToken:
        raise SystemExit("Telegram rejected TELEGRAM_BOT_TOKEN, get a new one from @BotFather.") from None   # its message contains the token


if __name__ == "__main__":
    main()
