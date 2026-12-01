"""
"Real or AI?" Telegram bot (demo for the Computer Vision project).

/start shows two buttons, 🖼 Image and 🎬 Video.
  Image: send a picture (as a photo, as a file, or a screenshot) and it answers whether it looks AI-generated.
  Video: send a video of up to a minute and it says whether it is real, partly AI or AI as a whole, and sends
         back each AI part as its own short clip with a red frame on it (bot/video.py).

How it decides:
  1. CLIP ViT-B/16 (OpenAI, frozen) turns the picture into a 512-number embedding.
  2. A small linear detector (logistic regression, trained in tools/train_detector.py on real MS COCO photos and
     images from SD 2.1, SDXL, SD 3, DALL-E 3 and Midjourney v6, also after simulated Telegram compression,
     forwarding and screenshots) turns the embedding into P(AI).
  A video is scored frame by frame with the same detector; it has not been trained on AI video yet.

Run (Python 3.10+):
    pip install -r bot/requirements.txt
    export TELEGRAM_BOT_TOKEN=...        # from @BotFather, never put it in the code or in git
    python bot/bot.py

The detector file bot/detector.npz is made by the GitHub Actions workflow "Train detector".
"""
import asyncio
import io
import logging
import os
import pathlib
import tempfile
import time

import numpy as np
import torch
from PIL import Image
from telegram import KeyboardButton, ReplyKeyboardMarkup, Update
from telegram.constants import ChatAction
from telegram.error import InvalidToken
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters
from transformers import CLIPModel, CLIPProcessor

import video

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

VIDEO_MAX_S = 60                  # longer videos are refused for now, to keep the frame-by-frame result accurate
VIDEO_MAX_MB = 20                 # the Bot API does not let bots download bigger files
MAX_CLIPS = 3                     # at most this many AI parts are sent back
video_lock = asyncio.Lock()       # one video at a time, the Mac has 8 GB


@torch.no_grad()
def p_ai_many(imgs: list[Image.Image]) -> list[float]:
    inputs = processor(images=[img.convert("RGB") for img in imgs], return_tensors="pt")
    emb = model.get_image_features(**inputs).numpy()
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    z = ((emb - MEAN) / STD) @ W + B
    return list(1 / (1 + np.exp(-z)))


def p_ai(img: Image.Image) -> float:
    return float(p_ai_many([img])[0])


def lang_uz(update: Update) -> bool:
    return (update.effective_user.language_code or "uz") not in ("en",)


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


IMAGE_BUTTONS, VIDEO_BUTTONS = ("🖼 Rasm", "🖼 Image"), ("🎬 Video",)


def keyboard(uz: bool) -> ReplyKeyboardMarkup:
    image = IMAGE_BUTTONS[0] if uz else IMAGE_BUTTONS[1]
    return ReplyKeyboardMarkup([[KeyboardButton(image), KeyboardButton(VIDEO_BUTTONS[0])]], resize_keyboard=True)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    log.info("/start from user %s", update.effective_user.id)
    uz = lang_uz(update)
    await update.message.reply_text(
        "Salom! Nimani tekshiramiz? Pastdagi tugmani tanlang:\n🖼 *Rasm* — foto, fayl yoki skrinshot\n"
        f"🎬 *Video* — {VIDEO_MAX_S} soniyagacha video, AI qismlarini kesib yuboraman" if uz else
        "Hi! What should I check? Pick a button below:\n🖼 *Image* — a photo, file or screenshot\n"
        f"🎬 *Video* — a video of up to {VIDEO_MAX_S} seconds, I'll send back its AI parts",
        parse_mode="Markdown", reply_markup=keyboard(uz))


async def on_mode(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    uz = lang_uz(update)
    if update.message.text in VIDEO_BUTTONS:
        text = (f"🎬 Video yuboring ({VIDEO_MAX_S} soniyagacha, {VIDEO_MAX_MB} MB gacha). AI qismlari bo'lsa, "
                "ularni qizil ramka bilan kesib yuboraman." if uz else
                f"🎬 Send a video (up to {VIDEO_MAX_S} seconds, {VIDEO_MAX_MB} MB). If parts of it are AI, "
                "I'll send them back with a red frame.")
    else:
        text = "🖼 Rasm yuboring: foto, fayl yoki skrinshot." if uz else "🖼 Send a picture: a photo, file or screenshot."
    await update.message.reply_text(text, reply_markup=keyboard(uz))


RATE_LIMIT, RATE_WINDOW = 10, 60   # images per user per minute, so nobody can flood the bot
recent: dict[int, list[float]] = {}


def too_many(user_id: int) -> bool:
    now = time.monotonic()
    times = [t for t in recent.get(user_id, []) if now - t < RATE_WINDOW]
    recent[user_id] = times + [now]
    return len(times) >= RATE_LIMIT


async def rate_limited(update: Update) -> bool:
    user_id = update.effective_user.id
    if not too_many(user_id):
        return False
    if len(recent[user_id]) == RATE_LIMIT + 1:            # warn once, then stay silent
        await update.message.reply_text("Juda ko'p so'rov. Bir daqiqadan keyin qayta urinib ko'ring. / Too many requests, try again in a minute.")
    return True


async def on_image(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    msg = update.message
    if await rate_limited(update):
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
    await msg.reply_text(verdict(p, lang_uz(update)), parse_mode="Markdown")


def mmss(seconds: float) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


async def on_video(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    msg = update.message
    if await rate_limited(update):
        return
    uz = lang_uz(update)
    v = msg.video or msg.video_note or msg.animation or msg.document     # an animation also fills msg.document
    too_long = (f"⚠️ Video {VIDEO_MAX_S} soniyadan uzun. Hozircha {VIDEO_MAX_S} soniyagacha videolarni tekshiraman — "
                "kerakli qismini kesib yuboring." if uz else
                f"⚠️ The video is longer than {VIDEO_MAX_S} seconds. For now I check videos of up to {VIDEO_MAX_S} "
                "seconds — please cut out the part you need.")
    if (getattr(v, "duration", None) or 0) > VIDEO_MAX_S:
        await msg.reply_text(too_long)
        return
    if (v.file_size or 0) > VIDEO_MAX_MB * 1024 * 1024:
        await msg.reply_text(f"⚠️ Video {VIDEO_MAX_MB} MB dan katta. / The video is bigger than {VIDEO_MAX_MB} MB.")
        return

    progress_text = "⏳ Tahlil qilinmoqda... {}%" if uz else "⏳ Analysing... {}%"
    queued = video_lock.locked()
    status = await msg.reply_text(progress_text.format(0) if not queued else
                                  ("⏳ Navbatda, boshqa video tekshirilyapti..." if uz else "⏳ Queued, another video is being checked..."))
    loop, edits, shown = asyncio.get_running_loop(), [], [0]

    def progress(fraction: float) -> None:            # called from the worker thread
        pct = int(fraction * 100) // 20 * 20
        if pct > shown[0]:
            shown[0] = pct
            edits.append(asyncio.run_coroutine_threadsafe(status.edit_text(progress_text.format(pct)), loop))

    async with video_lock:
        with tempfile.TemporaryDirectory() as tmp:
            src = pathlib.Path(tmp) / "input.mp4"
            try:
                await (await v.get_file()).download_to_drive(src)
                if await asyncio.to_thread(video.duration_of, src) > VIDEO_MAX_S + 1:   # files carry no duration
                    await status.edit_text(too_long)
                    return
                if queued:
                    await status.edit_text(progress_text.format(0))
                times, probs, duration = await asyncio.to_thread(video.score_video, src, p_ai_many, progress)
                await asyncio.gather(*map(asyncio.wrap_future, edits), return_exceptions=True)
                segments = video.find_segments(times, probs, THRESHOLD, duration)
                kind, share = video.summarize(segments, duration)
                log.info("video %.1fs frames=%d kind=%s share=%.2f segments=%s", duration, len(probs), kind, share,
                         [(round(s.start, 1), round(s.end, 1), round(s.p, 2)) for s in segments])

                mean_pct = round(float(np.mean(probs)) * 100) if len(probs) else 0
                note = ("\n\n_Bu taxmin: video kadrma-kadr rasm detektori bilan tekshirildi, u hali AI videolarda "
                        "o'qitilmagan._" if uz else
                        "\n\n_This is an estimate: the video was checked frame by frame with the image detector, "
                        "which has not been trained on AI video yet._")
                if kind == "real":
                    text = (f"📷 *Haqiqiy video* — AI qismi topilmadi\nO'rtacha AI ehtimoli: *{mean_pct}%*" if uz else
                            f"📷 *Real video* — no AI part found\nMean P(AI): *{mean_pct}%*")
                elif kind == "whole":
                    text = (f"🤖 *Butun video AI* ({mmss(duration)})\nO'rtacha AI ehtimoli: *{mean_pct}%*" if uz else
                            f"🤖 *The whole video is AI* ({mmss(duration)})\nMean P(AI): *{mean_pct}%*")
                else:
                    shown_segs = sorted(sorted(segments, key=lambda s: -s.p)[:MAX_CLIPS], key=lambda s: s.start)
                    count = (f"{len(segments)} ta AI qism topildi" if uz else f"{len(segments)} AI part(s) found")
                    if len(segments) > MAX_CLIPS:
                        count += (f", eng kuchli {MAX_CLIPS} tasini yuboraman" if uz else f", sending the strongest {MAX_CLIPS}")
                    text = (f"🎬 *Qisman AI* — {count}\nVideoning {round(share * 100)}% qismi AI" if uz else
                            f"🎬 *Partly AI* — {count}\n{round(share * 100)}% of the video is AI")
                await status.edit_text(text + note, parse_mode="Markdown")

                if kind == "partial":
                    for i, seg in enumerate(shown_segs, 1):
                        await context.bot.send_chat_action(msg.chat_id, ChatAction.UPLOAD_VIDEO)
                        clip = pathlib.Path(tmp) / f"ai_part_{i}.mp4"
                        await asyncio.to_thread(video.cut_clip, src, seg, clip)
                        caption = (f"🤖 AI qism {i}: {mmss(seg.start)}–{mmss(seg.end)} · AI ehtimoli {round(seg.p * 100)}%"
                                   if uz else f"🤖 AI part {i}: {mmss(seg.start)}–{mmss(seg.end)} · P(AI) {round(seg.p * 100)}%")
                        with clip.open("rb") as f:
                            await msg.reply_video(f, caption=caption, supports_streaming=True)
            except Exception:
                log.exception("video failed")
                await status.edit_text("❌ Videoni o'qib bo'lmadi. Boshqa formatda yuborib ko'ring." if uz else
                                       "❌ Could not read the video. Try sending it in another format.")


def main() -> None:
    token = "".join(os.environ.get("TELEGRAM_BOT_TOKEN", "").split())   # drop spaces / line breaks from pasting
    if not token:
        raise SystemExit("Set TELEGRAM_BOT_TOKEN first (the token from @BotFather).")
    app = Application.builder().token(token).concurrent_updates(True).build()   # a long video does not hold up others
    private = filters.ChatType.PRIVATE   # ignore groups, so the bot cannot be used to spam them
    buttons = filters.Text(IMAGE_BUTTONS + VIDEO_BUTTONS)
    videos = filters.VIDEO | filters.VIDEO_NOTE | filters.ANIMATION | filters.Document.VIDEO
    app.add_handler(CommandHandler("start", start, filters=private))
    app.add_handler(MessageHandler(private & buttons, on_mode))
    app.add_handler(MessageHandler(private & videos, on_video))
    app.add_handler(MessageHandler(private & (filters.PHOTO | filters.Document.IMAGE), on_image))
    log.info("bot is running — press Ctrl+C to stop")
    try:
        app.run_polling()
    except InvalidToken:
        raise SystemExit("Telegram rejected TELEGRAM_BOT_TOKEN, get a new one from @BotFather.") from None   # its message contains the token


if __name__ == "__main__":
    main()
