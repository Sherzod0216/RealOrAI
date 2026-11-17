"""
What happens to a picture on its way through Telegram, simulated with Pillow.

  clean       the original file
  tg_photo    sent as a "photo": longest side at most 1280 px, re-saved as JPEG (quality about 80-90)
  tg_forward  the same photo forwarded / re-sent again: a second JPEG step at a lower size
  screenshot  someone takes a phone screenshot of the picture in a chat and sends that:
              the picture is scaled into a phone screen with chat bars around it, then sent as a photo

Telegram does not publish its exact settings; the numbers below are typical values measured on
photos received through Telegram and are randomised a little so the detector does not learn one fixed setting.
"""
import io
import random

from PIL import Image, ImageDraw

CONDITIONS = ["clean", "tg_photo", "tg_forward", "screenshot"]


def _jpeg(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=quality, optimize=True)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _fit(img: Image.Image, max_side: int) -> Image.Image:
    w, h = img.size
    s = max_side / max(w, h)
    return img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC) if s < 1 else img


def tg_photo(img: Image.Image, rnd: random.Random) -> Image.Image:
    return _jpeg(_fit(img, 1280), rnd.randint(78, 90))


def tg_forward(img: Image.Image, rnd: random.Random) -> Image.Image:
    once = tg_photo(img, rnd)
    return _jpeg(_fit(once, rnd.choice([1280, 960, 800])), rnd.randint(70, 85))


def screenshot(img: Image.Image, rnd: random.Random) -> Image.Image:
    W, H = 1080, rnd.choice([2340, 2400, 2220])                     # common phone screens
    bg = rnd.choice([(14, 22, 33), (255, 255, 255), (231, 235, 240), (24, 24, 24)])
    screen = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(screen)
    bar = (36, 47, 61) if sum(bg) < 200 else (82, 136, 193)
    d.rectangle([0, 0, W, 220], fill=bar)                            # status + chat title bar
    d.rectangle([0, H - 170, W, H], fill=bar)                        # message input bar
    pic = _fit(img.convert("RGB"), rnd.randint(780, 1000))
    x = rnd.randint(20, W - pic.width - 20) if pic.width < W - 40 else 20
    y = rnd.randint(260, max(261, H - 200 - pic.height))
    screen.paste(pic, (x, y))
    return tg_photo(screen, rnd)


def apply(img: Image.Image, condition: str, seed: int = 0) -> Image.Image:
    rnd = random.Random(seed)
    img = img.convert("RGB")
    if condition == "clean":
        return img
    if condition == "tg_photo":
        return tg_photo(img, rnd)
    if condition == "tg_forward":
        return tg_forward(img, rnd)
    if condition == "screenshot":
        return screenshot(img, rnd)
    raise ValueError(condition)
