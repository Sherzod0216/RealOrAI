# Real or AI?

Computer Vision course project (Sherzod Bo'taboyev, CAU): detecting AI-generated images **after they pass through
Telegram** (compression, forwarding, screenshots), with a CLIP-based detector and a Telegram bot demo.

| folder | what |
|---|---|
| `tools/telegram_sim.py` | simulates what Telegram does to a picture (photo compression, forwarding, screenshot) |
| `tools/train_detector.py` | CLIP + logistic regression; trains a clean-only and a Telegram-aware detector, tests both on every condition |
| `bot/bot.py` | the Telegram bot (uses `bot/detector.npz`) |
| `.github/workflows/` | training runs in GitHub Actions (no GPU needed) |

Run the bot: `pip install -r bot/requirements.txt`, set `TELEGRAM_BOT_TOKEN`, then `python bot/bot.py`.

Data: Defactify / MS COCOAI (real MS COCO + SD 2.1, SDXL, SD 3, DALL-E 3, Midjourney v6).
