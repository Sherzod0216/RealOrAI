# Real or AI?

Computer Vision course project (Sherzod Bo'taboyev, CAU): detecting AI-generated images **after they pass through
Telegram** (compression, forwarding, screenshots), with a CLIP-based detector and a Telegram bot demo
([@realorai_detector_bot](https://t.me/realorai_detector_bot)).

**Paper:** [paper/main.pdf](paper/main.pdf) (LaTeX source in `paper/`) · **Slides:** [presentation/RealOrAI_slides.pdf](presentation/RealOrAI_slides.pdf) · **Poster:** [poster/RealOrAI_poster.pdf](poster/RealOrAI_poster.pdf)

## What was done

1. **Telegram simulation** (`tools/telegram_sim.py`): every picture is also turned into a Telegram photo, a forwarded
   photo and a phone screenshot of a chat.
2. **Detector** (`tools/train_detector.py`): frozen CLIP ViT-B/16 + logistic regression, trained on real MS COCO photos
   and images from SD 2.1, SDXL, SD 3, DALL-E 3 and Midjourney v6 (Defactify / MS COCOAI).
   Two versions with the same data: **A** trained on clean files only, **B** trained on clean + Telegram conditions.
3. **Evaluation** on a separate split (1000 real + 1005 AI images), every condition and every generator.
4. **Telegram bot** (`bot/`) using detector B, for images and videos of up to a minute.

![examples](paper/figures/conditions.png)

## Main result

| test condition | A clean-only acc / AUC | B Telegram-aware acc / AUC |
|---|---|---|
| clean | 0.969 / 0.996 | 0.960 / 0.992 |
| Telegram photo | 0.965 / 0.995 | 0.957 / 0.991 |
| forwarded | 0.963 / 0.994 | 0.954 / 0.991 |
| screenshot | 0.715 / 0.782 | **0.878 / 0.950** |

Telegram compression barely hurts the CLIP detector; screenshots do, and training on simulated Telegram conditions
recovers most of the loss. Full per-generator results: [results.md](results.md).

![accuracy](paper/figures/accuracy.png)

## Files

| folder | what |
|---|---|
| `tools/telegram_sim.py` | simulates what Telegram does to a picture (photo compression, forwarding, screenshot) |
| `tools/train_detector.py` | CLIP + logistic regression; trains detectors A and B, tests both on every condition |
| `tools/make_figures.py` | figures for the paper |
| `bot/bot.py`, `bot/video.py` | the Telegram bot (uses `bot/detector.npz`) |
| `.github/workflows/` | training runs in GitHub Actions (no GPU needed) |
| `paper/` | the paper (LaTeX + PDF) |
| `presentation/` | the final presentation (7 slides, PDF) |
| `poster/` | one-page poster (A1, PDF) |

## Reproduce

- Train: Actions tab > *Train detector* > Run workflow (CPU, about 1-2 hours). It writes `bot/detector.npz`,
  `results.md` and `results.json`.
- Bot: `pip install -r bot/requirements.txt`, set `TELEGRAM_BOT_TOKEN`, then `python bot/bot.py`.
- Paper: `cd paper && tectonic main.tex`.
