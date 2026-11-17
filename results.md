# Real or AI? — detector results

CLIP: `openai/clip-vit-base-patch16` (frozen) + logistic regression. Data: Defactify / MS COCOAI, 2000 real + 2000 AI pictures for training, 1000 + 1000 for testing (separate split).


## Detector A clean-only

| test condition | acc | auc | SD 2.1 | SDXL | SD 3 | DALL-E 3 | Midjourney v6 | real photos |
|---|---|---|---|---|---|---|---|---|
| clean | 0.969 | 0.996 | 0.968 | 0.973 | 0.972 | 0.973 | 0.968 | 0.971 |
| tg_photo | 0.965 | 0.995 | 0.961 | 0.968 | 0.967 | 0.969 | 0.963 | 0.966 |
| tg_forward | 0.963 | 0.994 | 0.963 | 0.971 | 0.967 | 0.973 | 0.965 | 0.970 |
| screenshot | 0.715 | 0.782 | 0.715 | 0.732 | 0.719 | 0.674 | 0.684 | 0.700 |

## Detector B Telegram-aware

| test condition | acc | auc | SD 2.1 | SDXL | SD 3 | DALL-E 3 | Midjourney v6 | real photos |
|---|---|---|---|---|---|---|---|---|
| clean | 0.960 | 0.992 | 0.960 | 0.969 | 0.965 | 0.970 | 0.962 | 0.968 |
| tg_photo | 0.957 | 0.991 | 0.956 | 0.967 | 0.963 | 0.966 | 0.958 | 0.964 |
| tg_forward | 0.954 | 0.991 | 0.959 | 0.974 | 0.965 | 0.974 | 0.964 | 0.974 |
| screenshot | 0.878 | 0.950 | 0.880 | 0.900 | 0.890 | 0.894 | 0.868 | 0.891 |

Per-generator columns: accuracy on that generator's pictures together with the real test photos.
