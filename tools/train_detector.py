"""
Trains the "Real or AI?" detector and measures how Telegram changes the result (runs in GitHub Actions, CPU).

Detector (in the spirit of UnivFD, Ojha et al., CVPR 2023): a frozen CLIP image encoder + a linear classifier.
Data: Defactify / MS COCOAI (Roy et al., 2025): real MS COCO photos and images made from the same captions by
SD 2.1, SDXL, SD 3, DALL-E 3 and Midjourney v6.

Every picture is also passed through the Telegram simulation (tools/telegram_sim.py):
clean, tg_photo, tg_forward, screenshot.

Two detectors are trained on the same pictures:
  A  "clean-only":       trained on the original files only (what most papers do)
  B  "Telegram-aware":   trained on all four conditions
and both are tested on every condition and every generator. The gap between A and B under Telegram
conditions is the main result.

Output: bot/detector.npz (detector B, used by the bot), results.md, results.json
"""
import io
import itertools
import json
import os
import pathlib
import random
import sys
import time

import numpy as np
import torch
from datasets import load_dataset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from transformers import CLIPModel, CLIPProcessor

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from telegram_sim import CONDITIONS, apply  # noqa: E402

REPO = "Rajarshi-Roy-research/Defactify_Image_Dataset"
CLIP_NAME = os.environ.get("CLIP_MODEL", "openai/clip-vit-base-patch16")
N_TRAIN = int(os.environ.get("N_TRAIN", "2000"))     # per class (real / AI) for training
N_TEST = int(os.environ.get("N_TEST", "1000"))       # per class for testing
torch.set_num_threads(os.cpu_count() or 4)

# ---------- data ----------
cfg = json.loads(os.environ.get("DATA_CFG") or "{}")   # column names, filled in after tools/inspect_data.py
IMG_COL = cfg.get("image", "Image")
AI_COL = cfg.get("label_ai", "Label_A")              # 0 = real, 1 = AI
SRC_COL = cfg.get("label_src", "Label_B")            # 0 = real, 1..5 = generator
SRC_NAMES = cfg.get("src_names", ["real (COCO)", "SD 2.1", "SDXL", "SD 3", "DALL-E 3", "Midjourney v6"])
TRAIN_SPLIT, TEST_SPLIT = cfg.get("train_split", "train"), cfg.get("test_split", "validation")


def stream(split, n_per_class, seed):
    """Yields up to n real and n AI pictures (AI spread over the generators), read in streaming mode."""
    ds = load_dataset(REPO, split=split, streaming=True).shuffle(seed=seed, buffer_size=200)
    per_src = {s: 0 for s in range(len(SRC_NAMES))}
    cap = {0: n_per_class, **{s: n_per_class // (len(SRC_NAMES) - 1) + 1 for s in range(1, len(SRC_NAMES))}}
    for row in ds:
        s = int(row[SRC_COL]) if SRC_COL in row else (0 if int(row[AI_COL]) == 0 else 1)
        if per_src.get(s, 0) >= cap.get(s, 0):
            if all(per_src[k] >= cap[k] for k in cap):
                break
            continue
        per_src[s] = per_src.get(s, 0) + 1
        yield row[IMG_COL].convert("RGB"), int(row[AI_COL]), s
    print(split, "taken per source:", per_src)


# ---------- CLIP features ----------
model = CLIPModel.from_pretrained(CLIP_NAME).eval()
processor = CLIPProcessor.from_pretrained(CLIP_NAME)


@torch.no_grad()
def embed(images, bs=32):
    out = []
    for i in range(0, len(images), bs):
        e = model.get_image_features(**processor(images=images[i:i + bs], return_tensors="pt")).numpy()
        out.append(e / np.linalg.norm(e, axis=1, keepdims=True))
    return np.concatenate(out)


def features(split, n_per_class, seed, tag, batch=32):
    """{condition: (X, y_ai, y_src)}. Pictures are processed in small batches and not kept in memory."""
    feats = {c: [] for c in CONDITIONS}
    ys, ss, buf = [], [], []
    t = time.time()

    def flush():
        for cond in CONDITIONS:
            feats[cond].append(embed([apply(img, cond, seed=k) for k, img in buf]))
        buf.clear()

    for k, (img, a, s) in enumerate(stream(split, n_per_class, seed)):
        img.thumbnail((1536, 1536))
        buf.append((k, img)); ys.append(a); ss.append(s)
        if len(buf) == batch:
            flush()
        if k % 500 == 0:
            print(f"{tag}: {k} pictures, {time.time() - t:.0f} s", flush=True)
    if buf:
        flush()
    y, s = np.array(ys), np.array(ss)
    return {c: (np.concatenate(feats[c]), y, s) for c in CONDITIONS}


train = features(TRAIN_SPLIT, N_TRAIN, 1, "train")
test = features(TEST_SPLIT, N_TEST, 2, "test")

# ---------- detectors ----------
def fit(conds):
    X = np.concatenate([train[c][0] for c in conds]); y = np.concatenate([train[c][1] for c in conds])
    mean, std = X.mean(0), X.std(0) + 1e-6
    clf = LogisticRegression(C=1.0, max_iter=3000).fit((X - mean) / std, y)
    return clf, mean, std


def score(det, cond):
    clf, mean, std = det
    X, y, s = test[cond]
    p = clf.predict_proba((X - mean) / std)[:, 1]
    row = {"acc": accuracy_score(y, p >= 0.5), "auc": roc_auc_score(y, p)}
    real = s == 0
    for k, name in enumerate(SRC_NAMES[1:], start=1):        # per generator: that generator vs the real photos
        m = (s == k) | real
        if (s == k).any():
            row[name] = accuracy_score(y[m], p[m] >= 0.5)
    row["real photos"] = accuracy_score(y[real], p[real] >= 0.5)
    return row


A = fit(["clean"])
B = fit(CONDITIONS)
results = {"A clean-only": {c: score(A, c) for c in CONDITIONS}, "B Telegram-aware": {c: score(B, c) for c in CONDITIONS}}

# ---------- save ----------
clf, mean, std = B
pathlib.Path("bot").mkdir(exist_ok=True)
np.savez("bot/detector.npz", coef=clf.coef_[0], intercept=clf.intercept_[0], mean=mean, std=std, threshold=0.5,
         clip_model=CLIP_NAME)
json.dump(results, open("results.json", "w"), indent=1)

cols = ["acc", "auc"] + SRC_NAMES[1:] + ["real photos"]
md = [f"# Real or AI? — detector results\n\nCLIP: `{CLIP_NAME}` (frozen) + logistic regression. "
      f"Data: Defactify / MS COCOAI, {N_TRAIN} real + {N_TRAIN} AI pictures for training, "
      f"{N_TEST} + {N_TEST} for testing (separate split).\n"]
for name, rows in results.items():
    md.append(f"\n## Detector {name}\n\n| test condition | " + " | ".join(cols) + " |\n|" + "---|" * (len(cols) + 1))
    for cond, r in rows.items():
        md.append(f"| {cond} | " + " | ".join(f"{r.get(c, float('nan')):.3f}" for c in cols) + " |")
md.append("\nPer-generator columns: accuracy on that generator's pictures together with the real test photos.")
open("results.md", "w").write("\n".join(md) + "\n")
print("\n".join(md))
