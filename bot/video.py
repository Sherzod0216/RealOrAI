"""
Video part of the "Real or AI?" bot: finds which parts of a short video look AI-generated and cuts them out.

How it works:
  1. Takes SAMPLE_FPS frames per second and scores each one with the image detector (P(AI) per frame).
  2. Smooths the scores over SMOOTH_S seconds, so one odd frame does not make a segment.
  3. Joins the frames above the threshold into segments (gaps up to MERGE_GAP_S are closed, segments shorter
     than MIN_SEG_S are dropped).
  4. Cuts each segment into its own clip with a red frame and "AI 91%" drawn on it (ffmpeg from imageio-ffmpeg).
"""
import subprocess
from dataclasses import dataclass

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image

SAMPLE_FPS = 2
SMOOTH_S = 2.0
MERGE_GAP_S = 1.0
MIN_SEG_S = 1.0
WHOLE_SHARE = 0.9   # at least this share of the video is AI -> "the whole video is AI"
MAX_SIDE = 1280     # clips are scaled down to this, so they stay small enough to send
RED, WHITE = (40, 40, 230), (255, 255, 255)   # BGR


@dataclass
class Segment:
    start: float   # seconds
    end: float
    p: float       # mean P(AI) of the frames inside


def _fps(cap) -> float:
    fps = cap.get(cv2.CAP_PROP_FPS)
    return fps if 1 <= fps <= 240 else 25.0   # some files report 0 or nonsense


def duration_of(path) -> float:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("cannot open video")
    seconds = cap.get(cv2.CAP_PROP_FRAME_COUNT) / _fps(cap)
    cap.release()
    return seconds


def score_video(path, score, progress=None, batch=16):
    """Scores SAMPLE_FPS frames per second with score(list of images) -> list of P(AI).
    Returns (times, P(AI) per sampled frame, duration in seconds)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("cannot open video")
    fps, total = _fps(cap), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, round(fps / SAMPLE_FPS))
    times, probs, pending = [], [], []
    i = 0
    while cap.grab():
        if i % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                times.append(i / fps)
                pending.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            if len(pending) == batch:   # score in batches, so a long video never sits in memory as images
                probs += score(pending)
                pending = []
                if progress and total:
                    progress(min(i / total, 1.0))
        i += 1
    cap.release()
    if pending:
        probs += score(pending)
    return np.array(times), np.array(probs, dtype=float), i / fps


def find_segments(times, probs, threshold, duration) -> list[Segment]:
    if len(probs) == 0:
        return []
    k = max(1, round(SMOOTH_S * SAMPLE_FPS))
    smooth = np.convolve(np.pad(probs, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")
    half = 0.5 / SAMPLE_FPS   # each sampled frame stands for this much time on both sides
    runs = []                 # [start, end, raw P(AI) of the frames inside]
    for t, s, p in zip(times, smooth, probs):
        if s < threshold:
            continue
        if runs and t - half - runs[-1][1] <= MERGE_GAP_S:
            runs[-1][1] = t + half
            runs[-1][2].append(p)
        else:
            runs.append([max(0.0, t - half), t + half, [p]])
    segs = [Segment(a, min(b, duration), float(np.mean(ps))) for a, b, ps in runs]
    return [s for s in segs if s.end - s.start >= MIN_SEG_S]


def summarize(segments: list[Segment], duration: float) -> tuple[str, float]:
    """Returns ("real" | "partial" | "whole", share of the video that is AI)."""
    share = sum(s.end - s.start for s in segments) / duration if duration else 0.0
    if not segments:
        return "real", 0.0
    return ("whole" if share >= WHOLE_SHARE else "partial"), share


def mark(frame, p: float) -> None:
    """Draws a red frame and an "AI 91%" label onto the picture (in place)."""
    h, w = frame.shape[:2]
    t = max(4, round(min(w, h) / 60))
    cv2.rectangle(frame, (t // 2, t // 2), (w - 1 - t // 2, h - 1 - t // 2), RED, t)
    label, font = f"AI {round(p * 100)}%", cv2.FONT_HERSHEY_SIMPLEX
    size, thick = min(w, h) / 450, max(2, round(min(w, h) / 250))
    (tw, th), base = cv2.getTextSize(label, font, size, thick)
    x, y, pad = 2 * t, 2 * t, max(4, th // 3)
    cv2.rectangle(frame, (x, y), (x + tw + 2 * pad, y + th + base + 2 * pad), RED, -1)
    cv2.putText(frame, label, (x + pad, y + pad + th), font, size, WHITE, thick, cv2.LINE_AA)


def cut_clip(src, seg: Segment, out) -> None:
    """Writes seg of src to out (H.264 mp4, with the original sound if there is any), marked with mark()."""
    cap = cv2.VideoCapture(str(src))
    fps = _fps(cap)
    first, last = round(seg.start * fps), round(seg.end * fps)
    for _ in range(first):          # read up to the start: exact, and cheap for videos of a minute
        if not cap.grab():
            break
    ok, frame = cap.read()
    if not ok:
        raise ValueError("segment is past the end of the video")
    h, w = frame.shape[:2]
    scale = min(1.0, MAX_SIDE / max(w, h))
    size = (int(w * scale) // 2 * 2, int(h * scale) // 2 * 2)   # H.264 needs even sides
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}", "-r", f"{fps:.3f}", "-i", "-",
           "-ss", f"{seg.start:.3f}", "-t", f"{seg.end - seg.start:.3f}", "-i", str(src),
           "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", "-movflags", "+faststart", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for _ in range(first, last):
            if not ok:
                break
            if size != (w, h):
                frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            mark(frame, seg.p)
            proc.stdin.write(frame.tobytes())
            ok, frame = cap.read()
    finally:
        cap.release()
        proc.stdin.close()
        err = proc.stderr.read().decode(errors="replace")
        proc.wait()
    if proc.returncode:
        raise RuntimeError(f"ffmpeg failed: {err[-500:]}")
