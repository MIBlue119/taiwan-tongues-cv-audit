#!/usr/bin/env python3
"""Pick a few TT / Common Voice clip pairs for the report page: copy the audio, draw spectrograms.

For each pair (same Common Voice filename) it writes to <out>/audio/:
  <id>_tt.mp3, <id>_cv.mp3            the two files as they are on disk (no re-encoding)
  <id>_tt.png, <id>_cv.png            log-power STFT spectrograms (dB; scipy.signal.stft, n_fft 1024, hop 256)
  <id>_diff.png                       |S_tt - S_cv| in dB, same colour scale -> all-black if identical
and <out>/listen.json with md5/sha256, duration, sample rate, sentence and client_id of each pair.

Ten pairs are chosen deterministically from data/sample/manifest_A.csv: zh-TW 48 kHz, zh-TW 32 kHz,
one from the Taiwan-Tongues test split, two zh-CN, one long clip, plus four more random zh-TW clips. Seed 20251203.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess

import matplotlib
import numpy as np
import pandas as pd
from scipy.signal import stft

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEED = 20251203


def probe(path):
    o = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                        "stream=sample_rate,bit_rate,duration", "-of", "json", path], capture_output=True, text=True).stdout
    s = json.loads(o)["streams"][0]
    return int(s["sample_rate"]), int(s.get("bit_rate", 0)), float(s.get("duration", 0))


def load(path):
    """Decode with ffmpeg to float32 mono at the file's native sample rate (no librosa/numba needed)."""
    sr = probe(path)[0]
    p = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(sr), "pipe:1"],
                       stdout=subprocess.PIPE, check=True)
    return np.frombuffer(p.stdout, dtype=np.float32), sr


def spec_db(y, sr, n_fft=1024, hop=256):
    f, t, Z = stft(y, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, boundary=None, padded=False)
    S = 10 * np.log10(np.maximum(np.abs(Z) ** 2, 1e-12))
    return S, (f, t)


def draw(S, axes, out, title, vmin=-80, vmax=40, cmap="magma"):
    f, t = axes
    fig, ax = plt.subplots(figsize=(7, 2.6), dpi=110)
    img = ax.pcolormesh(t, f, S, shading="auto", cmap=cmap, vmin=vmin, vmax=vmax, rasterized=True)
    ax.set_title(title, fontsize=10, loc="left")
    ax.set_ylim(0, min(f[-1], 12000))
    ax.set_ylabel("Hz"); ax.set_xlabel("s")
    fig.colorbar(img, ax=ax, format="%+.0f dB", pad=0.01)
    fig.tight_layout()
    fig.savefig(out); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", default="data/sample")
    ap.add_argument("--out", default="site")
    ap.add_argument("--n-extra", type=int, default=4, help="additional random zh-TW pairs")
    a = ap.parse_args()
    rng = random.Random(SEED)
    man = pd.read_csv(os.path.join(a.sample, "manifest_A.csv"), dtype=str, keep_default_na=False)
    man = man[(man.cv_path != "") & (man.tt_path != "")]

    # categorise by sample rate (probe is cheap on ~4k files but we only need a subset: sample 400)
    cand = man.sample(n=min(400, len(man)), random_state=SEED).copy()
    cand["sr"] = [probe(os.path.join(a.sample, p))[0] for p in cand.tt_path]
    cand["dur"] = [probe(os.path.join(a.sample, p))[2] for p in cand.tt_path]

    picks = []
    def take(df, label):
        df = df[~df.key.isin([p[1].key for p in picks])]
        if len(df):
            picks.append((label, df.sort_values("key").iloc[rng.randrange(len(df))]))
    take(cand[(cand.locale == "zh-TW") & (cand.sr == 48000) & (cand.tt_split == "train")], "zh-TW · 48 kHz · train")
    take(cand[(cand.locale == "zh-TW") & (cand.sr == 32000)], "zh-TW · 32 kHz · train")
    take(cand[(cand.locale == "zh-TW") & (cand.tt_split == "test")], "zh-TW · test split")
    take(cand[(cand.locale == "zh-CN")], "zh-CN")
    take(cand[(cand.locale == "zh-CN")], "zh-CN")
    take(cand[(cand.locale == "zh-TW") & (cand.dur > 6)], "zh-TW · 長句")
    for _ in range(a.n_extra):
        take(cand[cand.locale == "zh-TW"], "zh-TW")

    adir = os.path.join(a.out, "audio"); os.makedirs(adir, exist_ok=True)
    items = []
    for i, (label, r) in enumerate(picks, 1):
        pid = f"ex{i:02d}"
        tt_src, cv_src = os.path.join(a.sample, r.tt_path), os.path.join(a.sample, r.cv_path)
        rec = {"id": pid, "label": label, "cv_filename": r.cv_filename, "tt_key": r.key, "tt_split": r.tt_split,
               "sentence": r.sentence, "client_id": r.client_id}
        for side, src in (("tt", tt_src), ("cv", cv_src)):
            dst = os.path.join(adir, f"{pid}_{side}.mp3"); shutil.copyfile(src, dst)
            b = open(src, "rb").read()
            sr, br, dur = probe(src)
            rec[side] = {"file": f"audio/{pid}_{side}.mp3", "bytes": len(b), "md5": hashlib.md5(b).hexdigest(),
                         "sha256": hashlib.sha256(b).hexdigest(), "sample_rate": sr, "bit_rate": br, "duration": round(dur, 2)}
        y1, sr1 = load(tt_src); y2, sr2 = load(cv_src)
        S1, ax1 = spec_db(y1, sr1); S2, ax2 = spec_db(y2, sr2)
        draw(S1, ax1, os.path.join(adir, f"{pid}_tt.png"), f"Taiwan-Tongues  {r.key}.mp3")
        draw(S2, ax2, os.path.join(adir, f"{pid}_cv.png"), f"Common Voice  {r.cv_filename}")
        if S1.shape == S2.shape and sr1 == sr2:
            D = np.abs(S1 - S2); diff_max = float(D.max())
            pcm_equal = bool(len(y1) == len(y2) and np.array_equal(y1, y2))
        else:
            n = min(S1.shape[1], S2.shape[1]); D = np.abs(S1[:, :n] - S2[:, :n]); diff_max = float("nan"); pcm_equal = False
        draw(D, (ax1[0], ax1[1][:D.shape[1]]), os.path.join(adir, f"{pid}_diff.png"), f"|Taiwan-Tongues - Common Voice|  max diff {diff_max:.2f} dB", vmin=0, vmax=40, cmap="gray_r")
        rec["identical_bytes"] = rec["tt"]["sha256"] == rec["cv"]["sha256"]
        rec["identical_pcm"] = pcm_equal
        rec["spectrogram_max_abs_diff_db"] = diff_max
        items.append(rec)
        print(pid, label, r.cv_filename, "identical_bytes=", rec["identical_bytes"], "pcm=", pcm_equal, "maxdiff=", diff_max)
    json.dump(items, open(os.path.join(a.out, "listen.json"), "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
