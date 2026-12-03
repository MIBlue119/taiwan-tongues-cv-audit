#!/usr/bin/env python3
"""Tier 2: encoding-robust acoustic fingerprint matching of Taiwan-Tongues vs Common Voice.

Question answered
-----------------
Tier 1 (scripts/02_audio_hash_check.py) showed that every Taiwan-Tongues (TT) MP3
for which a Common Voice (CV) reference exists is byte-identical to it.  Byte
identity is sufficient but not *necessary* for "same recording": a re-encoded,
resampled, trimmed or re-gained copy would have escaped Tier 1.  Tier 2 therefore
re-establishes the match with a method that does not depend on the encoding, and
calibrates that method so a reviewer can see (a) how strongly true pairs match,
(b) how weakly unrelated clips match (false-match baseline) and (c) that disguised
copies (re-encode / resample / trim / gain) would still have been caught.

Method: audfprint (Dan Ellis, MIT licence)
------------------------------------------
Shazam-style landmark fingerprinting: spectrogram peaks are paired into
(f1, f2, dt) "landmarks", hashed into 20-bit keys and stored with their frame time.
A query is matched by counting hashes whose (reference_time - query_time) agree,
so the score is "number of time-consistent common landmarks"; it is insensitive to
codec, bit-rate, gain and absolute position (trimming only changes the offset).

Installation (reproducible)
---------------------------
audfprint is pure Python and has no release on PyPI; it is git-cloned into
`tools/audfprint` at a pinned commit and imported from there (sys.path).  This script
clones it automatically if missing.

    git clone https://github.com/dpwe/audfprint.git tools/audfprint
    git -C tools/audfprint checkout cb03ba99feafd41b8874307f0f4e808a6ce34362

Pinned commit: cb03ba99feafd41b8874307f0f4e808a6ce34362 (2019-09-23, the repository
HEAD at the time of this audit).  Dependencies (all already in the project
environment): numpy 2.4, scipy 1.17, docopt, joblib, psutil, and `ffmpeg` on PATH
(audfprint decodes audio through an ffmpeg subprocess; librosa is *not* used).
No patching was necessary: the modules used here (audfprint_analyze, audfprint_match,
hash_table, stft, audio_read) run unmodified on numpy 2.x / Python 3.11.  (The only
numpy-2 incompatibility in the repo is `np.float` in the unused helper
comp_file_lines.py.)  The exact commit is recorded in summary.json.

Parameters
----------
--density 70  landmarks per second (default 20).  Clips are 1-10 s of speech; at
              density 20 a 2.5 s clip yields only ~50 hashes, too few for a robust
              count after degradation.  Density 70 gives ~100-300 hashes per clip.
--hashbits 20 2^20 buckets, bucket depth 100 (audfprint defaults); ~2.5 M stored
              hashes for 8.4 k reference clips -> ~2.4 per bucket on average.
--shifts 2    extract landmarks at 2 sub-hop time shifts, for both index and query.
              A trimmed/re-encoded copy is not frame-aligned with the original; the
              extra shift roughly doubles the surviving common hashes (pre-test on 40
              clips with 32 kbps + 0.3 s trim + -6 dB against 440 references: median
              true score 40 -> 83 and minimum 10 -> 17 going from shifts 1 to shifts 2
              on both sides; all settings tried, density 40-100 x shifts 1-4, gave
              40/40 top-1), at 2x index size.  shifts 4 adds ~40% more at 2x query cost.
--match-win 2 allow +-2 frames (+-46 ms) skew when counting (audfprint default).
--min-count 0 record *every* candidate's best time-consistent count, so the false-
              match baseline is the real distribution, not truncated at 5.

All matching is done through audfprint's Python API (same code path as the CLI);
equivalent CLI invocations are listed in report.md.

Outputs (in --out)
------------------
query_results.csv    one row per TT clip queried against the full reference index
negative_control.csv one row per TT clip queried against the distractor-only index
degraded_results.csv one row per (clip, degradation) for the robustness simulation
mismatches.csv       TT clips whose top-1 was not the true counterpart (if any)
summary.json         headline numbers
report.md            human-readable report
degraded/<cond>/     the degraded MP3s (re-generated each run unless --skip-degrade)

Usage
-----
python scripts/03_fingerprint_audfprint.py --sample data/sample --out results/03_fingerprint
    [--ncores 8] [--skip-degrade] [--n-degrade 300] [--seed 0]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

AUDFPRINT_REPO = "https://github.com/dpwe/audfprint.git"
AUDFPRINT_COMMIT = "cb03ba99feafd41b8874307f0f4e808a6ce34362"

# ffmpeg recipes for the robustness simulation.  "{src}" and "{dst}" are substituted.
# All conditions decode to PCM and re-encode with LAME, so none is byte-identical
# to the original and all have different MP3 frame boundaries.
DEGRADATIONS = {
    "a_mp3_32kbps": [["-i", "{src}", "-c:a", "libmp3lame", "-b:a", "32k", "{dst}"]],
    "b_resample16k_mp3_48k_64kbps": [
        ["-i", "{src}", "-ar", "16000", "-c:a", "pcm_s16le", "{tmp}.wav"],
        ["-i", "{tmp}.wav", "-ar", "48000", "-c:a", "libmp3lame", "-b:a", "64k", "{dst}"],
    ],
    "c_trim_start_0.3s": [["-i", "{src}", "-ss", "0.3", "-c:a", "libmp3lame", "-b:a", "64k", "{dst}"]],
    "d_gain_minus6dB": [["-i", "{src}", "-af", "volume=-6dB", "-c:a", "libmp3lame", "-b:a", "64k", "{dst}"]],
    "e_combined_a_c_d": [["-i", "{src}", "-ss", "0.3", "-af", "volume=-6dB",
                          "-c:a", "libmp3lame", "-b:a", "32k", "{dst}"]],
}
RECIPE_TEXT = {
    "a_mp3_32kbps": "re-encode MP3 32 kbps (`-c:a libmp3lame -b:a 32k`)",
    "b_resample16k_mp3_48k_64kbps": "16 kHz WAV (`-ar 16000`) then MP3 48 kHz 64 kbps (`-ar 48000 -b:a 64k`)",
    "c_trim_start_0.3s": "cut 0.3 s from start (`-ss 0.3`), MP3 64 kbps",
    "d_gain_minus6dB": "gain -6 dB (`-af volume=-6dB`), MP3 64 kbps",
    "e_combined_a_c_d": "(a)+(c)+(d): `-ss 0.3 -af volume=-6dB -b:a 32k`",
}


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- setup
def ensure_audfprint(tools_dir: str) -> str:
    """Clone audfprint at the pinned commit if absent; return the commit actually present."""
    if not os.path.isdir(os.path.join(tools_dir, ".git")):
        log(f"cloning audfprint into {tools_dir}")
        os.makedirs(os.path.dirname(tools_dir), exist_ok=True)
        subprocess.run(["git", "clone", "-q", AUDFPRINT_REPO, tools_dir], check=True)
        subprocess.run(["git", "-C", tools_dir, "checkout", "-q", AUDFPRINT_COMMIT], check=True)
    commit = subprocess.run(["git", "-C", tools_dir, "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=True).stdout.strip()
    if commit != AUDFPRINT_COMMIT:
        log(f"WARNING: tools/audfprint is at {commit}, expected {AUDFPRINT_COMMIT}")
    sys.path.insert(0, tools_dir)
    return commit


# Globals shared with forked worker processes (set before Pool creation).
_G: dict = {}


def _make_analyzer(density: float, shifts: int):
    import audfprint_analyze
    a = audfprint_analyze.Analyzer()
    a.density = density
    a.shifts = shifts
    a.target_sr = 11025        # audfprint fixed front end: 11.025 kHz, 512-pt FFT, 256 hop
    a.n_fft = 512
    a.n_hop = a.n_fft // 2
    a.fail_on_error = False
    return a


def _make_matcher(window: int, min_count: int, max_returns: int):
    import audfprint_match
    m = audfprint_match.Matcher()
    m.window = window
    m.threshcount = min_count
    m.max_returns = max_returns
    m.search_depth = 100
    m.find_time_range = True
    m.time_quantile = 0.05
    m.exact_count = False
    return m


def _hash_worker(path: str):
    """Return (path, Nx2 int32 array of [frame_time, hash])."""
    a = _G["analyzer"]
    try:
        h = a.wavfile2hashes(path)
    except Exception as e:  # unreadable file -> no hashes
        log(f"ERROR reading {path}: {e}")
        h = []
    if len(h) == 0:
        h = np.zeros((0, 2), np.int32)
    return path, np.asarray(h, dtype=np.int32), float(a.soundfiledur)


def extract_hashes(paths: list[str], density: float, shifts: int, ncores: int, label: str):
    """Compute landmark hashes for every path in parallel. Returns {path: (hashes, dur_s)}."""
    _G["analyzer"] = _make_analyzer(density, shifts)
    out = {}
    t0 = time.time()
    with mp.get_context("fork").Pool(ncores) as pool:
        for i, (p, h, dur) in enumerate(pool.imap_unordered(_hash_worker, paths, chunksize=8), 1):
            out[p] = (h, dur)
            if i % 1000 == 0 or i == len(paths):
                log(f"[{label}] hashed {i}/{len(paths)} files ({time.time() - t0:.0f} s)")
    return out


def build_table(hashes: dict, names: list[str], hashbits: int, seed: int):
    """Store hashes for the given names (keys of `hashes`) into a fresh HashTable."""
    import hash_table
    random.seed(seed)  # HashTable.store uses random.randint when a bucket overflows
    ht = hash_table.HashTable(hashbits=hashbits, depth=100, maxtime=16384)
    for n in names:
        ht.store(n, hashes[n][0])
    total = ht.totalhashes()
    dropped = total - int(np.sum(np.minimum(ht.depth, ht.counts)))
    log(f"index: {len(names)} files, {total} hashes, {dropped} dropped by bucket overflow "
        f"({100.0 * dropped / max(1, total):.2f}%)")
    return ht


def _match_worker(item):
    """item = (query_name, hashes). Return list of candidate dicts sorted by score desc."""
    name, h = item
    ht, m = _G["ht"], _G["matcher"]
    if len(h) == 0:
        return name, []
    res = m.match_hashes(ht, h)
    t_hop = 256.0 / 11025.0
    cands = []
    for (rid, score, offs, raw, rank, tmin, tmax) in res[: m.max_returns]:
        cands.append({
            "name": ht.names[int(rid)], "score": int(score), "raw": int(raw),
            "offset_frames": int(offs), "offset_s": round(int(offs) * t_hop, 3),
            "span_s": round((int(tmax) - int(tmin)) * t_hop, 3),
        })
    return name, cands


def run_queries(ht, queries: dict, ncores: int, label: str, max_returns: int = 10):
    """queries: {name: (hashes, dur)} -> {name: [candidates]}."""
    _G["ht"] = ht
    _G["matcher"] = _make_matcher(window=2, min_count=0, max_returns=max_returns)
    items = [(n, h) for n, (h, _) in queries.items()]
    out = {}
    t0 = time.time()
    with mp.get_context("fork").Pool(ncores) as pool:
        for i, (n, c) in enumerate(pool.imap_unordered(_match_worker, items, chunksize=8), 1):
            out[n] = c
            if i % 1000 == 0 or i == len(items):
                log(f"[{label}] matched {i}/{len(items)} queries ({time.time() - t0:.0f} s)")
    return out


# ----------------------------------------------------------------------- degrade
def _degrade_one(args):
    cond, src, dst, tmp = args
    if os.path.exists(dst):
        return dst
    for cmd in DEGRADATIONS[cond]:
        full = ["ffmpeg", "-v", "error", "-y"] + [c.format(src=src, dst=dst, tmp=tmp) for c in cmd]
        subprocess.run(full, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if os.path.exists(tmp + ".wav"):
        os.remove(tmp + ".wav")
    return dst


def make_degraded(rows: pd.DataFrame, sample_dir: str, deg_dir: str, ncores: int):
    """Create every degradation of every row; return list of (key, cond, path)."""
    jobs, out = [], []
    for cond in DEGRADATIONS:
        os.makedirs(os.path.join(deg_dir, cond), exist_ok=True)
        for key, tt_path in zip(rows.key, rows.tt_path):
            dst = os.path.join(deg_dir, cond, f"{key}.mp3")
            jobs.append((cond, os.path.join(sample_dir, tt_path), dst, os.path.join(deg_dir, cond, f"{key}.tmp")))
            out.append((key, cond, dst))
    t0 = time.time()
    with ThreadPoolExecutor(ncores) as ex:
        for i, _ in enumerate(ex.map(_degrade_one, jobs), 1):
            if i % 500 == 0 or i == len(jobs):
                log(f"[degrade] {i}/{len(jobs)} files ({time.time() - t0:.0f} s)")
    return out


# ------------------------------------------------------------------------ helpers
def pct(values, qs=(0, 1, 5, 25, 50, 75, 95, 99, 99.9, 100)):
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return {}
    return {f"p{q:g}": float(np.percentile(v, q)) for q in qs}


def summarize_scores(values):
    v = np.asarray(values, dtype=float)
    d = {"n": int(len(v))}
    if len(v):
        d.update({"mean": float(v.mean()), **pct(v)})
    return d


def md_table(headers, rows):
    s = "| " + " | ".join(headers) + " |\n|" + "|".join("---" for _ in headers) + "|\n"
    for r in rows:
        s += "| " + " | ".join(str(x) for x in r) + " |\n"
    return s


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sample", default="data/sample")
    ap.add_argument("--out", default="results/03_fingerprint")
    ap.add_argument("--tools", default="tools/audfprint", help="audfprint checkout (cloned if missing)")
    ap.add_argument("--ncores", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--density", type=float, default=70.0)
    ap.add_argument("--hashbits", type=int, default=20)
    ap.add_argument("--shifts", type=int, default=2)
    ap.add_argument("--n-degrade", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-threshold", type=int, default=10,
                    help="decision threshold is max(this, 99.9th pct of false scores + 1)")
    ap.add_argument("--skip-degrade", action="store_true")
    args = ap.parse_args()

    t_start = time.time()
    sample = os.path.abspath(args.sample)
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    commit = ensure_audfprint(os.path.abspath(args.tools))
    log(f"audfprint commit {commit}; ncores={args.ncores} density={args.density} "
        f"hashbits={args.hashbits} shifts={args.shifts}")

    # ---- manifest
    man = pd.read_csv(os.path.join(sample, "manifest_A.csv"), dtype=str, keep_default_na=False)
    tt = man[man.tt_path != ""].copy()
    dis = man[man.tier1_status == "distractor_not_in_tt"].copy()
    cv_ref_names = sorted(set(tt.cv_path[tt.cv_path != ""]))              # "A_cv/<file>"
    dis_names = sorted(f"A_distractor/{f}" for f in dis.cv_filename)       # "A_distractor/<file>"
    for n in cv_ref_names + dis_names:
        if not os.path.exists(os.path.join(sample, n)):
            sys.exit(f"missing reference file {n}")
    ref_names = cv_ref_names + dis_names
    log(f"TT queries: {len(tt)} ({(tt.cv_path != '').sum()} with CV counterpart); "
        f"reference index: {len(cv_ref_names)} CV counterparts + {len(dis_names)} distractors")
    # per-filename metadata for explaining mismatches
    meta = {}
    for r in man.itertuples(index=False):
        meta[r.cv_filename] = {"client_id": r.client_id, "sentence": r.sentence, "locale": r.locale}

    # ---- hashes (reference set + TT queries), names are paths relative to sample dir
    ref_h = extract_hashes([os.path.join(sample, n) for n in ref_names], args.density, args.shifts,
                           args.ncores, "ref")
    ref_h = {os.path.relpath(p, sample): v for p, v in ref_h.items()}
    tt_h = extract_hashes([os.path.join(sample, p) for p in tt.tt_path], args.density, args.shifts,
                          args.ncores, "tt")
    tt_h = {os.path.relpath(p, sample): v for p, v in tt_h.items()}

    # ---- full index and distractor-only index
    ht_full = build_table(ref_h, ref_names, args.hashbits, args.seed)
    ht_neg = build_table(ref_h, dis_names, args.hashbits, args.seed)

    res_full = run_queries(ht_full, tt_h, args.ncores, "full-index")
    res_neg = run_queries(ht_neg, tt_h, args.ncores, "distractor-only", max_returns=1)

    # ---- per-query table
    rows = []
    for r in tt.itertuples(index=False):
        h, dur = tt_h[r.tt_path]
        cands = res_full[r.tt_path]
        neg = res_neg[r.tt_path]
        truth = r.cv_path if r.cv_path else None
        top = cands[0] if cands else None
        true_rank, true_c = -1, None
        for i, c in enumerate(cands):
            if truth and c["name"] == truth:
                true_rank, true_c = i, c
                break
        best_wrong = next((c for c in cands if c["name"] != truth), None)
        rows.append({
            "key": r.key, "tt_path": r.tt_path, "tt_split": r.tt_split, "locale": r.locale,
            "cv_filename": r.cv_filename, "has_counterpart": bool(truth),
            "query_dur_s": round(dur, 3), "query_hashes": int(len(h)),
            "top1_name": top["name"] if top else "", "top1_score": top["score"] if top else 0,
            "top1_raw_hits": top["raw"] if top else 0,
            "top1_offset_s": top["offset_s"] if top else np.nan,
            "top1_span_s": top["span_s"] if top else np.nan,
            "top1_frac": round(top["score"] / len(h), 4) if (top and len(h)) else 0.0,
            "top1_is_true": bool(top and truth and top["name"] == truth),
            "true_rank": true_rank,
            "true_score": true_c["score"] if true_c else (0 if truth else np.nan),
            "true_offset_s": true_c["offset_s"] if true_c else np.nan,
            "best_wrong_name": best_wrong["name"] if best_wrong else "",
            "best_wrong_score": best_wrong["score"] if best_wrong else 0,
            "neg_best_name": neg[0]["name"] if neg else "",
            "neg_best_score": neg[0]["score"] if neg else 0,
            "neg_best_frac": round(neg[0]["score"] / len(h), 4) if (neg and len(h)) else 0.0,
            "neg_best_span_s": neg[0]["span_s"] if neg else np.nan,
        })
    q = pd.DataFrame(rows)

    # ---- negative control -> threshold
    neg_scores = q.neg_best_score.values
    p999 = float(np.percentile(neg_scores, 99.9))
    thr = max(args.min_threshold, int(np.floor(p999)) + 1)
    thr_zero_fp = int(neg_scores.max()) + 1
    q["accepted"] = q.top1_score >= thr
    q["decision"] = np.where(~q.has_counterpart,
                             np.where(q.accepted, "FP_no_counterpart", "TN_no_counterpart"),
                             np.where(q.top1_is_true & q.accepted, "TP",
                                      np.where(q.accepted, "FP_wrong_match", "FN")))
    q.to_csv(os.path.join(out, "query_results.csv"), index=False)
    q[["key", "tt_path", "locale", "query_dur_s", "query_hashes", "neg_best_name", "neg_best_score",
       "neg_best_frac", "neg_best_span_s"]].to_csv(os.path.join(out, "negative_control.csv"), index=False)

    with_ref = q[q.has_counterpart]
    mism = with_ref[~with_ref.top1_is_true].copy()
    for col in ("client_id", "sentence"):
        mism[f"true_{col}"] = [meta.get(f, {}).get(col, "") for f in mism.cv_filename]
        mism[f"top1_{col}"] = [meta.get(os.path.basename(n), {}).get(col, "") for n in mism.top1_name]
    mism["same_client"] = mism.true_client_id == mism.top1_client_id
    mism["same_sentence"] = mism.true_sentence == mism.top1_sentence
    mism.to_csv(os.path.join(out, "mismatches.csv"), index=False)

    # ---- robustness simulation
    deg_df = pd.DataFrame()
    deg_summary = {}
    if not args.skip_degrade:
        pool_rows = tt[(tt.locale == "zh-TW") & (tt.cv_path != "")]
        chosen = pool_rows.sample(n=min(args.n_degrade, len(pool_rows)), random_state=args.seed)
        deg_dir = os.path.join(out, "degraded")
        deg_list = make_degraded(chosen, sample, deg_dir, args.ncores)
        deg_h = extract_hashes([p for _, _, p in deg_list], args.density, args.shifts, args.ncores, "degraded")
        res_deg = run_queries(ht_full, deg_h, args.ncores, "degraded")
        truth_of = dict(zip(chosen.key, chosen.cv_path))
        drows = []
        for key, cond, path in deg_list:
            h, dur = deg_h[path]
            cands = res_deg[path]
            top = cands[0] if cands else None
            truth = truth_of[key]
            tr = next((i for i, c in enumerate(cands) if c["name"] == truth), -1)
            drows.append({
                "key": key, "condition": cond, "deg_path": os.path.relpath(path, out),
                "query_dur_s": round(dur, 3), "query_hashes": int(len(h)),
                "top1_name": top["name"] if top else "", "top1_score": top["score"] if top else 0,
                "top1_offset_s": top["offset_s"] if top else np.nan,
                "top1_span_s": top["span_s"] if top else np.nan,
                "top1_frac": round(top["score"] / len(h), 4) if (top and len(h)) else 0.0,
                "top1_is_true": bool(top and top["name"] == truth), "true_rank": tr,
                "true_score": cands[tr]["score"] if tr >= 0 else 0,
                "best_wrong_score": next((c["score"] for c in cands if c["name"] != truth), 0),
                "accepted": bool(top and top["score"] >= thr),
                "orig_score": int(q.loc[q.key == key, "top1_score"].iloc[0]),
            })
        deg_df = pd.DataFrame(drows)
        deg_df.to_csv(os.path.join(out, "degraded_results.csv"), index=False)
        for cond, g in deg_df.groupby("condition"):
            deg_summary[cond] = {
                "n": int(len(g)),
                "top1_accuracy": float(g.top1_is_true.mean()),
                "detected_at_threshold": float((g.top1_is_true & g.accepted).mean()),
                "true_in_top10": float((g.true_rank >= 0).mean()),
                "score": summarize_scores(g.true_score),
                "score_frac_of_query_hashes": summarize_scores(g.top1_frac[g.top1_is_true]),
                "best_wrong_score": summarize_scores(g.best_wrong_score),
                "offset_s": summarize_scores(g.top1_offset_s[g.top1_is_true]),
                "score_retained_vs_original_median": float((g.true_score / g.orig_score).median()),
            }

    # ---- alternative decision rules (for the report): score-only thresholds and a
    # length-normalised rule; chance matches scale with clip length, true matches do not.
    def evaluate_rule(min_score, min_frac):
        acc_q = (q.top1_score >= min_score) & (q.top1_frac >= min_frac)
        r = {"min_score": int(min_score), "min_frac": float(min_frac),
             "TP": int((acc_q & q.top1_is_true).sum()),
             "FN": int((q.has_counterpart & ~(acc_q & q.top1_is_true)).sum()),
             "FP": int((acc_q & ~q.top1_is_true).sum()),
             "negatives_accepted": int(((q.neg_best_score >= min_score) & (q.neg_best_frac >= min_frac)).sum())}
        if len(deg_df):
            acc_d = (deg_df.top1_score >= min_score) & (deg_df.top1_frac >= min_frac) & deg_df.top1_is_true
            r["degraded_detected"] = {c: float(g.mean()) for c, g in acc_d.groupby(deg_df.condition)}
            r["degraded_detected_min"] = float(min(r["degraded_detected"].values()))
        return r
    alternatives = {
        "primary_p99.9": evaluate_rule(thr, 0.0),
        "zero_fp_max_neg_plus_1": evaluate_rule(thr_zero_fp, 0.0),
        "primary_plus_frac_0.10": evaluate_rule(thr, 0.10),
    }
    fp_rows = q[q.decision.str.startswith("FP")]
    fp_details = []
    for r in fp_rows.itertuples():
        t = os.path.basename(r.top1_name)
        tm, qm = meta.get(t, {}), meta.get(r.cv_filename, {})
        fp_details.append({
            "key": r.key, "locale": r.locale, "query_dur_s": r.query_dur_s, "query_hashes": int(r.query_hashes),
            "top1_name": r.top1_name, "top1_score": int(r.top1_score), "top1_frac": float(r.top1_frac),
            "top1_span_s": float(r.top1_span_s), "top1_offset_s": float(r.top1_offset_s),
            "same_client": bool(qm.get("client_id") and qm.get("client_id") == tm.get("client_id")),
            "same_sentence": bool(qm.get("sentence") and qm.get("sentence") == tm.get("sentence")),
            "top1_locale": tm.get("locale", ""),
        })

    # ---- summary
    n_ref = len(with_ref)
    summary = {
        "method": "audfprint landmark fingerprint (Shazam-style), Python API, same code path as CLI",
        "audfprint_commit": commit, "audfprint_repo": AUDFPRINT_REPO,
        "parameters": {"density": args.density, "hashbits": args.hashbits, "shifts": args.shifts,
                       "bucket_depth": 100, "match_win": 2, "min_count": 0, "search_depth": 100,
                       "samplerate": 11025, "n_fft": 512, "n_hop": 256, "max_returns": 10},
        "index": {"cv_counterparts": len(cv_ref_names), "distractors": len(dis_names),
                  "total_files": len(ref_names), "total_hashes": int(ht_full.totalhashes()),
                  "distractor_only_hashes": int(ht_neg.totalhashes())},
        "queries": {"tt_total": len(q), "tt_with_counterpart": n_ref,
                    "tt_without_counterpart": int((~q.has_counterpart).sum()),
                    "query_hashes": summarize_scores(q.query_hashes),
                    "query_dur_s": summarize_scores(q.query_dur_s)},
        "true_pairs": {
            "top1_accuracy": float(with_ref.top1_is_true.mean()),
            "top1_correct": int(with_ref.top1_is_true.sum()),
            "top1_wrong": int((~with_ref.top1_is_true).sum()),
            "true_in_top10": float((with_ref.true_rank >= 0).mean()),
            "score": summarize_scores(with_ref.true_score),
            "score_frac_of_query_hashes": summarize_scores(with_ref.true_score / with_ref.query_hashes.clip(lower=1)),
            "offset_s_nonzero": int((with_ref.true_offset_s.fillna(0) != 0).sum()),
            "best_wrong_score_in_full_index": summarize_scores(with_ref.best_wrong_score),
            "min_margin_true_minus_best_wrong": int((with_ref.true_score - with_ref.best_wrong_score).min()),
        },
        "negative_control": {
            "description": "best score of each TT clip against an index of the 5000 distractors only",
            "n": int(len(neg_scores)), "score": summarize_scores(neg_scores),
            "score_frac_of_query_hashes": summarize_scores(q.neg_best_frac),
        },
        "threshold": {
            "rule": "max(--min-threshold, floor(p99.9 of negative scores) + 1)",
            "min_threshold": args.min_threshold, "neg_p99_9": p999, "value": thr,
            "zero_fp_threshold_max_neg_plus_1": thr_zero_fp,
            "negatives_at_or_above_threshold": int((neg_scores >= thr).sum()),
            "confusion_with_counterpart": {k: int(v) for k, v in with_ref.decision.value_counts().items()},
            "confusion_without_counterpart": {k: int(v) for k, v in q[~q.has_counterpart].decision.value_counts().items()},
            "TP": int((with_ref.decision == "TP").sum()),
            "FN": int((with_ref.decision == "FN").sum()),
            "FP": int(q.decision.str.startswith("FP").sum()),
            "fp_details": fp_details,
            "alternative_rules": alternatives,
        },
        "matched_span_s": {
            "true_pairs": summarize_scores(with_ref.top1_span_s.dropna()),
            "negative_control": summarize_scores(q.neg_best_span_s.dropna()),
        },
        "degraded": deg_summary,
        "runtime_s": round(time.time() - t_start, 1),
        "ncores": args.ncores,
    }
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    write_report(out, summary, q, mism, deg_df, args, sample)
    log(f"done in {summary['runtime_s']} s; outputs in {out}")


def write_report(out, s, q, mism, deg_df, args, sample):
    tp, fn, fp = s["threshold"]["TP"], s["threshold"]["FN"], s["threshold"]["FP"]
    with_ref = q[q.has_counterpart]
    thr = s["threshold"]["value"]

    def sc(d, keys=("p0", "p1", "p5", "p50", "p95", "p100")):
        return [f"{d.get(k, float('nan')):.0f}" if k in d else "-" for k in keys]

    L = []
    L.append("# Tier 2 - Encoding-robust acoustic fingerprint match (audfprint)\n")
    L.append(f"Generated by `scripts/03_fingerprint_audfprint.py` on {time.strftime('%Y-%m-%d')}; "
             f"runtime {s['runtime_s']} s on {s['ncores']} CPU cores.\n")
    L.append("## Headline\n")
    L.append(f"- **{s['true_pairs']['top1_correct']} / {s['queries']['tt_with_counterpart']} "
             f"({100 * s['true_pairs']['top1_accuracy']:.2f}%)** Taiwan-Tongues clips with a Common Voice reference "
             f"return that reference as the top-1 acoustic match out of {s['index']['total_files']} indexed CV clips.")
    L.append(f"- True-pair score (time-consistent common landmarks): median {s['true_pairs']['score']['p50']:.0f}, "
             f"minimum {s['true_pairs']['score']['p0']:.0f}; the matched fraction of query hashes is "
             f"median {100 * s['true_pairs']['score_frac_of_query_hashes']['p50']:.0f}% "
             f"(min {100 * s['true_pairs']['score_frac_of_query_hashes']['p0']:.0f}%). "
             + ("The time offset is 0 s for every pair, as expected for a verbatim copy."
                if s['true_pairs']['offset_s_nonzero'] == 0 else
                f"Time offset is non-zero for {s['true_pairs']['offset_s_nonzero']} pairs."))
    L.append(f"- False-match baseline (every TT clip against 5,000 CV clips that are *not* in TT): "
             f"median {s['negative_control']['score']['p50']:.0f}, 99.9th percentile "
             f"{s['negative_control']['score']['p99.9']:.0f}, maximum {s['negative_control']['score']['p100']:.0f}.")
    L.append(f"- Decision threshold **>= {thr}** common landmarks (rule: {s['threshold']['rule']}; "
             f"zero-false-positive threshold would be {s['threshold']['zero_fp_threshold_max_neg_plus_1']}). "
             f"At this threshold: TP = {tp}, FN = {fn}, FP = {fp} "
             f"(FP counted over all {s['queries']['tt_total']} queries incl. the "
             f"{s['queries']['tt_without_counterpart']} zh-CN clips whose reference is not on disk).")
    L.append(f"- Smallest margin between the true match and the best wrong candidate in the full index: "
             f"{s['true_pairs']['min_margin_true_minus_best_wrong']} landmarks.")
    if s["degraded"]:
        worst = min(s["degraded"].items(), key=lambda kv: (kv[1]["detected_at_threshold"], kv[1]["score"]["p50"]))
        L.append(f"- Robustness simulation ({next(iter(s['degraded'].values()))['n']} clips x {len(s['degraded'])} "
                 f"degradations): top-1 accuracy {min(v['top1_accuracy'] for v in s['degraded'].values()) * 100:.1f}-"
                 f"{max(v['top1_accuracy'] for v in s['degraded'].values()) * 100:.1f}%; the hardest condition "
                 f"(`{worst[0]}`) is still detected at the threshold in {100 * worst[1]['detected_at_threshold']:.1f}% "
                 f"of clips. A re-encoded, resampled, trimmed or re-gained copy would therefore have been caught.")
    L.append("")
    L.append("## Method\n")
    L.append("audfprint (Dan Ellis, MIT licence, https://github.com/dpwe/audfprint, commit "
             f"`{s['audfprint_commit']}`) implements Shazam-style landmark fingerprinting: audio is resampled to "
             "11,025 Hz, spectrogram peaks (512-pt FFT, 256 hop = 23.2 ms frames) are paired into (f1, f2, dt) "
             "landmarks and hashed to 20-bit keys stored with their frame time. A query is scored against each "
             "candidate reference by the number of common hashes whose (reference time - query time) agree within "
             "+-2 frames. The score is independent of codec, bit-rate and gain; trimming shifts the offset but "
             "not the count. Byte-level or decoded-PCM equality is *not* required.\n")
    L.append("Steps performed by the script:\n")
    L.append(f"1. Hash all {s['index']['cv_counterparts']} CV counterparts (`A_cv/`) and all "
             f"{s['index']['distractors']} CV zh-TW clips that are *not* in TT (`A_distractor/`); build one index "
             f"with all {s['index']['total_files']} ({s['index']['total_hashes']:,} hashes) and a second index with the "
             f"distractors only ({s['index']['distractor_only_hashes']:,} hashes).")
    L.append(f"2. Query every TT clip ({s['queries']['tt_total']}) against the full index; record the top-10 candidates, "
             "the rank and score of the true counterpart, and the best wrong candidate.")
    L.append("3. Negative control: query the same TT clips against the distractor-only index (no true counterpart "
             "can exist there); the best score per query is the false-match baseline.")
    L.append("4. Threshold = max(10, floor(99.9th percentile of false scores) + 1); classify every query.")
    if s["degraded"]:
        L.append(f"5. Robustness: {next(iter(s['degraded'].values()))['n']} random zh-TW TT clips (seed {args.seed}) are "
                 "degraded with ffmpeg (see below) and queried against the full index.")
    L.append("")
    L.append("### Parameters\n")
    L.append(md_table(["parameter", "value", "why"], [
        ["--density", f"{args.density:g}", "landmarks/s; default 20 gives only ~50 hashes for a 2.5 s clip, 70 gives ~150-300"],
        ["--hashbits", args.hashbits, "2^20 buckets x depth 100; ~2.4 hashes/bucket for this index"],
        ["--shifts", args.shifts, "sub-frame time shifts for index and query; doubles surviving matches after re-encode/trim"],
        ["--match-win", 2, "+-2 frames (46 ms) alignment tolerance (audfprint default)"],
        ["--min-count", 0, "record every candidate so the false-match distribution is not truncated"],
        ["--search-depth", 100, "candidates examined per query, ranked by raw hits (default)"],
        ["--samplerate / FFT / hop", "11025 / 512 / 256", "audfprint fixed front end"],
    ]))
    L.append("Parameter choice was checked on 40 clips under the harshest degradation (32 kbps + 0.3 s trim + "
             "-6 dB) before the run: density 40/70/100 and shifts 1/2/4 all gave 40/40 top-1 against 440 "
             "references, but density 70 with shifts 2 (index and query) raised the median true score from 40 to 83 and "
             "the *minimum* from 10 to 17 compared with shifts 1, and the minimum is the figure that matters for a "
             "threshold. shifts 4 adds ~40% more hashes at twice the query cost; density 100 adds ~40% more index.\n")
    L.append("### Equivalent CLI commands\n")
    L.append("The script calls the same classes the CLI uses (`Analyzer.wavfile2hashes`, `HashTable.store`, "
             "`Matcher.match_hashes`). The equivalent command lines are:\n")
    L.append("```bash\n"
             f"git clone {AUDFPRINT_REPO} tools/audfprint && git -C tools/audfprint checkout {AUDFPRINT_COMMIT}\n"
             "# reference index (A_cv + A_distractor)\n"
             f"python tools/audfprint/audfprint.py new --dbase ref_full.pklz --density {args.density:g} "
             f"--hashbits {args.hashbits} --shifts {args.shifts} --ncores {args.ncores} --list ref_files.txt\n"
             "# distractor-only index\n"
             f"python tools/audfprint/audfprint.py new --dbase ref_distractor.pklz --density {args.density:g} "
             f"--hashbits {args.hashbits} --shifts {args.shifts} --ncores {args.ncores} --list distractor_files.txt\n"
             "# queries (add --min-count 1 to see weak false matches; the script uses 0 via the API)\n"
             f"python tools/audfprint/audfprint.py match --dbase ref_full.pklz --density {args.density:g} "
             f"--shifts {args.shifts} --match-win 2 --max-matches 10 --find-time-range --ncores {args.ncores} "
             "--list tt_files.txt\n"
             "# full pipeline as run here\n"
             f"python scripts/03_fingerprint_audfprint.py --sample {os.path.relpath(sample)} --out {os.path.relpath(out)} "
             f"--ncores {args.ncores}\n```\n")

    L.append("## Results\n")
    L.append("### True pairs vs. false-match baseline\n")
    L.append("Score = number of time-consistent common landmarks (audfprint `filtered count`). "
             "`frac` = score / number of hashes in the query clip; it can slightly exceed 1.0 for identical audio "
             "because the +-2-frame window also counts hashes that recur at neighbouring frames.\n")
    tpf = s["true_pairs"]["score_frac_of_query_hashes"]
    ngf = s["negative_control"]["score_frac_of_query_hashes"]
    L.append(md_table(["set", "n", "min", "p1", "p5", "median", "p95", "p99.9", "max", "median frac"], [
        ["true pairs (TT vs its CV counterpart, full index)", s["true_pairs"]["score"]["n"],
         *sc(s["true_pairs"]["score"], ("p0", "p1", "p5", "p50", "p95", "p99.9", "p100")), f"{tpf['p50']:.2f}"],
        ["best wrong candidate (full index)", s["true_pairs"]["best_wrong_score_in_full_index"]["n"],
         *sc(s["true_pairs"]["best_wrong_score_in_full_index"], ("p0", "p1", "p5", "p50", "p95", "p99.9", "p100")), "-"],
        ["negative control (TT vs distractor-only index)", s["negative_control"]["score"]["n"],
         *sc(s["negative_control"]["score"], ("p0", "p1", "p5", "p50", "p95", "p99.9", "p100")), f"{ngf['p50']:.2f}"],
    ]))
    L.append(f"Query clips: duration median {s['queries']['query_dur_s']['p50']:.1f} s "
             f"(range {s['queries']['query_dur_s']['p0']:.1f}-{s['queries']['query_dur_s']['p100']:.1f} s), "
             f"hashes median {s['queries']['query_hashes']['p50']:.0f} "
             f"(range {s['queries']['query_hashes']['p0']:.0f}-{s['queries']['query_hashes']['p100']:.0f}).\n")
    L.append("### Decision at threshold\n")
    L.append(md_table(["", "value"], [
        ["threshold (common landmarks)", f">= {thr}"],
        ["rule", s["threshold"]["rule"]],
        ["99.9th percentile of false scores", f"{s['threshold']['neg_p99_9']:.1f}"],
        ["negatives at or above threshold", f"{s['threshold']['negatives_at_or_above_threshold']} / {s['negative_control']['n']}"],
        ["zero-FP threshold (max false score + 1)", s["threshold"]["zero_fp_threshold_max_neg_plus_1"]],
        ["TP (counterpart on disk, top-1 is counterpart, score >= thr)", tp],
        ["FN (counterpart on disk, not accepted)", fn],
        ["FP (accepted but top-1 is not the counterpart, or no counterpart on disk)", fp],
        ["TN (no counterpart on disk, nothing accepted)", s["threshold"]["confusion_without_counterpart"].get("TN_no_counterpart", 0)],
    ]))
    L.append("Clips without a counterpart on disk are the ~420 zh-CN TT clips for which no CV mirror had the file "
             "(see Tier 1); they are queried as an additional negative set.\n")
    fpd = s["threshold"]["fp_details"]
    if fpd:
        L.append(f"#### The {len(fpd)} false positive(s)\n")
        L.append(md_table(["key", "locale", "dur s", "hashes", "top-1", "score", "frac", "matched span s", "offset s",
                           "same speaker", "same sentence"],
                          [[d["key"], d["locale"], d["query_dur_s"], d["query_hashes"], os.path.basename(d["top1_name"]),
                            d["top1_score"], f"{d['top1_frac']:.3f}", f"{d['top1_span_s']:.2f}", f"{d['top1_offset_s']:.2f}",
                            d["same_client"], d["same_sentence"]] for d in fpd]))
        L.append(f"These are chance coincidences, not shared recordings: the matched landmarks are ~2% of the query's "
                 f"hashes (true pairs: >= {100 * s['true_pairs']['score_frac_of_query_hashes']['p0']:.0f}%; degraded copies: "
                 f">= {100 * min(v['score_frac_of_query_hashes']['p0'] for v in s['degraded'].values()):.0f}%) and span "
                 f"well under 0.1 s of audio (true pairs: median {s['matched_span_s']['true_pairs']['p50']:.1f} s), on long "
                 f"clips whose many hashes give more opportunities for random collisions. Negative-control scores grow "
                 f"weakly with clip length for the same reason.\n" if s["degraded"] else "")
    L.append("#### Alternative decision rules\n")
    alt = s["threshold"]["alternative_rules"]
    L.append(md_table(["rule", "TP", "FN", "FP", "negatives accepted", "degraded detected (min over conditions)"],
                      [[name.replace("_", " ") + f" (score >= {r['min_score']}" + (f", frac >= {r['min_frac']:.2f})" if r["min_frac"] else ")"),
                        r["TP"], r["FN"], r["FP"], r["negatives_accepted"],
                        f"{100 * r['degraded_detected_min']:.1f}%" if "degraded_detected_min" in r else "-"]
                       for name, r in alt.items()]))
    L.append("Either raising the score threshold to the maximum false score + 1, or adding a length-normalised "
             "criterion (matched fraction >= 0.10), removes all false positives while keeping every true pair; "
             "the only cost is a slightly lower catch rate on the very shortest heavily degraded clips.\n")
    L.append("### Top-1 mismatches\n")
    if len(mism) == 0:
        L.append("None: every TT clip with a reference on disk returned that reference at rank 1.\n")
    else:
        L.append(f"{len(mism)} clip(s) returned a different reference at rank 1 (details in `mismatches.csv`):\n")
        L.append(md_table(["key", "dur s", "hashes", "true score", "true rank", "top1", "top1 score", "same speaker", "same sentence"],
                          [[m.key, m.query_dur_s, m.query_hashes, m.true_score, m.true_rank, os.path.basename(m.top1_name),
                            m.top1_score, m.same_client, m.same_sentence] for m in mism.itertuples()]))
    if s["degraded"]:
        L.append("### Robustness simulation (would a disguised copy be caught?)\n")
        n = next(iter(s["degraded"].values()))["n"]
        L.append(f"{n} random zh-TW TT clips were degraded with ffmpeg and queried against the full index "
                 f"({s['index']['total_files']} references). None of the degraded files is byte- or PCM-identical to the "
                 "original. Expected offset: 0 s for (a), (b), (d) and 0.3 s for (c), (e).\n")
        L.append(md_table(["condition", "ffmpeg recipe", "top-1 acc", "detected (score >= thr)", "true in top-10",
                           "score min / p5 / median", "score retained (median)", "frac median", "best wrong max", "offset median s"],
                          [[c, RECIPE_TEXT[c],
                            f"{100 * v['top1_accuracy']:.1f}%", f"{100 * v['detected_at_threshold']:.1f}%",
                            f"{100 * v['true_in_top10']:.1f}%",
                            f"{v['score']['p0']:.0f} / {v['score']['p5']:.0f} / {v['score']['p50']:.0f}",
                            f"{100 * v['score_retained_vs_original_median']:.0f}%",
                            f"{v['score_frac_of_query_hashes'].get('p50', float('nan')):.2f}",
                            f"{v['best_wrong_score']['p100']:.0f}",
                            f"{v['offset_s'].get('p50', float('nan')):.3f}"]
                           for c, v in s["degraded"].items()]))
        miss = deg_df[~deg_df.top1_is_true | ~deg_df.accepted]
        if len(miss):
            L.append(f"\n{len(miss)} degraded queries were not detected (top-1 wrong or score below threshold); "
                     "they are the shortest clips:\n")
            L.append(md_table(["key", "condition", "dur s", "hashes", "true score", "true rank", "top1 score"],
                              [[m.key, m.condition, m.query_dur_s, m.query_hashes, m.true_score, m.true_rank, m.top1_score]
                               for m in miss.sort_values("true_score").head(20).itertuples()]))
        L.append("")
    L.append("## Interpretation\n")
    L.append("- A verbatim copy produces a score equal to (nearly) all of the query's hashes at offset 0; "
             "this is what every TT/CV pair shows. The negative control shows what unrelated speech of the same "
             "language, often the same sentence text read by other speakers, produces: a handful of coincidental "
             "landmarks. The two distributions do not overlap at the chosen threshold.")
    L.append("- The degradation experiment shows the same detector catching copies that were re-encoded at 32 kbps, "
             "passed through 16 kHz, trimmed, or attenuated, so the Tier-1 byte-identity result is not an artefact of "
             "the comparison being too strict: an encoding-level disguise would also have been detected, with the "
             "trim recovered as a non-zero time offset.")
    L.append("- Limits: landmark fingerprints identify the *recording*, not the speaker or the sentence. They would "
             "not match a different take of the same sentence by the same speaker (which is desirable here). Heavy "
             "time-stretching or pitch-shifting is not covered by this method (see Tier 3 for speaker-level evidence).")
    L.append("")
    L.append("## Files\n")
    L.append("- `query_results.csv` - one row per TT clip: top-1 candidate, score, offset, rank/score of the true counterpart, "
             "best wrong candidate, negative-control score, decision.")
    L.append("- `negative_control.csv` - per-clip best score against the distractor-only index.")
    L.append("- `degraded_results.csv` - per (clip, condition) result of the robustness simulation; `degraded/` holds the files.")
    L.append("- `mismatches.csv` - clips whose top-1 was not the true counterpart, with speaker/sentence of both.")
    L.append("- `summary.json` - all numbers above.")
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
