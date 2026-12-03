#!/usr/bin/env python3
"""Tier 1: exact byte-level and decoded-PCM comparison of Taiwan-Tongues MP3s vs Common Voice.

Method
------
1. Walk every WebDataset tar shard of the Taiwan-Tongues (TT) dataset. For each
   sample read the JSON sidecar (to recover the original Common Voice filename)
   and the MP3 bytes; compute MD5 + SHA-256 of the raw bytes.
2. Walk every Common Voice (CV) mirror parquet file (HF `datasets` layout with an
   `audio{bytes,path}` struct). Compute the same hashes on the embedded MP3 bytes.
   A clip may appear in several CV parquet splits (e.g. validated and test); it is
   de-duplicated by filename.
3. Join by filename and report how many TT clips are byte-identical to the CV clip
   of the same name.  Additionally join by hash alone (ignoring filenames) to
   catch renamed copies.
4. For clips whose bytes differ (if any) optionally decode both to 16-bit PCM with
   ffmpeg and compare PCM hashes, so ID3-tag-only differences are not counted as
   different audio.

Outputs (in --out): tt_hashes.csv, cv_hashes.csv, join.csv, summary.json, report.md

Usage
-----
python scripts/02_audio_hash_check.py \
    --tt data/tt \
    --cv data/cv25_zhtw/data:zh-TW:cv25 \
    --cv data/cv21_zhcn_keeve101/data:zh-CN:cv21_keeve101 \
    --cv data/cv17_zhcn_masuidrive:zh-CN:cv17_masuidrive \
    --out results/02_audio_hash
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import subprocess
import sys
import tarfile
from collections import Counter, defaultdict

import pyarrow.parquet as pq


def md5_sha(b: bytes) -> tuple[str, str]:
    return hashlib.md5(b).hexdigest(), hashlib.sha256(b).hexdigest()


def pcm_md5(b: bytes) -> str:
    """Decode MP3 bytes to 16-bit mono PCM with ffmpeg and hash the samples."""
    p = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "s16le", "-ac", "1", "pipe:1"],
        input=b, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
    )
    return hashlib.md5(p.stdout).hexdigest()


def scan_tt(tt_dir: str):
    rows = []
    shards = sorted(glob.glob(os.path.join(tt_dir, "*", "*.tar")))
    for shard in shards:
        with tarfile.open(shard) as tf:
            members = {m.name: m for m in tf.getmembers()}
            for name, m in members.items():
                if not name.endswith(".json"):
                    continue
                base = name[:-5]
                meta = json.load(tf.extractfile(m))
                mp3 = tf.extractfile(members[base + ".mp3"]).read()
                md5, sha = md5_sha(mp3)
                rows.append({
                    "shard": os.path.relpath(shard, tt_dir), "key": base,
                    "cv_filename": os.path.basename(meta["path"].replace("\\", "/")),
                    "split": meta.get("split", ""), "locale": meta.get("locale", ""),
                    "bytes": len(mp3), "md5": md5, "sha256": sha,
                })
        print(f"[tt] {shard}: cumulative {len(rows)} clips", file=sys.stderr)
    return rows


def scan_cv(spec: str):
    """spec = dir:locale:label ; returns dict filename -> row (first occurrence)."""
    d, locale, label = spec.split(":")
    files = sorted(glob.glob(os.path.join(d, "**", "*.parquet"), recursive=True))
    out = {}
    dup = 0
    for f in files:
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=["audio"])
            aud = t.column("audio")
            for i in range(t.num_rows):
                a = aud[i]
                p = os.path.basename(str(a["path"].as_py()).replace("\\", "/"))
                b = a["bytes"].as_py()
                if p in out:
                    dup += 1
                    continue
                md5, sha = md5_sha(b)
                out[p] = {"source": label, "locale": locale, "parquet": os.path.relpath(f, d),
                          "cv_filename": p, "bytes": len(b), "md5": md5, "sha256": sha}
            del t
        print(f"[cv:{label}] {f}: {len(out)} unique clips (dups skipped {dup})", file=sys.stderr)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tt", default="data/tt")
    ap.add_argument("--cv", action="append", default=None,
                    help="dir:locale:label (repeatable)")
    ap.add_argument("--out", default="results/02_audio_hash")
    ap.add_argument("--pcm-check", action="store_true",
                    help="decode mismatching pairs with ffmpeg and compare PCM hashes")
    args = ap.parse_args()
    if not args.cv:
        args.cv = ["data/cv25_zhtw/data:zh-TW:cv25",
                   "data/cv21_zhcn_keeve101/data:zh-CN:cv21_keeve101",
                   "data/cv17_zhcn_masuidrive:zh-CN:cv17_masuidrive"]
    os.makedirs(args.out, exist_ok=True)

    tt = scan_tt(args.tt)
    with open(os.path.join(args.out, "tt_hashes.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(tt[0].keys())); w.writeheader(); w.writerows(tt)

    cv_all: dict[str, dict] = {}
    cv_by_hash: dict[str, list[str]] = defaultdict(list)
    for spec in args.cv:
        d = spec.split(":")[0]
        if not os.path.isdir(d):
            print(f"[warn] missing CV dir {d}, skipping", file=sys.stderr)
            continue
        for p, r in scan_cv(spec).items():
            if p not in cv_all:          # first source wins; record all sources
                cv_all[p] = r | {"sources": r["source"]}
            else:
                cv_all[p]["sources"] += "+" + r["source"]
                if cv_all[p]["md5"] != r["md5"]:
                    cv_all[p]["cross_source_mismatch"] = True
            cv_by_hash[r["md5"]].append(p)
    with open(os.path.join(args.out, "cv_hashes.csv"), "w", newline="") as fh:
        keys = ["cv_filename", "locale", "sources", "parquet", "bytes", "md5", "sha256"]
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore"); w.writeheader()
        w.writerows(cv_all.values())

    # ---- join ----
    join = []
    status = Counter()
    per_locale = defaultdict(Counter)
    for r in tt:
        c = cv_all.get(r["cv_filename"])
        loc = "zh-TW" if "zh-TW" in r["cv_filename"] else ("zh-CN" if "zh-CN" in r["cv_filename"] else "other")
        if c is None:
            # renamed copy? look up by hash
            same = cv_by_hash.get(r["md5"], [])
            st = "hash_match_other_filename" if same else "no_cv_reference_available"
            join.append(r | {"status": st, "cv_sources": "", "cv_md5": "", "hash_match_filenames": ";".join(same[:3])})
        else:
            if c["md5"] == r["md5"] and c["sha256"] == r["sha256"]:
                st = "identical_bytes"
            else:
                st = "same_filename_different_bytes"
            join.append(r | {"status": st, "cv_sources": c["sources"], "cv_md5": c["md5"], "hash_match_filenames": ""})
        status[st] += 1
        per_locale[loc][st] += 1

    if args.pcm_check:
        # reopen bytes for mismatches only
        mism = {j["key"]: j for j in join if j["status"] == "same_filename_different_bytes"}
        print(f"[pcm] checking {len(mism)} mismatching pairs", file=sys.stderr)
        # (left simple: re-scan tars for the needed keys)
        need = set(mism)
        tt_bytes = {}
        for shard in sorted(glob.glob(os.path.join(args.tt, "*", "*.tar"))):
            with tarfile.open(shard) as tf:
                for m in tf.getmembers():
                    k = m.name[:-4]
                    if m.name.endswith(".mp3") and k in need:
                        tt_bytes[k] = tf.extractfile(m).read()
        # CV bytes: scan parquets again for needed filenames
        need_fn = {mism[k]["cv_filename"]: k for k in need}
        for spec in args.cv:
            d = spec.split(":")[0]
            for f in sorted(glob.glob(os.path.join(d, "**", "*.parquet"), recursive=True)):
                pf = pq.ParquetFile(f)
                for rg in range(pf.num_row_groups):
                    t = pf.read_row_group(rg, columns=["audio"]); aud = t.column("audio")
                    for i in range(t.num_rows):
                        p = os.path.basename(str(aud[i]["path"].as_py()).replace("\\", "/"))
                        if p in need_fn and "pcm_equal" not in mism[need_fn[p]]:
                            k = need_fn[p]
                            mism[k]["pcm_equal"] = pcm_md5(tt_bytes[k]) == pcm_md5(aud[i]["bytes"].as_py())
        status["pcm_equal_after_bytes_differ"] = sum(1 for j in mism.values() if j.get("pcm_equal"))

    fields = list(join[0].keys()) + (["pcm_equal"] if args.pcm_check else [])
    with open(os.path.join(args.out, "join.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(join)

    n = len(tt)
    summary = {
        "tt_clips": n,
        "cv_reference_clips": len(cv_all),
        "cv_sources": args.cv,
        "status_counts": dict(status),
        "per_locale": {k: dict(v) for k, v in per_locale.items()},
        "identical_bytes_pct_of_all": round(100 * status["identical_bytes"] / n, 3),
        "identical_bytes_pct_of_clips_with_reference": round(
            100 * status["identical_bytes"] / max(1, n - status["no_cv_reference_available"] - status["hash_match_other_filename"]), 3),
    }
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    lines = ["# Tier 1 - exact hash comparison", "",
             f"TT clips scanned: **{n}**; CV reference clips available: **{len(cv_all)}**", "",
             "| status | count | % of TT |", "|---|---:|---:|"]
    for k, v in status.most_common():
        lines.append(f"| {k} | {v} | {100*v/n:.2f} |")
    lines += ["", "## By locale prefix", "", "| locale | status | count |", "|---|---|---:|"]
    for loc, c in per_locale.items():
        for k, v in c.most_common():
            lines.append(f"| {loc} | {k} | {v} |")
    lines += ["", "`identical_bytes` means MD5 **and** SHA-256 of the MP3 file in the TT tar equal those of the",
              "Common Voice clip with the same filename, i.e. the file was copied without re-encoding.",
              "`no_cv_reference_available` means no mirror on disk contains that Common Voice clip (coverage gap,",
              "not evidence of originality)."]
    with open(os.path.join(args.out, "report.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
