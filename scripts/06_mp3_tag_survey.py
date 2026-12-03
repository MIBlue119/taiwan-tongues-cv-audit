#!/usr/bin/env python3
"""Survey container/encoder tags and sample rates of Taiwan-Tongues MP3s with ffprobe.

Supports the statement in the report that the files keep Common Voice's server-side
transcoding signature (ID3v2.4 header, old ffmpeg `Lavf5x` encoder tag, leftover
`major_brand` of the browser upload container, mixed 48 kHz / 32 kHz sample rates).

Usage: python scripts/06_mp3_tag_survey.py --sample data/sample --out results/06_mp3_tags
Scans every MP3 under <sample>/A_tt (the Tier-2 sample, 3,787 clips) and the matching
Common Voice files under <sample>/A_cv. Output: summary.json, report.md.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import subprocess


def probe(path: str) -> dict:
    o = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                        "format_tags=encoder,major_brand:stream=sample_rate,bit_rate",
                        "-of", "json", path], capture_output=True, text=True).stdout
    j = json.loads(o)
    tags = j.get("format", {}).get("tags", {})
    st = (j.get("streams") or [{}])[0]
    with open(path, "rb") as fh:
        head = fh.read(4)
    return {"encoder": tags.get("encoder", ""), "major_brand": tags.get("major_brand", "").strip(),
            "sample_rate": st.get("sample_rate", ""), "bit_rate": st.get("bit_rate", ""),
            "id3v2": head[:3] == b"ID3", "id3_version": (f"2.{head[3]}" if head[:3] == b"ID3" else "")}


def survey(files):
    c = {k: collections.Counter() for k in ("encoder", "major_brand", "sample_rate", "bit_rate", "id3_version", "sr_br")}
    for f in files:
        r = probe(f)
        for k in ("encoder", "major_brand", "sample_rate", "bit_rate", "id3_version"):
            c[k][r[k] or "(none)"] += 1
        c["sr_br"][f'{r["sample_rate"]} Hz / {r["bit_rate"]} bps'] += 1
    return {"n": len(files), **{k: dict(v.most_common()) for k, v in c.items()}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", default="data/sample")
    ap.add_argument("--out", default="results/06_mp3_tags")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = {"taiwan_tongues": survey(sorted(glob.glob(os.path.join(a.sample, "A_tt", "*.mp3")))),
           "common_voice": survey(sorted(glob.glob(os.path.join(a.sample, "A_cv", "*.mp3"))))}
    json.dump(res, open(os.path.join(a.out, "summary.json"), "w"), indent=2, ensure_ascii=False)
    lines = ["# MP3 container / encoder tag survey (ffprobe)", "",
             "Same clips as the Tier-2 sample (`data/sample/A_tt`, `A_cv`). Counts of files per tag value.", ""]
    for name, r in res.items():
        lines += [f"## {name} (n = {r['n']})", ""]
        for k in ("id3_version", "encoder", "major_brand", "sr_br"):
            lines += [f"**{k}**", "", "| value | files |", "|---|---:|"]
            lines += [f"| {v or '(none)'} | {n} |" for v, n in r[k].items()]
            lines.append("")
    open(os.path.join(a.out, "report.md"), "w").write("\n".join(lines))
    print(json.dumps({k: {kk: r[kk] for kk in ("n", "encoder", "sr_br")} for k, r in res.items()}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
