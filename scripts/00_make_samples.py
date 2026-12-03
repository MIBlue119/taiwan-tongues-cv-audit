#!/usr/bin/env python3
"""Build the audio samples used by Tier 2 (fingerprint) and Tier 3 (speaker embedding).

Everything is deterministic (seed 20251203) and driven by results/02_audio_hash/join.csv
(produced by 02_audio_hash_check.py) plus the Common Voice 25 zh-TW TSVs.

Sample A  ("copy" test)      -> data/sample/A_tt/*.mp3, data/sample/A_cv/*.mp3, data/sample/A_distractor/*.mp3
    * all TT test clips (zh-TW) + N_TRAIN random TT train zh-TW clips + N_CN zh-CN clips with CV reference
    * the CV clip with the same filename for each (A_cv)
    * N_DISTRACT random CV zh-TW clips that are NOT in TT (A_distractor) - to make retrieval non-trivial
Sample B  ("speaker" test)   -> data/sample/B_tt/<client_id>/*.mp3, data/sample/B_cv_heldout/<client_id>/*.mp3,
                                 data/sample/B_cv_other_speakers/<client_id>/*.mp3
    * N_SPK TT speakers (client_id) having >= K clips in TT and >= K CV clips NOT included in TT
    * K TT clips per speaker, K held-out CV clips per speaker (same client_id, different recordings)
    * N_SPK additional CV speakers absent from TT, K clips each (negative controls / calibration)
Manifests: data/sample/manifest_A.csv, manifest_B.csv
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import random
import tarfile
from collections import defaultdict

import pandas as pd
import pyarrow.parquet as pq

SEED = 20251203


def read_cv_tsv(p):
    return pd.read_csv(p, sep="\t", dtype=str, keep_default_na=False, quoting=3)


def extract_tt(join: pd.DataFrame, keys: set[str], tt_dir: str, dest_of) -> None:
    """keys: TT sample keys (e.g. train-000012345). dest_of(key)->path"""
    by_shard = defaultdict(set)
    for _, r in join[join.key.isin(keys)].iterrows():
        by_shard[r.shard].add(r.key)
    for shard, ks in sorted(by_shard.items()):
        with tarfile.open(os.path.join(tt_dir, shard)) as tf:
            for m in tf.getmembers():
                if m.name.endswith(".mp3") and m.name[:-4] in ks:
                    out = dest_of(m.name[:-4])
                    os.makedirs(os.path.dirname(out), exist_ok=True)
                    with open(out, "wb") as fh:
                        fh.write(tf.extractfile(m).read())


def extract_cv(parquet_glob: str, wanted: dict[str, str]) -> set[str]:
    """wanted: cv_filename -> destination path. Returns set of filenames written."""
    done = set()
    for f in sorted(glob.glob(parquet_glob, recursive=True)):
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=["audio"])
            aud = t.column("audio")
            for i in range(t.num_rows):
                p = os.path.basename(str(aud[i]["path"].as_py()).replace("\\", "/"))
                if p in wanted and p not in done:
                    out = wanted[p]
                    os.makedirs(os.path.dirname(out), exist_ok=True)
                    with open(out, "wb") as fh:
                        fh.write(aud[i]["bytes"].as_py())
                    done.add(p)
            del t
        if len(done) == len(wanted):
            break
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tt", default="data/tt")
    ap.add_argument("--cv-zhtw", default="data/cv25_zhtw")
    ap.add_argument("--cv-zhcn", default="data/cv21_zhcn_keeve101/data")
    ap.add_argument("--join", default="results/02_audio_hash/join.csv")
    ap.add_argument("--out", default="data/sample")
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-cn", type=int, default=500)
    ap.add_argument("--n-distract", type=int, default=5000)
    ap.add_argument("--n-spk", type=int, default=100)
    ap.add_argument("--k", type=int, default=10)
    a = ap.parse_args()
    rng = random.Random(SEED)

    join = pd.read_csv(a.join, dtype=str, keep_default_na=False)
    tt_tsv = pd.concat([pd.read_csv(f"{a.tt}/{s}.tsv", sep="\t", dtype=str, keep_default_na=False) for s in ("train", "test")])
    tt_tsv["cv_filename"] = tt_tsv.path.str.replace("\\", "/", regex=False).str.split("/").str[-1]
    join = join.merge(tt_tsv[["cv_filename", "client_id", "sentence"]].drop_duplicates("cv_filename"), on="cv_filename", how="left")

    cv = pd.concat([read_cv_tsv(f"{a.cv_zhtw}/source/{b}.tsv").assign(bucket=b) for b in ("validated", "other", "invalidated")])
    tt_files = set(join.cv_filename)

    # ---------------- Sample A ----------------
    tw = join[join.cv_filename.str.contains("zh-TW")]
    test_keys = tw[tw.split == "test"].key.tolist()
    train_pool = tw[tw.split == "train"].key.tolist()
    train_keys = rng.sample(train_pool, a.n_train)
    cn_pool = join[(join.cv_filename.str.contains("zh-CN")) & (join.status == "identical_bytes")].key.tolist()
    cn_keys = rng.sample(cn_pool, a.n_cn)
    A_keys = set(test_keys + train_keys + cn_keys)
    A = join[join.key.isin(A_keys)].copy()
    distract_pool = cv[~cv.path.isin(tt_files)].path.tolist()
    distract = rng.sample(distract_pool, a.n_distract)

    extract_tt(join, A_keys, a.tt, lambda k: f"{a.out}/A_tt/{k}.mp3")
    want_tw = {r.cv_filename: f"{a.out}/A_cv/{r.cv_filename}" for r in A.itertuples() if "zh-TW" in r.cv_filename}
    want_tw.update({p: f"{a.out}/A_distractor/{p}" for p in distract})
    got = extract_cv(f"{a.cv_zhtw}/data/*.parquet", want_tw)
    want_cn = {r.cv_filename: f"{a.out}/A_cv/{r.cv_filename}" for r in A.itertuples() if "zh-CN" in r.cv_filename}
    got |= extract_cv(f"{a.cv_zhcn}/**/*.parquet", want_cn)
    rows = []
    for r in A.itertuples():
        rows.append({"key": r.key, "tt_path": f"A_tt/{r.key}.mp3", "cv_filename": r.cv_filename,
                     "cv_path": f"A_cv/{r.cv_filename}" if r.cv_filename in got else "",
                     "tt_split": r.split, "locale": "zh-TW" if "zh-TW" in r.cv_filename else "zh-CN",
                     "tier1_status": r.status, "client_id": r.client_id, "sentence": r.sentence})
    for p in distract:
        rows.append({"key": "", "tt_path": "", "cv_filename": p, "cv_path": f"A_distractor/{p}", "tt_split": "",
                     "locale": "zh-TW", "tier1_status": "distractor_not_in_tt", "client_id": "", "sentence": ""})
    pd.DataFrame(rows).to_csv(f"{a.out}/manifest_A.csv", index=False)
    print(f"[A] tt={len(A)} cv={len(got)} distractors={len(distract)}")

    # ---------------- Sample B ----------------
    tt_spk_counts = tt_tsv[tt_tsv.cv_filename.str.contains("zh-TW")].groupby("client_id").size()
    cv_held = cv[~cv.path.isin(tt_files)]
    held_counts = cv_held.groupby("client_id").size()
    eligible = [c for c, n in tt_spk_counts.items() if n >= a.k and held_counts.get(c, 0) >= a.k]
    eligible.sort()
    spk = rng.sample(eligible, min(a.n_spk, len(eligible)))
    other_pool = sorted(c for c, n in held_counts.items() if n >= a.k and c not in set(tt_spk_counts.index))
    other_spk = rng.sample(other_pool, min(a.n_spk, len(other_pool)))

    B_rows = []
    B_tt_keys = set()
    tw_join = join[join.cv_filename.str.contains("zh-TW")]
    for c in spk:
        ks = tw_join[tw_join.client_id == c].key.tolist(); ks.sort()
        for k in rng.sample(ks, a.k):
            B_tt_keys.add(k); B_rows.append({"group": "B_tt", "client_id": c, "path": f"B_tt/{c[:16]}/{k}.mp3", "key": k, "cv_filename": ""})
    want = {}
    for c in spk:
        ps = sorted(cv_held[cv_held.client_id == c].path.tolist())
        for p in rng.sample(ps, a.k):
            want[p] = f"{a.out}/B_cv_heldout/{c[:16]}/{p}"; B_rows.append({"group": "B_cv_heldout", "client_id": c, "path": f"B_cv_heldout/{c[:16]}/{p}", "key": "", "cv_filename": p})
    for c in other_spk:
        ps = sorted(cv_held[cv_held.client_id == c].path.tolist())
        for p in rng.sample(ps, a.k):
            want[p] = f"{a.out}/B_cv_other_speakers/{c[:16]}/{p}"; B_rows.append({"group": "B_cv_other_speakers", "client_id": c, "path": f"B_cv_other_speakers/{c[:16]}/{p}", "key": "", "cv_filename": p})
    key2cid = dict(zip(tw_join.key, tw_join.client_id))
    extract_tt(join, B_tt_keys, a.tt, lambda k: f"{a.out}/B_tt/{key2cid[k][:16]}/{k}.mp3")
    gotB = extract_cv(f"{a.cv_zhtw}/data/*.parquet", want)
    pd.DataFrame(B_rows).to_csv(f"{a.out}/manifest_B.csv", index=False)
    print(f"[B] speakers={len(spk)} other_speakers={len(other_spk)} tt_clips={len(B_tt_keys)} cv_clips={len(gotB)}/{len(want)}")


if __name__ == "__main__":
    main()
