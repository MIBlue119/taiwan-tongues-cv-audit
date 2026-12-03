#!/usr/bin/env python3
"""Metadata + transcript comparison: Taiwan-Tongues ASR CE (TT) vs Mozilla Common Voice (CV).

Method
------
1. Inventory the TT TSVs (train/test): rows, locale values, speakers, sentences,
   duplicate filenames, filename patterns (common_voice_<locale>_<id>.mp3), id ranges.
2. Read every ``.json``/``.txt`` member of the TT WebDataset tar shards (mp3s are
   skipped, never extracted) and join them to the TSV rows by clip basename; count
   field disagreements. Locale is compared case-insensitively (casing differences
   are counted separately).
3. zh-TW: join TT clips whose filename is ``common_voice_zh-TW_*`` to the original
   CV 25.0 zh-TW TSVs (validated / other / invalidated buckets, and official
   train/dev/test splits) by exact basename. Compare client_id, sentence_id,
   sentence, age, gender. Sentence differences are classified as:
   exact / equal after removing punctuation+whitespace (NFKC) / equal after
   Traditional<->Simplified conversion (OpenCC t2s on both sides) / '?' in TT in
   place of CV characters / same-length character substitutions / truncated
   prefix / different.
4. zh-CN: join TT ``common_voice_zh-CN_*`` clips by basename to two partial CV
   zh-CN mirrors (keeve101 = CV 21.0 official splits; masuidrive = CV 17.0 speaker
   subset). CV sentences (Simplified) are converted with OpenCC ``s2twp`` and ``s2t``
   and compared to TT after normalization. Missing sources degrade gracefully and
   coverage is reported.
5. Sentence pool test (filename-independent): distinct TT zh-TW sentences found
   verbatim in the CV 25.0 zh-TW sentence pool, and the reverse.
6. Speakers: TT client_ids that occur verbatim as CV client_ids; top-20 TT speakers.

All outputs are deterministic (sorted). No audio is decoded. Requires pandas,
pyarrow and OpenCC (``opencc`` or ``opencc-python-reimplemented``).
"""
from __future__ import annotations

import argparse
import csv
import difflib
import glob
import json
import os
import re
import sys
import tarfile
import time
import unicodedata
from collections import Counter

import pandas as pd
import pyarrow.parquet as pq

T0 = time.time()
FNAME_RE = re.compile(r"^common_voice_(zh-TW|zh-CN)_(\d+)\.mp3$")
TT_FIELDS = ["client_id", "sentence_id", "sentence", "age", "gender"]


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def pct(n: int, d: int) -> float | None:
    return round(100.0 * n / d, 4) if d else None


def basename(p: str) -> str:
    return str(p).replace("\\", "/").rsplit("/", 1)[-1]


def read_tsv(path: str) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", quoting=csv.QUOTE_NONE, keep_default_na=False,
                       dtype=str, encoding="utf-8")


# ---------------------------------------------------------------- text helpers
_CONVERTERS: dict = {}


def converter(cfg: str):
    if cfg not in _CONVERTERS:
        import opencc
        try:
            _CONVERTERS[cfg] = opencc.OpenCC(cfg)
        except Exception:
            _CONVERTERS[cfg] = opencc.OpenCC(cfg + ".json")
    return _CONVERTERS[cfg]


def conv(text: str, cfg: str) -> str:
    return converter(cfg).convert(text)


def norm(text: str) -> str:
    """NFKC, then drop Unicode punctuation (P*), separators (Z*), whitespace, controls."""
    t = unicodedata.normalize("NFKC", str(text))
    return "".join(ch for ch in t if not ch.isspace()
                   and unicodedata.category(ch)[0] not in ("P", "Z", "C"))


def qmark_substitution(tt: str, cv: str) -> list[str] | None:
    """If tt equals cv except that some cv characters appear as '?' in tt, return those cv chars."""
    if len(tt) != len(cv):
        return None
    diffs = [(a, b) for a, b in zip(tt, cv) if a != b]
    if diffs and all(a == "?" for a, _ in diffs):
        return [b for _, b in diffs]
    return None


def classify_sentence(tt: str, cv: str) -> str:
    if tt == cv:
        return "exact"
    if tt.strip() == cv.strip():
        return "leading/trailing whitespace only"
    if norm(tt) == norm(cv):
        return "punctuation/whitespace/width only"
    if norm(conv(tt, "t2s")) == norm(conv(cv, "t2s")):
        return "traditional/simplified variant"
    if qmark_substitution(tt, cv) or qmark_substitution(conv(tt, "t2s"), conv(cv, "t2s")):
        return "'?' in TT in place of CV character(s)"
    ns, cs = norm(conv(tt, "t2s")), norm(conv(cv, "t2s"))
    if len(ns) == len(cs):
        return "same length, character substitutions (e.g. variant characters)"
    if len(ns) < len(cs) and cs.startswith(ns):
        return "TT is a truncated prefix of CV"
    if len(ns) > len(cs) and ns.startswith(cs):
        return "CV is a truncated prefix of TT"
    return "different"


# ---------------------------------------------------------------- 1. TT inventory
def load_tt(tt_dir: str) -> pd.DataFrame:
    frames = []
    for split in ("train", "test"):
        p = os.path.join(tt_dir, f"{split}.tsv")
        df = read_tsv(p)
        df["split"] = split
        frames.append(df)
        log(f"TT {split}.tsv: {len(df):,} rows")
    tt = pd.concat(frames, ignore_index=True)
    tt["basename"] = tt["path"].map(basename)
    m = tt["basename"].str.extract(FNAME_RE)
    tt["prefix"] = m[0].fillna("other")
    tt["clip_num"] = pd.to_numeric(m[1], errors="coerce")
    return tt


def tt_inventory(tt: pd.DataFrame) -> dict:
    inv: dict = {"rows_total": int(len(tt)), "per_split": {}}
    for split, g in tt.groupby("split", sort=True):
        inv["per_split"][split] = {
            "rows": int(len(g)),
            "locale_values": {(k if k else "<empty>"): int(v)
                              for k, v in sorted(Counter(g["locale"]).items())},
            "filename_prefix": {k: int(v) for k, v in sorted(Counter(g["prefix"]).items())},
            "unique_client_ids": int(g["client_id"].nunique()),
            "unique_sentences": int(g["sentence"].nunique()),
            "duplicate_filename_rows": int(g["basename"].duplicated(keep=False).sum()),
            "windows_backslash_paths": int(g["path"].str.contains("\\\\", regex=True).sum()),
        }
    inv["unique_client_ids"] = int(tt["client_id"].nunique())
    inv["unique_sentences"] = int(tt["sentence"].nunique())
    inv["duplicate_filename_rows_total"] = int(tt["basename"].duplicated(keep=False).sum())
    inv["duplicate_filenames_distinct"] = int(tt.loc[tt["basename"].duplicated(), "basename"].nunique())
    tr = set(tt.loc[tt.split == "train", "basename"])
    te = set(tt.loc[tt.split == "test", "basename"])
    inv["filenames_in_both_train_and_test"] = len(tr & te)
    inv["filenames_in_both_train_and_test_list"] = sorted(tr & te)
    inv["windows_backslash_paths_total"] = int(tt["path"].str.contains("\\\\", regex=True).sum())
    inv["clip_id_range"] = {}
    for pre, g in tt[tt.prefix != "other"].groupby("prefix", sort=True):
        inv["clip_id_range"][pre] = {"min": int(g.clip_num.min()), "max": int(g.clip_num.max())}
    ct = pd.crosstab(tt["locale"].replace("", "<empty>"), tt["prefix"])
    inv["locale_vs_filename_prefix"] = {r: {c: int(ct.loc[r, c]) for c in ct.columns} for r in ct.index}
    empty = tt[tt.locale == ""]
    inv["empty_locale_rows"] = {
        "rows": int(len(empty)),
        "by_split": {k: int(v) for k, v in sorted(Counter(empty["split"]).items())},
        "by_prefix": {k: int(v) for k, v in sorted(Counter(empty["prefix"]).items())},
        "distinct_client_ids": int(empty["client_id"].nunique()),
    }
    return inv


# ---------------------------------------------------------------- 2. tar vs TSV
def read_tar_meta(tt_dir: str) -> pd.DataFrame:
    rows = []
    shards = sorted(glob.glob(os.path.join(tt_dir, "train", "*.tar"))) + \
        sorted(glob.glob(os.path.join(tt_dir, "test", "*.tar")))
    for shard in shards:
        recs: dict = {}
        with tarfile.open(shard, mode="r:") as tf:
            for mem in tf:
                if not mem.isfile():
                    continue
                key, _, ext = mem.name.rpartition(".")
                if ext not in ("json", "txt"):
                    continue
                data = tf.extractfile(mem).read().decode("utf-8")
                recs.setdefault(key, {})[ext] = data
        for key in sorted(recs):
            r = recs[key]
            j = json.loads(r["json"]) if "json" in r else {}
            rows.append({"shard": os.path.basename(shard), "key": key,
                         "has_json": "json" in r, "has_txt": "txt" in r,
                         "txt": r.get("txt"), **{f"j_{k}": v for k, v in j.items()}})
        log(f"tar {os.path.basename(shard)}: {len(recs):,} samples")
    df = pd.DataFrame(rows)
    df["basename"] = df["j_path"].fillna("").map(basename)
    return df


def tar_vs_tsv(tar: pd.DataFrame, tt: pd.DataFrame) -> dict:
    res: dict = {"tar_samples": int(len(tar)),
                 "samples_missing_json": int((~tar.has_json).sum()),
                 "samples_missing_txt": int((~tar.has_txt).sum()),
                 "tar_samples_per_split": {k: int(v) for k, v in sorted(Counter(tar["j_split"]).items())},
                 "duplicate_basenames_in_tar": int(tar["basename"].duplicated(keep=False).sum())}
    tsv = tt.drop_duplicates(["split", "basename"])
    m = tar.merge(tsv, left_on=["j_split", "basename"], right_on=["split", "basename"],
                  how="left", indicator=True)
    joined = m[m["_merge"] == "both"]
    res["joined_to_tsv_same_split"] = int(len(joined))
    res["not_joined"] = int((m["_merge"] != "both").sum())
    any_split = set(tt["basename"])
    res["joined_to_tsv_any_split"] = int(tar["basename"].isin(any_split).sum())
    tsv_keys = set(zip(tt.split, tt.basename))
    tar_keys = set(zip(tar.j_split, tar.basename))
    res["tsv_rows_without_tar_sample"] = len(tsv_keys - tar_keys)
    mism = {}
    for f in TT_FIELDS:
        mism[f] = int((joined[f"j_{f}"].fillna("") != joined[f]).sum())
    mism["locale_case_insensitive"] = int(
        (joined["j_locale"].fillna("").str.lower() != joined["locale"].str.lower()).sum())
    mism["locale_case_sensitive"] = int((joined["j_locale"].fillna("") != joined["locale"]).sum())
    mism["txt_vs_tsv_sentence"] = int((joined["txt"].fillna("") != joined["sentence"]).sum())
    mism["txt_vs_json_sentence"] = int((joined["txt"].fillna("") != joined["j_sentence"].fillna("")).sum())
    mism["path_after_slash_normalization"] = int(
        (joined["j_path"].fillna("") != joined["path"].str.replace("\\", "/", regex=False)).sum())
    res["field_mismatches"] = mism
    res["json_locale_values"] = {(k if k else "<empty>"): int(v)
                                 for k, v in sorted(Counter(tar["j_locale"].fillna("")).items())}
    return res


# ---------------------------------------------------------------- 3. zh-TW
def load_cv_zhtw(d: str) -> dict:
    out = {}
    for name in ("validated", "other", "invalidated", "train", "dev", "test"):
        p = os.path.join(d, f"{name}.tsv")
        out[name] = read_tsv(p)
        log(f"CV25 zh-TW {name}.tsv: {len(out[name]):,} rows")
    for name in ("validated_sentences", "unvalidated_sentences", "clip_durations"):
        p = os.path.join(d, f"{name}.tsv")
        if os.path.exists(p):
            out[name] = read_tsv(p)
    return out


def zhtw_join(tt: pd.DataFrame, cv: dict, out_dir: str) -> tuple[dict, pd.DataFrame]:
    q = tt[tt.prefix == "zh-TW"].copy()
    buckets = []
    for b in ("validated", "other", "invalidated"):
        x = cv[b].copy()
        x["bucket"] = b
        buckets.append(x)
    cvall = pd.concat(buckets, ignore_index=True)
    res: dict = {"tt_zhtw_rows": int(len(q)),
                 "cv_bucket_rows": {b: int(len(cv[b])) for b in ("validated", "other", "invalidated")},
                 "cv_paths_in_multiple_buckets": int(cvall["path"].duplicated().sum())}
    cvall = cvall.drop_duplicates("path")
    m = q.merge(cvall[["path", "bucket"] + TT_FIELDS], left_on="basename", right_on="path",
                how="left", suffixes=("", "_cv"))
    found = m[m["bucket"].notna()].copy()
    res["found"] = int(len(found))
    res["found_pct"] = pct(len(found), len(q))
    res["found_by_tt_split"] = {s: {"rows": int((q.split == s).sum()),
                                    "found": int((found.split == s).sum())}
                                for s in ("train", "test")}
    res["bucket_distribution"] = {b: int(v) for b, v in sorted(Counter(found["bucket"]).items())}
    if "clip_durations" in cv:
        res["found_in_clip_durations"] = int(q["basename"].isin(set(cv["clip_durations"]["clip"])).sum())
    eq = {}
    for f in TT_FIELDS:
        same = int((found[f] == found[f + "_cv"]).sum())
        eq[f] = {"equal": same, "mismatch": int(len(found) - same), "equal_pct": pct(same, len(found))}
    res["field_equality"] = eq
    found["sentence_class"] = [classify_sentence(a, b) for a, b in zip(found["sentence"], found["sentence_cv"])]
    res["sentence_classes"] = {k: int(v) for k, v in sorted(Counter(found["sentence_class"]).items())}
    mask = pd.Series(False, index=found.index)
    for f in TT_FIELDS:
        mask |= found[f] != found[f + "_cv"]
    mis = found[mask].copy()
    mis["mismatched_fields"] = [";".join(f for f in TT_FIELDS if r[f] != r[f + "_cv"])
                                for _, r in mis.iterrows()]
    mis["sentence_similarity"] = [round(difflib.SequenceMatcher(None, a, b).ratio(), 4)
                                  for a, b in zip(mis["sentence"], mis["sentence_cv"])]
    qchars = Counter()
    for a, b in zip(mis["sentence"], mis["sentence_cv"]):
        qchars.update(qmark_substitution(a, b) or [])
    res["qmark_substituted_cv_chars"] = {f"{ch} (U+{ord(ch):04X})": int(v) for ch, v in qchars.most_common()}
    cid = mis[mis["client_id"] != mis["client_id_cv"]]
    cv_ids = set(cvall["client_id"])
    res["client_id_mismatch_pairs"] = [
        {"tt_client_id": a, "cv_client_id": b, "rows": int(n), "tt_id_present_elsewhere_in_cv25": a in cv_ids}
        for (a, b), n in sorted(Counter(zip(cid["client_id"], cid["client_id_cv"])).items())]
    ag = mis[(mis["age"] != mis["age_cv"]) | (mis["gender"] != mis["gender_cv"])]
    res["age_gender_mismatch_rows"] = ag[["basename", "age", "age_cv", "gender", "gender_cv"]].to_dict("records")
    res["rows_with_any_field_mismatch"] = int(len(mis))
    res["mismatch_field_combinations"] = {k: int(v) for k, v in sorted(Counter(mis["mismatched_fields"]).items())}
    cols = ["split", "basename", "bucket", "mismatched_fields", "sentence_class", "sentence_similarity"]
    for f in TT_FIELDS:
        cols += [f, f + "_cv"]
    mis = mis.sort_values(["clip_num", "split"])[cols]
    mis.to_csv(os.path.join(out_dir, "zhtw_field_mismatches.csv"), index=False)

    # evaluation leakage across official CV splits
    split_sets = {s: set(cv[s]["path"]) for s in ("train", "dev", "test")}
    leak = {}
    for tts in ("train", "test"):
        names = q.loc[q.split == tts, "basename"]
        leak[f"tt_{tts}"] = {f"in_cv_{s}": int(names.isin(split_sets[s]).sum()) for s in ("train", "dev", "test")}
    res["cv_official_split_overlap"] = leak
    res["cv_official_split_sizes"] = {s: len(v) for s, v in split_sets.items()}
    rows = []
    for s in ("test", "dev"):
        sub = q[(q.split == "train") & q.basename.isin(split_sets[s])].copy()
        sub["cv_split"] = s
        rows.append(sub)
    lk = pd.concat(rows).sort_values(["cv_split", "clip_num"], ascending=[False, True])
    lk[["cv_split", "basename", "client_id", "sentence_id", "sentence"]].to_csv(
        os.path.join(out_dir, "tt_train_in_cv_test.csv"), index=False)
    res["mismatch_examples"] = mis.head(10)[["basename", "mismatched_fields", "sentence", "sentence_cv"]].to_dict("records")
    unmatched = m[m["bucket"].isna()][["split", "basename", "client_id", "sentence", "locale", "prefix"]]
    return res, unmatched


# ---------------------------------------------------------------- 4. zh-CN
def download_status(log_path: str) -> dict:
    if not os.path.exists(log_path):
        return {"log_found": False}
    txt = open(log_path, encoding="utf-8", errors="replace").read()
    return {"log_found": True, "keeve_done": "DONE keeve" in txt, "masuidrive_done": "DONE masuidrive" in txt}


def read_parquets(files: list[str], cols: list[str], src: str) -> tuple[pd.DataFrame, list[str]]:
    frames, bad = [], []
    for f in files:
        try:
            pf = pq.ParquetFile(f)
            t = pf.read(columns=cols).flatten()  # struct audio{path} -> column "audio.path"
            df = t.to_pandas()
            df.columns = [c.replace(".", "_") for c in df.columns]
            df["file"] = os.path.basename(f)
            frames.append(df)
        except Exception as e:  # partially downloaded / corrupt file
            bad.append(f"{os.path.basename(f)}: {type(e).__name__}: {e}")
    log(f"{src}: read {len(frames)}/{len(files)} parquet files")
    if not frames:
        return pd.DataFrame(), bad
    return pd.concat(frames, ignore_index=True), bad


def load_keeve(d: str) -> tuple[pd.DataFrame, dict]:
    files = sorted(glob.glob(os.path.join(d, "data", "*.parquet")))
    df, bad = read_parquets(files, ["client_id", "path", "sentence", "up_votes", "down_votes",
                                    "age", "gender", "locale", "segment", "source"], "keeve101")
    info = {"dir": d, "parquet_files": len(files), "unreadable_files": bad, "rows": int(len(df))}
    if len(df):
        df["basename"] = df["path"].map(basename)
        df["cv_split"] = df["file"].str.split("-").str[0]
        info["rows_per_split"] = {k: int(v) for k, v in sorted(Counter(df["cv_split"]).items())}
        info["duplicate_basenames"] = int(df["basename"].duplicated().sum())
    return df, info


def load_masuidrive(d: str) -> tuple[pd.DataFrame, dict]:
    files = sorted(glob.glob(os.path.join(d, "*.parquet")))
    df, bad = read_parquets(files, ["client_id", "sentence_id", "sentence", "age", "gender",
                                    "locale", "audio.path"], "masuidrive")
    info = {"dir": d, "parquet_files": len(files), "unreadable_files": bad, "rows": int(len(df)),
            "expected_rows_per_readme": 125098}
    if len(df):
        df["basename"] = df["audio_path"].map(basename)
        info["duplicate_basenames"] = int(df["basename"].duplicated().sum())
    return df, info


def zhcn_join(tt: pd.DataFrame, keeve: pd.DataFrame, masu: pd.DataFrame, out_dir: str) -> tuple[dict, pd.DataFrame]:
    q = tt[tt.prefix == "zh-CN"].copy()
    res: dict = {"tt_zhcn_rows": int(len(q))}
    k = keeve.drop_duplicates("basename") if len(keeve) else pd.DataFrame(columns=["basename"])
    mz = masu.drop_duplicates("basename") if len(masu) else pd.DataFrame(columns=["basename"])
    ks, ms = set(k["basename"]), set(mz["basename"])
    in_k, in_m = q.basename.isin(ks), q.basename.isin(ms)
    res["coverage"] = {
        "in_keeve101_cv21": int(in_k.sum()), "in_keeve101_pct": pct(int(in_k.sum()), len(q)),
        "in_masuidrive_cv17": int(in_m.sum()), "in_masuidrive_pct": pct(int(in_m.sum()), len(q)),
        "in_both": int((in_k & in_m).sum()),
        "in_union": int((in_k | in_m).sum()), "in_union_pct": pct(int((in_k | in_m).sum()), len(q)),
        "in_neither": int((~(in_k | in_m)).sum()),
    }
    if len(k):
        res["coverage"]["keeve101_by_cv_split"] = {
            s: int(v) for s, v in sorted(Counter(q.loc[in_k, "basename"].map(
                dict(zip(k.basename, k.cv_split)))).items())}
    # one CV record per TT clip: keeve101 first, else masuidrive
    recs = []
    if len(k):
        recs.append(k[["basename", "client_id", "sentence", "age", "gender"]].assign(cv_source="keeve101_cv21"))
    if len(mz):
        recs.append(mz[["basename", "client_id", "sentence", "age", "gender", "sentence_id"]].assign(cv_source="masuidrive_cv17"))
    if not recs:
        res["note"] = "no CV zh-CN source available"
        return res, q[["split", "basename", "client_id", "sentence", "locale", "prefix"]]
    cvr = pd.concat(recs, ignore_index=True).drop_duplicates("basename", keep="first")
    m = q.merge(cvr, on="basename", how="inner", suffixes=("", "_cv"))
    for c in ("age_cv", "gender_cv", "sentence_cv", "client_id_cv"):
        m[c] = m[c].fillna("")
    n = len(m)
    res["matched_rows"] = int(n)
    res["matched_by_source"] = {k_: int(v) for k_, v in sorted(Counter(m["cv_source"]).items())}
    res["client_id_equal"] = int((m.client_id == m.client_id_cv).sum())
    res["client_id_equal_pct"] = pct(res["client_id_equal"], n)
    res["age_equal_pct"] = pct(int((m.age == m.age_cv).sum()), n)
    res["gender_equal_pct"] = pct(int((m.gender == m.gender_cv).sum()), n)
    if len(mz):
        mm = q.merge(mz[["basename", "sentence_id", "client_id"]], on="basename", suffixes=("", "_cv"))
        res["masuidrive_sentence_id_equal"] = {"matched": int(len(mm)),
                                               "equal": int((mm.sentence_id == mm.sentence_id_cv).sum())}
        res["masuidrive_client_id_equal"] = int((mm.client_id == mm.client_id_cv).sum())
    if len(k):
        mk = q.merge(k[["basename", "client_id"]], on="basename", suffixes=("", "_cv"))
        res["keeve101_client_id_equal"] = {"matched": int(len(mk)),
                                           "equal": int((mk.client_id == mk.client_id_cv).sum())}
    log(f"zh-CN: converting {n:,} CV sentences with OpenCC")
    m["cv_s2twp"] = [conv(s, "s2twp") for s in m.sentence_cv]
    m["cv_s2t"] = [conv(s, "s2t") for s in m.sentence_cv]
    m["tt_t2s"] = [conv(s, "t2s") for s in m.sentence]
    ntt = m.sentence.map(norm)
    cmp = {
        "raw_exact": (m.sentence == m.sentence_cv),
        "normalized_no_conversion": ntt == m.sentence_cv.map(norm),
        "cv_s2twp_exact": m.sentence == m.cv_s2twp,
        "cv_s2twp_normalized": ntt == m.cv_s2twp.map(norm),
        "cv_s2t_exact": m.sentence == m.cv_s2t,
        "cv_s2t_normalized": ntt == m.cv_s2t.map(norm),
        "tt_t2s_vs_cv_normalized": m.tt_t2s.map(norm) == m.sentence_cv.map(norm),
    }
    res["sentence_equality"] = {k_: {"equal": int(v.sum()), "pct": pct(int(v.sum()), n)} for k_, v in cmp.items()}
    either = cmp["cv_s2twp_normalized"] | cmp["cv_s2t_normalized"] | cmp["tt_t2s_vs_cv_normalized"]
    res["sentence_equality"]["any_conversion_normalized"] = {"equal": int(either.sum()), "pct": pct(int(either.sum()), n)}
    m["sentence_class"] = [classify_sentence(a, b) for a, b in zip(m.sentence, m.sentence_cv)]
    res["sentence_classes"] = {k_: int(v) for k_, v in sorted(Counter(m["sentence_class"]).items())}
    m["sim_t2s"] = [round(difflib.SequenceMatcher(None, norm(a), norm(b)).ratio(), 4)
                    for a, b in zip(m.tt_t2s, m.sentence_cv)]
    res["non_matching_after_any_conversion_similarity"] = (
        m.loc[~either, "sim_t2s"].describe().round(4).to_dict() if (~either).any() else {})
    m = m.sort_values(["clip_num", "split"]).reset_index(drop=True)
    m["s2twp_norm_equal"] = m.sentence.map(norm) == m.cv_s2twp.map(norm)
    m["s2t_norm_equal"] = m.sentence.map(norm) == m.cv_s2t.map(norm)
    cols = ["split", "basename", "cv_source", "sentence", "sentence_cv", "cv_s2twp", "cv_s2t",
            "s2twp_norm_equal", "s2t_norm_equal", "sentence_class", "sim_t2s"]
    idx = sorted({int(round(i * (n - 1) / 19)) for i in range(20)}) if n >= 20 else list(range(n))
    m.loc[idx, cols].rename(columns={"sentence": "tt_sentence", "sentence_cv": "cv_sentence"}).to_csv(
        os.path.join(out_dir, "zhcn_sentence_examples.csv"), index=False)
    bad = m[~(m.s2twp_norm_equal | m.s2t_norm_equal)]
    bad[cols].rename(columns={"sentence": "tt_sentence", "sentence_cv": "cv_sentence"}).to_csv(
        os.path.join(out_dir, "zhcn_sentence_mismatches.csv"), index=False)
    res["rows_not_equal_under_s2twp_or_s2t"] = int(len(bad))
    res["examples"] = m.loc[idx, ["basename", "sentence", "sentence_cv", "cv_s2twp", "cv_s2t"]].to_dict("records")
    unmatched = q[~(in_k | in_m)][["split", "basename", "client_id", "sentence", "locale", "prefix"]]
    return res, unmatched


# ---------------------------------------------------------------- 5. sentence pool
def sentence_pool(tt: pd.DataFrame, cv: dict) -> dict:
    tts = set(tt.loc[tt.prefix == "zh-TW", "sentence"])
    pool_v = set(cv["validated"]["sentence"])
    if "validated_sentences" in cv:
        pool_v |= set(cv["validated_sentences"]["sentence"])
    pool_all = set(pool_v)
    for b in ("other", "invalidated"):
        pool_all |= set(cv[b]["sentence"])
    if "unvalidated_sentences" in cv:
        pool_all |= set(cv["unvalidated_sentences"]["sentence"])
    tts_n = {norm(s) for s in tts}
    pool_v_n = {norm(s) for s in pool_v}
    res = {
        "tt_zhtw_distinct_sentences": len(tts),
        "cv_validated_pool_distinct": len(pool_v),
        "cv_all_pool_distinct": len(pool_all),
        "tt_in_cv_validated_pool": len(tts & pool_v), "tt_in_cv_validated_pool_pct": pct(len(tts & pool_v), len(tts)),
        "tt_in_cv_all_pool": len(tts & pool_all), "tt_in_cv_all_pool_pct": pct(len(tts & pool_all), len(tts)),
        "tt_in_cv_validated_pool_normalized_pct": pct(len(tts_n & pool_v_n), len(tts_n)),
        "reverse_cv_validated_pool_in_tt": len(pool_v & tts),
        "reverse_cv_validated_pool_in_tt_pct": pct(len(pool_v & tts), len(pool_v)),
        "tt_not_in_cv_all_pool_examples": sorted(tts - pool_all)[:20],
        "pool_definition": "validated = validated_sentences.tsv + validated.tsv; all = validated + other + invalidated + unvalidated_sentences.tsv",
    }
    return res


# ---------------------------------------------------------------- 6. speakers
def speakers(tt: pd.DataFrame, cv: dict, keeve: pd.DataFrame, masu: pd.DataFrame) -> dict:
    cv_tw = pd.concat([cv[b] for b in ("validated", "other", "invalidated")]).drop_duplicates("path")
    tw_counts = cv_tw["client_id"].value_counts()
    twv_counts = cv["validated"]["client_id"].value_counts()
    k_counts = keeve.drop_duplicates("basename")["client_id"].value_counts() if len(keeve) else pd.Series(dtype=int)
    m_counts = masu.drop_duplicates("basename")["client_id"].value_counts() if len(masu) else pd.Series(dtype=int)
    tt_ids = set(tt.client_id)
    res = {"tt_distinct_client_ids": len(tt_ids),
           "tt_distinct_client_ids_by_prefix": {p: int(g.client_id.nunique()) for p, g in tt.groupby("prefix", sort=True)},
           "in_cv25_zhtw": len(tt_ids & set(tw_counts.index)),
           "in_cv21_keeve101": len(tt_ids & set(k_counts.index)),
           "in_cv17_masuidrive": len(tt_ids & set(m_counts.index))}
    all_cv = set(tw_counts.index) | set(k_counts.index) | set(m_counts.index)
    res["in_any_cv_source"] = len(tt_ids & all_cv)
    res["in_any_cv_source_pct"] = pct(res["in_any_cv_source"], len(tt_ids))
    for p, g in tt.groupby("prefix", sort=True):
        ids = set(g.client_id)
        res[f"{p}_client_ids_in_any_cv_source"] = {"distinct": len(ids), "in_cv": len(ids & all_cv)}
    vc = tt.groupby("client_id").agg(tt_clips=("basename", "size"),
                                     tt_zhtw=("prefix", lambda s: int((s == "zh-TW").sum())),
                                     tt_zhcn=("prefix", lambda s: int((s == "zh-CN").sum())))
    vc = vc.reset_index().sort_values(["tt_clips", "client_id"], ascending=[False, True]).head(20)
    top = []
    for _, r in vc.iterrows():
        c = r.client_id
        top.append({"client_id": c[:16] + "...", "tt_clips": int(r.tt_clips), "tt_zhTW": int(r.tt_zhtw),
                    "tt_zhCN": int(r.tt_zhcn), "cv25_zhtw_all": int(tw_counts.get(c, 0)),
                    "cv25_zhtw_validated": int(twv_counts.get(c, 0)),
                    "cv21_keeve101": int(k_counts.get(c, 0)), "cv17_masuidrive": int(m_counts.get(c, 0))})
    res["top20"] = top
    return res


# ---------------------------------------------------------------- report
def md_table(rows: list[dict], cols: list[str] | None = None) -> str:
    if not rows:
        return "_none_\n"
    cols = cols or list(rows[0].keys())
    esc = lambda v: str(v).replace("|", "\\|").replace("\n", " ")
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(esc(r.get(c, "")) for c in cols) + " |" for r in rows]
    return "\n".join(out) + "\n"


def kv_table(d: dict, k="metric", v="value") -> str:
    return md_table([{k: a, v: b} for a, b in d.items()])


def write_report(S: dict, path: str) -> None:
    L = ["# 01 - Metadata and transcript check: TT vs Common Voice\n",
         f"Generated by `scripts/01_metadata_transcript_check.py`. All numbers are also in `summary.json`.\n",
         "Join key: clip basename (`common_voice_<locale>_<id>.mp3`). Normalization = NFKC + remove Unicode "
         "punctuation, separators, whitespace and control characters.\n"]
    inv = S["tt_inventory"]
    L.append("## 1. TT inventory\n")
    rows = []
    for s, d in inv["per_split"].items():
        rows.append({"split": s, "rows": d["rows"], "zh-TW files": d["filename_prefix"].get("zh-TW", 0),
                     "zh-CN files": d["filename_prefix"].get("zh-CN", 0), "other files": d["filename_prefix"].get("other", 0),
                     "locale values": ", ".join(f"{k}={v}" for k, v in d["locale_values"].items()),
                     "unique client_ids": d["unique_client_ids"], "unique sentences": d["unique_sentences"],
                     "dup filename rows": d["duplicate_filename_rows"], "backslash paths": d["windows_backslash_paths"]})
    L.append(md_table(rows))
    L.append("\n" + kv_table({
        "total rows": inv["rows_total"], "unique client_ids (all)": inv["unique_client_ids"],
        "unique sentences (all)": inv["unique_sentences"],
        "duplicate filename rows (all)": inv["duplicate_filename_rows_total"],
        "filenames in both train and test": inv["filenames_in_both_train_and_test"],
        **{f"clip id range {k}": f'{v["min"]} - {v["max"]}' for k, v in inv["clip_id_range"].items()},
        "empty-locale rows": f'{inv["empty_locale_rows"]["rows"]} (by prefix: {inv["empty_locale_rows"]["by_prefix"]}, by split: {inv["empty_locale_rows"]["by_split"]})',
    }))
    if inv["filenames_in_both_train_and_test_list"]:
        L.append("\nFilenames present in both train and test: " + ", ".join(inv["filenames_in_both_train_and_test_list"]) + "\n")
    L.append("\nLocale column vs filename prefix:\n\n")
    L.append(md_table([{"locale": r, **c} for r, c in inv["locale_vs_filename_prefix"].items()]))

    tv = S["tar_vs_tsv"]
    L.append("\n## 2. WebDataset tar vs TSV\n")
    L.append(kv_table({"tar samples": tv["tar_samples"], "samples per split": tv["tar_samples_per_split"],
                       "joined to TSV (same split, basename)": tv["joined_to_tsv_same_split"],
                       "not joined": tv["not_joined"], "TSV rows without tar sample": tv["tsv_rows_without_tar_sample"],
                       "samples missing json / txt": f'{tv["samples_missing_json"]} / {tv["samples_missing_txt"]}',
                       "JSON locale values": tv["json_locale_values"]}))
    L.append("\nField mismatches among joined samples:\n\n" + kv_table(tv["field_mismatches"], "field", "mismatches"))
    L.append("\nThe JSON uses lowercase locale (`zh-tw`/`zh-cn`) whereas the TSV uses `zh-TW`/`zh-CN`; "
             "this is counted in `locale_case_sensitive` and ignored in `locale_case_insensitive`.\n")

    z = S["zhtw"]
    L.append("\n## 3. zh-TW clips vs CV 25.0 zh-TW\n")
    L.append(kv_table({"TT zh-TW rows": z["tt_zhtw_rows"], "found in CV25 (validated/other/invalidated)": f'{z["found"]} ({z["found_pct"]}%)',
                       "found in clip_durations.tsv": z.get("found_in_clip_durations"),
                       "found by TT split": z["found_by_tt_split"],
                       "bucket distribution": z["bucket_distribution"],
                       "CV paths in >1 bucket": z["cv_paths_in_multiple_buckets"],
                       "rows with any field mismatch": z["rows_with_any_field_mismatch"]}))
    L.append("\nPer-field equality (found rows):\n\n")
    L.append(md_table([{"field": f, **v} for f, v in z["field_equality"].items()]))
    L.append("\nSentence comparison classes:\n\n" + kv_table(z["sentence_classes"], "class", "rows"))
    L.append("\nMismatched-field combinations:\n\n" + kv_table(z["mismatch_field_combinations"], "fields", "rows"))
    if z["qmark_substituted_cv_chars"]:
        L.append("\nCV characters that appear as `?` in TT (occurrences): " +
                 ", ".join(f"{k}: {v}" for k, v in z["qmark_substituted_cv_chars"].items()) + "\n")
    L.append("\nclient_id mismatches (TT id -> CV id):\n\n" + md_table(z["client_id_mismatch_pairs"]))
    L.append("\nage/gender mismatches:\n\n" + md_table(z["age_gender_mismatch_rows"]))
    L.append("\nAll mismatched rows: `zhtw_field_mismatches.csv`. First 10:\n\n")
    L.append(md_table(z["mismatch_examples"]))
    L.append("\nOverlap of TT splits with CV 25.0 official splits (evaluation leakage check):\n\n")
    L.append(md_table([{"TT split": k, **v} for k, v in z["cv_official_split_overlap"].items()]))
    L.append(f'\nCV official split sizes: {z["cv_official_split_sizes"]}. List of TT train clips in CV test/dev: `tt_train_in_cv_test.csv`.\n')

    c = S["zhcn"]
    L.append("\n## 4. zh-CN clips vs partial CV zh-CN mirrors\n")
    L.append("Sources: keeve101 = CV 21.0 official train/dev/test only; masuidrive = CV 17.0 subset "
             "(speakers with 30-300 clips). Neither is a full zh-CN release, so coverage is a lower bound.\n\n")
    src = S["sources"]
    L.append(md_table([{"source": n, "status": "MISSING" if d.get("missing") else ("partial read" if d.get("unreadable_files") else "ok"),
                        "files read": f'{d.get("parquet_files", 0) - len(d.get("unreadable_files", []))}/{d.get("parquet_files", 0)}',
                        "rows": d.get("rows", 0), "dup basenames": d.get("duplicate_basenames", "")}
                       for n, d in src.items() if n != "download_log"]))
    L.append(f'\nDownload log status: {src.get("download_log")}\n\n')
    if "coverage" in c:
        L.append(kv_table({"TT zh-CN rows": c["tt_zhcn_rows"], **c["coverage"]}))
    if "matched_rows" in c:
        L.append("\n" + kv_table({"matched rows": c["matched_rows"], "matched by source": c["matched_by_source"],
                                  "client_id equal": f'{c["client_id_equal"]} ({c["client_id_equal_pct"]}%)',
                                  "age equal %": c["age_equal_pct"], "gender equal %": c["gender_equal_pct"],
                                  "masuidrive sentence_id equal": c.get("masuidrive_sentence_id_equal"),
                                  "rows not equal under s2twp or s2t (normalized)": c["rows_not_equal_under_s2twp_or_s2t"]}))
        L.append("\nSentence equality (TT vs CV):\n\n")
        L.append(md_table([{"comparison": k, **v} for k, v in c["sentence_equality"].items()]))
        L.append("\nSentence classes (same classifier as zh-TW; t2s applied to both sides for the variant test):\n\n" +
                 kv_table(c["sentence_classes"], "class", "rows"))
        L.append("\n20 examples (`zhcn_sentence_examples.csv`; non-matching rows in `zhcn_sentence_mismatches.csv`):\n\n")
        L.append(md_table(c["examples"]))
    elif "skipped" in c:
        L.append("zh-CN comparison skipped (--skip-zhcn).\n")

    p = S["sentence_pool"]
    L.append("\n## 5. Sentence pool (filename-independent)\n")
    L.append(kv_table({k: v for k, v in p.items() if k != "tt_not_in_cv_all_pool_examples"}))
    if p["tt_not_in_cv_all_pool_examples"]:
        L.append("\nTT zh-TW sentences not in any CV25 pool (first 20): " + " / ".join(p["tt_not_in_cv_all_pool_examples"]) + "\n")

    sp = S["speakers"]
    L.append("\n## 6. Speakers (client_id)\n")
    L.append(kv_table({k: v for k, v in sp.items() if k != "top20"}))
    L.append("\nTop-20 TT speakers by clip count (CV counts per source; zh-CN sources are partial):\n\n")
    L.append(md_table(sp["top20"]))

    L.append(f'\n## Unmatched\n\nTT rows not found in any available CV source: {S["unmatched_rows"]} (`unmatched.csv`).\n')
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(x if x.endswith("\n") else x + "\n" for x in L))


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tt", default="data/tt")
    ap.add_argument("--cv-zhtw", default="data/cv25_zhtw/source")
    ap.add_argument("--cv-zhcn-keeve", default="data/cv21_zhcn_keeve101")
    ap.add_argument("--cv-zhcn-masuidrive", default="data/cv17_zhcn_masuidrive")
    ap.add_argument("--download-log", default="data/download_zhcn.log")
    ap.add_argument("--out", default="results/01_metadata")
    ap.add_argument("--skip-zhcn", action="store_true", help="skip zh-CN parquet sources")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    S: dict = {"args": vars(a)}

    log("1. TT inventory")
    tt = load_tt(a.tt)
    S["tt_inventory"] = tt_inventory(tt)

    log("2. tar vs TSV")
    S["tar_vs_tsv"] = tar_vs_tsv(read_tar_meta(a.tt), tt)

    log("3. zh-TW join")
    cv = load_cv_zhtw(a.cv_zhtw)
    S["zhtw"], un_tw = zhtw_join(tt, cv, a.out)

    keeve = masu = pd.DataFrame()
    S["sources"] = {"download_log": download_status(a.download_log)}
    if a.skip_zhcn:
        S["zhcn"], un_cn = {"skipped": True}, tt.loc[tt.prefix == "zh-CN", ["split", "basename", "client_id", "sentence", "locale", "prefix"]]
    else:
        log("4. zh-CN join")
        if os.path.isdir(a.cv_zhcn_keeve):
            keeve, S["sources"]["keeve101_cv21"] = load_keeve(a.cv_zhcn_keeve)
        else:
            S["sources"]["keeve101_cv21"] = {"dir": a.cv_zhcn_keeve, "missing": True}
        if os.path.isdir(a.cv_zhcn_masuidrive):
            masu, S["sources"]["masuidrive_cv17"] = load_masuidrive(a.cv_zhcn_masuidrive)
        else:
            S["sources"]["masuidrive_cv17"] = {"dir": a.cv_zhcn_masuidrive, "missing": True}
        S["zhcn"], un_cn = zhcn_join(tt, keeve, masu, a.out)

    log("5. sentence pool")
    S["sentence_pool"] = sentence_pool(tt, cv)
    log("6. speakers")
    S["speakers"] = speakers(tt, cv, keeve, masu)

    un_other = tt.loc[tt.prefix == "other", ["split", "basename", "client_id", "sentence", "locale", "prefix"]]
    un = pd.concat([un_tw, un_cn, un_other]).sort_values(["prefix", "basename", "split"])
    un.to_csv(os.path.join(a.out, "unmatched.csv"), index=False)
    S["unmatched_rows"] = int(len(un))

    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(S, fh, ensure_ascii=False, indent=2, default=str)
    write_report(S, os.path.join(a.out, "report.md"))
    log(f"done -> {a.out}")


if __name__ == "__main__":
    sys.exit(main())
