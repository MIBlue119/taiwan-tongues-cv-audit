#!/usr/bin/env python3
"""Tier 3: speaker-embedding comparison of Taiwan-Tongues (TT) voices vs Common Voice (CV).

Question
--------
Are the *speakers* in TT the same people as the CV ``client_id`` they are labelled
with, measured on CV recordings that are NOT in TT?  If TT were an independent
recording effort its voices would not match CV client_ids on held-out CV clips.
Everything is judged at the speaker-cluster level (centroids over 10 clips), never
on a single clip.

Data (``--sample``, produced by scripts/00_make_samples.py)
----------------------------------------------------------
manifest_B.csv with groups
  B_tt                100 TT speakers x 10 TT clips (client_id from TT metadata)
  B_cv_heldout        the same 100 client_ids x 10 CV clips absent from TT
  B_cv_other_speakers 100 other CV speakers absent from TT x 10 clips (negatives)

Models (two independent systems)
--------------------------------
  redimnet2  ReDimNet2-B6 LM, trained on VoxBlink2+VoxCeleb2+CN-Celeb2
             (torch.hub PalabraAI/redimnet2, MIT)
  ecapa      SpeechBrain ECAPA-TDNN, speechbrain/spkrec-ecapa-voxceleb

Analysis per model
------------------
a. Calibration on CV-only trials: same-client_id pairs within B_cv_heldout vs
   different-client_id pairs across all 200 CV speakers -> EER, threshold at EER,
   thresholds at FAR = 0.1 % and 1 %.
b. Test: TT clip -> CV held-out clip cosines (same vs different client_id);
   speaker-level centroid identification of each TT speaker against the 200 CV
   speakers (top-1 accuracy, top1-top2 margin); fraction of TT speakers whose
   median TT->own-CV-heldout cosine exceeds the EER threshold.
c. Sanity control: TT speaker labels randomly reassigned from the 200 CV ids,
   centroid identification recomputed (expected ~1/200).
d. Outputs in --out: emb_<model>.npz, scores_<model>.csv, score_matrices_<model>.npz,
   speaker_match_<model>.csv, hist_<model>.png, speaker_scatter_<model>.png,
   summary.json, report.md

Usage
-----
python scripts/04_speaker_embedding.py --sample data/sample --out results/04_speaker \
    --models redimnet2,ecapa
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import sys
import time
import traceback
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# torchaudio >= 2.9 dropped the backend dispatcher that speechbrain 1.0.x probes
# at import time; provide a harmless stub (we never use torchaudio I/O here).
import torchaudio  # noqa: E402

if not hasattr(torchaudio, "list_audio_backends"):
    torchaudio.list_audio_backends = lambda: ["soundfile"]  # type: ignore[attr-defined]
import torchaudio.functional as AF  # noqa: E402
import soundfile as sf  # noqa: E402

TARGET_SR = 16000
REDIMNET_HUB = "PalabraAI/redimnet2"
REDIMNET_KW = dict(model_name="b6", train_type="lm", dataset="vb2+vox2+cnc2_v0", pretrained=True)
ECAPA_REPO = "speechbrain/spkrec-ecapa-voxceleb"

# dataviz reference palette (light mode): slot 1 blue, slot 2 orange
C_DIFF = "#2a78d6"
C_SAME = "#eb6834"
C_TEXT = "#0b0b0b"
C_TEXT2 = "#52514e"
C_GRID = "#d9d8d3"


def log(msg: str) -> None:
    print(f"[04_speaker {time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def set_determinism(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# --------------------------------------------------------------------------- audio
def load_clip(path: str) -> np.ndarray:
    """Decode MP3 -> float32 mono 16 kHz numpy array."""
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = torch.from_numpy(data.mean(axis=1))
    if sr != TARGET_SR:
        wav = AF.resample(wav, sr, TARGET_SR)
    return wav.numpy()


def load_all(paths: list[str], workers: int) -> list[np.ndarray]:
    out: list[np.ndarray | None] = [None] * len(paths)
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, wav in zip(range(len(paths)), ex.map(load_clip, paths)):
            out[i] = wav
            done += 1
            if done % 500 == 0 or done == len(paths):
                log(f"decoded {done}/{len(paths)} clips")
    return out  # type: ignore[return-value]


# --------------------------------------------------------------------------- models
class Embedder:
    name: str
    info: dict

    def __call__(self, wav: torch.Tensor) -> torch.Tensor:  # (1, T) -> (D,)
        raise NotImplementedError


class ReDimNet2Embedder(Embedder):
    name = "redimnet2"

    def __init__(self, device: str):
        t0 = time.time()
        self.model = torch.hub.load(REDIMNET_HUB, "redimnet2", trust_repo=True, **REDIMNET_KW)
        self.model = self.model.eval().to(device)
        hub_dir = torch.hub.get_dir()
        weight = f"{REDIMNET_KW['model_name']}-{REDIMNET_KW['dataset']}-{REDIMNET_KW['train_type']}.pt"
        ckpt = Path(hub_dir) / "checkpoints" / weight
        src_dir = Path(hub_dir) / (REDIMNET_HUB.replace("/", "_") + "_main")
        self.info = {
            "system": "ReDimNet2-B6 (large-margin fine-tuned), train set VoxBlink2+VoxCeleb2+CN-Celeb2",
            "license": "MIT",
            "torch_hub_repo": REDIMNET_HUB + ":main",
            "torch_hub_kwargs": REDIMNET_KW,
            "weights_url": f"https://github.com/{REDIMNET_HUB}/releases/download/v1.0.0/{weight}",
            "weights_file": str(ckpt),
            "weights_sha256": sha256_file(ckpt) if ckpt.exists() else None,
            "hub_source_dir": str(src_dir),
            "hub_source_sha256": {
                p.name: sha256_file(p) for p in sorted(src_dir.glob("redimnet2/*.py")) if p.is_file()
            } if src_dir.exists() else None,
            "github_head_sha": github_head_sha(REDIMNET_HUB),
            "embedding_dim": None,
            "load_seconds": round(time.time() - t0, 1),
        }
        self.device = device

    @torch.no_grad()
    def __call__(self, wav: torch.Tensor) -> torch.Tensor:
        return self.model(wav.to(self.device)).squeeze(0).float()


class EcapaEmbedder(Embedder):
    name = "ecapa"

    def __init__(self, device: str, savedir: Path):
        t0 = time.time()
        import huggingface_hub
        import speechbrain.utils.fetching as sbf

        # speechbrain 1.0.1 passes `use_auth_token` (removed in huggingface_hub 1.x)
        # and expects a requests HTTPError on 404; adapt both.
        _orig = sbf.huggingface_hub.hf_hub_download

        def _patched(*a, **k):
            k.pop("use_auth_token", None)
            try:
                return _orig(*a, **k)
            except huggingface_hub.errors.EntryNotFoundError as e:
                raise ValueError("File not found on HF hub") from e

        sbf.huggingface_hub.hf_hub_download = _patched
        from speechbrain.inference.speaker import EncoderClassifier

        savedir.mkdir(parents=True, exist_ok=True)
        self.model = EncoderClassifier.from_hparams(
            source=ECAPA_REPO, savedir=str(savedir), run_opts={"device": device}
        )
        self.model.eval()
        files = {}
        snapshot = None
        for f in sorted(savedir.iterdir()):
            real = Path(os.path.realpath(f))
            if real.is_file():
                files[f.name] = sha256_file(real)
                # one symlink level (savedir -> HF snapshot path) carries the commit hash
                link = Path(os.readlink(f)) if f.is_symlink() else real
                if "snapshots" in link.parts:
                    snapshot = link.parts[link.parts.index("snapshots") + 1]
        self.info = {
            "system": "SpeechBrain ECAPA-TDNN speaker encoder (VoxCeleb1+2)",
            "license": "Apache-2.0",
            "hf_repo": ECAPA_REPO,
            "hf_snapshot_commit": snapshot,
            "file_sha256": files,
            "savedir": str(savedir),
            "embedding_dim": None,
            "load_seconds": round(time.time() - t0, 1),
        }
        self.device = device

    @torch.no_grad()
    def __call__(self, wav: torch.Tensor) -> torch.Tensor:
        emb = self.model.encode_batch(wav.to(self.device))  # (1, 1, 192)
        return emb.reshape(-1).float()


def github_head_sha(repo: str) -> str | None:
    try:
        req = urllib.request.Request(
            f"https://api.github.com/repos/{repo}/commits/main",
            headers={"Accept": "application/vnd.github.sha", "User-Agent": "04_speaker_embedding"},
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.read().decode().strip()
    except Exception as e:  # best effort only
        log(f"could not query GitHub HEAD sha for {repo}: {e}")
        return None


def build_embedder(name: str, device: str, out: Path) -> Embedder:
    if name == "redimnet2":
        return ReDimNet2Embedder(device)
    if name == "ecapa":
        return EcapaEmbedder(device, out / "_models" / "ecapa")
    raise ValueError(f"unknown model {name!r} (choose from redimnet2, ecapa)")


def embed_all(emb: Embedder, wavs: list[np.ndarray]) -> np.ndarray:
    vecs = []
    t0 = time.time()
    for i, w in enumerate(wavs):
        v = emb(torch.from_numpy(w)[None])
        vecs.append(torch.nn.functional.normalize(v, dim=0).cpu().numpy())
        if (i + 1) % 500 == 0 or i + 1 == len(wavs):
            log(f"{emb.name}: embedded {i + 1}/{len(wavs)} clips ({time.time() - t0:.0f}s)")
    return np.stack(vecs).astype(np.float32)


# --------------------------------------------------------------------------- metrics
def eer_and_thresholds(target: np.ndarray, nontarget: np.ndarray) -> dict:
    from sklearn.metrics import roc_curve

    y = np.concatenate([np.ones(len(target)), np.zeros(len(nontarget))])
    s = np.concatenate([target, nontarget])
    fpr, tpr, thr = roc_curve(y, s)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float((fpr[i] + fnr[i]) / 2)
    res = {
        "n_target": int(len(target)),
        "n_nontarget": int(len(nontarget)),
        "eer": eer,
        "thr_eer": float(thr[i]),
        "target_mean": float(target.mean()),
        "target_std": float(target.std()),
        "nontarget_mean": float(nontarget.mean()),
        "nontarget_std": float(nontarget.std()),
    }
    for far in (0.01, 0.001):
        t = float(np.quantile(nontarget, 1 - far))
        res[f"thr_far{far:g}"] = t
        res[f"frr_at_far{far:g}"] = float((target < t).mean())
    return res


def near_duplicates(C: np.ndarray, names: list[str], heldout: set, thr: float) -> list[dict]:
    """Pairs of distinct speaker centroids whose cosine exceeds thr (possible duplicate client_ids)."""
    S = C @ C.T
    a, b = np.triu_indices(len(names), 1)
    hits = [(float(S[i, j]), i, j) for i, j in zip(a, b) if S[i, j] > thr]
    return [{"a_cid16": names[i][:16], "a_group": "B_cv_heldout" if names[i] in heldout else "B_cv_other_speakers",
             "b_cid16": names[j][:16], "b_group": "B_cv_heldout" if names[j] in heldout else "B_cv_other_speakers",
             "centroid_cos": round(c, 3)} for c, i, j in sorted(hits, reverse=True)]


def centroids(E: np.ndarray, labels: np.ndarray, order: list[str]) -> np.ndarray:
    C = np.stack([E[labels == l].mean(axis=0) for l in order])
    return C / np.linalg.norm(C, axis=1, keepdims=True)


def analyse_model(name: str, E: np.ndarray, man: pd.DataFrame, out: Path, seed: int,
                  n_shuffles: int) -> dict:
    g = man["group"].to_numpy()
    cid = man["client_id"].to_numpy()
    is_tt = g == "B_tt"
    is_ho = g == "B_cv_heldout"
    is_ot = g == "B_cv_other_speakers"
    is_cv = is_ho | is_ot

    tt_spk = sorted(set(cid[is_tt]))
    ho_spk = sorted(set(cid[is_ho]))
    ot_spk = sorted(set(cid[is_ot]))
    cv_spk = ho_spk + ot_spk
    assert tt_spk == ho_spk, "B_tt and B_cv_heldout must contain the same client_ids"
    assert not (set(ho_spk) & set(ot_spk)), "other-speaker group overlaps held-out speakers"

    # ---- (a) calibration on CV-only trials
    Ecv, cid_cv, g_cv = E[is_cv], cid[is_cv], g[is_cv]
    S_cv = Ecv @ Ecv.T
    iu = np.triu_indices(len(Ecv), k=1)
    same = cid_cv[iu[0]] == cid_cv[iu[1]]
    both_ho = (g_cv[iu[0]] == "B_cv_heldout") & (g_cv[iu[1]] == "B_cv_heldout")
    cal_target = S_cv[iu][same & both_ho]
    cal_nontarget = S_cv[iu][~same]
    cal = eer_and_thresholds(cal_target, cal_nontarget)
    thr = cal["thr_eer"]

    # ---- (b-i) TT clip -> CV held-out clip scores
    Ett, cid_tt, key_tt, path_tt = E[is_tt], cid[is_tt], man["key"].to_numpy()[is_tt], man["path"].to_numpy()[is_tt]
    Eho, cid_ho, path_ho = E[is_ho], cid[is_ho], man["path"].to_numpy()[is_ho]
    S = Ett @ Eho.T  # (1000, 1000)
    same_m = cid_tt[:, None] == cid_ho[None, :]
    test_target = S[same_m]
    test_nontarget = S[~same_m]
    test = eer_and_thresholds(test_target, test_nontarget)
    test["frac_target_above_thr_eer_cal"] = float((test_target > thr).mean())
    test["frac_nontarget_above_thr_eer_cal"] = float((test_nontarget > thr).mean())

    # clip-level identification of each TT clip among 2000 CV clips -> speaker of nearest clip
    S_all = Ett @ Ecv.T
    nn_cid = cid_cv[S_all.argmax(axis=1)]
    clip_top1 = float((nn_cid == cid_tt).mean())

    # ---- (b-ii) speaker-level centroid identification among 200 CV speakers
    C_tt = centroids(Ett, cid_tt, tt_spk)
    C_cv = centroids(Ecv, cid_cv, cv_spk)
    SC = C_tt @ C_cv.T  # (100, 200)
    order = np.argsort(-SC, axis=1)
    rows = []
    for i, s in enumerate(tt_spk):
        true_j = cv_spk.index(s)
        top1, top2 = order[i, 0], order[i, 1]
        rank = int(np.where(order[i] == true_j)[0][0]) + 1
        own = S[cid_tt == s][:, cid_ho == s]  # (10, 10) TT clips -> own CV held-out clips
        impostor_best = float(np.delete(SC[i], true_j).max())
        tt_self = Ett[cid_tt == s] @ Ett[cid_tt == s].T
        ho_self = Eho[cid_ho == s] @ Eho[cid_ho == s].T
        iu_t, iu_h = np.triu_indices(len(tt_self), 1), np.triu_indices(len(ho_self), 1)
        rows.append({
            "client_id": s,
            "cid16": s[:16],
            "within_tt_median_cos": float(np.median(tt_self[iu_t])) if len(iu_t[0]) else np.nan,
            "within_cv_heldout_median_cos": float(np.median(ho_self[iu_h])) if len(iu_h[0]) else np.nan,
            "n_tt_clips": int((cid_tt == s).sum()),
            "n_cv_heldout_clips": int((cid_ho == s).sum()),
            "centroid_cos_own": float(SC[i, true_j]),
            "top1_client_id16": cv_spk[top1][:16],
            "top1_group": "B_cv_heldout" if cv_spk[top1] in ho_spk else "B_cv_other_speakers",
            "top1_cos": float(SC[i, top1]),
            "top2_cos": float(SC[i, top2]),
            "margin_top1_top2": float(SC[i, top1] - SC[i, top2]),
            "best_impostor_cos": impostor_best,
            "own_minus_best_impostor": float(SC[i, true_j] - impostor_best),
            "true_rank": rank,
            "top1_correct": bool(top1 == true_j),
            "median_clip_cos_own": float(np.median(own)),
            "min_clip_cos_own": float(own.min()),
            "max_clip_cos_own": float(own.max()),
            "median_above_thr_eer": bool(np.median(own) > thr),
            "median_above_thr_far1pct": bool(np.median(own) > cal["thr_far0.01"]),
            "median_above_thr_far0.1pct": bool(np.median(own) > cal["thr_far0.001"]),
            "frac_own_clip_pairs_above_thr_eer": float((own > thr).mean()),
        })
    spk = pd.DataFrame(rows).sort_values("own_minus_best_impostor").reset_index(drop=True)
    spk.to_csv(out / f"speaker_match_{name}.csv", index=False)

    speaker_level = {
        "n_tt_speakers": len(tt_spk),
        "n_cv_candidate_speakers": len(cv_spk),
        "top1_correct": int(spk["top1_correct"].sum()),
        "top1_accuracy": float(spk["top1_correct"].mean()),
        "true_rank_max": int(spk["true_rank"].max()),
        "margin_top1_top2_mean": float(spk["margin_top1_top2"].mean()),
        "margin_top1_top2_median": float(spk["margin_top1_top2"].median()),
        "margin_top1_top2_min": float(spk["margin_top1_top2"].min()),
        "own_minus_best_impostor_min": float(spk["own_minus_best_impostor"].min()),
        "centroid_cos_own_mean": float(spk["centroid_cos_own"].mean()),
        "centroid_cos_own_min": float(spk["centroid_cos_own"].min()),
        "best_impostor_cos_max": float(spk["best_impostor_cos"].max()),
        "frac_median_above_thr_eer": float(spk["median_above_thr_eer"].mean()),
        "frac_median_above_thr_far1pct": float(spk["median_above_thr_far1pct"].mean()),
        "frac_median_above_thr_far0.1pct": float(spk["median_above_thr_far0.1pct"].mean()),
        "clip_level_top1_accuracy_vs_2000_cv_clips": clip_top1,
        "near_duplicate_pairs_threshold": 0.8,
        "cv_cv_near_duplicate_pairs": near_duplicates(C_cv, cv_spk, set(ho_spk), 0.8),
        "tt_tt_near_duplicate_pairs": near_duplicates(C_tt, tt_spk, set(tt_spk), 0.8),
        "low_cohesion_speakers_cv_heldout": spk[spk["within_cv_heldout_median_cos"] < thr][
            ["cid16", "within_cv_heldout_median_cos", "within_tt_median_cos", "true_rank"]].to_dict("records"),
        "weakest_speakers": spk.head(5)[["cid16", "centroid_cos_own", "best_impostor_cos", "true_rank",
                                         "median_clip_cos_own", "min_clip_cos_own"]].to_dict("records"),
    }

    # ---- (c) shuffle control: random relabelling from the 200 CV ids
    rng = np.random.default_rng(seed)
    accs = []
    for _ in range(n_shuffles):
        fake = rng.choice(len(cv_spk), size=len(tt_spk), replace=False)
        accs.append(float((order[:, 0] == fake).mean()))
    shuffle = {
        "method": "TT speaker labels replaced by a random draw (without replacement) from the 200 CV ids; "
                  "centroid top-1 recomputed",
        "n_repeats": n_shuffles,
        "top1_accuracy_mean": float(np.mean(accs)),
        "top1_accuracy_max": float(np.max(accs)),
        "expected_chance": 1.0 / len(cv_spk),
    }

    # ---- (d) files: trial scores (all target trials + fixed-seed nontarget subsample), full matrices
    rng2 = np.random.default_rng(seed + 1)
    ti, tj = np.where(same_m)
    ni, nj = np.where(~same_m)
    keep = rng2.choice(len(ni), size=min(len(ni), 50000), replace=False)
    trials = pd.DataFrame({
        "tt_path": np.concatenate([path_tt[ti], path_tt[ni[keep]]]),
        "cv_path": np.concatenate([path_ho[tj], path_ho[nj[keep]]]),
        "tt_client_id16": np.concatenate([cid_tt[ti], cid_tt[ni[keep]]]).astype("U16"),
        "cv_client_id16": np.concatenate([cid_ho[tj], cid_ho[nj[keep]]]).astype("U16"),
        "same_client_id": np.concatenate([np.ones(len(ti), bool), np.zeros(len(keep), bool)]),
        "cosine": np.concatenate([S[ti, tj], S[ni[keep], nj[keep]]]),
    })
    trials.to_csv(out / f"scores_{name}.csv", index=False, float_format="%.5f")
    np.savez_compressed(
        out / f"score_matrices_{name}.npz",
        tt_vs_cv_heldout=S.astype(np.float32), tt_path=path_tt, cv_heldout_path=path_ho,
        tt_client_id=cid_tt, cv_heldout_client_id=cid_ho,
        centroid_tt_vs_cv=SC.astype(np.float32), centroid_tt_spk=np.array(tt_spk), centroid_cv_spk=np.array(cv_spk),
        thr_eer=thr,
    )

    plot_hist(name, cal_target, cal_nontarget, test_target, test_nontarget, cal, out / f"hist_{name}.png")
    plot_scatter(name, spk, thr, out / f"speaker_scatter_{name}.png", len(cv_spk))

    return {
        "calibration_cv_only": cal,
        "test_tt_vs_cv_heldout_clips": test,
        "speaker_level": speaker_level,
        "shuffle_control": shuffle,
        "files": {
            "scores_csv": f"scores_{name}.csv (all {len(ti)} same-client_id TT->CV-heldout trials + {len(keep)} "
                          f"random different-client_id trials; full 1000x1000 matrix in score_matrices_{name}.npz)",
            "speaker_table": f"speaker_match_{name}.csv",
            "histogram": f"hist_{name}.png",
            "scatter": f"speaker_scatter_{name}.png",
            "embeddings": f"emb_{name}.npz",
        },
    }


# --------------------------------------------------------------------------- plots
def _style(ax):
    ax.set_facecolor("#fcfcfb")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(C_GRID)
    ax.tick_params(colors=C_TEXT2, labelsize=9)
    ax.grid(True, axis="y", color=C_GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def plot_hist(name, cal_t, cal_n, tst_t, tst_n, cal, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bins = np.linspace(-0.3, 1.0, 131)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), facecolor="#fcfcfb", sharey=True)
    panels = [
        ("Calibration: CV held-out vs CV (no TT audio)", cal_t, cal_n,
         "same client_id (within CV held-out)", "different client_id (CV vs CV)"),
        ("Test: TT clip vs CV held-out clip", tst_t, tst_n,
         "same client_id (TT -> own CV held-out)", "different client_id"),
    ]
    for ax, (title, t, n, lt, ln) in zip(axes, panels):
        _style(ax)
        ax.hist(n, bins=bins, density=True, color=C_DIFF, alpha=0.75, label=f"{ln}  (n={len(n):,})")
        ax.hist(t, bins=bins, density=True, color=C_SAME, alpha=0.75, label=f"{lt}  (n={len(t):,})")
        ax.axvline(cal["thr_eer"], color=C_TEXT, linewidth=1.2, linestyle="--")
        ax.text(cal["thr_eer"] + 0.01, ax.get_ylim()[1] * 0.96,
                f"EER thr = {cal['thr_eer']:.3f}\n(CV-only EER {100 * cal['eer']:.2f} %)",
                color=C_TEXT, fontsize=8.5, va="top")
        ax.set_title(title, color=C_TEXT, fontsize=11, loc="left")
        ax.set_xlabel("cosine similarity (L2-normalised embeddings)", color=C_TEXT2)
        ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0, 0.86))
        ax.set_xlim(-0.3, 1.0)
    axes[0].set_ylabel("density", color=C_TEXT2)
    fig.suptitle(f"Speaker-similarity scores, model {name}", color=C_TEXT, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_scatter(name, spk: pd.DataFrame, thr: float, path: Path, n_cv: int):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 5.2), facecolor="#fcfcfb")
    _style(ax)
    ax.grid(True, axis="x", color=C_GRID, linewidth=0.6)
    ok = spk["top1_correct"].to_numpy()
    ax.scatter(spk["best_impostor_cos"][ok], spk["centroid_cos_own"][ok], s=26, color=C_SAME,
               edgecolor="#fcfcfb", linewidth=0.8, label=f"top-1 = own client_id (n={ok.sum()})")
    if (~ok).any():
        ax.scatter(spk["best_impostor_cos"][~ok], spk["centroid_cos_own"][~ok], s=40, color=C_DIFF,
                   marker="D", edgecolor="#fcfcfb", linewidth=0.8, label=f"top-1 = other speaker (n={(~ok).sum()})")
        for _, r in spk[~ok].iterrows():
            ax.annotate(r["cid16"][:8], (r["best_impostor_cos"], r["centroid_cos_own"]),
                        textcoords="offset points", xytext=(5, -3), fontsize=7.5, color=C_TEXT2)
    lo, hi = -0.2, 1.0
    ax.plot([lo, hi], [lo, hi], color=C_TEXT2, linewidth=0.8, linestyle=":")
    ax.axhline(thr, color=C_TEXT, linewidth=1.0, linestyle="--")
    ax.text(lo + 0.02, thr + 0.015, f"clip-level EER threshold {thr:.3f} (reference)", fontsize=8.5, color=C_TEXT)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(f"best impostor: max centroid cosine to the other {n_cv - 1} CV speakers", color=C_TEXT2)
    ax.set_ylabel("centroid cosine: TT speaker vs own CV held-out clips", color=C_TEXT2)
    ax.set_title(f"Speaker-level match, model {name} (one point per TT speaker)", color=C_TEXT, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- report
def fmt_pct(x: float) -> str:
    return f"{100 * x:.2f} %"


def write_report(summary: dict, out: Path) -> None:
    L = []
    L.append("# Tier 3: speaker-embedding comparison (TT voices vs CV client_ids on held-out CV audio)\n")
    L.append("**Question.** Are the speakers in `adi-gov-tw/Taiwan-Tongues-ASR-CE-dataset-zhtw` (TT) the same "
             "people as the Common Voice (CV) `client_id` they carry, measured on CV recordings that are *not* in TT? "
             "An independent recording effort would not reproduce CV speakers on held-out CV clips. "
             "Judged at the speaker-cluster level (10-clip centroids), never per clip.\n")
    d = summary["data"]
    L.append("## Data\n")
    L.append(f"- `{d['manifest']}`: {d['n_clips']} clips, {d['n_speakers_tt']} TT speakers "
             f"(= {d['n_speakers_cv_heldout']} CV held-out speakers) + {d['n_speakers_cv_other']} other CV speakers.")
    L.append(f"- Groups: " + ", ".join(f"`{k}` {v}" for k, v in d["clips_per_group"].items()) + ".")
    L.append(f"- Clip duration (s): median {d['duration_s']['median']:.2f}, min {d['duration_s']['min']:.2f}, "
             f"max {d['duration_s']['max']:.2f}; decoded with libsndfile, mono, resampled to 16 kHz "
             f"(torchaudio.functional.resample).\n")
    L.append("## Models\n")
    for m, info in summary["models"].items():
        if info.get("error"):
            L.append(f"- **{m}**: FAILED to load/run - `{info['error']}`")
            continue
        if m == "redimnet2":
            L.append(f"- **redimnet2**: {info['system']}; `torch.hub.load(\"{REDIMNET_HUB}\", \"redimnet2\", "
                     f"model_name=\"b6\", train_type=\"lm\", dataset=\"vb2+vox2+cnc2_v0\")`; "
                     f"GitHub HEAD `{info.get('github_head_sha')}`; weights `{Path(info['weights_file']).name}` "
                     f"sha256 `{info['weights_sha256']}`; embedding dim {info['embedding_dim']}.")
        elif m == "ecapa":
            L.append(f"- **ecapa**: {info['system']}; HF `{info['hf_repo']}` snapshot `{info['hf_snapshot_commit']}`; "
                     f"embedding_model.ckpt sha256 `{info['file_sha256'].get('embedding_model.ckpt')}`; "
                     f"embedding dim {info['embedding_dim']}.")
    env = summary["environment"]
    L.append(f"- Environment: Python {env['python']}, torch {env['torch']}, torchaudio {env['torchaudio']}, "
             f"speechbrain {env['speechbrain']}, numpy {env['numpy']}, sklearn {env['sklearn']}; "
             f"device {env['device']} ({env.get('gpu')}); seed {env['seed']}; TF32 disabled, cuDNN deterministic.")
    L.append("- Scoring: cosine similarity of L2-normalised embeddings; one clip at a time (no padding).\n")

    res = {m: r for m, r in summary["results"].items() if r}
    if res:
        L.append("## (a) Calibration on CV-only trials\n")
        n_cv = d["n_speakers_cv_heldout"] + d["n_speakers_cv_other"]
        L.append("Targets: same-`client_id` pairs within `B_cv_heldout` (different clips). "
                 f"Non-targets: different-`client_id` pairs across all {n_cv} CV speakers. No TT audio involved.\n")
        L.append("| model | #target | #non-target | EER | thr @EER | thr @FAR 1 % (FRR) | thr @FAR 0.1 % (FRR) | "
                 "target mean±sd | non-target mean±sd |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m, r in res.items():
            c = r["calibration_cv_only"]
            L.append(f"| {m} | {c['n_target']:,} | {c['n_nontarget']:,} | {fmt_pct(c['eer'])} | {c['thr_eer']:.3f} | "
                     f"{c['thr_far0.01']:.3f} ({fmt_pct(c['frr_at_far0.01'])}) | "
                     f"{c['thr_far0.001']:.3f} ({fmt_pct(c['frr_at_far0.001'])}) | "
                     f"{c['target_mean']:.3f}±{c['target_std']:.3f} | {c['nontarget_mean']:.3f}±{c['nontarget_std']:.3f} |")
        L.append("")
        L.append("## (b-i) Test: TT clip vs CV held-out clip scores\n")
        L.append(f"Every TT clip ({d['clips_per_group'].get('B_tt', 0):,}) against every CV held-out clip "
                 f"({d['clips_per_group'].get('B_cv_heldout', 0):,}). 'Same' = same `client_id`.\n")
        L.append("| model | same mean±sd | different mean±sd | same > thr@EER(cal) | different > thr@EER(cal) | "
                 "EER of these trials |")
        L.append("|---|---:|---:|---:|---:|---:|")
        for m, r in res.items():
            t = r["test_tt_vs_cv_heldout_clips"]
            L.append(f"| {m} | {t['target_mean']:.3f}±{t['target_std']:.3f} | "
                     f"{t['nontarget_mean']:.3f}±{t['nontarget_std']:.3f} | {fmt_pct(t['frac_target_above_thr_eer_cal'])} | "
                     f"{fmt_pct(t['frac_nontarget_above_thr_eer_cal'])} | {fmt_pct(t['eer'])} |")
        L.append("")
        L.append(f"## (b-ii, b-iii) Speaker level: TT centroid vs {n_cv} CV speaker centroids\n")
        L.append("| model | top-1 = own client_id | worst true rank | margin top1-top2 (mean / median / min) | "
                 "own - best impostor (min) | median own-clip cosine > thr@EER | > thr@FAR 1 % | > thr@FAR 0.1 % | "
                 "clip-level top-1 (vs 2,000 CV clips) |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m, r in res.items():
            s = r["speaker_level"]
            L.append(f"| {m} | {s['top1_correct']}/{s['n_tt_speakers']} | {s['true_rank_max']} | "
                     f"{s['margin_top1_top2_mean']:.3f} / {s['margin_top1_top2_median']:.3f} / {s['margin_top1_top2_min']:.3f} | "
                     f"{s['own_minus_best_impostor_min']:.3f} | {s['frac_median_above_thr_eer']*s['n_tt_speakers']:.0f}/{s['n_tt_speakers']} | "
                     f"{s['frac_median_above_thr_far1pct']*s['n_tt_speakers']:.0f}/{s['n_tt_speakers']} | "
                     f"{s['frac_median_above_thr_far0.1pct']*s['n_tt_speakers']:.0f}/{s['n_tt_speakers']} | "
                     f"{fmt_pct(s['clip_level_top1_accuracy_vs_2000_cv_clips'])} |")
        L.append("")
        L.append("## (c) Sanity control: shuffled labels\n")
        for m, r in res.items():
            sh = r["shuffle_control"]
            L.append(f"- **{m}**: {sh['method']}; {sh['n_repeats']} repeats -> mean top-1 "
                     f"{fmt_pct(sh['top1_accuracy_mean'])} (max {fmt_pct(sh['top1_accuracy_max'])}); "
                     f"chance = 1/{n_cv} = {fmt_pct(sh['expected_chance'])}.")
        L.append("")
        L.append("## Weakest TT speakers (lowest own-centroid minus best-impostor cosine)\n")
        for m, r in res.items():
            L.append(f"**{m}**\n")
            L.append("| client_id (16) | own centroid cos | best impostor cos | true rank | median own-clip cos | min own-clip cos |")
            L.append("|---|---:|---:|---:|---:|---:|")
            for w in r["speaker_level"]["weakest_speakers"]:
                L.append(f"| `{w['cid16']}` | {w['centroid_cos_own']:.3f} | {w['best_impostor_cos']:.3f} | {w['true_rank']} | "
                         f"{w['median_clip_cos_own']:.3f} | {w['min_clip_cos_own']:.3f} |")
            L.append("")
        L.append("## Data-quality notes (CV client_id noise visible in both corpora)\n")
        L.append("Speaker centroids closer than 0.8 cosine are almost certainly the same person under two `client_id`s; "
                 "speakers whose own CV held-out clips cohere below the EER threshold likely mix voices or devices.\n")
        for m, r in res.items():
            s = r["speaker_level"]
            cvd = ", ".join(f"`{p['a_cid16'][:8]}`/`{p['b_cid16'][:8]}` {p['centroid_cos']:.3f}" for p in s["cv_cv_near_duplicate_pairs"]) or "none"
            ttd = ", ".join(f"`{p['a_cid16'][:8]}`/`{p['b_cid16'][:8]}` {p['centroid_cos']:.3f}" for p in s["tt_tt_near_duplicate_pairs"]) or "none"
            low = ", ".join(f"`{w['cid16'][:8]}` (within-CV {w['within_cv_heldout_median_cos']:.2f}, within-TT "
                            f"{w['within_tt_median_cos']:.2f}, rank {w['true_rank']})" for w in s["low_cohesion_speakers_cv_heldout"]) or "none"
            L.append(f"- **{m}**: near-duplicate CV speaker pairs (CV audio only): {cvd}. Near-duplicate TT speaker pairs "
                     f"(TT audio only): {ttd}. TT speakers whose CV held-out clips cohere below thr@EER: {low}.")
        L.append("")
        L.append("## Interpretation\n")
        for line in summary["interpretation"]:
            L.append(f"- {line}")
        L.append("")
    L.append("## Outputs\n")
    L.append("`emb_<model>.npz` (L2-normalised embeddings + manifest columns), `scores_<model>.csv` (all same-client_id "
             "TT->CV-heldout trials + up to 50,000 random different-client_id trials), `score_matrices_<model>.npz` "
             "(full TT x CV-held-out clip matrix and TT-speaker x CV-speaker centroid matrix), `speaker_match_<model>.csv` (one row per TT "
             "speaker), `hist_<model>.png`, `speaker_scatter_<model>.png`, `summary.json`.\n")
    rt = summary["runtime_seconds"]
    L.append(f"Runtime: total {rt['total']:.0f} s (decode {rt['decode']:.0f} s; "
             + "; ".join(f"{m} {v:.0f} s" for m, v in rt.get("per_model", {}).items()) + ").")
    L.append(f"\nCommand: `{summary['command']}`")
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def interpret(results: dict) -> list[str]:
    lines = []
    for m, r in results.items():
        if not r:
            continue
        s, c, sh = r["speaker_level"], r["calibration_cv_only"], r["shuffle_control"]
        n = s["n_tt_speakers"]
        lines.append(
            f"{m}: {s['top1_correct']}/{n} TT speakers are nearest (centroid cosine) to the CV speaker with the same "
            f"client_id among {s['n_cv_candidate_speakers']} candidates (shuffled labels: {fmt_pct(sh['top1_accuracy_mean'])}); "
            f"{s['frac_median_above_thr_eer']*n:.0f}/{n} have a median TT->own-CV-heldout clip cosine above the CV-only "
            f"EER threshold ({c['thr_eer']:.3f}, EER {fmt_pct(c['eer'])}). TT->CV same-client_id scores "
            f"(mean {r['test_tt_vs_cv_heldout_clips']['target_mean']:.3f}) sit where CV->CV same-speaker scores do "
            f"(mean {c['target_mean']:.3f}), i.e. TT voices behave like additional recordings of the CV speakers."
        )
    oks = [r["speaker_level"]["top1_accuracy"] for r in results.values() if r]
    if oks and min(oks) >= 0.95:
        lines.append("Both systems agree: the TT speakers ARE the CV speakers they are labelled with, measured on CV "
                     "audio that is not in TT. This is incompatible with TT being an independent recording effort and "
                     "corroborates Tiers 0-2 (file-level identity).")
    elif oks:
        lines.append("Speaker-level agreement is below 95 %; inspect the weakest speakers before drawing conclusions.")
    weak = []
    for m, r in results.items():
        if r:
            weak += [f"{m}:{w['cid16'][:8]} (rank {w['true_rank']})" for w in r["speaker_level"]["weakest_speakers"]
                     if w["true_rank"] > 1]
    for m, r in results.items():
        if not r:
            continue
        cvp = {tuple(sorted((p["a_cid16"], p["b_cid16"]))) for p in r["speaker_level"]["cv_cv_near_duplicate_pairs"]}
        ttp = {tuple(sorted((p["a_cid16"], p["b_cid16"]))) for p in r["speaker_level"]["tt_tt_near_duplicate_pairs"]}
        both = cvp & ttp
        if both:
            lines.append(f"{m}: {len(both)} near-duplicate client_id pair(s) seen in CV-only audio recur as the same pairs "
                         f"in TT-only audio ({', '.join(a[:8] + '/' + b[:8] for a, b in sorted(both))}): CV's own "
                         "speaker-label noise is reproduced in TT, which is expected for a copy and not for an "
                         "independent collection.")
    if weak:
        lines.append("TT speakers whose voice does NOT best match their CV client_id (possible CV client_id noise, "
                     "shared device/account, or very short clips): " + ", ".join(weak) + ".")
    else:
        lines.append("No TT speaker fails the centroid match under any model.")
    return lines


# --------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", default="data/sample", help="directory with manifest_B.csv and clip folders")
    ap.add_argument("--out", default="results/04_speaker")
    ap.add_argument("--models", default="redimnet2,ecapa", help="comma-separated subset of redimnet2,ecapa")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8, help="threads for MP3 decoding")
    ap.add_argument("--n-shuffles", type=int, default=200)
    ap.add_argument("--limit-speakers", type=int, default=0, help="debug: keep only the first N speakers per group")
    args = ap.parse_args()

    t_start = time.time()
    set_determinism(args.seed)
    sample, out = Path(args.sample), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    man = pd.read_csv(sample / "manifest_B.csv", dtype=str, keep_default_na=False)
    if args.limit_speakers:
        keep = []
        for g_, sub in man.groupby("group", sort=False):
            ids = list(dict.fromkeys(sub["client_id"]))[: args.limit_speakers]
            keep.append(sub[sub["client_id"].isin(ids)])
        man = pd.concat(keep).reset_index(drop=True)
    man = man.sort_values(["group", "client_id", "path"]).reset_index(drop=True)
    paths = [str(sample / p) for p in man["path"]]
    log(f"manifest: {len(man)} clips; groups {man['group'].value_counts().to_dict()}")

    t0 = time.time()
    wavs = load_all(paths, args.workers)
    t_decode = time.time() - t0
    dur = np.array([len(w) / TARGET_SR for w in wavs])
    man["duration_s"] = dur

    summary = {
        "tier": 3,
        "title": "Speaker-embedding comparison: TT speakers vs CV client_ids on held-out CV audio",
        "command": " ".join(sys.argv),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "data": {
            "manifest": str(sample / "manifest_B.csv"),
            "n_clips": int(len(man)),
            "clips_per_group": {k: int(v) for k, v in man["group"].value_counts().sort_index().items()},
            "n_speakers_tt": int(man.loc[man.group == "B_tt", "client_id"].nunique()),
            "n_speakers_cv_heldout": int(man.loc[man.group == "B_cv_heldout", "client_id"].nunique()),
            "n_speakers_cv_other": int(man.loc[man.group == "B_cv_other_speakers", "client_id"].nunique()),
            "duration_s": {"median": float(np.median(dur)), "min": float(dur.min()), "max": float(dur.max()),
                           "total_hours": float(dur.sum() / 3600)},
            "sample_rate_model_input": TARGET_SR,
        },
        "environment": {
            "python": platform.python_version(), "torch": torch.__version__, "torchaudio": torchaudio.__version__,
            "numpy": np.__version__, "pandas": pd.__version__, "device": args.device,
            "gpu": torch.cuda.get_device_name(0) if args.device.startswith("cuda") and torch.cuda.is_available() else None,
            "seed": args.seed, "torch_hub_dir": torch.hub.get_dir(),
        },
        "models": {}, "results": {}, "runtime_seconds": {"decode": t_decode, "per_model": {}},
    }
    try:
        import speechbrain, sklearn
        summary["environment"]["speechbrain"] = speechbrain.__version__
        summary["environment"]["sklearn"] = sklearn.__version__
    except Exception as e:  # pragma: no cover
        summary["environment"]["speechbrain"] = summary["environment"]["sklearn"] = f"unavailable: {e}"

    for name in [m.strip() for m in args.models.split(",") if m.strip()]:
        t0 = time.time()
        try:
            log(f"loading model {name}")
            emb = build_embedder(name, args.device, out)
            E = embed_all(emb, wavs)
            emb.info["embedding_dim"] = int(E.shape[1])
            summary["models"][name] = emb.info
            np.savez_compressed(out / f"emb_{name}.npz", emb=E, group=man["group"].to_numpy(),
                                client_id=man["client_id"].to_numpy(), path=man["path"].to_numpy(),
                                key=man["key"].to_numpy(), duration_s=dur)
            del emb
            torch.cuda.empty_cache()
            log(f"analysing {name}")
            summary["results"][name] = analyse_model(name, E, man, out, args.seed, args.n_shuffles)
            r = summary["results"][name]
            log(f"{name}: CV-only EER {100*r['calibration_cv_only']['eer']:.2f}% | speaker top-1 "
                f"{r['speaker_level']['top1_correct']}/{r['speaker_level']['n_tt_speakers']} | shuffle "
                f"{100*r['shuffle_control']['top1_accuracy_mean']:.2f}%")
        except Exception as e:
            log(f"model {name} FAILED: {e!r}")
            traceback.print_exc(file=sys.stderr)
            summary["models"][name] = {"error": f"{type(e).__name__}: {e}"}
            summary["results"][name] = None
        summary["runtime_seconds"]["per_model"][name] = time.time() - t0

    summary["interpretation"] = interpret(summary["results"])
    summary["runtime_seconds"]["total"] = time.time() - t_start
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    write_report(summary, out)
    log(f"done in {summary['runtime_seconds']['total']:.0f}s -> {out}")
    return 0 if all(summary["results"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
