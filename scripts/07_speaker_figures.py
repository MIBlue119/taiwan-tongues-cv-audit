#!/usr/bin/env python3
"""Reader-facing figures for Tier 3 (speaker embeddings), Traditional Chinese.

Replaces hist_<model>.png / speaker_scatter_<model>.png with three figures that
each carry one idea:

  fig_speaker_match_<model>.png    one row per Taiwan-Tongues speaker: similarity to
                                   the Common Voice speaker with the same client_id
                                   vs the most similar *other* Common Voice speaker
  fig_speaker_scores_<model>.png   clip-pair similarity distributions, same person vs
                                   different people, Common Voice-internal reference
                                   vs Taiwan-Tongues-to-Common Voice test
  fig_speaker_heatmap_<model>.png  100 x 200 speaker-level similarity matrix; the
                                   matched client_id sits on the diagonal

Reads only files already produced by scripts/04_speaker_embedding.py (no model is
run):
  score_matrices_<model>.npz   clip matrix (1000 x 1000) + centroid matrix (100 x 200)
  speaker_match_<model>.csv    one row per Taiwan-Tongues speaker
  emb_<model>.npz              stored L2-normalised embeddings; used only to rebuild
                               the Common Voice-internal calibration pairs (plain dot
                               products of stored vectors, nothing is re-embedded)
  summary.json                 thresholds, shuffle control, near-duplicate pairs
  data/sample/manifest_B.csv   group membership of each client_id (sanity check)

Deterministic: no random numbers are drawn anywhere.

Usage:
  python scripts/07_speaker_figures.py --in results/04_speaker --out results/04_speaker
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# --------------------------------------------------------------------------- style
BLUE = "#2a78d6"      # same person / same client_id
ORANGE = "#eb6834"    # different people / most similar other speaker
INK = "#0b0b0b"
INK2 = "#52514e"
INK3 = "#8a8984"
GRID = "#e4e3df"
SURFACE = "#ffffff"
MODEL_LABEL = {"redimnet2": "ReDimNet2-B6", "ecapa": "ECAPA-TDNN"}
DPI = 150


def setup_font(cache_dir: Path) -> str:
    """Make 'Noto Sans CJK TC' available to matplotlib.

    matplotlib only registers the first face of a .ttc (the JP face), so the TC
    face is extracted once with fontTools into cache_dir and registered.
    """
    want = "Noto Sans CJK TC"
    names = {f.name for f in fm.fontManager.ttflist}
    if want not in names:
        try:
            from fontTools.ttLib import TTCollection

            cache_dir.mkdir(parents=True, exist_ok=True)
            for weight in ("Regular", "Bold"):
                src = Path(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc")
                dst = cache_dir / f"NotoSansCJKtc-{weight}.otf"
                if not dst.exists() and src.exists():
                    coll = TTCollection(str(src))
                    for face in coll.fonts:
                        if face["name"].getDebugName(1) == want:
                            face.save(str(dst))
                            break
                if dst.exists():
                    fm.fontManager.addfont(str(dst))
        except Exception as exc:  # pragma: no cover - depends on machine
            print(f"[warn] could not extract {want}: {exc}", file=sys.stderr)
    names = {f.name for f in fm.fontManager.ttflist}
    family = want if want in names else ("Noto Sans CJK JP" if "Noto Sans CJK JP" in names else "DejaVu Sans")
    if family != want:
        print(f"[warn] falling back to font family {family}", file=sys.stderr)
    plt.rcParams.update({
        "font.family": family,
        "axes.unicode_minus": False,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "text.color": INK,
        "axes.titlelocation": "left",
        "font.size": 11,
    })
    return family


def despine(ax, keep=("bottom",)):
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(side in keep)


# --------------------------------------------------------------------------- data
def load_model(in_dir: Path, model: str, manifest: pd.DataFrame, summary: dict) -> dict:
    z = np.load(in_dir / f"score_matrices_{model}.npz", allow_pickle=True)
    clip = z["tt_vs_cv_heldout"].astype(np.float64)               # 1000 x 1000
    same_clip = z["tt_client_id"][:, None] == z["cv_heldout_client_id"][None, :]
    cent = z["centroid_tt_vs_cv"].astype(np.float64)              # 100 x 200
    tt_spk = list(z["centroid_tt_spk"])
    cv_spk = list(z["centroid_cv_spk"])
    own_col = np.array([cv_spk.index(s) for s in tt_spk])
    n_tt, n_cv = cent.shape

    # which columns are the 'other' Common Voice speakers (negative controls)
    grp_of = manifest.groupby("client_id")["group"].agg(lambda g: set(g))
    is_other = np.array(["B_cv_other_speakers" in grp_of[s] for s in cv_spk])
    assert is_other.sum() == 100 and not is_other[own_col].any()

    own = cent[np.arange(n_tt), own_col]
    masked = cent.copy()
    masked[np.arange(n_tt), own_col] = -np.inf
    imp_col = masked.argmax(1)
    imp = masked[np.arange(n_tt), imp_col]

    sm = pd.read_csv(in_dir / f"speaker_match_{model}.csv")
    cid16_of = {s: s[:16] for s in tt_spk}
    sm = sm.set_index("cid16")
    assert np.allclose(sm.loc[[cid16_of[s] for s in tt_spk], "centroid_cos_own"].to_numpy(), own, atol=1e-5)

    # Common Voice-internal calibration pairs from stored embeddings (dot products only)
    e = np.load(in_dir / f"emb_{model}.npz", allow_pickle=True)
    emb, grp, cid = e["emb"].astype(np.float64), e["group"], e["client_id"]
    m = grp != "B_tt"
    X, c, g = emb[m], cid[m], grp[m]
    S = X @ X.T
    iu = np.triu_indices(len(c), 1)
    pair_same = (c[:, None] == c[None, :])[iu]
    pair_heldout = ((g == "B_cv_heldout")[:, None] & (g == "B_cv_heldout")[None, :])[iu]
    s = S[iu]
    cal_same = s[pair_same & pair_heldout]          # 4,500 (within held-out group)
    cal_diff = s[~pair_same]                        # 1,990,000 (across all 200 speakers)
    res = summary["results"][model]
    assert len(cal_same) == res["calibration_cv_only"]["n_target"]
    assert len(cal_diff) == res["calibration_cv_only"]["n_nontarget"]
    assert abs(cal_same.mean() - res["calibration_cv_only"]["target_mean"]) < 1e-3

    return dict(
        model=model, cent=cent, own=own, imp=imp, own_col=own_col, imp_col=imp_col,
        tt_spk=tt_spk, cv_spk=cv_spk, is_other=is_other,
        test_same=clip[same_clip], test_diff=clip[~same_clip],
        cal_same=cal_same, cal_diff=cal_diff,
        thr=float(res["calibration_cv_only"]["thr_eer"]),
        eer=float(res["calibration_cv_only"]["eer"]),
        shuffle=res["shuffle_control"],
        near_dup=res["speaker_level"]["cv_cv_near_duplicate_pairs"],
        sm=sm,
    )


# --------------------------------------------------------------------------- fig 1
def fig_match(d: dict, out: Path) -> Path:
    model = d["model"]
    own, imp = d["own"], d["imp"]
    n = len(own)
    n_ok = int((own > imp).sum())
    order = np.argsort(-own, kind="stable")          # most similar at top
    y = np.arange(n, 0, -1)                           # rank 1 at top

    fig, ax = plt.subplots(figsize=(9, 13.4), dpi=DPI)
    fig.subplots_adjust(left=0.085, right=0.975, top=0.858, bottom=0.052)

    for yi, i in zip(y, order):
        ax.plot([imp[i], own[i]], [yi, yi], color="#c9c8c3", lw=1.2, zorder=1, solid_capstyle="round")
    ax.scatter(imp[order], y, s=34, marker="D", color=ORANGE, edgecolor=SURFACE, lw=0.8, zorder=3)
    ax.scatter(own[order], y, s=46, marker="o", color=BLUE, edgecolor=SURFACE, lw=0.8, zorder=4)

    xmin = np.floor(min(imp.min(), own.min()) * 10) / 10 - 0.17   # empty strip on the left for notes
    ax.set_xlim(xmin, 1.0)
    ax.set_xticks([t for t in np.arange(0.0, 1.01, 0.1) if t >= xmin + 0.02])
    ax.set_ylim(0, n + 1)
    ax.set_yticks([1] + list(range(10, n + 1, 10)))
    ax.set_yticklabels([f"第 {k} 位" for k in [1] + list(range(10, n + 1, 10))], fontsize=9.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    despine(ax, keep=())
    ax.set_xlabel("聲紋相似度（cosine；1 = 完全相同，越靠右越像）", fontsize=11)
    ax.xaxis.set_label_coords(0.5, -0.035)

    # title + subtitle
    title = (f"{n_ok} / {n} 位 Taiwan-Tongues 說話人，聲音都最像\n「同一 client_id」的 Common Voice 說話人"
             if n_ok == n else
             f"{n_ok} / {n} 位 Taiwan-Tongues 說話人，聲音最像\n「同一 client_id」的 Common Voice 說話人")
    fig.text(0.03, 0.972, title, fontsize=16, fontweight="bold", color=INK, ha="left", va="top", linespacing=1.3)
    lead = ("藍點全部在橘點右邊：最像的永遠是同一 client_id 的那個人。" if n_ok == n
            else f"{n_ok} 列的藍點在橘點右邊，{n - n_ok} 列例外。")
    sub = ("每一列是一位 Taiwan-Tongues 說話人，依藍點由高到低排序。比對對象是 Taiwan-Tongues 沒有收錄的 Common Voice 保留錄音；\n"
           f"每位說話人以 10 段錄音的平均聲紋代表。模型：{MODEL_LABEL[model]}。{lead}")
    fig.text(0.03, 0.925, sub, fontsize=10.5, color=INK2, ha="left", va="top", linespacing=1.5)

    handles = [
        Line2D([], [], marker="o", color=BLUE, ls="", ms=8.5, mec=SURFACE, label="與「同一 client_id」的 Common Voice 說話人的相似度"),
        Line2D([], [], marker="D", color=ORANGE, ls="", ms=7, mec=SURFACE, label="與其他 199 位 Common Voice 說話人中「最像的一位」的相似度"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.03, 0.893), frameon=False,
               fontsize=10.5, ncol=1, handletextpad=0.4, borderaxespad=0, labelspacing=0.35)

    # annotate the smallest gap (and any failure)
    gap = own - imp
    i_min = int(np.argmin(gap))
    cid = d["tt_spk"][i_min][:8]
    imp_id = d["cv_spk"][d["imp_col"][i_min]][:8]
    dup_ids = {(p["a_cid16"][:8], p["b_cid16"][:8]) for p in d["near_dup"]}
    is_dup = (cid, imp_id) in dup_ids or (imp_id, cid) in dup_ids
    y_min = int(y[np.where(order == i_min)[0][0]])
    if gap[i_min] > 0:
        txt = f"差距最小的一位：{gap[i_min]:.3f}"
    else:
        txt = f"唯一例外：\n橘點比藍點高 {-gap[i_min]:.3f}"
    if is_dup:
        txt += ("\nCommon Voice 本身就把\n這兩個 client_id 錄成\n同一個聲音（標籤重複），\n"
                "Taiwan-Tongues 也一樣")
    y_txt = float(np.clip(y_min, 7, n - 7))          # keep the note clear of the tick labels
    ax.annotate(txt, xy=(min(own[i_min], imp[i_min]) - 0.012, y_min), xytext=(xmin + 0.012, y_txt),
                fontsize=9.3, color=INK2, ha="left", va="center", linespacing=1.45,
                arrowprops=dict(arrowstyle="-", color=INK3, lw=0.9, shrinkA=0, shrinkB=2,
                                relpos=(1.0, 0.5)))

    path = out / f"fig_speaker_match_{model}.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- fig 2
def _violin_shape(v: np.ndarray, lo: float, hi: float, bins: int = 130, smooth: int = 5):
    h, edges = np.histogram(v, bins=bins, range=(lo, hi))
    k = np.ones(smooth) / smooth
    hs = np.convolve(h.astype(float), k, mode="same")
    x = 0.5 * (edges[:-1] + edges[1:])
    keep = hs > 0
    return x[keep], hs[keep] / hs.max()


def fig_scores(d: dict, out: Path) -> Path:
    model = d["model"]
    rows = [
        # label, data, colour, filled?
        ("同一人：Common Voice 內部\n兩段保留錄音\n（參考基準）", d["cal_same"], BLUE, False),
        ("同一 client_id：Taiwan-Tongues 片段\n對 Common Voice 保留錄音\n（檢驗）", d["test_same"], BLUE, True),
        ("不同人：Common Voice 內部\n兩段錄音\n（參考基準）", d["cal_diff"], ORANGE, False),
        ("不同人：Taiwan-Tongues 片段\n對 Common Voice 保留錄音\n（檢驗）", d["test_diff"], ORANGE, True),
    ]
    ypos = [4.45, 3.1, 1.75, 0.4]
    lo, hi = -0.3, 1.0
    fig, ax = plt.subplots(figsize=(9, 7.2), dpi=DPI)
    fig.subplots_adjust(left=0.345, right=0.975, top=0.785, bottom=0.10)

    for (label, v, col, filled), yc in zip(rows, ypos, strict=True):
        x, hgt = _violin_shape(v, lo, hi)
        hgt = hgt * 0.40
        if filled:
            ax.fill_between(x, yc - hgt, yc + hgt, color=col, alpha=0.9, lw=0, zorder=2)
        else:
            ax.fill_between(x, yc - hgt, yc + hgt, color=col, alpha=0.18, lw=0, zorder=2)
            ax.plot(np.r_[x, x[::-1], x[0]], np.r_[yc + hgt, (yc - hgt)[::-1], yc + hgt[0]],
                    color=col, lw=1.6, zorder=3)
        med = float(np.median(v))
        ax.plot([med, med], [yc - 0.44, yc + 0.44], color=INK, lw=1.3, zorder=4)
        ax.text(med, yc + 0.47, f"中位數 {med:.2f}", ha="center", va="bottom", fontsize=10, color=INK, zorder=5)
        ax.text(lo - 0.03, yc, label, ha="right", va="center", fontsize=10.5, color=INK, linespacing=1.4)
        ax.text(hi - 0.005, yc - 0.44, f"n = {len(v):,}", ha="right", va="bottom", fontsize=8.5, color=INK3)

    thr = d["thr"]
    ax.axvline(thr, color=INK3, lw=1.1, ls=(0, (4, 3)), zorder=1)
    ax.text(thr, 5.2, f"同一人 / 不同人的判定分界 {thr:.3f}\n（只用 Common Voice 的錄音定出，不含 Taiwan-Tongues）",
            ha="center", va="bottom", fontsize=9, color=INK2, linespacing=1.35)

    ax.set_xlim(lo, hi)
    ax.set_ylim(-0.15, 5.95)
    ax.set_yticks([])
    ax.set_xticks(np.arange(-0.2, 1.01, 0.2))
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    despine(ax, keep=())
    ax.set_xlabel("兩段錄音的聲紋相似度（cosine；1 = 完全相同）", fontsize=11)

    title = "Taiwan-Tongues 對 Common Voice 的相似度，\n和 Common Voice 自己內部的相似度一模一樣"
    fig.text(0.03, 0.972, title, fontsize=16, fontweight="bold", ha="left", va="top", linespacing=1.3)
    sub = ("每個形狀是一組「兩段錄音配對」的相似度分布，越寬代表落在該分數的配對越多。上兩列是同一人，下兩列是不同人；\n"
           f"實心 = 檢驗（Taiwan-Tongues 對 Common Voice），空心 = 參考基準（Common Voice 內部）。模型：{MODEL_LABEL[model]}。")
    fig.text(0.03, 0.885, sub, fontsize=10.3, color=INK2, ha="left", va="top", linespacing=1.5)

    path = out / f"fig_speaker_scores_{model}.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- fig 3
def fig_heatmap(d: dict, out: Path) -> Path:
    model = d["model"]
    cent = d["cent"]
    n_tt, n_cv = cent.shape
    n_ok = int((d["own"] > d["imp"]).sum())
    sh = d["shuffle"]

    fig = plt.figure(figsize=(9, 7.4), dpi=DPI)
    ax = fig.add_axes([0.075, 0.215, 0.90, 0.555])
    cax = fig.add_axes([0.075, 0.082, 0.36, 0.022])

    im = ax.imshow(cent, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto", interpolation="nearest")
    ax.axvline(n_tt - 0.5, color=INK, lw=1.0)
    for s in ax.spines.values():
        s.set_edgecolor("#bdbcb7")
    ax.set_xticks([0, 49, 99, 149, 199])
    ax.set_xticklabels(["1", "50", "100", "150", "200"], fontsize=9.5)
    ax.set_yticks([0, 49, 99])
    ax.set_yticklabels(["1", "50", "100"], fontsize=9.5)
    ax.tick_params(length=0)
    ax.set_ylabel("100 位 Taiwan-Tongues 說話人", fontsize=11)
    ax.set_xlabel("200 位 Common Voice 候選說話人", fontsize=11)

    # column-group brackets above the matrix
    ax.text((n_tt - 1) / 2, -3.0, "左半：與 Taiwan-Tongues 同 client_id 的 100 位",
            ha="center", va="bottom", fontsize=9.8, color=INK2)
    ax.text(n_tt + (n_cv - n_tt - 1) / 2, -3.0, "右半：不在 Taiwan-Tongues 內的另 100 位（對照）",
            ha="center", va="bottom", fontsize=9.8, color=INK2)

    # annotate the diagonal
    diag_note = (f"每一列顏色最深的格子都在對角線上（{n_ok} / {n_tt}）" if n_ok == n_tt
                 else f"{n_ok} / {n_tt} 列顏色最深的格子在對角線上")
    ax.annotate("對角線上的深色格 = 同一個 client_id。\n" + diag_note,
                xy=(72, 72), xytext=(118, 28), fontsize=10.5, color=INK, ha="left", va="center", linespacing=1.45,
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0, shrinkA=2, shrinkB=4))

    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.outline.set_edgecolor("#bdbcb7")
    cb.set_ticks([0, 0.25, 0.5, 0.75, 1.0])
    cb.ax.tick_params(labelsize=9)
    cax.set_title("平均聲紋相似度（cosine；1 = 完全相同）", fontsize=9.6, color=INK2, loc="left", pad=4)

    fig.text(0.50, 0.105,
             f"對照實驗：把 Taiwan-Tongues 的說話人標籤隨機打亂 {sh['n_repeats']} 次，\n"
             f"平均只有 {sh['top1_accuracy_mean'] * 100:.2f}% 的說話人會「剛好」最像自己的標籤（理論值 {sh['expected_chance'] * 100:.1f}%）。",
             fontsize=9.6, color=INK2, ha="left", va="center", linespacing=1.5)

    title = "每位 Taiwan-Tongues 說話人只和一位 Common Voice 說話人高度相似，\n而那一位就是同一個 client_id 的人"
    fig.text(0.03, 0.975, title, fontsize=16, fontweight="bold", ha="left", va="top", linespacing=1.3)
    sub = ("每一格是一位 Taiwan-Tongues 說話人（列）與一位 Common Voice 說話人（欄）的平均聲紋相似度，顏色越深越像；\n"
           "Common Voice 這一側只用 Taiwan-Tongues 沒有收錄的保留錄音。列與欄都依 client_id 排序，\n"
           f"所以「同一個 client_id」落在左半部的對角線上。模型：{MODEL_LABEL[model]}。")
    fig.text(0.03, 0.89, sub, fontsize=10.3, color=INK2, ha="left", va="top", linespacing=1.5)

    path = out / f"fig_speaker_heatmap_{model}.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="in_dir", default="results/04_speaker")
    ap.add_argument("--out", dest="out_dir", default="results/04_speaker")
    ap.add_argument("--manifest", default="data/sample/manifest_B.csv")
    ap.add_argument("--models", default="redimnet2,ecapa")
    ap.add_argument("--font-cache", default=str(Path.home() / ".cache" / "taiwan_tongues_cv_audit" / "fonts"))
    args = ap.parse_args()

    in_dir, out = Path(args.in_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    family = setup_font(Path(args.font_cache))
    print(f"font family: {family}")

    manifest = pd.read_csv(args.manifest)
    summary = json.loads((in_dir / "summary.json").read_text())

    for model in [m.strip() for m in args.models.split(",") if m.strip()]:
        d = load_model(in_dir, model, manifest, summary)
        print(f"[{model}] own>best impostor: {(d['own'] > d['imp']).sum()}/{len(d['own'])}; "
              f"medians same(cal/test) {np.median(d['cal_same']):.3f}/{np.median(d['test_same']):.3f}, "
              f"diff(cal/test) {np.median(d['cal_diff']):.3f}/{np.median(d['test_diff']):.3f}")
        for fn in (fig_match, fig_scores, fig_heatmap):
            print("  wrote", fn(d, out))


if __name__ == "__main__":
    main()
