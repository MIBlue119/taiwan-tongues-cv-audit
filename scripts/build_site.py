#!/usr/bin/env python3
"""Render docs/*.md and results/*/report.md into a static site (site/) for Cloudflare Pages.

Usage: python scripts/build_site.py [--out site]
Pure python-markdown (tables, fenced_code, toc). No JS frameworks; works offline.
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import html
import os
import re
import shutil

import markdown

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CSS = """
:root{--bg:#fafaf7;--fg:#1d1d1b;--muted:#5f5f5a;--acc:#9a3412;--line:#e3e1da;--code:#f1efe8;--ok:#166534;--warn:#92400e}
@media (prefers-color-scheme:dark){:root{--bg:#141412;--fg:#ecebe6;--muted:#a3a29b;--acc:#fb923c;--line:#2d2d29;--code:#1f1f1c}}
*{box-sizing:border-box}html{color-scheme:light dark}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.7 -apple-system,"Noto Sans TC","PingFang TC","Microsoft JhengHei",system-ui,sans-serif}
header{border-bottom:1px solid var(--line);padding:16px 24px;display:flex;flex-wrap:wrap;gap:8px 20px;align-items:baseline}
header .t{font-weight:700;font-size:1.05rem}header a{color:var(--muted);text-decoration:none}header a:hover{color:var(--acc)}
main{max-width:960px;margin:0 auto;padding:24px 24px 80px}
h1{font-size:1.8rem;line-height:1.3;margin:.4em 0}h2{font-size:1.3rem;margin-top:2em;border-bottom:1px solid var(--line);padding-bottom:.2em}h3{font-size:1.1rem;margin-top:1.6em}
a{color:var(--acc)}table{border-collapse:collapse;width:100%;margin:1em 0;font-size:.93rem;display:block;overflow-x:auto}
th,td{border:1px solid var(--line);padding:6px 10px;text-align:left;vertical-align:top}th{background:var(--code)}
code,pre{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:.9em}pre{background:var(--code);padding:12px 14px;border-radius:6px;overflow-x:auto}
code{background:var(--code);padding:1px 4px;border-radius:3px}pre code{background:none;padding:0}
blockquote{border-left:3px solid var(--acc);margin:1em 0;padding:.2em 1em;color:var(--muted)}
.verdict{border:2px solid var(--acc);border-radius:8px;padding:14px 18px;margin:1.2em 0;background:var(--code)}
.meta{color:var(--muted);font-size:.9rem}
.pair{border:1px solid var(--line);border-radius:8px;padding:12px 16px;margin:16px 0}.pair h4{margin:.2em 0 .4em;font-size:1rem}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:12px}@media(max-width:700px){.cols{grid-template-columns:1fr}}
.lbl{font-size:.9rem;font-weight:600;margin:.4em 0 .2em}.hash{font-family:ui-monospace,monospace;font-size:.75rem;color:var(--muted);word-break:break-all}
audio{width:100%;margin:4px 0}.pair img{display:block;width:100%;border-radius:4px}img{max-width:100%}footer{color:var(--muted);font-size:.85rem;text-align:center;padding:24px}
nav.toc{font-size:.9rem;background:var(--code);padding:10px 16px;border-radius:6px}nav.toc ul{margin:0;padding-left:1.2em}
"""

PAGES = [  # (source, output, nav label)
    ("docs/04_report.md", "index.html", "研究報告"),
    ("docs/00_plan.md", "plan.html", "研究計畫"),
    ("docs/01_background.md", "background.html", "背景"),
    ("docs/02_method_research.md", "methods.html", "方法調查"),
    ("docs/03_reproduce.md", "reproduce.html", "重現步驟"),
    ("results/01_metadata/report.md", "tier0.html", "Tier 0 結果"),
    ("results/02_audio_hash/report.md", "tier1.html", "Tier 1 結果"),
    ("results/03_fingerprint/report.md", "tier2.html", "Tier 2 結果"),
    ("results/04_speaker/report.md", "tier3.html", "Tier 3 結果"),
]


def listen_html(root: str) -> str:
    """Render site/listen.json (made by 05_listening_examples.py) as side-by-side players + spectrograms."""
    import json
    p = os.path.join(root, "site", "listen.json")
    if not os.path.exists(p):
        return ""
    items = json.load(open(p, encoding="utf-8"))
    e = html.escape
    out = ['<section class="listen"><p class="meta">每一組有兩個播放器。左邊的檔案直接取自 Taiwan-Tongues 資料集的 tar，右邊取自 Common Voice 鏡像的 parquet，'
           '兩者都未經任何轉換。每個播放器下方是該檔的頻譜圖；最下方的差異圖是兩張頻譜圖相減的結果，全白代表兩者完全相同（相差 0 dB）。</p>']
    for it in items:
        tt, cv = it["tt"], it["cv"]
        same = "位元組完全相同" if it["identical_bytes"] else "位元組不同"
        pcm = "是" if it["identical_pcm"] else "否"
        out.append(
            f'<div class="pair"><h4>{e(it["id"])} · {e(it["label"])} · <code>{e(it["cv_filename"])}</code></h4>'
            f'<p>句子：{e(it["sentence"])}　<span class="meta">client_id {e(it["client_id"][:12])}… · '
            f'{tt["sample_rate"] // 1000} kHz · {tt["duration"]} s · {same}</span></p>'
            '<div class="cols">'
            f'<div><div class="lbl">Taiwan-Tongues <code>{e(it["tt_key"])}.mp3</code></div>'
            f'<audio controls preload="none" src="{tt["file"]}"></audio>'
            f'<div class="hash">SHA-256 {tt["sha256"][:16]}…{tt["sha256"][-8:]} · {tt["bytes"]} 位元組</div>'
            f'<img src="audio/{it["id"]}_tt.png" alt="Taiwan-Tongues 頻譜圖" loading="lazy"></div>'
            f'<div><div class="lbl">Common Voice <code>{e(it["cv_filename"])}</code></div>'
            f'<audio controls preload="none" src="{cv["file"]}"></audio>'
            f'<div class="hash">SHA-256 {cv["sha256"][:16]}…{cv["sha256"][-8:]} · {cv["bytes"]} 位元組</div>'
            f'<img src="audio/{it["id"]}_cv.png" alt="Common Voice 頻譜圖" loading="lazy"></div>'
            '</div>'
            f'<div class="diff"><div class="lbl">差異頻譜：Taiwan-Tongues 減 Common Voice 的絕對值（最大相差 {it["spectrogram_max_abs_diff_db"]:.2f} dB；'
            f'解碼後逐個樣本相同：{pcm}）</div><img src="audio/{it["id"]}_diff.png" alt="difference spectrogram" loading="lazy"></div>'
            '</div>')
    out.append("</section>")
    return "\n".join(out)


def render(md_text: str, title: str, nav: str, built: str) -> str:
    md = markdown.Markdown(extensions=["tables", "fenced_code", "toc", "sane_lists", "md_in_html"])
    body = md.convert(md_text)
    return f"""<!doctype html><html lang="zh-Hant-TW"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover"><title>{html.escape(title)}</title>
<style>{CSS}</style></head><body>
<header><span class="t">Taiwan-Tongues ↔ Common Voice 來源查核</span>{nav}</header>
<main>{body}</main>
<footer>建置時間 {built} · 原始碼與資料表：<a href="https://github.com/MIBlue119/taiwan-tongues-cv-audit">GitHub</a> · 本頁由腳本自動產生，數字以 <code>results/</code> 為準</footer>
</body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "site"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    built = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    nav = "".join(f'<a href="{o}">{l}</a>' for _, o, l in PAGES)
    for src, out, label in PAGES:
        p = os.path.join(ROOT, src)
        if not os.path.exists(p):
            print("skip (missing)", src); continue
        text = open(p, encoding="utf-8").read()
        # make links to repo-relative result files point at GitHub
        text = re.sub(r"\]\((results/[^)]+)\)", r"](https://github.com/MIBlue119/taiwan-tongues-cv-audit/blob/main/\1)", text)
        text = text.replace("<!-- LISTEN -->", listen_html(ROOT))
        if src.startswith("results/"):
            text = re.sub(r"^(#\s+.+)$", r"\1\n\n> 本頁是腳本自動產生的英文技術明細，未經人工改寫。明細中的縮寫 TT 指 Taiwan-Tongues 資料集（`adi-gov-tw/Taiwan-Tongues-ASR-CE-dataset-zhtw`），CV 指 Mozilla Common Voice。中文總結請見[研究報告](index.html)。",
                          text, count=1, flags=re.M)
        m = re.search(r"^#\s+(.+)$", text, re.M)
        title = (m.group(1).strip() if m else label)
        with open(os.path.join(a.out, out), "w", encoding="utf-8") as fh:
            fh.write(render(text, title, nav, built))
        print("wrote", out)
    # copy figures
    for png in glob.glob(os.path.join(ROOT, "results", "*", "*.png")):
        shutil.copy(png, os.path.join(a.out, os.path.basename(png)))
    open(os.path.join(a.out, "_headers"), "w").write("/*\n  X-Content-Type-Options: nosniff\n")
    # explicit 404 page so Cloudflare Pages does not fall back to index.html for unknown paths
    with open(os.path.join(a.out, "404.html"), "w", encoding="utf-8") as fh:
        fh.write(render("# 404 找不到頁面\n\n這個網址不存在。回到[研究報告](index.html)。", "404", nav, built))


if __name__ == "__main__":
    main()
