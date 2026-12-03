# 03 重現步驟

所有步驟在 Linux、Python 3.11、ffmpeg 可用的環境下測試。Tier 3 需要一張 NVIDIA GPU（RTX 3090 可在 10 分鐘內完成）。資料下載約 12 GB。

## 1. 安裝

```bash
git clone https://github.com/MIBlue119/taiwan-tongues-cv-audit.git
cd taiwan-tongues-cv-audit
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## 2. 下載資料

### 2.1 受檢資料集（約 3.8 GB）

主要來源是原始 repo。先執行這一段，讓讀者對照官方釋出的版本：

```bash
# 受檢資料集：原始 repo，鎖定查核時的 commit
python -c "from huggingface_hub import snapshot_download as s; s('adi-gov-tw/Taiwan-Tongues-ASR-CE-dataset-zhtw', repo_type='dataset', revision='ff0e8047bdce71c881c6d26eec7b2bbab6381ac1', local_dir='data/tt')"
```

**若原始 repo 無法下載**（2026-12-03 15:22 UTC 起 API 回 401；見 `docs/04_report.md` 第 7a 節），改用未修改的公開快照：

```bash
# 備援：存證快照，檔案與原始 repo 逐位元組相同
python -c "from huggingface_hub import snapshot_download as s; s('weiren119/Taiwan-Tongues-ASR-CE-dataset-zhtw-snapshot-20261203', repo_type='dataset', local_dir='data/tt')"
```

不論從哪個來源下載，都用 `results/00_snapshot_manifest.json` 核對每個檔案的 SHA-256：

```bash
python -c "import json; [print(f['sha256'], ' data/tt/' + f['path']) for f in json.load(open('results/00_snapshot_manifest.json'))['files']]" | sha256sum -c
```

從快照下載時，`README.md` 一項會顯示 FAILED：快照的資料卡取代了原始 README，原文保存在 `data/tt/original_README.md`。其餘檔案都應顯示 OK。

### 2.2 對照資料集

```bash
# 對照：Common Voice 25 zh-TW 鏡像，含 Mozilla 原始 TSV 與 MP3 位元組（約 3.7 GB）
python -c "from huggingface_hub import snapshot_download as s; s('OpenFormosa/common_voice_25_zh-TW', repo_type='dataset', local_dir='data/cv25_zhtw')"

# 對照：Common Voice zh-CN 部分鏡像（約 2.0 GB 與 3.9 GB）
python -c "from huggingface_hub import snapshot_download as s; s('keeve101/common-voice-21.0-2025-03-14-zh-CN-split', repo_type='dataset', local_dir='data/cv21_zhcn_keeve101')"
python -c "from huggingface_hub import snapshot_download as s; s('masuidrive/cv-corpus-17.0-zh-CN-client_id-grouped', repo_type='dataset', local_dir='data/cv17_zhcn_masuidrive')"
```

若你有 Mozilla Data Collective 帳號，可改用官方 `cv-corpus-*-zh-TW.tar.gz` 當對照：

1. 解壓後把 `zh-TW/*.tsv` 放到 `data/cv_official/source/`。
2. 把 `clips/` 內的 MP3 轉成一個 parquet（欄位 `audio{bytes,path}`）。
3. 執行 `02_audio_hash_check.py` 時加上 `--cv data/cv_official:zh-TW:official`。

官方檔案與鏡像的雜湊若一致，即可排除「鏡像被改動」的疑慮。

## 3. 執行

```bash
# Tier 0：中繼資料與文字稿（約 3 分鐘，CPU）
python scripts/01_metadata_transcript_check.py

# Tier 1：全量位元組雜湊（約 10 分鐘，CPU）
python scripts/02_audio_hash_check.py --pcm-check

# 抽樣（依賴 Tier 1 的 join.csv）
python scripts/00_make_samples.py

# Tier 2：audfprint 聲學指紋（約 20 分鐘，CPU）
python scripts/03_fingerprint_audfprint.py

# Tier 3：說話人 embedding（約 10 分鐘，GPU）
python scripts/04_speaker_embedding.py

# 試聽範例（10 組 Taiwan-Tongues 資料集與 Common Voice 的同名片段、頻譜圖與差異圖）→ site/audio/, site/listen.json
python scripts/05_listening_examples.py

# MP3 標籤與取樣率統計（ffprobe）→ results/06_mp3_tags/
python scripts/06_mp3_tag_survey.py

# Tier 3 的說明用圖（從 results/04_speaker 的輸出重繪，不重算聲紋）
python scripts/07_speaker_figures.py --in results/04_speaker --out results/04_speaker

# 產生靜態報告網站
python scripts/build_site.py
# 部署到 Cloudflare Pages（需先 wrangler login）
bash scripts/deploy_cloudflare.sh
```

每個腳本都在 `results/<tier>/` 寫出 `summary.json`、`report.md` 與明細 CSV。報告引用的每一個數字都來自 `results/`。

## 4. 已知限制

- zh-CN 只有部分對照檔（28,286 / 35,497）。要補齊需要官方 zh-CN 語料。
- Hugging Face 鏡像不是 Mozilla 官方發布管道。本研究的事實陳述是「Taiwan-Tongues 資料集的檔案與鏡像檔案位元組相同」；鏡像是否忠於官方檔案，可由任何持有官方檔案的人重跑 Tier 1 確認。
- 受檢資料集的原始 repo 自 2026-12-03 起無法存取。快照的 26 個 LFS 檔案 SHA-256 與 Hugging Face 當時回傳的 etag 一致，但快照由研究者持有，不是發布組織。原始 repo 若恢復，請優先用原始 repo 驗證。
- 隨機抽樣固定種子 20251203。改變種子會改變 Tier 2 與 Tier 3 的樣本，但不應改變結論。
