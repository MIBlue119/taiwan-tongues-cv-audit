# 01 背景與受檢對象

## 受檢資料集

| 項目 | 內容 |
|---|---|
| Hugging Face 位址 | <https://huggingface.co/datasets/adi-gov-tw/Taiwan-Tongues-ASR-CE-dataset-zhtw> |
| 發布組織 | `adi-gov-tw`（GitHub 組織名稱：數位發展部數位產業署，Administration for Digital Industries, moda） |
| 建立時間 / 最後更新 | 2025-10-01 / 2025-12-22（Hugging Face API） |
| 目前狀態 | 原始 repo 自 2026-12-03 15:22 UTC 起無法公開存取（API 401、網頁 Disabled）；下載時 commit 為 `ff0e8047`。重現時以原始 repo 為主要來源；無法下載時改用未修改的公開快照 <https://huggingface.co/datasets/weiren119/Taiwan-Tongues-ASR-CE-dataset-zhtw-snapshot-20261203>。兩種來源都以 `results/00_snapshot_manifest.json` 核對檔案 SHA-256 |
| 授權 | `license: other`；LICENSE 檔為 **TRAIL v0.1（TWM Responsible AI License，2025-09-30）** |
| 格式 | WebDataset tar（`train/train-000000..000023.tar`、`test/test-000000.tar`）加上 `train.tsv`、`test.tsv` |
| 規模 | 30 個檔案，約 3.8 GB；train 118,695 筆、test 1,317 筆，合計 120,012 筆 |
| 資料卡宣稱 | 「本資料集為 Taiwan-Tongues-ASR-CE 專案所使用的預訓練資料」「專案收集與處理的語音語料」「特別聚焦於台灣多樣的語音特徵」 |

資料卡（README）**沒有** 提到 Mozilla Common Voice，也沒有任何來源歸屬。

## 所屬專案

- GitHub：<https://github.com/adi-gov-tw/Taiwan-Tongues-ASR-CE>（建立於 2025-10-01）
- 專案說明：「本專案為數位發展部數位產業署『114年數位產業跨域軟體基盤系統建置案』之實證成果之一……由台灣大哥大執行與維護。」
- 同組織另有三個語料集：`-dataset-en`、`-dataset-hokkien`、`-dataset-hakka`。前兩者的 TSV 檔名同樣是 `common_voice_en_*.mp3` 與 `common_voice_nan-tw_*.mp3`；hakka 則是 `tts/tts_*.wav`，檔名顯示為 TTS 合成語音。本研究只深入檢驗 zhtw 語料集，其餘僅記錄觀察。

## 政府採購紀錄

來源：政府電子採購網，經 pcc-api.openfun.app 查得。

| 標案名稱 | 案號 | 公告 | 日期 | 得標廠商 |
|---|---|---|---|---|
| 數位產業跨域軟體基盤系統建置案 | ADI-113211501 | 決標公告 | 2024-04-19 | 財團法人資訊工業策進會 |
| 數位產業跨域軟體基盤系統建置案 | ADI-114211501 | 決標公告 | 2025-01-09 | 財團法人資訊工業策進會、台灣智慧雲端服務股份有限公司 |
| 數位產業跨域軟體基盤系統建置案 | ADI-115211501 | 決標公告 | 2026-05-05 | 台灣智慧雲端服務股份有限公司 |

GitHub 專案說明中的「台灣大哥大」沒有出現在決標公告的得標廠商欄位。得標廠商與實際執行者之間的關係，本研究無法從公開資料確認。

## 對照來源：Mozilla Common Voice

- Common Voice 是 Mozilla 以 **CC0 1.0** 釋出的群眾錄音語料。zh-TW 語料的句子大多來自 MozTW CC0 句庫與 g0v 社群，錄音者為台灣志工。
- 2025 年起新版本改由 **Mozilla Data Collective**（<https://mozilladatacollective.com>）發布，下載需登入並同意平台條款。平台條款禁止將資料集鏡像或轉載到其他平台（Terms §2(b)(ix)），但資料集本身的授權仍標示 CC0。
- Hugging Face 上的官方版本 `mozilla-foundation/common_voice_*` 已下架（目前 repo 只剩 2 個檔案）。
- 本研究使用的對照副本：
  - zh-TW：`OpenFormosa/common_voice_25_zh-TW`（Common Voice Scripted Speech 25.0，`cv-corpus-25.0-2026-03-09`，含 Mozilla 原始 `source/*.tsv` 與原始 MP3 位元組）。
  - zh-CN：`keeve101/common-voice-21.0-2025-03-14-zh-CN-split`（Common Voice 21.0 官方 train、dev、test 切分）與 `masuidrive/cv-corpus-17.0-zh-CN-client_id-grouped`（Common Voice 17.0 子集）。兩者都不是完整語料，所以 zh-CN 只能做部分覆蓋的比對。

### Common Voice 的檔案特徵（可當作來源線索）

Common Voice 的 MP3 由 Mozilla 後端用 ffmpeg 轉檔而成，有下列穩定特徵：

- 檔名為 `common_voice_<locale>_<clip_id>.mp3`，`clip_id` 是全球遞增的整數。
- 單聲道 MP3。2020 年前的片段為 48 kHz、64 kbps，之後為 32 kHz、48 kbps。檔案開頭為 ID3v2.4 標頭。
- ID3 標籤含舊版 ffmpeg 的 `encoder=Lavf56.40.101` 或 `Lavf57.56.101`。部分檔案殘留瀏覽器上傳容器的 `major_brand=M4A`、`iso5` 或 `mp42`（3,787 個抽樣片段中有 854 個；統計見 `results/06_mp3_tags/`）。
- 中繼資料 TSV 欄位：`client_id`（128 字元十六進位雜湊，每位錄音者一個）、`path`、`sentence_id`（64 字元十六進位雜湊，每個句子一個）、`sentence`、`age`、`gender`、`locale` 等。
