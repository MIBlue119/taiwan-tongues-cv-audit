# Taiwan-Tongues 與 Common Voice 來源查核

這個 repo 檢驗 Hugging Face 資料集 [`adi-gov-tw/Taiwan-Tongues-ASR-CE-dataset-zhtw`](https://huggingface.co/datasets/adi-gov-tw/Taiwan-Tongues-ASR-CE-dataset-zhtw) 是不是 Mozilla Common Voice 的重新上傳。所有步驟都可以重跑。

**報告網站：** <https://taiwan-tongues-cv-audit.pages.dev>

## 結論

| 檢驗 | 結果 |
|---|---|
| 檔名、說話人 ID、句子 ID | 與 Common Voice 相同 |
| 音檔位元組（MD5 + SHA-256） | 有對照的 112,801 個 MP3，100% 相同 |
| zh-TW 片段 | 84,515 / 84,515 來自 Common Voice zh-TW |
| zh-CN 片段 | 28,286 / 35,497 有對照，100% 相同；其餘 7,211 個鏡像缺檔 |
| zh-CN 文字 | Common Voice 簡體句子經 OpenCC 轉為繁體 |
| 聲學指紋（audfprint，3,787 個抽樣） | 3,366 / 3,366 有對照者 top-1 命中；重編碼、裁切、改音量後仍 100% |
| 說話人 embedding（ReDimNet2-B6，100 位說話人） | 100 / 100 與 Common Voice 同一 `client_id` 的未收錄錄音相符 |

資料集沒有重新錄製，也沒有重新編碼。資料卡沒有提到 Common Voice，並以 TRAIL 授權取代原本的 CC0。

## 目錄

| 路徑 | 內容 |
|---|---|
| `docs/00_plan.md` | 研究計畫與判讀規則 |
| `docs/01_background.md` | 受檢資料集、專案、採購案與 Common Voice 背景 |
| `docs/02_method_research.md` | 指紋與說話人模型的方法調查 |
| `docs/03_reproduce.md` | 重現步驟 |
| `docs/04_report.md` | 完整報告 |
| `scripts/` | 六個分析腳本、網站產生器與部署腳本 |
| `results/` | 每一層的 `summary.json`、`report.md` 與明細表 |

## 方法

1. **Tier 0**：比對 TSV 與 tar 內 JSON 的每一個欄位。
2. **Tier 1**：計算全部 120,012 個 MP3 的 MD5 與 SHA-256，對照 Common Voice 鏡像中的 MP3。
3. **Tier 2**：用 audfprint 做聲學指紋，並測試重新編碼、重取樣、裁切、改音量後是否仍可辨認。
4. **Tier 3**：用 ReDimNet2-B6 與 ECAPA-TDNN 比對說話人。對照用的是 Taiwan-Tongues 資料集沒有收錄的 Common Voice 錄音。

## 快速重現

```bash
pip install -r requirements.txt
# 下載資料：見 docs/03_reproduce.md
python scripts/01_metadata_transcript_check.py
python scripts/02_audio_hash_check.py --pcm-check
python scripts/00_make_samples.py
python scripts/03_fingerprint_audfprint.py
python scripts/04_speaker_embedding.py
python scripts/05_listening_examples.py   # 試聽範例與頻譜圖
python scripts/build_site.py
```

## 資料來源

- 受檢資料集：`adi-gov-tw/Taiwan-Tongues-ASR-CE-dataset-zhtw`
- 對照 zh-TW：`OpenFormosa/common_voice_25_zh-TW`（含 Mozilla 原始 TSV）
- 對照 zh-CN：`keeve101/common-voice-21.0-2025-03-14-zh-CN-split`、`masuidrive/cv-corpus-17.0-zh-CN-client_id-grouped`

這個 repo 不重新發布任何音檔。程式碼授權為 MIT。
