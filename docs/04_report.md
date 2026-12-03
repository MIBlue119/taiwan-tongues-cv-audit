# Taiwan-Tongues-ASR-CE-dataset-zhtw 是否為 Common Voice 的重新上傳？查核報告

- 查核對象：<https://huggingface.co/datasets/adi-gov-tw/Taiwan-Tongues-ASR-CE-dataset-zhtw>
- 對照對象：Mozilla Common Voice zh-TW（Scripted Speech 25.0）與 zh-CN（17.0 / 21.0 部分鏡像）
- 報告日期：2026-12-03
- 原始碼、腳本與全部數據表：<https://github.com/MIBlue119/taiwan-tongues-cv-audit>

<div class="verdict" markdown="1">

## 結論

**Taiwan-Tongues 資料集的 120,012 個音檔中，有對照檔的 112,801 個（94.0%）與 Common Voice 的 MP3 位元組完全相同（MD5 與 SHA-256 皆一致），未經任何重新錄製或重新編碼。** zh-TW 的 84,515 個片段 100% 來自 Common Voice zh-TW；zh-CN 的 35,497 個片段中，79.7% 在可取得的部分鏡像中找到且 100% 位元組相同，其餘 20.3% 只是鏡像缺少對照檔。中繼資料（說話人 ID、句子 ID、年齡、性別）與 Common Voice 逐欄相同；zh-CN 的文字是把 Common Voice 的簡體句子用 OpenCC 轉成繁體。Taiwan-Tongues 資料集的資料卡沒有提到 Common Voice，而且以 TRAIL 授權重新發布。

聲學指紋（audfprint）在 3,366 個抽樣片段上 100% 命中同一段 Common Voice 錄音，且人工重新編碼、裁切、改音量後仍 100% 命中；說話人 embedding（ReDimNet2-B6）顯示 100 位抽樣說話人全部與 Common Voice 同一 `client_id` 的 **未收錄** 錄音聲紋相符。

Taiwan-Tongues 資料集不是「專案收集與處理的語音語料」，而是 Common Voice 語料的直接複製與重新打包。

</div>

## 1. 查核問題與方法

Taiwan-Tongues 資料集資料卡宣稱資料集是「Taiwan-Tongues-ASR-CE 專案收集與處理的語音語料」，用於 ASR 預訓練。外界質疑它只是 Common Voice 換名重傳。本研究用四層獨立方法檢驗（完整設計見 [研究計畫](plan.html)，重現步驟見 [重現步驟](reproduce.html)）：

| 層 | 方法 | 回答的問題 |
|---|---|---|
| Tier 0 | 檔名、`client_id`、`sentence_id`、文字逐欄比對 | 中繼資料是否就是 Common Voice 的？ |
| Tier 1 | 全部 120,012 個 MP3 的 MD5 + SHA-256 對照 | 檔案是否直接複製？ |
| Tier 2 | audfprint 聲學指紋（含人工劣化測試） | 若對方重新編碼，是否仍能辨認同一段錄音？ |
| Tier 3 | ReDimNet2-B6 / ECAPA-TDNN 說話人 embedding | Taiwan-Tongues 資料集的說話人是否就是 Common Voice 的說話人（用 Taiwan-Tongues 資料集未收錄的 Common Voice 錄音驗證）？ |

對照資料來自 Hugging Face 上保留 Mozilla 原始 TSV 與 MP3 位元組的鏡像（`OpenFormosa/common_voice_25_zh-TW` 等）。任何持有 Mozilla 官方檔案的人都可以用同一套腳本重跑。

## 2. Tier 0：中繼資料與文字稿

完整輸出：[results/01_metadata/report.md](tier0.html)

**Taiwan-Tongues 資料集自己的結構就是 Common Voice 的結構。** Taiwan-Tongues 資料集的 TSV 欄位為 `client_id, path, sentence_id, sentence, age, gender, locale`，與 Common Voice 的 TSV 欄位同名同序。`path` 全部是 `clips\common_voice_zh-TW_<id>.mp3` 或 `clips\common_voice_zh-CN_<id>.mp3`（120,012 筆全部使用 Windows 反斜線）。

| 比對項目（zh-TW，84,515 筆） | 結果 |
|---|---|
| 檔名存在於 Common Voice 25 zh-TW | 84,515 / 84,515（100%；84,510 在 validated、5 在 invalidated） |
| `sentence_id` 相同 | 100% |
| `client_id` 相同 | 99.96%（僅 1 位說話人、34 筆不同） |
| `sentence` 相同 | 99.82%；153 筆差異全部是 Taiwan-Tongues 資料集把 Common Voice 的「麽」「内」「値」「爲」等字換成 `?` |
| `age` / `gender` 相同 | 99.998% |
| Taiwan-Tongues 資料集相異句子出現在 Common Voice 句庫 | 17,471 / 17,501（99.83%） |
| Taiwan-Tongues 資料集說話人 `client_id` 出現在 Common Voice | 2,750 / 2,768（99.35%） |

| 比對項目（zh-CN，35,497 筆） | 結果 |
|---|---|
| 檔名存在於兩個部分鏡像聯集 | 28,286（79.7%）；其餘 7,211 無對照（鏡像不完整，不是反證） |
| `client_id` 相同 | 100%（有對照者） |
| 文字 | Common Voice 為簡體；Taiwan-Tongues 資料集為繁體。用 OpenCC `s2twp` 轉換後 89.4% 完全相同；三種轉換任一相同 99.4%。1,349 筆 Taiwan-Tongues 資料集仍是簡體未轉換 |

**評測洩漏**：Taiwan-Tongues 資料集的 train 集包含 Common Voice 官方 test 集 5,119 筆中的 4,945 筆、dev 集 5,119 筆中的 4,951 筆。任何用 Common Voice test 評估以 Taiwan-Tongues 資料集訓練之模型的人，會得到被污染的分數。

其他異常：1,974 筆 `locale` 為空、5 個 zh-CN 檔名同時出現在 train 與 test、tar 內 JSON 的 locale 是小寫 `zh-tw`。

## 3. Tier 1：位元組雜湊

完整輸出：[results/02_audio_hash/report.md](tier1.html)

| 狀態 | 片段數 | 佔 Taiwan-Tongues 資料集 |
|---|---:|---:|
| MD5 與 SHA-256 皆與同名 Common Voice 檔相同 | 112,801 | 93.99% |
| 無對照檔（zh-CN 鏡像缺） | 7,211 | 6.01% |
| 同名但位元組不同 | 0 | 0% |

有對照者 **100%** 位元組相同。zh-TW 84,515 / 84,515；zh-CN 28,286 / 28,286。沒有任何一個檔案被重新編碼、修剪或改標籤。Taiwan-Tongues 資料集的 MP3 保留 Common Voice 伺服器端轉檔流程的所有特徵：ID3v2.4 標頭、`encoder=Lavf56.40.101` 或 `Lavf57.56.101` 等舊版 ffmpeg 標籤、部分檔案殘留瀏覽器上傳的 `major_brand=M4A`／`iso5`，以及 2020 年前 48 kHz / 之後 32 kHz 的混合取樣率。

### 聽聽看：同一個檔案，兩個來源

以下十組片段由 `scripts/05_listening_examples.py` 以固定種子挑出，左邊取自 Taiwan-Tongues 資料集的 tar，右邊取自 Common Voice 鏡像的 parquet。十組的 SHA-256 全部相同，解碼後的 PCM 逐樣本相同，差異頻譜為全零。線上版本（<https://taiwan-tongues-cv-audit.pages.dev>）可直接播放。

<!-- LISTEN -->

## 4. Tier 2：聲學指紋（audfprint）

完整輸出：[results/03_fingerprint/report.md](tier2.html)

指紋法不看位元組，而是把音訊重取樣到 11 kHz、取頻譜峰值配對成 landmark 雜湊，再比對兩段音訊之間時間一致的共同 landmark 數。這個分數不受編碼格式、位元率、音量影響；裁切只會改變時間偏移。因此它能回答「如果對方有重新編碼或裁切，我們還抓得到嗎？」

抽樣 3,787 個 Taiwan-Tongues 片段，索引 8,366 個 Common Voice 片段（其中 5,000 個是 **不在** Taiwan-Tongues 資料集內的干擾片段）。

| 項目 | 結果 |
|---|---|
| 有對照檔的 3,366 個片段，top-1 命中同名 Common Voice 片段 | 3,366 / 3,366（100%） |
| 真配對分數（共同 landmark 數） | 中位數 257、最小 27；佔查詢雜湊比例中位數 104% |
| 負對照（對 5,000 個不在 Taiwan-Tongues 內的片段） | 中位數 4、99.9 百分位 13、最大 16 |
| 判定門檻 | ≥ 14；TP 3,366、FN 0、FP 2（FP 落在無對照檔的 zh-CN 片段） |
| 真配對與最佳錯誤候選的最小差距 | 25 個 landmark |

**劣化測試**：對 300 個片段分別做 32 kbps 重編碼、16 kHz 重取樣、裁掉開頭 0.3 秒、−6 dB、三者疊加，再查詢同一索引：

| 劣化條件 | top-1 正確 | 分數中位數（原為 257 等級） | 偏移中位數 |
|---|---:|---:|---:|
| MP3 32 kbps 重編碼 | 100% | 100 | 0.000 s |
| 16 kHz 重取樣再轉 48 kHz 64 kbps | 100% | 170 | 0.000 s |
| 裁掉開頭 0.3 秒 | 100% | 110 | 0.302 s |
| 音量 −6 dB | 100% | 149 | 0.000 s |
| 三者疊加 | 100% | 81 | 0.302 s |

結論：即使 Taiwan-Tongues 資料集當初有重新編碼、重取樣、裁切或調整音量，這個方法仍會把每一段辨認為同一段 Common Voice 錄音，而且能回報被裁掉的時間。工具為 audfprint（MIT 授權，commit `cb03ba99`），參數與等價指令列在明細頁。

## 5. Tier 3：說話人 embedding

完整輸出：[results/04_speaker/report.md](tier3.html)

這一層回答的是另一個問題：Taiwan-Tongues 資料集裡的 **人** 是不是 Common Voice 的錄音者？方法是拿 Taiwan-Tongues 資料集 **沒有收錄** 的 Common Voice 錄音來比對聲紋。若 Taiwan-Tongues 是獨立錄製，它的聲音不會與 Common Voice 同一 `client_id` 的其他錄音相符。

抽 100 位 Taiwan-Tongues 說話人，各取 10 段 Taiwan-Tongues 片段；同一 `client_id` 在 Common Voice 中未被收錄的 10 段錄音當對照；另取 100 位不在 Taiwan-Tongues 內的 Common Voice 說話人當負對照。兩個獨立模型：ReDimNet2-B6（VoxBlink2 + VoxCeleb2 + CN-Celeb2 訓練，MIT）與 SpeechBrain ECAPA-TDNN（基線）。門檻先用 Common Voice 自身配對校準（不含任何 Taiwan-Tongues 音訊）。

| 項目 | ReDimNet2-B6 | ECAPA-TDNN |
|---|---:|---:|
| 校準：Common Voice 內部 EER / 門檻 | 3.62% / 0.434 | 9.11% / 0.267 |
| Taiwan-Tongues 說話人質心最近鄰＝同一 `client_id`（200 選 1） | **100 / 100** | 99 / 100 |
| 打亂標籤的對照組（200 次平均） | 0.47%（理論值 0.5%） | 0.48% |
| 同 `client_id` 的 Taiwan-Tongues→Common Voice 片段 cosine 平均 | 0.712（Common Voice 內部同人為 0.716） | 0.475（內部 0.479） |
| 不同人的 cosine 平均 | 0.243 | 0.143 |
| 中位數高於 EER 門檻的說話人 | 98 / 100 | 95 / 100 |

Taiwan-Tongues 片段對 Common Voice 保留錄音的同人分數，與 Common Voice 自己的同人分數分布完全重疊（見下圖）。也就是說，Taiwan-Tongues 資料集的聲音就是 Common Voice 那些志工的聲音，而不是另一批人。唯一例外是 ECAPA 下一位說話人排第 2，ReDimNet2 下仍排第 1，屬於短片段造成的正常誤差。

另一個佐證：Common Voice 自身的說話人標籤雜訊也原封不動出現在 Taiwan-Tongues 資料集裡。兩組 Common Voice `client_id`（`27611abd`／`7837e1cb`、`48c59b79`／`a551182b`）在 Common Voice 音訊中是同一個人（質心 cosine 0.90–0.91）；只用 Taiwan-Tongues 的音訊計算，同樣這兩組也是同一個人。獨立錄製不會複製出對方的標籤錯誤。

![說話人相似度分布（ReDimNet2-B6）](hist_redimnet2.png)

![每位 Taiwan-Tongues 說話人：對自己的 Common Voice 保留錄音 vs 對最像的其他人](speaker_scatter_redimnet2.png)

## 6. 授權與揭露

| 項目 | Common Voice | Taiwan-Tongues 資料集 |
|---|---|---|
| 授權 | CC0 1.0（公有領域貢獻） | `license: other`；LICENSE 檔為 TRAIL v0.1（TWM Responsible AI License，2025-09-30），含 copyleft 與用途限制 |
| 來源說明 | Mozilla、MozTW 社群、g0v、志工錄音者 | 「Taiwan-Tongues-ASR-CE 專案收集與處理的語音語料」；未提及 Common Voice |
| 發布平台條款 | Mozilla Data Collective 條款禁止鏡像或轉載到其他平台（Terms §2(b)(ix)） | 轉載到 Hugging Face |

CC0 在法律上允許任何人重新發布與再授權，所以「複製 CC0 資料」本身不違法。問題在於：(1) 資料卡把志工的群眾錄音描述成專案自行收集的成果；(2) 以更嚴格的 TRAIL 授權覆蓋原本的 CC0；(3) 若資料是從 Mozilla Data Collective 下載，轉載違反該平台的使用條款。這些是揭露誠信與條款問題，本報告只陳述事實，不做法律判斷。

## 7. 其他觀察（未深入查核）

同組織的另外三個語料集呈現相同模式：`-dataset-en` 檔名為 `common_voice_en_*.mp3`、`-dataset-hokkien` 為 `common_voice_nan-tw_*.mp3`；`-dataset-hakka` 則是 `tts/tts_*.wav`（檔名顯示為 TTS 合成語音）。本研究沒有對這三者做雜湊比對。

## 8. 限制

- zh-CN 只有 79.7% 有對照，因為沒有完整的 Common Voice zh-CN 鏡像；補齊需要 Mozilla 官方檔案。
- 對照來源為 Hugging Face 社群鏡像，不是 Mozilla 官方下載。鏡像是否忠於官方檔案，可由持有官方檔案者重跑 `02_audio_hash_check.py` 確認。
- Tier 2 與 Tier 3 為抽樣（分別 3,787 與 1,000 個 Taiwan-Tongues 資料集片段），Tier 0 與 Tier 1 為全量。

## 9. 如何重現

```bash
git clone https://github.com/MIBlue119/taiwan-tongues-cv-audit.git && cd taiwan-tongues-cv-audit
pip install -r requirements.txt
# 下載資料後（見 docs/03_reproduce.md）
python scripts/01_metadata_transcript_check.py
python scripts/02_audio_hash_check.py --pcm-check
python scripts/00_make_samples.py
python scripts/03_fingerprint_audfprint.py
python scripts/04_speaker_embedding.py
```

全部數字都來自 `results/` 下的 `summary.json`。
