# Taiwan-Tongues-ASR-CE-dataset-zhtw 是否為 Common Voice 的重新上傳？查核報告

- 查核對象：<https://huggingface.co/datasets/adi-gov-tw/Taiwan-Tongues-ASR-CE-dataset-zhtw>（下稱「Taiwan-Tongues 資料集」）
- 備份快照（原始 repo 於 2026-12-03 下架後的未修改副本，供查看與驗證）：<https://huggingface.co/datasets/weiren119/Taiwan-Tongues-ASR-CE-dataset-zhtw-snapshot-20261203>
- 對照對象：Mozilla Common Voice zh-TW（Scripted Speech 25.0）與 zh-CN（17.0 與 21.0 的部分鏡像）
- 報告日期：2026-12-03
- 原始碼、腳本與全部數據表：<https://github.com/MIBlue119/taiwan-tongues-cv-audit>

<div class="verdict" markdown="1">

## 結論

**Taiwan-Tongues 資料集是 Common Voice 錄音的直接複製與重新打包，不是它的資料卡所說「專案收集與處理的語音語料」。**

四個關鍵數字：

- **112,801 / 120,012 個片段（94.0%）與同名的 Common Voice MP3 位元組完全相同**（MD5 與 SHA-256 兩種雜湊都一致）。這些檔案沒有重新錄製，也沒有重新編碼。
- **凡是找得到對照檔的片段，100% 位元組相同**：zh-TW 84,515 / 84,515；zh-CN 28,286 / 28,286。其餘 7,211 個 zh-CN 片段（20.3%）只是鏡像沒有對照檔，無法比對，不是反證。
- **中繼資料逐欄相同**：說話人 ID、句子 ID、年齡、性別與 Common Voice 一致；zh-CN 的文字是把 Common Voice 的簡體句子用 OpenCC 轉成繁體。
- **兩個獨立的聲學方法都指向同一結論**：聲學指紋在 3,366 個抽樣片段上 100% 命中同一段 Common Voice 錄音，而且在人工重新編碼、裁切、改音量後仍 100% 命中；說話人聲紋比對顯示 100 位抽樣說話人全部與 Common Voice 同一 `client_id` 的 **未收錄** 錄音相符。

Taiwan-Tongues 資料集的資料卡沒有提到 Common Voice，而且把原本 CC0 授權的資料改以 TRAIL 授權重新發布。

</div>

## 1. 查核問題、方法與名詞

### 1.1 問題

Taiwan-Tongues 資料集的資料卡宣稱，資料集是「Taiwan-Tongues-ASR-CE 專案收集與處理的語音語料」，用於語音辨識（ASR）模型的預訓練。外界質疑它只是 Mozilla Common Voice 換名重傳。本研究要回答的問題是：Taiwan-Tongues 資料集裡的錄音，是不是 Common Voice 的錄音？

### 1.2 四層方法

本研究用四層互相獨立的方法檢驗。每一層回答一個不同的問題；前兩層檢查全部 120,012 個片段，後兩層抽樣。完整設計見 [研究計畫](plan.html)，重現步驟見 [重現步驟](reproduce.html)。

| 層 | 回答的問題 | 方法 | 範圍 |
|---|---|---|---|
| Tier 0 | 中繼資料是不是 Common Voice 的？ | 檔名、`client_id`、`sentence_id`、文字逐欄比對 | 全部 120,012 筆 |
| Tier 1 | 檔案是不是直接複製？ | 每個 MP3 的 MD5 與 SHA-256 與同名 Common Voice 檔比對 | 全部 120,012 個 |
| Tier 2 | 如果對方曾重新編碼或裁切，還認得出是同一段錄音嗎？ | audfprint 聲學指紋，加上人工劣化測試 | 抽樣 3,787 個 |
| Tier 3 | 錄音裡的人是不是 Common Voice 的錄音者？ | ReDimNet2-B6 與 ECAPA-TDNN 說話人聲紋，用 Taiwan-Tongues 資料集 **未收錄** 的 Common Voice 錄音驗證 | 抽樣 100 位說話人、1,000 個片段 |

### 1.3 名詞說明

- **片段**：一段錄音，對應一個 MP3 檔。本報告的「片段」與「MP3 檔」是同一件事。
- **中繼資料**：描述每個片段的表格欄位，例如說話人、句子、年齡、性別。
- **`client_id`**：Common Voice 給每位錄音者的匿名代號（128 字元的十六進位字串）。同一個人的所有錄音共用同一個 `client_id`。
- **`sentence_id`**：Common Voice 給每個被朗讀句子的代號（64 字元的十六進位字串）。
- **MD5、SHA-256**：兩種檔案雜湊。對同一個檔案計算，一定得到同一個值；只要檔案有任何一個位元組不同，值就不同。兩種雜湊都相同，表示兩個檔案位元組完全相同。
- **對照檔**：與 Taiwan-Tongues 資料集某個片段同名的 Common Voice 檔案。「無對照檔」表示本研究取得的 Common Voice 鏡像裡沒有這個檔名，無法比對。
- **鏡像**：Hugging Face 上由社群保存的 Common Voice 副本。本研究使用保留 Mozilla 原始 TSV 與 MP3 位元組的鏡像，不是 Mozilla 官方下載。
- **聲學指紋（landmark）**：把音訊的頻譜峰值配對成一組「地標」雜湊，再比對兩段音訊有多少地標在時間上對得起來。這種方法不看檔案位元組，只看聲音內容，所以重新編碼、改音量、裁切都不會讓它失效。
- **說話人 embedding 與 cosine**：用模型把一段聲音壓縮成一個向量（聲紋）。兩個向量的 cosine 相似度介於 -1 到 1，越接近 1 表示越像同一個人。
- **EER（等錯誤率）**：調整判定門檻時，「把同一人誤判為不同人」與「把不同人誤判為同一人」兩種錯誤率相等的那一點。EER 越低，模型分辨力越好。

### 1.4 對照資料來源

對照資料來自 Hugging Face 上保留 Mozilla 原始 TSV 與 MP3 位元組的鏡像：zh-TW 使用 `OpenFormosa/common_voice_25_zh-TW`（覆蓋 Taiwan-Tongues 資料集全部 zh-TW 片段）；zh-CN 沒有完整鏡像，使用兩個部分鏡像的聯集（覆蓋 79.7%）。任何持有 Mozilla 官方檔案的人都可以用同一套腳本重跑。

## 2. Tier 0：中繼資料與文字稿

完整輸出：[results/01_metadata/report.md](tier0.html)

**問題**：Taiwan-Tongues 資料集的中繼資料，是不是直接取自 Common Voice？

**方法**：以檔名為鍵，把 Taiwan-Tongues 資料集的 `train.tsv`、`test.tsv` 與 tar 內的 JSON，對 Common Voice 的 TSV 逐欄比對 `client_id`、`sentence_id`、`sentence`、`age`、`gender`。

**結果**：Taiwan-Tongues 資料集的結構本身就是 Common Voice 的結構。它的 TSV 欄位為 `client_id, path, sentence_id, sentence, age, gender, locale`，與 Common Voice 的 TSV 欄位同名同序。`path` 全部是 `clips\common_voice_zh-TW_<id>.mp3` 或 `clips\common_voice_zh-CN_<id>.mp3`，120,012 筆全部使用 Windows 反斜線。

zh-TW 部分（84,515 筆）：

| 比對項目 | 結果 |
|---|---|
| 檔名存在於 Common Voice 25 zh-TW | 84,515 / 84,515（100%；84,510 筆在 validated、5 筆在 invalidated） |
| `sentence_id` 相同 | 100% |
| `client_id` 相同 | 99.96%（只有 1 位說話人、34 筆不同） |
| `sentence` 相同 | 99.82%；153 筆差異全部是 Taiwan-Tongues 資料集把 Common Voice 的「内」「麽」「値」「爲」等字換成 `?` |
| `age`、`gender` 相同 | 99.998%（各 2 筆不同） |
| Taiwan-Tongues 資料集的 17,501 個相異句子，出現在 Common Voice 句庫 | 17,471（99.83%） |
| Taiwan-Tongues 資料集的 2,768 個 `client_id`，出現在 Common Voice | 2,750（99.35%） |

zh-CN 部分（35,497 筆）：

| 比對項目 | 結果 |
|---|---|
| 檔名存在於兩個部分鏡像的聯集 | 28,286（79.7%）；其餘 7,211 筆無對照檔（鏡像不完整，不是反證） |
| `client_id` 相同（有對照檔者） | 100% |
| 文字 | Common Voice 為簡體，Taiwan-Tongues 資料集為繁體。把 Common Voice 句子用 OpenCC `s2twp` 轉成繁體後，89.4% 相同（忽略標點與空白差異）；三種轉換方式任一相同者達 99.4%。另有 1,349 筆（4.8%）與 Common Voice 原文逐字相同（多為簡繁同形的短句，或未轉換的簡體句） |

**評測洩漏**：Taiwan-Tongues 資料集的 train 集包含 Common Voice zh-TW 官方 test 集 5,119 筆中的 4,945 筆、dev 集 5,119 筆中的 4,951 筆。任何人若用 Common Voice test 集評估以 Taiwan-Tongues 資料集訓練的模型，分數會被污染。

**其他異常**：1,974 筆的 `locale` 欄為空；5 個 zh-CN 檔名同時出現在 train 與 test；tar 內 JSON 的 locale 寫成小寫 `zh-tw`。

**解讀**：中繼資料的每一欄都能在 Common Voice 找到相同內容，連 Common Voice 的句子代號與說話人代號都原樣保留。這表示 Taiwan-Tongues 資料集的表格是從 Common Voice 的 TSV 直接轉出，不是自行建立。

## 3. Tier 1：位元組雜湊

完整輸出：[results/02_audio_hash/report.md](tier1.html)

**問題**：Taiwan-Tongues 資料集的 MP3 檔，是不是 Common Voice 檔案的直接複製？

**方法**：對全部 120,012 個 MP3 計算 MD5 與 SHA-256，與同名 Common Voice 檔案的雜湊比對。兩種雜湊都相同，表示位元組完全相同。

**結果**：

| 狀態 | 片段數 | 佔全部 120,012 個片段 |
|---|---:|---:|
| MD5 與 SHA-256 皆與同名 Common Voice 檔相同 | 112,801 | 94.0% |
| 無對照檔（zh-CN 鏡像缺） | 7,211 | 6.0% |
| 同名但位元組不同 | 0 | 0% |

有對照檔的片段 **100%** 位元組相同：zh-TW 84,515 / 84,515；zh-CN 28,286 / 28,286。沒有任何一個檔案被重新編碼、修剪或改標籤。

Taiwan-Tongues 資料集的 MP3 也保留 Common Voice 伺服器端轉檔流程的特徵。對 Tier 2 抽樣的 3,787 個片段用 ffprobe 統計（`scripts/06_mp3_tag_survey.py`，輸出在 [results/06_mp3_tags](https://github.com/MIBlue119/taiwan-tongues-cv-audit/tree/main/results/06_mp3_tags)）：全部以 ID3v2.4 標頭開頭；編碼器標籤為舊版 ffmpeg 的 `Lavf56.40.101`（2,416 個）或 `Lavf57.56.101`（1,360 個）；854 個殘留瀏覽器上傳容器的 `major_brand`（`M4A`、`iso5` 或 `mp42`）；取樣率為 48 kHz（2,660 個，2020 年前的錄音）與 32 kHz（1,123 個，之後的錄音）混合。這些特徵與同名的 Common Voice 檔案完全一致。

**解讀**：位元組相同是最強的證據。兩個獨立錄製、獨立編碼的 MP3 不可能位元組相同。對這 112,801 個片段而言，「直接複製」已經是證明，不只是佐證。

### 聽聽看：同一個檔案，兩個來源

以下十組片段由 `scripts/05_listening_examples.py` 以固定隨機種子挑出。每組左邊取自 Taiwan-Tongues 資料集的 tar，右邊取自 Common Voice 鏡像的 parquet。十組的 SHA-256 全部相同，解碼後逐個樣本相同，差異頻譜為全零。線上版本（<https://taiwan-tongues-cv-audit.pages.dev>）可直接播放。

<!-- LISTEN -->

## 4. Tier 2：聲學指紋（audfprint）

完整輸出：[results/03_fingerprint/report.md](tier2.html)

**問題**：如果 Taiwan-Tongues 資料集當初有重新編碼、重取樣、裁切或調整音量，Tier 1 的雜湊就會失效。這一層要回答：在那種情況下，是否仍能辨認出同一段 Common Voice 錄音？

**方法**：audfprint 把音訊重取樣到 11 kHz，取頻譜峰值配對成 landmark 雜湊，再計算兩段音訊之間時間一致的共同 landmark 數。這個分數不受編碼格式、位元率、音量影響；裁切只會改變時間偏移。

抽樣 3,787 個 Taiwan-Tongues 資料集片段當查詢，其中 3,366 個有對照檔、421 個是 zh-CN 無對照檔的片段。索引含 8,366 個 Common Voice 片段：3,366 個對照檔，加上 5,000 個 **不在** Taiwan-Tongues 資料集內的 Common Voice 片段當干擾項。

**結果**：

| 項目 | 結果 |
|---|---|
| 有對照檔的 3,366 個片段，排名第一的命中是同名 Common Voice 片段 | 3,366 / 3,366（100%） |
| 真配對分數（共同 landmark 數） | 中位數 257、最小 27；佔查詢片段全部 landmark 的比例中位數 104% |
| 負對照：每個片段只對 5,000 個干擾項的最高分 | 中位數 4、99.9 百分位 13、最大 16 |
| 判定門檻 | 共同 landmark 數 ≥ 14；真陽性 3,366、漏判 0、誤判 2（2 個誤判都是無對照檔的 zh-CN 片段，分數剛好 14） |
| 真配對分數減去最佳錯誤候選分數的最小差距 | 25 個 landmark |

**劣化測試**：取 300 個片段，分別做四種人工劣化：(a) MP3 32 kbps 重新編碼；(b) 重取樣到 16 kHz 再轉回 48 kHz、64 kbps；(c) 裁掉開頭 0.3 秒；(d) 音量減 6 dB；(e) (a)、(c)、(d) 三者疊加。再用同一個索引查詢：

| 劣化條件 | 排名第一正確 | 分數中位數（未劣化的真配對中位數為 257） | 偵測到的時間偏移中位數 |
|---|---:|---:|---:|
| (a) MP3 32 kbps 重新編碼 | 100% | 100 | 0.000 秒 |
| (b) 16 kHz 重取樣再轉 48 kHz、64 kbps | 100% | 170 | 0.000 秒 |
| (c) 裁掉開頭 0.3 秒 | 100% | 110 | 0.302 秒 |
| (d) 音量減 6 dB | 100% | 149 | 0.000 秒 |
| (e) (a)、(c)、(d) 疊加 | 100% | 81 | 0.302 秒 |

**解讀**：即使 Taiwan-Tongues 資料集當初有重新編碼、重取樣、裁切或調整音量，這個方法仍會把每一段辨認為同一段 Common Voice 錄音，而且能回報被裁掉的時間。劣化後的分數雖然下降，仍遠高於門檻 14，也遠高於負對照的最大值 16。工具為 audfprint（MIT 授權，commit `cb03ba99`），參數與等價指令列在明細頁。

## 5. Tier 3：說話人聲紋

完整輸出：[results/04_speaker/report.md](tier3.html)

**問題**：前三層看的是檔案。這一層看的是人：Taiwan-Tongues 資料集裡的聲音，是不是 Common Voice 那些錄音者的聲音？

**方法**：關鍵在於拿 Taiwan-Tongues 資料集 **沒有收錄** 的 Common Voice 錄音來比對（下稱「保留錄音」）。如果 Taiwan-Tongues 資料集是獨立錄製，它的聲音不會與 Common Voice 同一 `client_id` 的保留錄音相符；如果是複製，就會相符。

抽 100 位 Taiwan-Tongues 資料集說話人，各取 10 個片段（共 1,000 個）；對每位說話人，取同一 `client_id` 在 Common Voice 中的 10 段保留錄音；另取 100 位不在 Taiwan-Tongues 資料集內的 Common Voice 說話人當負對照。候選說話人共 200 位。用兩個獨立模型計算聲紋：ReDimNet2-B6（以 VoxBlink2、VoxCeleb2、CN-Celeb2 訓練，MIT 授權）為主，SpeechBrain ECAPA-TDNN 為基線。判定門檻先用 Common Voice 自身的配對校準，不含任何 Taiwan-Tongues 資料集的音訊。

**結果**：

| 項目 | ReDimNet2-B6 | ECAPA-TDNN |
|---|---:|---:|
| 校準：只用 Common Voice 配對算出的 EER 與門檻 | 3.62%、門檻 0.434 | 9.11%、門檻 0.267 |
| 每位 Taiwan-Tongues 說話人的聲紋，在 200 位候選中最接近的就是同一 `client_id` 的保留錄音 | **100 / 100** | 99 / 100 |
| 對照組：隨機打亂說話人標籤後的命中率（200 次平均；理論值 0.5%） | 0.47% | 0.48% |
| 同一 `client_id` 的 Taiwan-Tongues 片段對保留錄音的平均 cosine | 0.712 | 0.475 |
| 參考：Common Voice 內部同一人的平均 cosine | 0.716 | 0.479 |
| 不同人之間的平均 cosine | 0.243 | 0.143 |
| 中位數 cosine 高於 EER 門檻的說話人數 | 98 / 100 | 95 / 100 |

Taiwan-Tongues 片段對保留錄音的同人分數（0.712），與 Common Voice 自己的同人分數（0.716）幾乎相同，兩個分布完全重疊（見圖 5-2）。唯一的例外是 ECAPA-TDNN 下有一位說話人排第 2；同一位在 ReDimNet2-B6 下仍排第 1，屬於短片段造成的正常誤差。

另一個佐證：Common Voice 自身的說話人標籤雜訊也原封不動出現在 Taiwan-Tongues 資料集裡。兩組 Common Voice `client_id`（`27611abd` 與 `7837e1cb`、`48c59b79` 與 `a551182b`）在 Common Voice 的音訊中聽起來是同一個人（質心 cosine 0.90 至 0.91）；只用 Taiwan-Tongues 資料集的音訊計算，同樣這兩組也是同一個人。獨立錄製不會複製出對方的標籤錯誤。

**解讀**：Taiwan-Tongues 資料集的聲音就是 Common Voice 那些志工的聲音，不是另一批人。這一層獨立於檔案層的證據，排除了「只借用 Common Voice 的中繼資料格式，音檔另外錄製」的可能。

![100 位 Taiwan-Tongues 說話人，每一位的聲音都最像同一 client_id 的 Common Voice 說話人（ReDimNet2-B6）](fig_speaker_match_redimnet2.png)

*圖 5-1：每一列是一位 Taiwan-Tongues 說話人。藍點是與同一 `client_id` 的 Common Voice 說話人的相似度，橘點是其他 199 位 Common Voice 說話人中最像的一位；比對只用 Taiwan-Tongues 沒有收錄的保留錄音。藍點 100 列全部在橘點右邊。差距最小的一列是 Common Voice 本身把同一個人登記成兩個 `client_id` 的情況，Taiwan-Tongues 原封不動地繼承了這個重複。*

![Taiwan-Tongues 對 Common Voice 的相似度，和 Common Voice 自己內部的相似度一模一樣（ReDimNet2-B6）](fig_speaker_scores_redimnet2.png)

*圖 5-2：兩段錄音的聲紋相似度分布。上兩列是同一人、下兩列是不同人；空心是只用 Common Voice 錄音互比的參考基準，實心是 Taiwan-Tongues 片段對 Common Voice 保留錄音的檢驗。同一 `client_id` 的檢驗配對中位數 0.74，與 Common Voice 內部同一人的 0.74 重合；不同人落在 0.24 附近，遠低於判定分界 0.434。*

![每位 Taiwan-Tongues 說話人只和一位 Common Voice 說話人高度相似，而那一位就是同一個 client_id（ReDimNet2-B6）](fig_speaker_heatmap_redimnet2.png)

*圖 5-3：100 位 Taiwan-Tongues 說話人（列）對 200 位 Common Voice 候選說話人（欄）的平均聲紋相似度。左半 100 欄是同 `client_id` 的保留錄音，右半 100 欄是不在 Taiwan-Tongues 內的對照說話人。唯一一條深色線就是「同一個 `client_id`」的對角線；隨機打亂標籤 200 次，平均只有 0.47% 命中（理論值 0.5%）。*

ECAPA-TDNN 基線的同一組圖：[fig_speaker_match_ecapa.png](fig_speaker_match_ecapa.png)、[fig_speaker_scores_ecapa.png](fig_speaker_scores_ecapa.png)、[fig_speaker_heatmap_ecapa.png](fig_speaker_heatmap_ecapa.png)。圖由 `scripts/07_speaker_figures.py` 從 Tier 3 的輸出直接繪製，沒有重新計算聲紋。

## 6. 授權與揭露

| 項目 | Common Voice | Taiwan-Tongues 資料集 |
|---|---|---|
| 授權 | CC0 1.0（公有領域貢獻） | `license: other`；LICENSE 檔為 TRAIL v0.1（TWM Responsible AI License，2025-09-30），含 copyleft 與用途限制 |
| 來源說明 | Mozilla、MozTW 社群、g0v、志工錄音者 | 「Taiwan-Tongues-ASR-CE 專案收集與處理的語音語料」；未提及 Common Voice |
| 發布平台條款 | Mozilla Data Collective 條款禁止鏡像或轉載到其他平台（Terms §2(b)(ix)） | 轉載到 Hugging Face |

CC0 在法律上允許任何人重新發布與再授權，所以「複製 CC0 資料」本身不違法。問題有三點：(1) 資料卡把志工的群眾錄音描述成專案自行收集的成果；(2) 以更嚴格的 TRAIL 授權覆蓋原本的 CC0；(3) 若資料是從 Mozilla Data Collective 下載，轉載違反該平台的使用條款。這些是揭露誠信與平台條款的問題。本報告只陳述事實，不做法律判斷。

## 7. 其他觀察（未深入查核）

同組織的另外三個語料集呈現相同模式：`-dataset-en` 的檔名為 `common_voice_en_*.mp3`；`-dataset-hokkien` 的檔名為 `common_voice_nan-tw_*.mp3`；`-dataset-hakka` 則是 `tts/tts_*.wav`，檔名顯示為 TTS 合成語音。本研究沒有對這三者做雜湊比對。

## 7a. 後記：原始資料集已於查核當天下架

本研究於 2026-12-03 13:11 至 13:15 UTC 從 Hugging Face 下載受檢資料集（repo commit `ff0e8047bdce71c881c6d26eec7b2bbab6381ac1`）。同日 15:22 UTC 再次查詢時，`adi-gov-tw` 組織的四個語料集 repo（zhtw、en、hokkien、hakka）都已無法公開存取：API 回應 401，網頁顯示「404 / Disabled」；兩個模型 repo 仍可存取。原始 HTTP 回應存於 `results/00_takedown_evidence/`。Internet Archive 在下架前（2026-12-03 09:45 UTC）留有資料集頁面的存檔：<http://web.archive.org/web/20261203094542/https://huggingface.co/datasets/adi-gov-tw/Taiwan-Tongues-ASR-CE-dataset-zhtw>。

為了讓本報告的數字可以被重新驗證，下載到的完整副本（29 個檔案，未做任何修改）連同每個檔案的 SHA-256 與 Hugging Face 當時回傳的 etag（`results/00_snapshot_manifest.json`）已另存為公開快照：<https://huggingface.co/datasets/weiren119/Taiwan-Tongues-ASR-CE-dataset-zhtw-snapshot-20261203>。26 個 LFS 檔案的 SHA-256 與 Hugging Face 的 LFS etag 完全一致。重現時的來源順序：優先從原始 repo `adi-gov-tw/Taiwan-Tongues-ASR-CE-dataset-zhtw` 下載，以便對照官方釋出的版本；只有在原始 repo 無法下載時，才改用這份快照。兩種情況都應以 `results/00_snapshot_manifest.json` 核對每個檔案的 SHA-256。

## 8. 限制

- zh-CN 只有 79.7%（28,286 / 35,497）有對照檔，因為沒有完整的 Common Voice zh-CN 鏡像。其餘 7,211 個片段無法比對；補齊需要 Mozilla 官方檔案。
- 對照來源是 Hugging Face 社群鏡像，不是 Mozilla 官方下載。本報告的事實陳述是「Taiwan-Tongues 資料集的檔案與鏡像檔案位元組相同」。鏡像是否忠於官方檔案，可由持有官方檔案者重跑 `02_audio_hash_check.py` 確認。
- Tier 0 與 Tier 1 檢查全部 120,012 個片段。Tier 2 與 Tier 3 為抽樣，分別使用 3,787 個與 1,000 個 Taiwan-Tongues 資料集片段。
- 本報告的結論限於 zhtw 語料集。第 7 節的其他三個語料集只記錄檔名觀察。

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

下載受檢資料集時，優先使用原始 repo `adi-gov-tw/Taiwan-Tongues-ASR-CE-dataset-zhtw`；原始 repo 無法下載時，改用快照 `weiren119/Taiwan-Tongues-ASR-CE-dataset-zhtw-snapshot-20261203`。兩種來源都以 `results/00_snapshot_manifest.json` 核對 SHA-256。

全部數字都來自 `results/` 下各層的 `summary.json`。
