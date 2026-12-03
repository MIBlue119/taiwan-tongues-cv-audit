# 審稿筆記（docs/review/）

審稿範圍：docs/04_report.md（主頁）、docs/00_plan.md、docs/01_background.md、docs/03_reproduce.md、README.md，以及 scripts/build_site.py 內 listen_html() 的中文字串與名詞說明橫幅。改寫稿放在同目錄的 `*.reviewed.md`，原檔未動。所有數字已逐一對照 results/*/summary.json。

## 一、實質問題與修法（主頁 04_report.md）

1. **結論框太長、關鍵數字埋在段落裡。** 改為：第一句直接給結論，接著用四條項目列出最關鍵數字（112,801 / 120,012 位元組相同；有對照檔者 100%；中繼資料逐欄相同；指紋 3,366 / 3,366 與聲紋 100 / 100），最後一句講揭露與授權。所有數字在後文都有鋪陳。
2. **各層缺少「這一層回答什麼問題」的開頭。** 每一層（Tier 0 至 3）統一改為「問題 → 方法 → 結果 → 解讀」四段，用粗體小標標出。原本 Tier 2、Tier 3 已有問題句，Tier 0、Tier 1 沒有，現已補齊。
3. **專有名詞沒有白話解釋。** 新增 1.3「名詞說明」，一次解釋：片段、中繼資料、`client_id`、`sentence_id`、MD5 與 SHA-256、對照檔、鏡像、聲學指紋（landmark）、說話人 embedding 與 cosine、EER。方法表新增「範圍」欄，讓讀者一眼看出哪兩層是全量、哪兩層是抽樣。
4. **「證明」與「佐證」未區分。** Tier 1 解讀明確寫出「對這 112,801 個片段而言，直接複製已經是證明」；Tier 3 保持「佐證」用語；結論第一句改為針對能比對的範圍下判斷。
5. **Tier 2 的抽樣數字沒有拆解。** 原文只說「抽樣 3,787 個」。現補上 3,366 個有對照檔、421 個是 zh-CN 無對照檔；索引 8,366 = 3,366 對照檔 + 5,000 干擾項。這樣「2 個誤判落在無對照檔的 zh-CN 片段」才有脈絡。
6. **劣化測試的「三者疊加」語意不清。** 原文列了四種劣化再說「三者疊加」，讀者無法知道是哪三種。依 summary.json 的 `e_combined_a_c_d`，改為「(a)、(c)、(d) 三者疊加」並給每個條件編號。
7. **Tier 2 表格「原為 257 等級」含糊。** 改為「未劣化的真配對中位數為 257」，與 `true_pairs.score.p50` 一致。
8. **Tier 3 表格欄名靠正文才看得懂。** 「質心最近鄰＝同一 client_id（200 選 1）」改寫成完整句子；把「Taiwan-Tongues→Common Voice 同人 cosine（內部 0.716）」拆成兩列，一列是測得值、一列是 Common Voice 內部參考值。
9. **「保留錄音」與「未收錄錄音」混用。** 在 Tier 3 方法段定義一次「保留錄音 = Taiwan-Tongues 資料集沒有收錄的 Common Voice 同人錄音」，之後統一用「保留錄音」。
10. **「片段」與「音檔」混用。** 結論框原寫「120,012 個音檔」，後文用「片段」。統一為「片段」，並在名詞說明寫明「一個片段對應一個 MP3 檔」。
11. **百分比不一致。** 結論框 94.0% 與 Tier 1 表格 93.99% 指同一數字（JSON 93.991）。統一為 94.0%，無對照檔對應改為 6.0%。
12. **en-dash。** 04_report.md:124 的質心 cosine 範圍原本用 en-dash 連接（0.90 與 0.91 之間），改為「0.90 至 0.91」。這是五個檔案中唯一的 em/en-dash。
13. **限制段補充。** 新增「結論限於 zhtw 語料集」一條，呼應第 7 節只做檔名觀察。zh-CN 覆蓋率同時給比例與分數（79.7%，28,286 / 35,497）。
14. **其他措辭。** 「top-1」改為「排名第一」；「−6 dB」改為「音量減 6 dB」；「FN / FP / TP」改為「漏判 / 誤判 / 真陽性」；「PCM 逐樣本相同」改為「解碼後逐個樣本相同」。

## 二、次要頁面

15. **00_plan.md**：每一層標註對應的 Q1 / Q2 / Q3，讓問題表與分層設計能互相對照；「三者疊加」同第 6 點改寫；補「保留錄音」一詞。
16. **01_background.md**：採購紀錄的來源從標題移到正文；`client_id`、`sentence_id` 加一句「每位錄音者一個 / 每個句子一個」；「可當作指紋」改為「可當作來源線索」，避免與 Tier 2 的「聲學指紋」混淆；規模列補「合計 120,012 筆」。
17. **03_reproduce.md**：官方檔案替代流程從一段長句改為三步驟清單。
18. **README.md**：維持 ASD-STE100 風格，只加「下稱 Taiwan-Tongues 資料集」、「同名 MP3」、「無法比對」三處小修。

## 三、正文與 summary.json 的事實不一致

19. **docs/00_plan.md:28「含 8,400 個 Common Voice 片段」** 與 results/03_fingerprint/summary.json `index.total_files = 8366` 不符（04_report.md:83 與 results/03_fingerprint/report.md 都寫 8,366）。改寫稿已改為 8,366 並在此標記；若 8,400 是當初的設計值而非實際值，請改回並加「設計值」字樣。
20. **docs/04_report.md:53「1,349 筆 Taiwan-Tongues 資料集仍是簡體未轉換」** 過度解讀。summary.json `zhcn.sentence_equality.raw_exact.equal = 1349` 只表示 Taiwan-Tongues 的文字與 Common Voice 簡體原文逐字相同，其中包含簡繁同形的句子（例如 summary.json 內的範例「即休克早期。」）。用 results/01_metadata/zhcn_sentence_mismatches.csv 複核：這 1,349 筆中只有 39 筆在 s2twp 轉換後與原文不同，也就是真正含簡體專用字而未轉換的只有 39 筆，其餘約 1,310 筆是簡繁同形。改寫稿改為「1,349 筆（4.8%）與 Common Voice 原文逐字相同（多為簡繁同形的短句，或未轉換的簡體句）」，未引入 39 這個新數字；如要寫明 39，建議先由 01_metadata_transcript_check.py 輸出到 summary.json。
21. **docs/04_report.md:53「89.4% 完全相同」** 對應 JSON 的 `cv_s2twp_normalized` 89.387（經標點與空白正規化），嚴格「完全相同」的 `cv_s2twp_exact` 是 89.27。改寫稿保留 89.4%，但建議在明細頁或此處註明「標點與空白正規化後」。
22. **docs/04_report.md:117 打亂標籤 0.47%**：JSON `top1_accuracy_mean = 0.00475`，四捨五入可為 0.47% 或 0.48%；results/04_speaker/report.md 寫 0.47%，改寫稿沿用。僅提醒。
23. **docs/01_background.md:48「600 個抽樣片段中 154 個」與 04_report.md:69 的 ID3 / encoder / 取樣率描述**：在四個 summary.json 與 results/*/report.md 中找不到對應輸出，無法核對。建議在 results/ 補一個 ID3 抽樣統計檔，或在正文註明「依手動抽查」。

## 四、build_site.py 中文字串建議（未改動原檔）

24. listen_html() 第 65 至 66 行開頭說明，建議改為：
    「每一組有兩個播放器。左邊的檔案直接取自 Taiwan-Tongues 資料集的 tar，右邊取自 Common Voice 鏡像的 parquet，兩者都未經任何轉換。每個播放器下方是該檔的頻譜圖；最下方的差異圖是兩張頻譜圖相減的結果，全白代表兩者完全相同（相差 0 dB）。」
    第 85 至 86 行差異圖標題建議改為：「差異頻譜：Taiwan-Tongues 減 Common Voice 的絕對值（最大相差 {x:.2f} dB；解碼後逐個樣本相同：{是/否}）」；第 78、82 行的 `bytes` 建議改為「位元組」。
25. 名詞說明橫幅（第 120 行）目前以粗體 **TT**、**CV** 開頭，容易被讀成本站自己的用語。建議改為：「本頁是腳本自動產生的英文技術明細，未經人工改寫。明細中的縮寫 TT 指 Taiwan-Tongues 資料集（`adi-gov-tw/Taiwan-Tongues-ASR-CE-dataset-zhtw`），CV 指 Mozilla Common Voice。中文總結請見[研究報告](index.html)。」這兩個縮寫只出現在這裡，是為了解釋英文明細頁的用法，中文正文全篇已不含 TT / CV。
