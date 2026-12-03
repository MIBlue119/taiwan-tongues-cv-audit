# Tier 3 圖說（說話人聲紋）

產生指令：`python scripts/07_speaker_figures.py --in results/04_speaker --out results/04_speaker`
（只讀取 `score_matrices_<model>.npz`、`speaker_match_<model>.csv`、`emb_<model>.npz`、`summary.json`、`data/sample/manifest_B.csv`；不重新計算聲紋，無隨機數。）

每個模型各三張圖；ReDimNet2-B6 為主圖，ECAPA-TDNN 版本檔名相同、以 `_ecapa` 結尾，供附錄或完整輸出頁使用。
網站建置時 `build_site.py` 會把 `results/*/*.png` 複製到站台根目錄，因此 Markdown 直接引用檔名即可。

---

## 圖 1：`fig_speaker_match_redimnet2.png`（每一位說話人最像誰）

**圖說**
每一列是一位抽樣的 Taiwan-Tongues 說話人，共 100 列。藍點是這位說話人的聲音與「同一 client_id」的 Common Voice 說話人有多像，橘點是在其他 199 位 Common Voice 說話人裡「最像的一位」有多像；比對時 Common Voice 這一側只用 Taiwan-Tongues 沒有收錄的保留錄音，每位說話人以 10 段錄音的平均聲紋代表。只要藍點在橘點右邊，就表示這位說話人的聲音最像的是自己標籤上的那個人；100 列全部如此。差距最小的一列（0.019）是 Common Voice 本身把同一個人登記成兩個 client_id 的情況，Taiwan-Tongues 也原封不動地繼承了這個重複。

**ECAPA-TDNN 版本**（`fig_speaker_match_ecapa.png`）：99 / 100，唯一例外的橘點只比藍點高 0.003，同一位在 ReDimNet2-B6 下仍排第 1。

---

## 圖 2：`fig_speaker_scores_redimnet2.png`（相似度分數怎麼分布）

**圖說**
橫軸是兩段錄音的聲紋相似度（1 = 完全相同），每個形狀是一組「兩段錄音配對」的分數分布，越寬代表落在該分數的配對越多，黑線是中位數。上兩列是同一人、下兩列是不同人；空心是參考基準（只用 Common Voice 自己的錄音互比），實心是檢驗（Taiwan-Tongues 片段對 Common Voice 保留錄音）。同一 client_id 的 Taiwan-Tongues 片段對 Common Voice 保留錄音，中位數 0.74，與 Common Voice 內部同一人的 0.74 完全重合；不同人則落在 0.24 附近，遠低於只用 Common Voice 資料定出的判定分界 0.434。換句話說，Taiwan-Tongues 的片段表現得就像 Common Voice 這些志工多錄的幾段話。

**ECAPA-TDNN 版本**（`fig_speaker_scores_ecapa.png`）：同一人 0.49 對 0.49，不同人 0.13 對 0.14，判定分界 0.267。

---

## 圖 3：`fig_speaker_heatmap_redimnet2.png`（100 × 200 相似度矩陣，對照實驗）

**圖說**
每一格是一位 Taiwan-Tongues 說話人（列）與一位 Common Voice 候選說話人（欄）的平均聲紋相似度，顏色越深越像。欄的左半是與 Taiwan-Tongues 同 client_id 的 100 位（用保留錄音計算），右半是另外 100 位不在 Taiwan-Tongues 內的 Common Voice 說話人，當對照。列與欄都依 client_id 排序，所以「同一個 client_id」正好落在左半部的對角線上；圖中唯一一條深色線就是這條對角線，右半部沒有任何一格特別深。把 Taiwan-Tongues 的說話人標籤隨機打亂 200 次，平均只有 0.47% 的說話人會剛好最像自己的標籤（理論值 0.5%），證明 100 / 100 不是巧合。

**ECAPA-TDNN 版本**（`fig_speaker_heatmap_ecapa.png`）：99 / 100，打亂標籤後 0.48%。

---

## 建議替換 docs/04_report.md 第 5 節圖片區塊

把第 5 節結尾的兩行

```markdown
![說話人相似度分布（ReDimNet2-B6）](hist_redimnet2.png)

![每位 Taiwan-Tongues 說話人：對自己的 Common Voice 保留錄音 vs 對最像的其他人](speaker_scatter_redimnet2.png)
```

換成

```markdown
![100 位 Taiwan-Tongues 說話人，每一位的聲音都最像同一 client_id 的 Common Voice 說話人（ReDimNet2-B6）](fig_speaker_match_redimnet2.png)

*圖 5-1：每一列是一位 Taiwan-Tongues 說話人。藍點是與同一 client_id 的 Common Voice 說話人的相似度，橘點是其他 199 位 Common Voice 說話人中最像的一位；比對只用 Taiwan-Tongues 沒有收錄的保留錄音。藍點 100 列全部在橘點右邊。差距最小的一列是 Common Voice 本身把同一個人登記成兩個 client_id 的情況，Taiwan-Tongues 原封不動地繼承了這個重複。*

![Taiwan-Tongues 對 Common Voice 的相似度，和 Common Voice 自己內部的相似度一模一樣（ReDimNet2-B6）](fig_speaker_scores_redimnet2.png)

*圖 5-2：兩段錄音的聲紋相似度分布。上兩列是同一人、下兩列是不同人；空心是只用 Common Voice 錄音互比的參考基準，實心是 Taiwan-Tongues 片段對 Common Voice 保留錄音的檢驗。同一 client_id 的檢驗配對中位數 0.74，與 Common Voice 內部同一人的 0.74 重合；不同人落在 0.24 附近，遠低於判定分界 0.434。*

![每位 Taiwan-Tongues 說話人只和一位 Common Voice 說話人高度相似，而那一位就是同一個 client_id（ReDimNet2-B6）](fig_speaker_heatmap_redimnet2.png)

*圖 5-3：100 位 Taiwan-Tongues 說話人（列）對 200 位 Common Voice 候選說話人（欄）的平均聲紋相似度。左半 100 欄是同 client_id 的保留錄音，右半 100 欄是不在 Taiwan-Tongues 內的對照說話人。唯一一條深色線就是「同一個 client_id」的對角線；隨機打亂標籤 200 次，平均只有 0.47% 命中（理論值 0.5%）。*

ECAPA-TDNN 基線的同一組圖：[fig_speaker_match_ecapa.png](fig_speaker_match_ecapa.png)、[fig_speaker_scores_ecapa.png](fig_speaker_scores_ecapa.png)、[fig_speaker_heatmap_ecapa.png](fig_speaker_heatmap_ecapa.png)。
```

若版面只容得下兩張圖，保留圖 5-1 與圖 5-2，圖 5-3 移到完整輸出頁（tier3.html）。
