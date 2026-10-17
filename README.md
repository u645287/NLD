# NLD 淨尖離峰落差預測：模型滾動更新與 Benchmark

本文件說明「每年例行滾動更新模型權重」與「新舊模型比較 (benchmark)」的方法、操作步驟與注意事項。

> 範圍：只涵蓋 `rolling_update_wf.py`、`benchmark.py`、`nld_common.py`。
> `NLD_main.py`、`NLD_data.py`、`NLD_model.py`、`Database.py` 為原始開發者的程式，不在本文件範圍，
> 這裡只說明滾動更新與它們的介面（`pred()` 讀取 `model/h_k.h5`）。

---

## 1. 檔案結構

```
NLD/
├── rolling_update_wf.py   # 滾動更新：walk-forward 決定訓練步數 N → 產出挑戰者模型
├── benchmark.py           # 比較上線模型 vs 挑戰者模型在「沒訓練過的月份」的表現
├── nld_common.py          # 上面兩支共用：讀資料、建立模型輸入、指標
├── data/NLD_TRAIN.xlsx    # 資料（與資料庫 ordc_edreg_input 欄位相同）
├── model/                 # 上線中的模型（pred() 讀這裡）；滾動腳本只讀不寫
├── model_challenger/      # 滾動更新產出的挑戰者模型 + manifest.json
├── legacy/                # 歷代上線模型備份，例：model.bk.to_202511/
└── logs/                  # 每次執行的紀錄（檔名含時間，不會互相覆蓋）
```

---

## 2. 環境

```bash
cd ~/NLD
uv venv --python 3.12
uv pip install "tensorflow>=2.16" "keras>=3.12" pandas numpy openpyxl h5py sqlalchemy psycopg2-binary
```

- 模型 `.h5` 是用 Keras 3.12 存的，Keras 版本不要低於 3.12
- TensorFlow 目前不支援 Python 3.14，請用 3.11 ~ 3.13
- 預設用 CPU（`--device cpu`），這個模型很小，GPU 不會比較快

---

## 3. 模型檔與輸入

模型檔名 `h_k.h5`：

| 符號 | 意義 |
|---|---|
| `h` | horizon（提前期），1 或 2 |
| `k` | 第幾顆模型，1 ~ 30；正式預測值 = 30 顆的平均 |

**業務只使用 horizon 1（下月預測）**，所以所有評估與決策只看 horizon 1。
horizon 2 的模型會用同一套參數一起更新（因為 `pred()` 會讀取 `2_k.h5`，少了會出錯），但不參與任何決策。

horizon `h` 的模型預測目標月 `T` 時的輸入（與 `NLD_data.get_input` 完全一致）：

| 輸入 | 期間 | 正規化 |
|---|---|---|
| 淨尖離峰落差 `nl_diff_avg` | T−h−12 ~ T−h−1（12 個月，必須都是實際值） | ÷ 10000 |
| 光電容量 `cap_pv` | 同上 + 目標月 T | ÷ 20000 |
| 風電容量 `cap_wind` | 同上 + 目標月 T | ÷ 7000 |
| 北 / 中 / 南溫度 | 同上 + 目標月 T | (x − 15) ÷ 25 |
| 負載 `load_avg` | 同上 + 目標月 T | (x − 20000) ÷ 20000 |
| 年 | 目標月 T | ÷ 2030 |
| 月 | 目標月 T | 月 − 1（embedding） |

例：最後實際月是 2026/09 → horizon 1 預測 **2026/11**，用 2025/10 ~ 2026/09 的資料。
也就是說「下月預測」實際上是「最後實際月之後第 2 個月」。

---

## 4. 滾動更新方法（`rolling_update_wf.py`）

### 4.1 基本想法

- 以上線中的模型（`model/`）為起點做微調（fine-tune），**不是從頭重訓**
- 訓練資料 = 舊資料 + 新資料
  - **舊資料 (replay)**：舊模型已經學過的一段期間，sample weight = 1，避免模型只看少量新資料而忘記季節性
  - **新資料**：舊模型沒看過的月份，sample weight = 2
- 學習率固定（1e-4），**不做 early stopping**；唯一要決定的參數是「訓練步數 N」
- N 用 walk-forward 決定（見 4.3）；30 顆模型、兩個 horizon 共用同一個 N

### 4.2 step 與 epoch

- **1 step** = 拿 8 筆資料（batch size）更新一次權重
- **1 epoch** = 整份訓練資料看過一遍；約 33 筆資料時，1 epoch ≈ 4 steps
- 用 steps 而不用 epoch：資料筆數每年、每個 walk-forward 起點都不同，
  固定步數才能讓「訓練量」在 walk-forward、正式訓練、明年之間意義一致

| steps | 10 | 20 | 40 | 80 | 150 | 300 |
|---|---|---|---|---|---|---|
| ≈ epoch（33 筆時） | 2.4 | 4.8 | 9.7 | 19 | 36 | 73 |

### 4.3 walk-forward：決定 N

模擬「每個月都滾動一次，預測下一個沒看過的月份」，只用新資料期間內的月份，**不另外切 validation set**：

```
新資料 2025-12 ~ 2026-07（horizon 1）
  最後實際月 2025-12 → 舊資料 + 2025-12        訓練 → 預測 2026-02
  最後實際月 2026-01 → 舊資料 + 2025-12 ~ 01   訓練 → 預測 2026-03
  ...
  最後實際月 2026-05 → 舊資料 + 2025-12 ~ 05   訓練 → 預測 2026-07
```

- 每個起點都從舊權重開始訓練，在第 0、10、20、40、80、150、300 步各記錄一次預測
- **第 0 步 = 不更新（舊模型）**，一定在候選裡
- 每個 N 的分數 = 30 顆平均後的預測，對所有評估月份的 MAPE
- **選 N 的規則**：取 MAPE 最低者；若有幾個 N 與最低值差距在 `--tie-tol`（0.05 個百分點）以內，取步數最少的（改動越少越保守）
- **若選出 N = 0**：代表「不更新」最好，腳本停止、不產出挑戰者模型

walk-forward 的分數表（`logs/wf_scores_*.csv`）本身就是「新舊模型對實際值」的比較：
steps = 0 那一列是舊模型，選中的 N 那一列是更新後的模型，兩者都是在「訓練時沒看過該月」的條件下比較。

### 4.4 正式訓練

每顆模型從舊權重開始，用「舊資料 + 全部新資料」訓練 N 步，存到 `model_challenger/`，並寫入 `manifest.json`：

| 欄位 | 內容 |
|---|---|
| `train_end` | 訓練資料最後一個目標月（benchmark 用來檢查測試期是否重疊） |
| `steps` / `steps_chosen_by` | N 是多少、由 walk-forward 選出或手動指定 |
| `replay` / `new` | 舊資料、新資料期間 |
| `lr`、`batch_size`、`recent_weight`、`tie_tol`、`seed` | 參數 |
| `data_md5` | 訓練資料檔的雜湊值（確認用的是哪一版資料） |
| `wf_scores` | walk-forward 分數表 |

### 4.5 安全設計

- `model/` 只讀不寫；`--out-dir` 與 `--base-dir` 相同時直接中止
- 先寫到 `model_challenger.partial/`，**60 顆全部完成才換成 `model_challenger/`**；中途失敗不會留下新舊混雜的模型
- `model_challenger/` 已存在時必須加 `--overwrite` 才會覆蓋（覆蓋會刪掉舊的挑戰者模型與其 manifest；`logs/` 不受影響）
- `--update-end` 的月份必須已有實際值，否則中止
- 所有模型共用一個訓練器（換權重 + 重設 Adam 狀態），啟動時逐顆確認「換權重後的預測」與原始檔案一致

---

## 5. Benchmark（`benchmark.py`）

比較「上線模型 `model/`」與「挑戰者 `model_challenger/`」在**挑戰者沒訓練過的月份**的預測誤差。

- 測試期預設：`manifest.json` 的 `train_end` 下一個月 ~ 資料最後一個月
- 手動指定的測試期若與訓練期重疊，直接中止
- 每個測試月，兩組模型各取 30 顆平均，與實際值比較 MAPE、MAE、RMSE
- 沒有實際值的月份只列出預測、不計分；實際值出來後重跑即可
- **判斷只看 horizon 1**：挑戰者 MAPE ≤ 上線模型 MAPE + `--margin`（0.2 個百分點）→「不劣於，可採用」；否則「較差，不採用」
- horizon 2 與「全部」的數字標示為「僅供參考」

輸出 `logs/benchmark_*.xlsx`：

| 工作表 | 內容 |
|---|---|
| 摘要 | 兩組模型的 MAPE / MAE / RMSE（全部、各 horizon） |
| 逐月 | 每個測試月的實際值、兩組平均預測、30 顆標準差、誤差 |
| 單顆 | 每顆模型各自的 MAPE（參考用，判斷以 30 顆平均為準） |

---

## 6. 判斷規則（看結果之前就固定，不要看完再改）

| 規則 | 值 | 位置 |
|---|---|---|
| 評估基準 | 只看 horizon 1（業務只用下月預測） | 兩支腳本 |
| 候選步數 | 0, 10, 20, 40, 80, 150, 300 | `--candidates` |
| 選 N 的平手範圍 | 0.05 個百分點，平手取步數少的 | `--tie-tol` |
| 採用門檻 | 挑戰者 h1 MAPE ≤ 上線模型 h1 MAPE + 0.2 個百分點 | `benchmark.py --margin` |
| 學習率 / batch / 新資料權重 | 1e-4 / 8 / 2 | `--lr` / `--batch-size` / `--recent-weight` |

若要調整，請在**下一輪執行前**修改並記錄原因，不要在看到結果後為了讓結果好看而修改。

---

## 7. 例行更新 SOP

以下以「舊模型訓練到 2025/11、最後實際月 2026/09」為例；每年把月份往後推。

### Step 0：準備

1. 更新 `data/NLD_TRAIN.xlsx`（從資料庫 `ordc_edreg_input` 匯出），確認最後實際月
2. 確認 `model/` 是目前上線中的模型，且 `legacy/` 已有一份相同的備份
3. 確認舊模型訓練到哪個月 → 決定 `--update-start`（舊模型沒看過的第一個月）

### Step 1：驗證方法（保留最近幾個月當測試）

先只用前段的新資料跑完整套流程，保留最近幾個月（建議 ≥ 4 個月）完全不參與，用來驗證「這套方法」是否可行：

```bash
# 例：訓練用到 2026-04，2026-05 以後當測試
uv run rolling_update_wf.py --update-end 2026-04 --overwrite
uv run benchmark.py
```

- walk-forward 會在 2026-04 以前的月份上重新選 N（**不能沿用看過測試月份的 N**）
- benchmark 自動從 2026-05 開始比較；有實際值的月份計分
- 驗證的是「方法」，不是某個特定的 N

### Step 2：判斷

| 結果 | 處理 |
|---|---|
| Step 1 的 walk-forward 選出 N = 0 | 方法判斷不需要更新 → 今年維持舊模型 |
| benchmark h1「不劣於」 | 方法可行 → 進行 Step 3 |
| benchmark h1「較差」 | 今年維持舊模型 |

### Step 3：正式滾動到最新

照同一套方法，用到最後實際月的全部資料重做一次（**重新選 N**，不是沿用 Step 1 的 N）：

```bash
uv run rolling_update_wf.py --update-end 2026-09 --overwrite
```

- walk-forward 用 2026-02 ~ 09 選 N，再用到 2026-09 的全部資料訓練
- 這次的 `logs/wf_scores_*.csv` 就是給長官的「新舊模型對實際值比較」
- 若選出 N = 0，今年維持舊模型

### Step 4：上線

```bash
# 備份目前上線模型（資料夾名稱寫「訓練到哪個月」）
cp -R model legacy/model.bk.to_202511
# 換上新模型（manifest.json 一起放進去，記錄這組模型的來歷）
rm -rf model && mv model_challenger model
```

上線後 `model/manifest.json` 的 `train_end` 就是下一輪的 `--update-start` 前一個月。

### Step 5：上線後追蹤

每月實際值公布後，比較「新上線模型」與「舊模型」在上線後月份的表現：

```bash
uv run benchmark.py --base-dir legacy/model.bk.to_202511 --challenger-dir model
```

測試期自動從新模型 `train_end` 的下一個月開始。累積到下一輪更新時，就有約一年份、完全事後的比較。

### 回退

表現變差時，把備份放回即可：

```bash
rm -rf model && cp -R legacy/model.bk.to_202511 model
```

---

## 8. 參數一覽

### `rolling_update_wf.py`

| 參數 | 預設 | 說明 |
|---|---|---|
| `--replay-start` | 2023-11 | 舊資料起始目標月；空字串 = 不用舊資料 |
| `--update-start` | 2025-12 | 新資料起始目標月（舊模型沒看過的第一個月） |
| `--update-end` | 2026-07 | 新資料結束目標月；必須已有實際值 |
| `--recent-weight` | 2.0 | 新資料 sample weight（舊資料 = 1） |
| `--lr` | 1e-4 | 學習率（Adam） |
| `--batch-size` | 8 | |
| `--candidates` | 0,10,20,40,80,150,300 | 候選步數；0 會自動加入 |
| `--tie-tol` | 0.05 | MAPE 差距在此範圍內視為相同，取步數少的 |
| `--min-new` | 1 | walk-forward 起點至少要有幾個月新資料 |
| `--steps` | — | 直接指定 N，跳過 walk-forward（不建議用於正式流程） |
| `--wf-only` | — | 只跑 walk-forward，不做正式訓練 |
| `--base-dir` | model | 起始權重（只讀） |
| `--out-dir` | model_challenger | 輸出資料夾 |
| `--overwrite` | — | 允許覆蓋已存在的 out-dir |
| `--source` / `--xlsx` | xlsx / data/NLD_TRAIN.xlsx | 資料來源；`--source db` 改讀資料庫 |
| `--seed` | 42 | |
| `--device` | cpu | cpu / gpu |

### `benchmark.py`

| 參數 | 預設 | 說明 |
|---|---|---|
| `--base-dir` | model | 上線模型 |
| `--challenger-dir` | model_challenger | 挑戰者模型（讀它的 manifest.json） |
| `--test-start` | train_end 下一個月 | 不可早於或等於 train_end |
| `--test-end` | 資料最後一個月 | |
| `--margin` | 0.2 | 採用門檻（百分點） |
| `--source` / `--xlsx` | xlsx / data/NLD_TRAIN.xlsx | |

---

## 9. 輸出檔

| 檔案 | 內容 |
|---|---|
| `logs/wf_scores_時間.csv` | 每個候選 N 的 MAPE / MAE / RMSE 與「與不更新差」 |
| `logs/wf_detail_時間.csv` | 每個評估月份 × 每個 N 的實際值、30 顆平均預測、標準差 |
| `logs/rolling_log_時間.csv` | 正式訓練每顆模型的步數、訓練筆數、seed |
| `logs/benchmark_時間.xlsx` | 見第 5 節 |
| `model_challenger/manifest.json` | 見 4.4 |

`.gitignore` 已排除 csv / xlsx，`logs/` 不會進 git。

---

## 10. 注意事項

- **執行時間**：horizon 1 的 walk-forward 約 6 ~ 8 個起點 × 30 顆，整體約 5 ~ 10 分鐘（CPU）
- **月份少，結論要保守**：每年只多約 12 個月資料，walk-forward 與 benchmark 都只有幾個月可比較；
  h1 MAPE 差距在零點零幾個百分點時，應說「更新後誤差相當」，不要說「明顯改善」
- **單月異常**：例如 2026/08 天氣異常，新舊模型都高估約 500 MW；這類誤差來自模型輸入沒有的因素，再多訓練也修不掉
- **資料來源**：腳本預設讀 `data/NLD_TRAIN.xlsx`，正式預測 `pred()` 讀資料庫；執行前確認兩者一致（特別是已公布實際值是否有修正）
- **容量正規化上限**：`cap_pv` ÷ 20000、`cap_wind` ÷ 7000；容量超過這兩個值後會超出模型訓練過的範圍，屆時需由模型開發端處理
- **舊模型來歷**：`legacy/model.bk.to_202511` 於 2025-12-02 更新，推定訓練資料到 2025/11（先留 6 個月驗證、確認後以全部資料重訓）；此推定沒有留下原始紀錄
- **30 顆模型的標準差**：只反映隨機初始值的差異，不是預測誤差的區間，通常會低估實際誤差

---

## 11. 執行紀錄

每次正式更新後補一列：

| 執行日 | 舊模型 | 新資料期間 | N | walk-forward h1 MAPE（不更新 → 更新） | benchmark h1 | 決定 |
|---|---|---|---|---|---|---|
| | | | | | | |
