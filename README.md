# Time-History-Analysis

以圖神經網路 GraphLSTM 預測鋼構架在雙向地震下的非線性動力歷時反應（NRHA），作為 NRHA 的代理模型。訓練好的模型用在 [GraphRL-StoryLevel](https://github.com/JackLi0711/GraphRL-StoryLevel)，在設計最佳化中取代實際的 NRHA。

本文件是「NRHA 資料集 → 代理模型 → 應用」三者對應關係的正本。資料與模型都不在 git 裡，以下寫的是本機路徑。

## 相關 repo

| 專案 | Tony 開發版 | Jack 開發版 | 正式發布版 |
|---|---|---|---|
| GraphLSTM（NRHA 代理模型） | [ton731/time-history-analysis](https://github.com/ton731/time-history-analysis)（private） | [JackLi0711/Time-History-Analysis](https://github.com/JackLi0711/Time-History-Analysis) | [CMMAi/GraphLSTM-nonlinear-dynamic-analysis](https://github.com/CMMAi/GraphLSTM-nonlinear-dynamic-analysis) |
| GraphRL（斷面設計最佳化） | [ton731/structure-section-optimization](https://github.com/ton731/structure-section-optimization)（private） | [JackLi0711/GraphRL-StoryLevel](https://github.com/JackLi0711/GraphRL-StoryLevel) | [CMMAi/GraphRL_Steel](https://github.com/CMMAi/GraphRL_Steel) |

本 repo 是 GraphLSTM 的 Jack 開發版，接續 Tony 的版本開發。

## 三個資料夾的關係

```
D:\TimeHistoryAnalysis_regular\Data\GroundMotions_World_processed_BSE-1、BSE-2   地震庫，各 88 筆
        │  DataGeneration/：產生隨機結構，以 PISA3D 分析
        ▼
D:\TimeHistoryAnalysis_regular\Data\<資料集>\structure_<N>_World_processed\      NRHA 資料集
        │  train.py：用哪些資料集記在 training_args.json，每個結構的分組記在 data_paths.json
        ▼
D:\TimeHistoryAnalysis_regular\Results\<資料集資料夾>\<時間戳>\                  代理模型（checkpoint）
        │  手動複製整個時間戳資料夾
        ▼
D:\GraphRL_StoryLevel_GitHub\NonlinearDynamicAnalysisSimulator\trained_GraphLSTM\<時間戳>\   應用
```

時間戳是 checkpoint 的識別名，在 `Results\` 與 GraphRL 兩邊相同。要追溯 GraphRL 用的模型是哪些資料訓練的：以時間戳在下方「代理模型」表找到資料集，再到「NRHA 資料集」表看內容。

## NRHA 資料集（`Data\`）

名稱省略共同前綴 `Nonlinear_Dynamic_Analysis_WorldGM_`。

| 資料集 | 結構數（編號） | 地震庫 | `graph.y` 維度 | 用它訓練的 checkpoint |
|---|---|---|---|---|
| `TaiwanSection_BSE-1` | 1000（1–1000） | BSE-1 | 18 | `2023_07_11`、`2023_07_16`、`2023_07_20`（兩個） |
| `TaiwanSection_BSE-2` | 1000（1–1000） | BSE-2 | 18 | 同上 |
| `TaiwanMoreSection_MCE_0001_2000` | 2000（1–2000） | BSE-2 | 18 | `2023_12_05` |
| `TaiwanAdjustedMoreSection_MCE_0001-2000` | 2000（1–2000） | BSE-2 | 18 | `2024_01_12`、`2024_01_14` |
| `TaiwanAdjustedMoreSection_MCE_2001-3000` | 1000（2001–3000） | BSE-2 | 18 | `2024_01_14` |
| `TaiwanSection_MoreYFeature_BSE-1_0001-1000` | 1000（1–1000） | BSE-1 | 30 | `2024_08_20`（兩個） |
| `TaiwanSection_MoreYFeature_BSE-2_0001-1000` | 1000（1–1000） | BSE-2 | 30 | `2024_08_20`（兩個） |
| `TaiwanAdjustedMoreSection_MoreYFeature_MCE_0001-2000` | 2000（1–2000） | BSE-2 | 30 | `2024_11_07` |
| `TaiwanAdjustedMoreSection_MoreYFeature_MCE_2001-3000` | 1000（2001–3000） | BSE-2 | 30 | `2024_11_07` |
| `TaiwanAdjustedMoreSection_MoreYFeature_MCE_OpenSees_0001-2000` | 2000（1–2000） | BSE-2 | 30 | `2025_04_23`、`2025_05_09`、`2025_05_19` |
| `TaiwanAdjustedMoreSection_MoreYFeature_MCE_OpenSees_2001-3000` | 1000（2001–3000） | BSE-2 | 30 | `2025_04_23`、`2025_05_09`、`2025_05_19` |

- 每個結構一個資料夾：`structure.ipt`、`modal.ipt`（PISA3D 輸入檔）、`ground_motion_1.txt`、`ground_motion_2.txt`（雙向地震）、`structure_graph_NodeAsNode.pt`（訓練用的圖）。
- **`MCE_OpenSees` 由同名的 `MCE` 衍生**：同編號是同一個結構、同一筆地震，只有圖不同。其他名稱相近的資料集（例如有無 `MoreYFeature`）編號相同也不是同一個結構。
- `..._MCE_OpenSees_0001-3000_norm_dict.json` 是兩段合計 3000 筆的正規化範圍，與 `2025_05_19` 的 `norm_dict.json` 內容相同。

### 地震紀錄來源

地震歷時下載自 [PEER NGA-West2](https://ngawest2.berkeley.edu/)，共 88 組，每組為 FN、FP 兩個水平方向，經前處理並縮放為 BSE-1 與 BSE-2 兩個強度；BSE-2 是 BSE-1 的 4/3 倍。每個結構資料夾內的 `ground_motion_1.txt`、`ground_motion_2.txt` 即取自這些紀錄。

地震紀錄的著作權屬於加州大學董事會（The Regents of the University of California）。使用本資料集發表成果時，請依 PEER 的要求註明 Pacific Earthquake Engineering Research Center（PEER）。

### 命名規則

- **斷面池**
  - `TaiwanSection`：台灣常用斷面，梁柱各 9 種（Tony 使用）
  - `TaiwanMoreSection`：台灣常用斷面，梁柱各 15 種（`sections_tw.py` 斷面表的第 0–8、15–20 項；接手初期使用）
  - `TaiwanAdjustedMoreSection`：台灣常用斷面，梁柱各 15 種（斷面表的第 0–14 項，即 `BEAM_SECTION_DATASET[0:15]`、`COLUMN_SECTION_DATASET[0:15]`；接手後主要使用）
- **地震強度**：`BSE-1`／`DBE` 是設計基準地震，`BSE-2`／`MCE` 是最大考量地震。兩種寫法強度等級相同、地震庫也相同，差別在 NRHA 資料集由誰產生：`BSE-1`、`BSE-2` 為 Tony，`DBE`、`MCE` 為接手後。
- **`MoreYFeature`**：`graph.y` 補上 momentY（6）與 shearZ（6），最後一維由 18 增為 30（acc 2、vel 2、disp 2、My 6、Mz 6、Sy 6、Sz 6）。
- **`OpenSees`**：圖中的模態特徵（`graph.x` 第 9–22 欄）由 PISA3D 的結果換成 OpenSees 算出的結果；歷時反應 `graph.y` 不變，仍是 PISA3D 的分析結果。會多做這一版，是因為 GraphRL 的結構分析後來由 PISA3D 改用 OpenSeesPy，代理模型的輸入要跟著一致；只重現 GraphLSTM 的訓練結果時用不到。
- **`0001-2000`、`2001-3000`**：結構編號範圍。

## 代理模型（`Results\`）

資料夾名稱省略共同前綴 `Nonlinear_Dynamic_Analysis_WorldGM_`。資料量（`data_num`）是**整個資料集的大小**，再依 7:2:1 切成訓練／驗證／測試。

| 資料夾 | checkpoint | 資料集 | 資料量（訓練／驗證／測試） | GraphRL |
|---|---|---|---|---|
| `TaiwanSection_DBE1000+MCE1000` | `2023_07_11__22_49_23` | `TaiwanSection_BSE-1`＋`BSE-2` | 2000 | — |
| 同上 | `2023_07_16__11_06_12` | 同上 | 2000 | — |
| 同上 | `2023_07_20__15_43_32` | 同上 | 2000 | — |
| 同上 | `2023_07_20__22_46_09` | 同上 | 2000 | — |
| `TaiwanMoreSection_MCE` | `2023_12_05__19_09_23` | `TaiwanMoreSection_MCE_0001_2000` ¹ | 2000 | — |
| `TaiwanAdjustedMoreSection_MCE` | `2024_01_12__14_48_26` | `TaiwanAdjustedMoreSection_MCE_0001-2000` ¹ | 2000 | — |
| 同上 | `2024_01_14__00_07_29` | 上列＋`..._2001-3000` ¹ | 3000 | — |
| `TaiwanSection_MoreYFeature_DBE1000+MCE1000` | `2024_08_20__15_54_56` | `TaiwanSection_MoreYFeature_BSE-1`＋`BSE-2` ² | 2000（1400／400／200） | — |
| 同上 | `2024_08_20__16_51_02`（**論文發布版**） | 同上 ² | 2000（1400／400／200） | — |
| `TaiwanAdjustedMoreSection_MoreYFeature_MCE` | `2024_11_07__07_17_12` | `..._MoreYFeature_MCE_0001-2000`＋`2001-3000` | 3000（2100／600／300） | 有複本；PISA 階段使用 |
| `TaiwanAdjustedMoreSection_MoreYFeature_MCE_OpenSees` | `2025_04_23__13_18_19` | `..._MCE_OpenSees_0001-2000`＋`2001-3000` ³ | 2000（1400／400／200） | 有複本；未使用 |
| 同上 | `2025_05_09__22_48_35` | 同上 ³ | 2500（1750／500／250） | — |
| 同上 | `2025_05_19__22_59_28` | 同上 | 3000（2100／600／300） | **目前預設** |

- ¹ 資料集改過名，依下方「舊名對照」推定。
- ² `training_args.json` 的 `comment` 與 `ckpt_dir` 寫 AdjustedMoreSection，但資料實際是 `TaiwanSection` 的 9 種斷面，以資料集名稱為準。
- ³ 從兩段共 3000 個結構中抽取，不是只用前 2000 個（`2025_04_23` 為 1328 + 672，`2025_05_09` 為 1660 + 840）。
- 沒列分組數的 checkpoint 沒有 `data_paths.json`，無法得知每個結構分在哪一組。

每個 checkpoint 的完整設定看資料夾內的檔案：

- `training_args.json`：資料集（`dataset_name`＋`other_datasets`）、模型與訓練超參數
- `data_paths.json`：每個結構屬於訓練、驗證或測試（2024-08 起才有）
- `data_path_and_sample_index.json`：完整的資料切分，即分組加上每個結構的抽樣節點；論文發布版、Jack 版與之後訓練的 checkpoint 都有
- `norm_dict.json`：正規化範圍，推論時必須與模型成對使用
- `Models/model_Best.pt`：驗證 loss 最低的權重

### 論文使用的 checkpoint

論文的公開 repo [CMMAi/GraphLSTM-nonlinear-dynamic-analysis](https://github.com/CMMAi/GraphLSTM-nonlinear-dynamic-analysis) 先後放過兩個 checkpoint：

| | 論文發布版（現行） | Tony 版（初次公開） |
|---|---|---|
| checkpoint | `2024_08_20__16_51_02` | `2023_03_26__10_35_37` |
| 公開 repo 的位置 | `main` 的 `Results/2024_08_20__16_51_02/` | 只在 git 歷史：2024-04 的 `452c2ee` 加入，2024-09 的 `eb58692` 換成現行版 |
| 本機 `Results\` | 有 | 無，需從公開 repo 的歷史取回 |
| 資料集 | `TaiwanSection_MoreYFeature_BSE-1_0001-1000`＋`BSE-2_0001-1000` | `TaiwanSection_BSE-2`＋`BSE-1` |
| 資料量 | 2000（1400／400／200） | 2000（實際載入 1999，`BSE-2` 的 `structure_817` 缺圖檔） |
| `graph.y` 維度 | 30 | 18 |
| 加速度 | 絕對加速度 | 相對加速度 |
| 訓練設定 | batch 12、300 epoch、seed 731、`neglect_beam_My_Sz=True` | batch 17、300 epoch |
| test 準確度（整段／峰值） | 0.924／0.979 | 0.933／0.979 |
| 可用的程式版本 | 本 repo `main`，或公開 repo `main` | 本 repo 的 tag `v1-tony-18dim` |

- 兩版的資料集與預測目標不同，準確度不能直接比較。準確度取自各自 `record.log` 中驗證 loss 最低的 epoch。
- 公開 repo 只附 10 個範例結構（取自 `TaiwanSection_MoreYFeature_BSE-2_0001-1000`），完整資料集只在本機 `Data\`。
- 公開 repo 的地震庫 `GroundMotions_World_processed_DBE`、`_MCE` 就是本機的 `_BSE-1`、`_BSE-2`，內容相同。
- Tony 版的 `norm_dict.json` 只存最大值；用本 repo 的程式（tag `v1-tony-18dim`）推論前，要把每個值 `v` 改成 `[0, v]`。

取回 Tony 版：

```
git clone https://github.com/CMMAi/GraphLSTM-nonlinear-dynamic-analysis.git
cd GraphLSTM-nonlinear-dynamic-analysis
git checkout 640706f -- Results/2023_03_26__10_35_37
```

### 舊名對照

資料集與 `Results\` 的資料夾事後改過名，checkpoint 裡的紀錄保留訓練當時的名稱。紀錄不更動，對照如下：

| 紀錄中的名稱 | 出現在 | 現在的 `Data\` 名稱 | 依據 |
|---|---|---|---|
| `15-TaiwanSection_MCE_1000`、`15-TaiwanSection_MCE_1001-2000` | `2023_12_05` 的 `training_args.json` | `TaiwanMoreSection_MCE_0001_2000` | 推定：斷面種類數（15）與結構總數（2000）相符 |
| `AdjustedMore_TaiwanSection_MCE_0001-2000`、`..._2001-3000` | `2024_01_12`、`2024_01_14` 的 `training_args.json` | `TaiwanAdjustedMoreSection_MCE_0001-2000`、`..._2001-3000` | 推定：名稱與編號範圍相符 |
| `TaiwanAdjustedSection_MoreYFeature_BSE-1_0001-1000`、`BSE-2` | `2024_08_20`（兩個）的 `data_paths.json` | `TaiwanSection_MoreYFeature_BSE-1_0001-1000`、`BSE-2` | 同一 checkpoint 的 `training_args.json` 已是新名 |

### 資料量的影響

2000 筆主要用於 GraphLSTM 的論文（見上方「論文使用的 checkpoint」）；3000 筆主要用於 GraphRL 需要的代理模型，以更多資料換取更好的表現。

三個 3000 筆的 checkpoint 都只用 MCE 資料集，原因有二：

- **涵蓋非線性行為**：GraphRL 的使用情境需要涵蓋非線性，地震強度到 MCE，結構會出現更多非線性反應。
- **增加殘餘位移（displacement residual）的樣本**：地震歷時結束後，結構偶爾會留下殘餘位移，但這類樣本太少，模型一直學不到。全部改用 MCE，是為了增加有殘餘位移的資料。

殘餘位移的樣本數確實隨地震強度增加。斷面池同為 `TaiwanSection` 時，殘餘位移超過 20 mm 的結構，BSE-1 有 5/60，BSE-2 有 24/60。斷面較大的 `TaiwanAdjustedMoreSection_MoreYFeature_MCE_0001-2000` 是 12/60，比例較低，可能與斷面較大有關。（2026-12-30 從 `MoreYFeature` 資料集各抽 60 個結構；殘餘位移取最後 200 個時間步的平均位移，以全結構最大值計。）

論文的 2000 筆則是 BSE-1（設計基準地震）與 BSE-2（最大考量地震）各 1000 筆。

`2025_04_23`、`2025_05_09`、`2025_05_19` 的設定只差資料量，`2025_05_19` 最好，因此成為 GraphRL 的預設：

| checkpoint | 資料量 | Disp（整段／峰值） | My（整段／峰值） | Mz（整段／峰值） |
|---|---|---|---|---|
| `2025_04_23` | 2000 | 0.844／0.973 | 0.879／0.956 | 0.886／0.949 |
| `2025_05_09` | 2500 | 0.891／0.977 | 0.880／0.958 | 0.905／0.955 |
| `2025_05_19` | 3000 | 0.933／0.983 | 0.940／0.969 | 0.940／0.967 |

數值取自各 checkpoint 的 `opensees_graph_inference_acc.txt`（`inference.py` 產生），只計三者都沒拿來訓練或驗證的 52 個結構。樣本少，適合看趨勢，不適合當精確的誤差估計。

## 建立環境

需要 NVIDIA 顯示卡與 conda。

```
conda create -n graphlstm python=3.9.18
conda activate graphlstm
pip install -r requirements.txt
```

確認安裝成功（應印出 `True`，且沒有錯誤）：

```
python -c "import torch, train, inference; print(torch.cuda.is_available())"
```

- **Python 請用 3.9.18**：conda 較新的 3.9（實測 3.9.25）少了 openseespy 需要的 `tcl86t.dll`，在 Windows 上 `inference.py` 會無法執行；`train.py` 不受影響。
- **PyTorch 不要自行升級到 2.6 以上**：`torch.load` 的預設行為改變，可能無法讀取資料集的圖檔。
- 只在 Windows 11、RTX 4080 測試過；Linux 有對應的安裝檔，但未實測。
- `Interpretability/interpretability.py` 需要的 `captum` 沒有列入，因為該程式與目前的 `Utils/normalization.py` 不相容，無法執行。

## 下載資料

資料集與 checkpoint 放在雲端硬碟，不公開連結，請向 repo 擁有者索取權限。

| 版本 | 資料集（`.zip`） | checkpoint（`.zip`） |
|---|---|---|
| 論文發布版 | `Nonlinear_Dynamic_Analysis_WorldGM_TaiwanSection_MoreYFeature_BSE-1_0001-1000`、`..._BSE-2_0001-1000`（共約 35 GB） | `2024_08_20__16_51_02` |
| Jack 版 | `Nonlinear_Dynamic_Analysis_WorldGM_TaiwanAdjustedMoreSection_MoreYFeature_MCE_0001-2000`、`..._MCE_2001-3000` | `2024_11_07__07_17_12` |

解壓縮後放成以下結構，`Data` 與 `Results` 在 repo 的隔壁：

```
<任意資料夾>/
├── Time-History-Analysis/        本 repo
├── Data/
│   └── <資料集>/structure_<N>_World_processed/
└── Results/
    └── <資料夾>/<時間戳>/         checkpoint，內有 training_args.json
```

資料集放在別處時，`train.py` 和 `evaluate.py` 都可以用 `--data_root <路徑>` 指定。程式會先檢查需要的結構是否齊全，缺檔就停止並列出缺了哪些。

## 重現

用詞定義見 [GLOSSARY.md](GLOSSARY.md)。可以重現的是以下兩版，模型設定與超參數相同，差別在資料集與資料量，圖中的模態特徵都來自 PISA3D。

| | 論文發布版 | Jack 版 |
|---|---|---|
| 資料集 | `TaiwanSection_MoreYFeature_BSE-1_0001-1000`＋`BSE-2_0001-1000` | `TaiwanAdjustedMoreSection_MoreYFeature_MCE_0001-2000`＋`2001-3000` |
| 對照 checkpoint | `2024_08_20__16_51_02` | `2024_11_07__07_17_12` |
| 資料量／大小（解壓後） | 2000／約 52 GB | 3000／約 77 GB |
| test 紀錄準確度（整段／峰值） | 0.9239／0.9794 | 0.9513／0.9828 |
| 訓練時間（Tesla V100 32GB） | 約 3.5 天 | 約 5 天 |

### 第一步：驗證 checkpoint

訓練前先做，確認環境與資料都正確，只需要幾分鐘：

```
python evaluate.py ../Results/<資料夾>/2024_08_20__16_51_02
```

最後應印出 `MATCH`，表示 test 準確度與 `record.log` 相同。

- 預設只計抽樣節點。加上 `--all_nodes` 會改計全部節點，這是另一種指標，不能與紀錄準確度比較。
- 沒有 `data_path_and_sample_index.json` 的 checkpoint（例如 OpenSees 版）只能用 `--all_nodes`。

### 第二步：重現訓練

```
python train.py --split_from ../Results/<資料夾>/2024_08_20__16_51_02
```

資料集、分組與抽樣節點全部沿用該 checkpoint。結果存在同一個 `<資料夾>` 底下的新時間戳資料夾，再用 `evaluate.py` 驗證。

- **判定標準**：test 整段與峰值準確度，與對照 checkpoint 相差都在 ±0.01 以內。這是暫定值，尚未經過重複訓練驗證。
- **記憶體**：`train.py` 會一次載入整個資料集，正規化時再複製一份。估計論文發布版至少需要 100 GB RAM，Jack 版 150 GB（未實測）。
- **顯示記憶體**：batch 12 一般約 9 GB；test 集最大的 12 個結構湊成一批時約 20 GB。建議 24 GB 以上。

### 使用新的切分

不給 `--split_from` 時會隨機切分，用於訓練新的資料集：

```
python train.py --dataset_name <主要資料集> --other_datasets <附加資料集 1> <附加資料集 2>
```

新切分的 test 準確度不能與既有 checkpoint 直接比較，也不能拿既有 checkpoint 在新的 test 集上評估，因為其中會有它訓練過的結構。

隨機切分取決於讀取資料夾的順序，只靠相同的 seed 不一定能重現：在本機以 seed 731 抽樣，論文發布版的切分相同，Jack 版的 300 個 test 結構只有 119 個相同。

## 應用（GraphRL）

GraphRL 以 `load_simulator.py` 讀取 checkpoint 的 `training_args.json`、`norm_dict.json`、`Models/model_Best.pt`。哪支程式用哪個 checkpoint、地震的方向對應，見 [GraphRL 的模擬器 README](https://github.com/JackLi0711/GraphRL-StoryLevel/blob/main/NonlinearDynamicAnalysisSimulator/README.md)。

GraphRL 預設的 11 筆地震（`selected_ground_motions_World_processed_one_scaling_MCE`）全部選自 `GroundMotions_World_processed_BSE-2` 再縮放，與 MCE 資料集出自同一個地震庫。

## 核對方式

2026-12-31 核對：

- 地震強度：BSE-1 與 BSE-2 的 176 個檔案逐一比對，全部是同一倍率 4/3。

2026-12-29 核對：

- 資料集對應：比對 `training_args.json`、`data_paths.json` 與 `Data\` 的資料夾名稱；`2024_11_07` 起的 checkpoint，`data_paths.json` 列出的結構全部找得到。
- 地震庫與 `graph.y` 維度：每個資料集抽 8 個結構，讀圖中的 `gm_X_name` 與 `y`。
- `MCE` 與 `MCE_OpenSees`：兩段各抽 60 個結構，`structure.ipt`、`modal.ipt`、`ground_motion_1.txt` 的 md5 全部相同，圖檔全部不同；再各抽 5 個結構比對圖的內容，只有 `graph.x` 第 9–22 欄不同。
- 斷面池：六個資料集（三種斷面池都有）各讀前 60 個結構的 `structure.ipt`，出現的梁斷面為 9 或 15 種，與命名規則一致。
- GraphRL 的三個複本：`model_Best.pt`、`training_args.json`、`norm_dict.json` 的 md5 與 `Results\` 相同。

2026-12-30 核對：

- 論文發布版：公開 repo 的 `model_Best.pt`、`norm_dict.json`、`data_paths.json`、`record.log` 與本機相同；`training_args.json` 只有資料集名稱不同（公開版為舊名）。
- 地震庫：公開 repo 兩個強度各 176 個檔案，與本機內容全部相同（忽略換行字元）。
- 載入 checkpoint 重算部分 test 結構的準確度（整段／峰值）：論文發布版 60 個為 0.914／0.980，Tony 版 68 個為 0.937／0.981，與紀錄接近。沒有重新訓練。
- 資料切分：在本機（Windows）以 seed 731 模擬 `train.py` 的抽樣，與各 checkpoint 的 `data_paths.json` 比對 test 集。
- 載入 `2024_11_07__07_17_12` 重算 60 個 test 結構的準確度為 0.948／0.982，與紀錄接近。
