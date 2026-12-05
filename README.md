# MLB Pitch Physics：以 3D 空氣動力學模型解析 MLB 變化球軌跡

大一普通物理期末專題。以 Python 建立「重力 + 空氣阻力 + 馬格努斯力」的 3D 運動微分方程模型，
並以 2026 年 MLB Statcast 逐球數據進行驗證與干擾分析。

完整規劃請見 [`docs/專題規劃書.md`](docs/專題規劃書.md)。

## 研究內容

- **數值驗證**：手寫 Explicit Euler 與 RK4，以純拋體與純二次方阻力解析解驗證 1 階／4 階收斂與牛頓法精確本壘板落地
- **空氣阻力對照與互動模擬**：比較無阻力（$C_d = 0$）與真實空氣阻力（$C_d = 0.346$）的末速衰減、動能損耗與額外下墜，並提供 4 位投手 × 20 種球路的即時互動視窗（支援即時調整 $C_d$、$\rho$ 與馬格努斯力開關）與動態 GIF 匯出
- **基準驗證與 SSW 稽核**：模擬進壘點 `(plate_x, plate_z)`、位移 `(pfx_x, pfx_z)`、三軸平均加速度與光學轉軸夾角差 $\Delta\phi$，與 2026 Statcast 實測比對
- **實驗 1**：等效旋轉效率 $\eta_{\text{eff}}$ 反推、SSW 垂直／平行殘差拆解，與 Sweeper 對決（大谷翔平 vs. 鄧愷威）
- **實驗 2**：環境干擾（高海拔空氣密度、順／逆／側風速掃描）與 Coors Field 真實投球數據對照（Misiorowski `COL` 實測）
- **實驗 3**：打者視角共軌效應（山本由伸 `FF` vs. `CU` / `FS` 決策點分離分析）

## 目錄結構

```text
mlb-pitch-physics/
├── data/
│   ├── raw/            # 原始 Statcast CSV（英制，不手動修改）
│   └── processed/      # 清洗後 SI 數據 pitches_si.csv 及所有分析結果 CSV（共 10 份）
├── docs/               # 完整專題規劃書（docs/專題規劃書.md）與報告相關文件
├── src/
│   ├── physics_core.py          # 運動方程、Euler/RK4、本壘板精確落地、極限驗證
│   ├── statcast_io.py           # 抓取資料、英制轉 SI、50 ft 初速還原、清洗
│   ├── analysis_gyro_env.py     # 基準驗證、加速度與夾角差稽核、實驗 1（η 反推 / Sweeper / SSW）、實驗 2（環境與 COL 實測對照）
│   ├── analysis_tunnel.py       # 實驗 3：山本由伸共軌效應
│   ├── plotting.py              # 統一繪圖模組（輸出 7 張主實驗 300 DPI PNG）
│   └── drag_comparison.py       # 獨立有／無空氣阻力對照、20 球種互動模擬視窗與動態 GIF 匯出
├── notebooks/          # 探索與調圖用（核心邏輯一律放 src/）
├── figures/            # 主實驗 7 張圖 + 阻力對比圖（fig_drag_comparison.png）與動態 GIF（fig_drag_animation.gif）
├── main.py             # 一鍵重現所有主實驗表格與 7 張圖表
├── run_drag_comparison.py       # 獨立執行有／無空氣阻力對照表、圖、GIF 與互動模擬視窗
└── requirements.txt
```

## 環境建置（Windows PowerShell）

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS / Linux：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 使用方式

### 1. 一鍵執行完整主實驗管線

```powershell
python main.py
```

將自動產出清洗數據與 8 份主實驗分析表至 `data/processed/`，並輸出 7 張 300 DPI 圖表（`fig1`–`fig7`）至 `figures/`。

### 2. 執行有／無空氣阻力對比與即時互動模擬器

```powershell
# 輸出對比表、靜態圖與 GIF，並開啟互動模擬視窗
python run_drag_comparison.py

# 略過 GIF 匯出，秒開 4 位投手 × 20 球種互動視窗（支援即時調整 Cd、ρ 與開關馬格努斯力）
python run_drag_comparison.py --no-gif

# 指定預設顯示球種，或預設開啟馬格努斯旋轉效應
python run_drag_comparison.py --no-gif --pitch "大谷 ST" --with-magnus

# 不依賴 CSV 的內建示範球模式 / 僅產出檔案不跳視窗
python run_drag_comparison.py --demo
python run_drag_comparison.py --no-show
```

## 主要輸出檔案一覽

| 類別 | 檔案 | 說明 |
| :--- | :--- | :--- |
| **清洗資料** | `data/processed/pitches_si.csv` | 2026 例行賽四位投手共 7,905 顆 SI 制投球資料 |
| **基準與稽核** | `table1_baseline_errors.csv`、`table1b_accel_validation.csv`、`table2_accel_ssw_audit.csv` | 進壘／位移誤差、加速度驗證與轉軸夾角差 $\Delta\phi$ 稽核 |
| **實驗 1–2 數據** | `exp1_spin_efficiency.csv`、`exp1_ssw_residuals.csv`、`exp1_sweeper_comparison.csv`、`exp2_environment_scan.csv`、`exp2_coors_real_vs_sim.csv` | $\eta_{\text{eff}}$ 反推、SSW 殘差拆解、大谷 vs. 鄧愷威 Sweeper、環境掃描與 Coors 實測對照 |
| **阻力對照數據** | `data/processed/drag_comparison_summary.csv` | 四位投手 8 大主力球種之末速衰減、動能損耗與額外下墜量化表 |
| **主實驗圖表** | `figures/fig1_*.png` ～ `figures/fig7_*.png` | 數值驗證、Statcast 總覽、山本 3D 軌跡、Sweeper 拆解、$\eta_{\text{eff}}$、環境干擾、共軌效應 |
| **阻力對照圖／動畫** | `figures/fig_drag_comparison.png`、`figures/fig_drag_animation.gif` | 四投手有／無阻力側面軌跡與損耗對比圖、同步飛行動態 GIF |

## 協作規範

1. **單位**：程式內部一律使用 SI 制（m、m/s、rad/s、kg）。英制只出現在 `statcast_io.py` 的轉換處。
2. **座標系**：與 Statcast 一致的捕手視角。原點在本壘板尖端地面，+x 指向一壘側，+y 指向投手丘，+z 向上。
3. **原始資料不修改**：`data/raw/` 下的 CSV 抓下來後不手動編輯，所有清洗都寫在程式裡。
4. **核心邏輯放 `src/`**：notebook 只用來探索和調圖，不放會被其他檔案引用的函數。
5. **分支**：功能開發開新分支（例如 `feature/rk4`），完成後發 Pull Request 給對方看過再合併到 `main`。
6. **不要提交**：`.venv/`、`__pycache__/`、notebook 的暫存檔、任何密碼或金鑰。

## 數據來源

- [Baseball Savant – Statcast Search](https://baseballsavant.mlb.com/statcast_search)（MLB Advanced Media）
- 數據版權屬 MLB Advanced Media，僅供本課程教學與研究使用。

## 參考文獻

- A. M. Nathan, "The effect of spin on the flight of a baseball," *American Journal of Physics* **76**, 119–124 (2008).
- A. W. Smith & B. L. Smith, "Using baseball seams to alter a pitch direction: The seam shifted wake," *Proc. IMechE Part P: J. Sports Eng. Technol.* **235**, 21–28 (2020).
- L. W. Alaways & M. Hubbard, "Experimental determination of baseball spin and lift," *J. Sports Sciences* **19**, 349–358 (2001).
- A. M. Nathan, "Baseball at High Altitude," University of Illinois Physics of Baseball.
- J. Long, J. Judge, & H. Pavlidis, "Moving Beyond Pitch Tunneling," Baseball Prospectus (2017); R. K. Adair, *The Physics of Baseball* (3rd ed., 2002).
- Baseball Savant Statcast 欄位說明文件。
