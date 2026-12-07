# MLB Pitch Physics：以 3D 空氣動力學模型解析 MLB 變化球軌跡

國立中興大學電機資訊學院大一普通物理期末專題。以牛頓第二定律建立包含「重力 + 二次方空氣阻力 + 馬格努斯力」的 3D 物理機制數值模型（搭配 UIUC 3D 軌跡計算器經驗升力係數），並以 2026 年 MLB Statcast（ABS 新制本壘板中央平面）逐球數據進行驗證與環境敏感度分析。

- **書面報告 PDF（21 頁精簡嚴謹版）**：[`docs/report/MLB變化球3D空氣動力學期末專題報告.pdf`](docs/report/MLB變化球3D空氣動力學期末專題報告.pdf)
- **Overleaf 上傳包**：[`docs/report/overleaf_upload.zip`](docs/report/overleaf_upload.zip)
- **專題規劃書（2026 最終定案口徑）**：[`docs/專題規劃書.md`](docs/專題規劃書.md)

## 研究內容（與書面報告 100% 對應）

- **數值驗證（Verification A 與 3D 收斂）**：手寫 Explicit Euler 與 RK4，搭配具 `[0, dt]` 區間保護（bracketed）與殘差驗收（$|y - y_{\text{plate}}| < 10^{-10}\ \text{m}$）之 Newton–Raphson 本壘板中央（$y_{\text{plate}} = 8.5/12\ \text{ft} \approx 0.2159\ \text{m}$）終止求根；於無阻力無旋轉拋體解析解驗證（誤差 `2.532e-15 m`）與完整 3D 四縫線速球步長收斂測試（Euler 斜率 `1.000`、RK4 斜率 `4.009`、$\Delta t = 10^{-3}\ \text{s}$ 誤差 `2.04e-14 m`）中達雙精度浮點誤差量級（僅驗證數值積分器對指定 ODE 的求解表現，不代表真實投球物理模型誤差或 Statcast 量測誤差）
- **基準進壘點驗證（$\eta_{\text{eff}} = 1$）**：以 7,789 顆 2026 非高海拔例行賽投球，於本壘板中央主指標 `(plate_x, plate_z)` 評估 MAE 與 RMSE（附 `game_pk` 場次層級 1,000 次 Cluster Bootstrap 95% CI，最大單側偏離幅度 `0.43–4.62 cm`；$\eta_{\text{eff}} = 1$ 代表模型不額外縮放有效旋轉向量，不代表真實 Gyro 比例為零）
- **有／無空氣阻力對比與 $y = 50\ \text{ft}$ 局部 $C_d$ 代理值**：比較無阻力（$C_d = 0$）與標準阻力（$C_d = 0.346$）之本壘末端動能差（`17.2%–17.6%`）與淨高度差（山本曲球達 `-7.40 cm`）；並於同一位置 $y = 50\ \text{ft}$ 處（零風近似、固定代表性密度 $\rho = 1.17\ \text{kg/m}^3$）反推局部有效代理值 `Cd_est_50ft`（中位數 `0.312`，IQR `0.294–0.330`，與基準常數 `0.346` 存在約 `9.8%` 之系統性差異且基準值高於 IQR 上界；與 `S_total_50ft` 呈跨球種非因果探索性正相關 $r = +0.301$，非風洞直接量測）
- **跨投手 Sweeper 描述性 PFX 位移差簡要對照**：以大谷翔平（$N = 393$）vs. 鄧愷威（$N = 439$）Sweeper 經樣本內一維最佳化（最小化本壘進壘 RMSE，未切分獨立測試集，屬樣本內現象學校準參數）得等效旋轉縮放參數 $\eta_{\text{eff}} = 30.4\%$ 與 $29.8\%$，呈現 Statcast 官方 PFX 與模型反事實 PFX 間 `+22.53 cm` 與 `+20.45 cm` 之描述性垂直位移差；**由於兩者採用不同追蹤與參考軌跡定義，此差值僅作為呈現純馬格努斯模型解釋限制之描述性比較指標，不代表嚴格定義下之模型預測殘差，亦不直接換算為額外升力**（方向與 SSW 候選機制相容）
- **純物理環境敏感度模擬（$\eta_{\text{eff}} = 1$）**：於控制變因下掃描代表性高海拔低密度情境（$\rho = 1.010$ vs. $1.170\ \text{kg/m}^3$，非 Coors Field 實戰單場觀測幅度）與 $10\ \text{m/s}$ 順風（$-y$）、逆風（$+y$）、側風（$+x$）對本壘進壘點之純物理偏移（山本曲球於 $10\ \text{m/s}$ 逆風總偏移達 `43.2 cm`）
- **山本由伸自然共放球共軌幾何示範（$\eta_{\text{eff}} = 1$，無最佳化）**：於相同放球點直接以合成中位數代表球模擬至打者決策參考平面（幾何分析用，$y = 23.8\ \text{ft} = 7.254\ \text{m}$，不代表所有打者實際視覺決策點）與本壘中央，`FF` vs. `FS` 幾何距離由 `3.02 cm` 擴大 `6.00×` 至 `18.13 cm`

## 模型假設與真實量測邊界

1. **物理機制模型（非第一原理 CFD）**：運動方程由牛頓第二定律建立，氣動係數 $C_d = 0.346$ 與 $C_L(S)$ 採用文獻／UIUC 3D 軌跡計算器經驗閉合式，未納入動態 $C_d(S)$、飛行自轉衰減與微觀流場模擬。
2. **二維光學轉軸近似（$\omega_y = 0$）**：公開 Statcast `spin_axis` 僅為 $x$–$z$ 平面二維投影角，缺乏沿球道軸角速度分量 $\omega_y$；模型轉成三維旋轉向量屬近似假設，而非 Hawk-Eye 直接量測之完整 3D 角速度。
3. **50 ft 初速回推僅驗證標量速率**：公開 Statcast 未另提供放球點三維真實速度分量，回推檢核（有號差中位數 `-0.050 mph`、絕對差 `0.054 mph`）係針對總速率 `release_speed`，而非 $(v_x, v_y, v_z)$ 各分量之獨立驗證。
4. **主動捨棄之進階分支（詳見報告第 6.2 節）**：全球種 $\eta_{\text{eff}}$ 物理 Gyro 解讀、2D 等效偏角 $\Delta\phi$ 與全程平均加速度比對、單場 Coors Field（62 球）實戰因果對照、理想共軌最佳化調角與多餘理想驗證分支（驗證 B–D），因存在資料限制或過度推論風險，已自本倉庫與最終報告一併移除。

## 目錄結構

```text
mlb-pitch-physics/
├── data/
│   ├── raw/            # 原始 2026 Statcast CSV（英制，唯讀不手動修改）
│   └── processed/      # 清洗後 SI 數據 pitches_si.csv 及報告核心輸出 CSV（共 6 份）
├── docs/
│   ├── 專題規劃書.md    # 2026 本壘中央最終口徑專題規劃書
│   └── report/         # LaTeX 原始碼 (main.tex)、21 頁正式 PDF 與 Overleaf ZIP
├── src/
│   ├── physics_core.py          # 3D 運動方程、Euler/RK4、區間保護本壘求根、驗證 A 與 3D 速球收斂
│   ├── statcast_io.py           # 資料抓取、英制轉 SI、50 ft 初速回推與清洗
│   ├── analysis_gyro_env.py     # 基準進壘驗證、y=50 ft 局部 Cd_est_50ft、Sweeper 簡要對比與環境模擬
│   ├── analysis_tunnel.py       # 山本由伸自然共放球共軌幾何示範
│   ├── plotting.py              # 統一 300 DPI PNG 繪圖模組（輸出報告 7 張主流程圖）
│   ├── drag_comparison.py       # 有／無空氣阻力對照、互動模擬視窗與動態 GIF 匯出
│   └── sweeper_ssw_sim.py       # 大谷 vs. 鄧愷威 Sweeper 捕手透視視角現象學互動模擬與 GIF 匯出
├── figures/                     # 報告使用之 9 張 300 DPI PNG 圖表與 2 支互動模擬 GIF
├── main.py                      # 一鍵重現報告核心 CSV 與 7 張主流程圖表
├── run_drag_comparison.py       # 獨立執行有／無空氣阻力對照表、圖、GIF 與互動視窗
├── run_sweeper_ssw_sim.py       # 獨立執行 Sweeper 捕手透視對照表、圖、GIF 與互動視窗
├── requirements.txt             # 主要開發依賴清單（未鎖版本範圍）
└── requirements-lock.txt        # 實際執行環境完整鎖定檔（Python 3.14.7 / Windows 11）
```

## 環境建置（Windows PowerShell）

欲精確重現報告與附錄之執行環境，請安裝版本鎖定檔 `requirements-lock.txt`（`requirements.txt` 僅列主要相容依賴，不保證完全相同之套件小版本）：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-lock.txt
```

macOS / Linux（若作業系統不同，請改以 `requirements.txt` 安裝相容版本）：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 使用方式

### 1. 一鍵重現報告核心數據與圖表

```powershell
python main.py
```

將產出清洗資料（若尚未存在）與 4 份報告主表格至 `data/processed/`，並輸出 7 張 300 DPI 圖表至 `figures/`。

### 2. 執行有／無空氣阻力對比與互動模擬器（對應報告圖 5、表 6）

```powershell
# 輸出對比表與靜態圖（略過 GIF 與視窗）
python run_drag_comparison.py --no-gif --no-show

# 秒開 4 位投手 × 20 球種互動模擬視窗（支援調整 Cd、ρ 與開關馬格努斯力）
python run_drag_comparison.py --no-gif
```

### 3. 執行大谷翔平 vs. 鄧愷威 Sweeper 捕手視角模擬器（對應報告圖 8）

```powershell
# 輸出描述性 PFX 位移差摘要 CSV 與 300 DPI 捕手透視靜態圖
python run_sweeper_ssw_sim.py --no-gif --no-show

# 秒開捕手透視即時互動視窗
python run_sweeper_ssw_sim.py --no-gif
```

## 主要輸出檔案一覽（與報告一一對應）

| 類別 | 檔案 | 說明 |
| :--- | :--- | :--- |
| **清洗資料** | `data/processed/pitches_si.csv` | 2026 例行賽四位投手共 7,905 顆 SI 制投球資料（7,789 非 COL / 116 COL） |
| **基準驗證** | `data/processed/table1_baseline_errors.csv` | 基準模型（$\eta_{\text{eff}} = 1$）本壘板中央進壘點誤差（MAE 與 `game_pk` 場次 Cluster Bootstrap RMSE 95% CI；報告表 5） |
| **局部阻力代理** | `data/processed/table3_empirical_cd.csv` | $y = 50\ \text{ft}$ 同點局部有效阻力係數代理值 `Cd_est_50ft`（零風、固定 $\rho = 1.17$；報告圖 6） |
| **阻力對照** | `data/processed/drag_comparison_summary.csv` | 四位投手 8 顆代表球有／無空氣阻力之末速衰減、末端動能差與本壘淨高度差（報告圖 5、表 6） |
| **Sweeper 簡要對照** | `data/processed/exp1_sweeper_comparison.csv`、`data/processed/sweeper_ssw_sim_summary.csv` | 大谷 vs. 鄧愷威 Sweeper 官方 PFX 與模型反事實 PFX 描述性位移差及樣本內現象學參數化摘要（報告圖 7、圖 8） |
| **環境模擬** | `data/processed/exp2_environment_scan.csv` | 基準模型（$\eta_{\text{eff}} = 1$）代表性高海拔低密度與順風（$-y$）、逆風（$+y$）、側風（$+x$）純物理偏移表（報告圖 9、表 7） |
| **報告核心圖表** | `figures/fig1`–`fig4`, `fig6`–`fig8`, `fig_drag_comparison.png`, `fig_sweeper_ssw_comparison.png` | 對應書面報告圖 2 ～ 圖 10 之全部 9 張 300 DPI PNG（圖 1 為 LaTeX TikZ 向量圖） |
| **動態展示 GIF** | `figures/fig_drag_animation.gif`、`figures/fig_sweeper_ssw_animation.gif` | 有／無空氣阻力與捕手視角 Sweeper 現象學模擬器輸出之飛行動畫 |

## 協作規範

1. **單位**：程式內部一律使用 SI 制（`m`、`m/s`、`rad/s`、`kg`）。英制轉換僅集中於 `src/statcast_io.py`。
2. **座標系**：與 Statcast 一致的捕手視角右手座標系。原點位於**本壘板捕手側尖端之地面投影**，$+x$ 指向一壘側，$+y$ 指向投手丘，$+z$ 向上；2026 本壘板中央終止面 $y_{\text{plate}} = 8.5/12\ \text{ft} \approx 0.2159\ \text{m}$ 由原點沿 $+y$ 軸量起。
3. **原始資料唯讀**：`data/raw/` 下的 CSV 保留原始下載檔不手動編輯，所有清洗規則皆寫於程式中。
4. **不要提交**：`.venv/`、`__pycache__/`、暫存檔與任何金鑰。

## 數據來源

- [Baseball Savant – Statcast Search](https://baseballsavant.mlb.com/statcast_search)（MLB Advanced Media）
- 數據版權屬 MLB Advanced Media，僅供本課程教學與研究使用。

## 參考文獻

- A. M. Nathan, "The effect of spin on the flight of a baseball," *American Journal of Physics* **76**(2), 119–124 (2008).
- A. W. Smith & B. L. Smith, "Using baseball seams to alter a pitch direction: The seam shifted wake," *Proc. IMechE Part P: J. Sports Eng. Technol.* **235**(1), 21–28 (2021; online first Oct. 2020).
- B. Smith, A. M. Nathan, & H. Pavlidis, "Not Just About Magnus Anymore," *Baseball Prospectus* (2020-11-05).
- L. W. Alaways & M. Hubbard, "Experimental determination of baseball spin and lift," *Journal of Sports Sciences* **19**(5), 349–358 (2001).
- A. M. Nathan, "Trajectory Calculator – New 3D Version," Physics of Baseball, University of Illinois at Urbana-Champaign (updated June 2026).
- A. M. Nathan, "Baseball at High Altitude," Physics of Baseball, University of Illinois at Urbana-Champaign.
- J. Long, J. Judge, & H. Pavlidis, "Moving Beyond Pitch Tunneling," *Baseball Prospectus* (2017); R. K. Adair, *The Physics of Baseball* (3rd ed., 2002).
- MLB Advanced Media, *Statcast Search CSV Documentation*, Baseball Savant (`https://baseballsavant.mlb.com/csv-docs`).
