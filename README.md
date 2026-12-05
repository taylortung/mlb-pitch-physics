# MLB Pitch Physics：以 3D 空氣動力學模型解析 MLB 變化球軌跡

大一普通物理期末專題。以 Python 建立「重力 + 空氣阻力 + 馬格努斯力」的 3D 運動微分方程模型，
並以 2026 年 MLB Statcast 逐球數據進行驗證與干擾分析。

完整規劃請見 [`docs/專題規劃書.md`](docs/專題規劃書.md)。

## 研究內容

- **基準驗證**：模擬進壘點 `(plate_x, plate_z)` 與位移 `(pfx_x, pfx_z)`，與 Statcast 實測比較（MAE / RMSE）
- **實驗 1**：旋轉效率 η 反推與 Sweeper 對決（大谷翔平 vs. 鄧愷威）
- **實驗 2**：環境干擾（高海拔空氣密度、風速）
- **實驗 3**：打者視角共軌效應（山本由伸）

## 目錄結構

```text
mlb-pitch-physics/
├── data/
│   ├── raw/            # 原始 Statcast CSV（英制，不手動修改）
│   └── processed/      # 清洗後、已轉 SI 制的 pitches_si.csv
├── docs/               # 規劃書與報告相關文件
├── src/
│   ├── physics_core.py          # 運動方程、Euler/RK4、本壘板精確落地、極限驗證
│   ├── statcast_io.py           # 抓取資料、英制轉 SI、50 ft 初速還原、清洗
│   ├── analysis_gyro_env.py     # 基準驗證、加速度與夾角差稽核、實驗 1（η 反推 / Sweeper / SSW）、實驗 2（環境與 COL 實測對照）
│   ├── analysis_tunnel.py       # 實驗 3：山本由伸共軌效應
│   └── plotting.py              # 統一繪圖模組（輸出 7 張 300 DPI PNG）
├── notebooks/          # 探索與調圖用（核心邏輯一律放 src/）
├── figures/            # 輸出圖表（300 DPI PNG）
├── main.py             # 一鍵重現所有表格與圖表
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

```powershell
python main.py
```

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
