"""一鍵重現全部定量表格與圖表。

各步驟會隨開發進度逐一啟用。
"""

from src import analysis_gyro_env, analysis_tunnel, physics_core, statcast_io


def main():
    print("MLB Pitch Physics：骨架已建立，各模組尚待實作。")
    print(f"本壘板前緣 y = {physics_core.Y_PLATE:.4f} m")
    print(f"原始資料路徑：{statcast_io.RAW_DIR}")
    # TODO 1：數值方法驗證（physics_core）
    # TODO 2：建立 pitches_si.csv（statcast_io.build_processed）
    # TODO 3：基準驗證與實驗 1、2（analysis_gyro_env）
    # TODO 4：實驗 3（analysis_tunnel）


if __name__ == "__main__":
    main()
