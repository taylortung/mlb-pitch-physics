"""獨立執行腳本：動態模擬四位投手在有阻力與無阻力下的飛行軌跡與能量損耗差異。

不修改既有的 main.py；可直接透過 CLI 執行：
    python run_drag_comparison.py                 # 輸出 4 位投手對比表、圖與動態 GIF，並跳出互動視窗
    python run_drag_comparison.py --no-gif        # 略過 GIF 匯出，秒開四位投手 × 全球種互動視窗
    python run_drag_comparison.py --pitch "鄧愷威 ST"
    python run_drag_comparison.py --with-magnus   # 預設同時開啟馬格努斯旋轉效應
    python run_drag_comparison.py --demo          # 不依賴 CSV 的 4 投手內建示範球模式
    python run_drag_comparison.py --no-show       # 僅輸出 CSV、PNG 與 GIF（不跳視窗）
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.drag_comparison import (
    build_all_pitcher_specs,
    build_summary_row,
    compare_pitches_drag_effect,
    launch_interactive_drag_simulator,
    plot_drag_comparison,
    save_drag_animation_gif,
    simulate_drag_vs_nodrag,
)
from src.physics_core import spin_axis_to_vector
from src.statcast_io import PROCESSED_DIR

ROOT = Path(__file__).resolve().parent


def _build_demo_pitcher_specs() -> dict[str, dict[str, dict]]:
    """建立不依賴 CSV 的四位投手示範球初值（涵蓋四縫線、曲球、Sweeper、滑球）。"""
    demo_entries = [
        ("山本由伸", "yamamoto", "FF", np.array([-0.55, 16.5, 1.75, 1.0, -42.9, -1.2]), 217.0, 236.0),
        ("山本由伸", "yamamoto", "CU", np.array([-0.55, 16.5, 1.75, 0.3, -34.4, 0.8]), 35.0, 290.0),
        ("大谷翔平", "ohtani", "ST", np.array([-0.64, 16.4, 1.70, 0.2, -38.1, -0.5]), 66.0, 285.0),
        ("鄧愷威", "teng", "ST", np.array([-0.60, 16.5, 1.72, 0.1, -37.6, -0.6]), 58.0, 286.0),
        ("J. Misiorowski", "misiorowski", "FF", np.array([-0.50, 16.6, 1.80, 0.8, -44.9, -1.3]), 222.0, 250.0),
    ]
    pitcher_specs: dict[str, dict[str, dict]] = {}
    for zh_name, key, pt, s0, axis_deg, spin_rad in demo_entries:
        pitcher_specs.setdefault(zh_name, {})[pt] = {
            "init_state": s0,
            "omega_vec": spin_axis_to_vector(axis_deg, spin_rad, efficiency=1.0),
            "pitch_type": pt,
            "pitcher": key,
            "full_label": f"{zh_name} {pt}",
        }
    return pitcher_specs


def _run_demo(use_magnus: bool) -> tuple[pd.DataFrame, dict[str, dict], dict[str, dict[str, dict]]]:
    """執行四位投手內建示範球模擬。"""
    pitcher_specs = _build_demo_pitcher_specs()
    rows: list[dict] = []
    results: dict[str, dict] = {}
    for zh_name, pt_map in pitcher_specs.items():
        for pt, spec in pt_map.items():
            lbl = spec["full_label"]
            sim = simulate_drag_vs_nodrag(spec["init_state"], omega_vec=spec["omega_vec"], use_magnus=use_magnus)
            sim["pitch_type"] = pt
            sim["pitcher"] = spec["pitcher"]
            results[lbl] = sim
            rows.append(build_summary_row(lbl, spec["pitcher"], pt, sim))
    return pd.DataFrame(rows), results, pitcher_specs


def main():
    parser = argparse.ArgumentParser(description="動態模擬四位 MLB 投手在有阻力與無阻力下的 3D 飛行軌跡差異")
    parser.add_argument("--demo", action="store_true", help="使用四位投手內建示範球（不讀取 pitches_si.csv）")
    parser.add_argument("--with-magnus", action="store_true", help="同時開啟馬格努斯力（預設僅比較純拋體 vs. 阻力）")
    parser.add_argument("--pitch", type=str, default=None, help="指定動畫預設顯示球種（例如 '鄧愷威 ST' 或 '山本 CU'）")
    parser.add_argument("--no-gif", action="store_true", help="略過 GIF 匯出，直接開啟互動視窗")
    parser.add_argument("--no-show", action="store_true", help="不跳出視窗，僅輸出 CSV、PNG 與 GIF")
    args = parser.parse_args()

    si_path = PROCESSED_DIR / "pitches_si.csv"
    if args.demo or not si_path.exists():
        if not args.demo:
            print("找不到 pitches_si.csv，自動切換為四投手內建示範球模式 (--demo)...")
        summary_df, results, pitcher_specs = _run_demo(use_magnus=args.with_magnus)
    else:
        df = pd.read_csv(si_path)
        summary_df, results = compare_pitches_drag_effect(df, use_magnus=args.with_magnus)
        pitcher_specs = build_all_pitcher_specs(df)

    out_csv = PROCESSED_DIR / "drag_comparison_summary.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_csv, index=False, lineterminator="\n")
    out_fig = plot_drag_comparison(summary_df, results)

    mode_str = "含馬格努斯力" if args.with_magnus else "純重力 vs. 重力+空氣阻力"
    print(f"\n=== 四位投手空氣阻力效應對比結果（{mode_str}）===")
    print(summary_df.to_string(index=False))
    print(f"\n已輸出摘要表：  {out_csv.relative_to(ROOT)}")
    print(f"已輸出靜態圖：  {out_fig.relative_to(ROOT)}")

    gif_label = args.pitch if args.pitch in results else list(results.keys())[0]
    if not args.no_gif:
        out_gif = save_drag_animation_gif(results[gif_label], gif_label)
        print(f"已輸出動態 GIF：{out_gif.relative_to(ROOT)}（示範球種：{gif_label}）")

    if not args.no_show:
        n_total_pts = sum(len(v) for v in pitcher_specs.values())
        print(
            f"正在開啟即時互動動態模擬視窗（涵蓋 {len(pitcher_specs)} 位投手、共 {n_total_pts} 種球路，"
            f"關閉視窗後結束）..."
        )
        launch_interactive_drag_simulator(
            pitcher_specs,
            default_label=args.pitch or gif_label,
            use_magnus=args.with_magnus,
            show=True,
        )


if __name__ == "__main__":
    main()
