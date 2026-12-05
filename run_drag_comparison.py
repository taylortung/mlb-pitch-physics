"""獨立執行腳本：比較球在有阻力與無阻力下的飛行軌跡與能量損耗差異。

不修改既有的 main.py；可直接透過 CLI 執行：
    python run_drag_comparison.py
    python run_drag_comparison.py --demo
    python run_drag_comparison.py --with-magnus
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.drag_comparison import (
    build_summary_row,
    compare_pitches_drag_effect,
    plot_drag_comparison,
    simulate_drag_vs_nodrag,
)
from src.physics_core import spin_axis_to_vector
from src.statcast_io import PROCESSED_DIR

ROOT = Path(__file__).resolve().parent


def _run_demo(use_magnus: bool) -> tuple[pd.DataFrame, dict[str, dict]]:
    """不依賴 CSV 的預設展示模式（高速直球 vs. 慢速曲球）。"""
    demo_specs = [
        ("示範四縫線 FF", "demo", "FF", np.array([-0.55, 16.5, 1.75, 1.0, -42.5, -1.2]), 217.0, 240.0),
        ("示範曲球 CU", "demo", "CU", np.array([-0.55, 16.5, 1.75, 0.3, -34.5, 0.8]), 35.0, 290.0),
    ]
    rows: list[dict] = []
    results: dict[str, dict] = {}
    for label, pitcher, pt, s0, axis_deg, spin_rad in demo_specs:
        omega = spin_axis_to_vector(axis_deg, spin_rad, efficiency=1.0)
        sim = simulate_drag_vs_nodrag(s0, omega_vec=omega, use_magnus=use_magnus)
        sim["pitch_type"] = pt
        results[label] = sim
        rows.append(build_summary_row(label, pitcher, pt, sim))
    return pd.DataFrame(rows), results


def main():
    parser = argparse.ArgumentParser(description="比較棒球在有阻力與無阻力下的 3D 飛行軌跡差異")
    parser.add_argument("--demo", action="store_true", help="使用內建示範球（不讀取 pitches_si.csv）")
    parser.add_argument("--with-magnus", action="store_true", help="同時開啟馬格努斯力（預設僅比較純拋體 vs. 阻力）")
    args = parser.parse_args()

    si_path = PROCESSED_DIR / "pitches_si.csv"
    if args.demo or not si_path.exists():
        if not args.demo:
            print("找不到 pitches_si.csv，自動切換為內建示範球模式 (--demo)...")
        summary_df, results = _run_demo(use_magnus=args.with_magnus)
    else:
        df = pd.read_csv(si_path)
        summary_df, results = compare_pitches_drag_effect(df, use_magnus=args.with_magnus)

    out_csv = PROCESSED_DIR / "drag_comparison_summary.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_csv, index=False)
    out_fig = plot_drag_comparison(summary_df, results)

    mode_str = "含馬格努斯力" if args.with_magnus else "純重力 vs. 重力+空氣阻力"
    print(f"\n=== 空氣阻力效應對比結果（{mode_str}）===")
    print(summary_df.to_string(index=False))
    print(f"\n已輸出摘要表：{out_csv.relative_to(ROOT)}")
    print(f"已輸出圖表：  {out_fig.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
