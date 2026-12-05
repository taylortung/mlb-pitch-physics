"""獨立執行腳本：動態模擬球在有阻力與無阻力下的飛行軌跡與能量損耗差異。

不修改既有的 main.py；可直接透過 CLI 執行：
    python run_drag_comparison.py               # 產生表格與動態 GIF，並跳出可互動動態視窗
    python run_drag_comparison.py --demo        # 不依賴 CSV 的內建示範球模式
    python run_drag_comparison.py --with-magnus # 同時開啟馬格努斯力
    python run_drag_comparison.py --no-gif      # 略過 GIF 匯出，直接開啟互動動態視窗
    python run_drag_comparison.py --no-show     # 僅輸出 CSV、PNG 與 GIF（不跳視窗）
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis_tunnel import representative_pitch
from src.drag_comparison import (
    DEFAULT_TARGETS,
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


def _build_demo_specs() -> dict[str, dict]:
    """建立不依賴 CSV 的預設示範球初值。"""
    demo_list = [
        ("示範四縫線 FF", "FF", np.array([-0.55, 16.5, 1.75, 1.0, -42.5, -1.2]), 217.0, 240.0),
        ("示範曲球 CU", "CU", np.array([-0.55, 16.5, 1.75, 0.3, -34.5, 0.8]), 35.0, 290.0),
    ]
    return {
        label: {
            "init_state": s0,
            "omega_vec": spin_axis_to_vector(axis_deg, spin_rad, efficiency=1.0),
            "pitch_type": pt,
        }
        for label, pt, s0, axis_deg, spin_rad in demo_list
    }


def _build_statcast_specs(df: pd.DataFrame) -> dict[str, dict]:
    """從 pitches_si.csv 擷取預設代表球的初值字典。"""
    specs: dict[str, dict] = {}
    for label, pitcher, pt in DEFAULT_TARGETS:
        rep = representative_pitch(df, pitcher, pt)
        specs[label] = {
            "init_state": rep[["x0", "y0", "z0", "vx0", "vy0", "vz0"]].to_numpy(dtype=float),
            "omega_vec": spin_axis_to_vector(rep["spin_axis_deg"], rep["spin_rad_s"], efficiency=1.0),
            "pitch_type": pt,
        }
    return specs


def _run_demo(use_magnus: bool) -> tuple[pd.DataFrame, dict[str, dict], dict[str, dict]]:
    """執行內建示範球模擬。"""
    specs = _build_demo_specs()
    rows: list[dict] = []
    results: dict[str, dict] = {}
    for label, spec in specs.items():
        sim = simulate_drag_vs_nodrag(spec["init_state"], omega_vec=spec["omega_vec"], use_magnus=use_magnus)
        sim["pitch_type"] = spec["pitch_type"]
        results[label] = sim
        rows.append(build_summary_row(label, "demo", spec["pitch_type"], sim))
    return pd.DataFrame(rows), results, specs


def main():
    parser = argparse.ArgumentParser(description="動態模擬棒球在有阻力與無阻力下的 3D 飛行軌跡差異")
    parser.add_argument("--demo", action="store_true", help="使用內建示範球（不讀取 pitches_si.csv）")
    parser.add_argument("--with-magnus", action="store_true", help="同時開啟馬格努斯力（預設僅比較純拋體 vs. 阻力）")
    parser.add_argument("--pitch", type=str, default=None, help="指定動畫預設顯示球種名稱（例如 '山本 CU'）")
    parser.add_argument("--no-gif", action="store_true", help="略過 GIF 匯出，直接開啟互動視窗")
    parser.add_argument("--no-show", action="store_true", help="不跳出視窗，僅輸出 CSV、PNG 與 GIF")
    args = parser.parse_args()

    si_path = PROCESSED_DIR / "pitches_si.csv"
    if args.demo or not si_path.exists():
        if not args.demo:
            print("找不到 pitches_si.csv，自動切換為內建示範球模式 (--demo)...")
        summary_df, results, pitch_specs = _run_demo(use_magnus=args.with_magnus)
    else:
        df = pd.read_csv(si_path)
        summary_df, results = compare_pitches_drag_effect(df, use_magnus=args.with_magnus)
        pitch_specs = _build_statcast_specs(df)

    out_csv = PROCESSED_DIR / "drag_comparison_summary.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_csv, index=False)
    out_fig = plot_drag_comparison(summary_df, results)

    mode_str = "含馬格努斯力" if args.with_magnus else "純重力 vs. 重力+空氣阻力"
    print(f"\n=== 空氣阻力效應對比結果（{mode_str}）===")
    print(summary_df.to_string(index=False))
    print(f"\n已輸出摘要表：  {out_csv.relative_to(ROOT)}")
    print(f"已輸出靜態圖：  {out_fig.relative_to(ROOT)}")

    default_label = args.pitch if args.pitch in results else list(results.keys())[0]
    if not args.no_gif:
        out_gif = save_drag_animation_gif(results[default_label], default_label)
        print(f"已輸出動態 GIF：{out_gif.relative_to(ROOT)}（示範球種：{default_label}）")

    if not args.no_show:
        print(f"正在開啟即時互動動態模擬視窗（預設球種：{default_label}，關閉視窗後結束）...")
        launch_interactive_drag_simulator(
            pitch_specs,
            default_label=default_label,
            use_magnus=args.with_magnus,
            show=True,
        )


if __name__ == "__main__":
    main()
