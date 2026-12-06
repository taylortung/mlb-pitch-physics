"""獨立執行腳本：大谷翔平 vs. 鄧愷威 Sweeper 有／無縫線尾流效應（SSW）捕手視角動態比較。

不修改既有的 main.py；支援與 run_drag_comparison.py 相同之命令列執行方式：
    python run_sweeper_ssw_sim.py                 # 輸出摘要 CSV、靜態對比圖與動態 GIF，並跳出互動視窗
    python run_sweeper_ssw_sim.py --no-gif        # 略過 GIF 匯出，秒開捕手視角即時互動視窗
    python run_sweeper_ssw_sim.py --pitcher ohtani
    python run_sweeper_ssw_sim.py --demo          # 不依賴 CSV 的內建示範球模式
    python run_sweeper_ssw_sim.py --no-show       # 僅輸出 CSV、PNG 與 GIF（不跳視窗）
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.physics_core import RHO_SUMMER, Environment, simulate_pitch, spin_axis_to_vector
from src.statcast_io import PROCESSED_DIR
from src.sweeper_ssw_sim import (
    SWEEPER_COLORS,
    SWEEPER_MARKERS,
    _calibrate_ssw_coeffs,
    build_sweeper_ssw_summary,
    calibrate_sweeper_ssw_specs,
    launch_interactive_sweeper_ssw_simulator,
    plot_sweeper_ssw_static,
    save_sweeper_ssw_animation_gif,
    simulate_pitch_with_ssw,
)

ROOT = Path(__file__).resolve().parent


def _build_demo_sweeper_specs() -> dict[str, dict]:
    """建立不依賴 CSV 的 2026 大谷翔平與鄧愷威 Sweeper 內建代表球規格。"""
    env = Environment(rho=RHO_SUMMER)
    demo_items = [
        {
            "pitcher": "ohtani",
            "name_zh": "大谷翔平",
            "short_zh": "大谷",
            "n_pitches": 393,
            "init_state": np.array([-0.64, 16.45, 1.71, 0.25, -38.06, -0.45], dtype=float),
            "spin_axis_deg": 66.5,
            "spin_rpm": 2728.0,
            "eta_opt": 0.3038,
            "real_pfx_x_cm": 38.10,
            "real_pfx_z_cm": 9.14,
            "inferred_axis_deg": 97.1,
            "delta_phi_deg": 30.62,
        },
        {
            "pitcher": "teng",
            "name_zh": "鄧愷威",
            "short_zh": "鄧愷威",
            "n_pitches": 439,
            "init_state": np.array([-0.60, 16.50, 1.73, 0.15, -37.62, -0.55], dtype=float),
            "spin_axis_deg": 57.6,
            "spin_rpm": 2732.0,
            "eta_opt": 0.2977,
            "real_pfx_x_cm": 38.40,
            "real_pfx_z_cm": 2.44,
            "inferred_axis_deg": 86.9,
            "delta_phi_deg": 29.39,
        },
    ]

    specs: dict[str, dict] = {}
    for item in demo_items:
        p = item["pitcher"]
        s0 = item["init_state"]
        spin_rad_s = item["spin_rpm"] * 2.0 * np.pi / 60.0
        omega_opt = spin_axis_to_vector(item["spin_axis_deg"], spin_rad_s, efficiency=item["eta_opt"])
        nomag_traj = simulate_pitch(
            s0, np.zeros(3), env=Environment(rho=env.rho, use_magnus=False), compute_pfx=False
        )["trajectory"]
        cx, cz = _calibrate_ssw_coeffs(
            s0, omega_opt, item["real_pfx_x_cm"] / 100.0, item["real_pfx_z_cm"] / 100.0, env, nomag_traj
        )
        sim_no = simulate_pitch_with_ssw(s0, omega_opt, 0.0, 0.0, env=env, nomag_traj=nomag_traj)
        sim_yes = simulate_pitch_with_ssw(s0, omega_opt, cx, cz, env=env, nomag_traj=nomag_traj)

        specs[p] = {
            **item,
            "color": SWEEPER_COLORS[p],
            "marker": SWEEPER_MARKERS[p],
            "spin_rad_s": float(spin_rad_s),
            "v0_m_s": float(np.linalg.norm(s0[3:6])),
            "c_ssw_x": cx,
            "c_ssw_z": cz,
            "real_plate_x_cm": float(sim_yes["plate_x"] * 100.0),
            "real_plate_z_cm": float(sim_yes["plate_z"] * 100.0),
            "scatter_pfx_x_cm": np.array([item["real_pfx_x_cm"]], dtype=float),
            "scatter_pfx_z_cm": np.array([item["real_pfx_z_cm"]], dtype=float),
            "sim_no_ssw_default": sim_no,
            "sim_with_ssw_default": sim_yes,
        }
    return specs


def main():
    parser = argparse.ArgumentParser(description="動態模擬大谷翔平 vs. 鄧愷威 Sweeper 有／無 SSW 之物理差異")
    parser.add_argument("--demo", action="store_true", help="使用內建代表球初值（不讀取 pitches_si.csv）")
    parser.add_argument(
        "--pitcher",
        type=str,
        choices=["both", "ohtani", "teng"],
        default="both",
        help="互動視窗預設顯示模式（預設 both 兩人同場對比）",
    )
    parser.add_argument("--no-gif", action="store_true", help="略過 GIF 匯出，直接開啟互動視窗")
    parser.add_argument("--no-show", action="store_true", help="不跳出視窗，僅輸出 CSV、PNG 與 GIF")
    args = parser.parse_args()

    si_path = PROCESSED_DIR / "pitches_si.csv"
    if args.demo or not si_path.exists():
        if not args.demo:
            print("找不到 pitches_si.csv，自動切換為內建 Sweeper 示範球模式 (--demo)...")
        specs = _build_demo_sweeper_specs()
    else:
        df = pd.read_csv(si_path)
        specs = calibrate_sweeper_ssw_specs(df)

    summary_df = build_sweeper_ssw_summary(specs)
    out_csv = PROCESSED_DIR / "sweeper_ssw_sim_summary.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_csv, index=False, lineterminator="\n")

    out_fig = plot_sweeper_ssw_static(specs)

    print("\n=== 大谷翔平 vs. 鄧愷威 Sweeper 有／無 SSW 效應對比摘要 ===")
    print(summary_df.to_string(index=False))
    print(f"\n已輸出摘要表：  {out_csv.relative_to(ROOT)}")
    print(f"已輸出靜態圖：  {out_fig.relative_to(ROOT)}")

    if not args.no_gif:
        out_gif = save_sweeper_ssw_animation_gif(specs)
        print(f"已輸出動態 GIF：{out_gif.relative_to(ROOT)}")

    if not args.no_show:
        print("正在開啟大谷 vs. 鄧愷威 Sweeper 捕手視角即時互動動態模擬視窗（關閉視窗結束）...")
        launch_interactive_sweeper_ssw_simulator(specs, default_mode=args.pitcher, show=True)


if __name__ == "__main__":
    main()
