"""一鍵重現全部定量表格與圖表。"""

import pandas as pd

from src.analysis_gyro_env import (
    acceleration_angle_audit,
    baseline_errors,
    coors_real_comparison,
    environment_scan,
    fit_spin_efficiency,
    sweeper_comparison,
)
from src.analysis_tunnel import representative_pitch, tunnel_separation
from src.plotting import (
    plot_fig1_numerical_validation,
    plot_fig2_statcast_overview,
    plot_fig3_yamamoto_3d,
    plot_fig4_sweeper_comparison,
    plot_fig5_spin_efficiency,
    plot_fig6_environment,
    plot_fig7_tunneling,
)
from src.statcast_io import PROCESSED_DIR, build_processed


def main():
    si_path = PROCESSED_DIR / "pitches_si.csv"
    if not si_path.exists():
        print("找不到 pitches_si.csv，開始從 Statcast 建立...")
        df = build_processed()
    else:
        df = pd.read_csv(si_path)
    print(f"已載入 {len(df)} 筆 2026 Statcast SI 制資料。")

    # 1. 數值方法極限與收斂圖（圖 1）
    plot_fig1_numerical_validation()
    print("已輸出圖 1：fig1_numerical_validation.png")

    # 2. 四位投手實測位移總覽（圖 2）與山本 3D 軌跡（圖 3）
    plot_fig2_statcast_overview(df)
    plot_fig3_yamamoto_3d(df)
    print("已輸出圖 2、圖 3。")

    # 2b. 輔助物理驗證：加速度與轉軸夾角差 Δφ（Smith & Smith 2020）
    audit_df = acceleration_angle_audit(df)
    audit_df.to_csv(PROCESSED_DIR / "table2_accel_ssw_audit.csv", index=False)
    print("\n=== 輔助物理驗證：實測加速度與光學轉軸夾角差 Δφ ===")
    print(audit_df[["pitcher", "pitch_type", "N", "spin_axis_deg", "inferred_axis_deg", "delta_phi_deg", "sim_ay_m_s2", "real_ay_m_s2"]].to_string(index=False))

    # 3. 基準誤差驗證（表 1）
    print("正在執行基準逐球模擬（排除 COL）...")
    summary_df, _ = baseline_errors(df)
    summary_df.to_csv(PROCESSED_DIR / "table1_baseline_errors.csv", index=False)
    print("\n=== 表 1：基準模型進壘點與位移誤差 ===")
    print(summary_df.to_string(index=False))

    # 4. 實驗 1：旋轉效率 η 反推（圖 5）與 Sweeper 對決（圖 4）
    eta_targets = [
        ("yamamoto", "FF"), ("yamamoto", "CU"), ("yamamoto", "FS"), ("yamamoto", "FC"),
        ("ohtani", "FF"), ("ohtani", "ST"),
        ("teng", "FF"), ("teng", "ST"),
        ("misiorowski", "FF"), ("misiorowski", "SL"),
    ]
    eta_rows = []
    for p, pt in eta_targets:
        sub = df[(df["pitcher"] == p) & (df["pitch_type"] == pt)]
        res = fit_spin_efficiency(sub)
        res["pitcher"] = p
        res["pitch_type"] = pt
        eta_rows.append(res)
    eta_df = pd.DataFrame(eta_rows)
    eta_df.to_csv(PROCESSED_DIR / "exp1_spin_efficiency.csv", index=False)
    plot_fig5_spin_efficiency(eta_df)

    sw_df = sweeper_comparison(df)
    sw_df.to_csv(PROCESSED_DIR / "exp1_sweeper_comparison.csv", index=False)
    plot_fig4_sweeper_comparison(sw_df, df=df)
    print("\n=== 實驗 1：大谷 vs. 鄧愷威 Sweeper 拆解 ===")
    print(sw_df.to_string(index=False))

    # 5. 實驗 2：環境干擾掃描＋Coors Field 實測對照（圖 6）
    rep_pitches = {
        "山本 FF": representative_pitch(df, "yamamoto", "FF"),
        "山本 CU": representative_pitch(df, "yamamoto", "CU"),
        "大谷 ST": representative_pitch(df, "ohtani", "ST"),
        "Misiorowski FF": representative_pitch(df, "misiorowski", "FF"),
    }
    env_df = environment_scan(rep_pitches)
    env_df.to_csv(PROCESSED_DIR / "exp2_environment_scan.csv", index=False)
    coors_real_df = coors_real_comparison(df)
    coors_real_df.to_csv(PROCESSED_DIR / "exp2_coors_real_vs_sim.csv", index=False)
    print("\n=== 實驗 2 實測對照：Coors Field (COL) vs 非高海拔 ===")
    print(coors_real_df.to_string(index=False))
    plot_fig6_environment(env_df, coors_real_df=coors_real_df)
    print("已輸出圖 4、圖 5、圖 6。")

    # 6. 實驗 3：山本由伸共軌效應（圖 7）
    y_ff = representative_pitch(df, "yamamoto", "FF")
    y_cu = representative_pitch(df, "yamamoto", "CU")
    y_fs = representative_pitch(df, "yamamoto", "FS")
    tun_cu = tunnel_separation(y_ff, y_cu)
    tun_fs = tunnel_separation(y_ff, y_fs)
    plot_fig7_tunneling(tun_cu, tun_fs)
    print(f"\n=== 實驗 3：山本由伸共軌效應 ===")
    print(f"FF vs CU: 決策點 {tun_cu['dist_decision_cm']:.2f} cm -> 本壘 {tun_cu['dist_plate_cm']:.2f} cm (剩餘 {tun_cu['remaining_time_ms']:.1f} ms)")
    print(f"FF vs FS: 決策點 {tun_fs['dist_decision_cm']:.2f} cm -> 本壘 {tun_fs['dist_plate_cm']:.2f} cm (剩餘 {tun_fs['remaining_time_ms']:.1f} ms)")
    print("已輸出圖 7。全部結果已儲存於 figures/ 與 data/processed/！")


if __name__ == "__main__":
    main()
