"""一鍵重現全部定量表格與圖表。"""

import pandas as pd

from src.analysis_gyro_env import (
    acceleration_angle_audit,
    acceleration_validation,
    baseline_errors,
    compare_active_spin,
    coors_real_comparison,
    environment_scan,
    estimate_empirical_cd,
    fit_spin_efficiency,
    ssw_residual_decomposition,
    sweeper_comparison,
)
from src.analysis_tunnel import representative_pitch, tunnel_separation
from src.physics_core import verify_analytic_limits
from src.plotting import (
    plot_fig1_numerical_validation,
    plot_fig2_statcast_overview,
    plot_fig3_yamamoto_3d,
    plot_fig4_sweeper_comparison,
    plot_fig5_spin_efficiency,
    plot_fig6_environment,
    plot_fig7_tunneling,
    plot_fig8_empirical_cd,
)
from src.statcast_io import PROCESSED_DIR, build_processed, fetch_active_spin


def main():
    si_path = PROCESSED_DIR / "pitches_si.csv"
    if not si_path.exists():
        print("找不到 pitches_si.csv，開始從 Statcast 建立...")
        df = build_processed()
    else:
        df = pd.read_csv(si_path)
    print(f"已載入 {len(df)} 筆 2026 Statcast SI 制資料。")

    # 1. 數值方法極限與守恆律驗證（圖 1）
    lim = verify_analytic_limits()
    print("\n=== 數值極限、守恆律與收斂驗證 ===")
    print(f"驗證 A（無阻力拋體誤差）  : {lim['proj_err_norm_m']:.3e} m (pass={lim['proj_pass']})")
    print(f"驗證 B（純阻力）斜率     : Euler={lim['drag_slope_euler']:.2f}, RK4={lim['drag_slope_rk4']:.2f}")
    print(f"驗證 C（力學能守恆漂移）  : {lim['energy_rel_drift']:.3e} (pass={lim['energy_pass']})")
    print(
        f"驗證 D（圓周運動 r={lim['circ_r_exact_m']:.2f} m）: "
        f"半徑誤差={lim['circ_radius_err_m']:.3e} m, 速率相對誤差={lim['circ_speed_rel_err']:.3e} (pass={lim['circ_pass']})"
    )
    print(f"3D 完整四縫線速球斜率    : Euler={lim['ff3d_slope_euler']:.2f}, RK4={lim['ff3d_slope_rk4']:.2f}")
    plot_fig1_numerical_validation()
    print("已輸出圖 1：fig1_numerical_validation.png")

    # 2. 四位投手實測位移總覽（圖 2）與山本 3D 軌跡（圖 3）
    plot_fig2_statcast_overview(df)
    plot_fig3_yamamoto_3d(df)
    print("已輸出圖 2、圖 3。")

    # 2b. 輔助物理驗證：全程等效平均加速度與扣除阻力後之轉軸夾角差 Δφ（Nathan & Smith 2020）
    audit_df = acceleration_angle_audit(df)
    audit_df.to_csv(PROCESSED_DIR / "table2_accel_ssw_audit.csv", index=False, lineterminator="\n")
    print("\n=== 輔助物理驗證：扣除空氣阻力後之轉軸夾角差 Δφ（圓平均 ± 圓標準差） ===")
    print(
        audit_df[
            ["pitcher", "pitch_type", "N", "spin_axis_deg", "inferred_axis_deg",
             "delta_phi_deg", "delta_phi_std_deg", "a_perp_med_m_s2", "angle_stable",
             "sim_ay_m_s2", "real_ay_m_s2"]
        ].to_string(index=False)
    )

    # 2c. 實測減速度反推阻力係數 C_d（圖 8 與表 3）
    cd_valid_df, cd_summary_df, cd_stats = estimate_empirical_cd(df)
    cd_summary_df.to_csv(PROCESSED_DIR / "table3_empirical_cd.csv", index=False, lineterminator="\n")
    plot_fig8_empirical_cd(cd_valid_df, cd_summary_df, cd_stats)
    print("\n=== 實測減速度反推阻力係數 C_d（非 COL，N=" + str(cd_stats["n_valid"]) + "） ===")
    print(
        f"整體中位數 Cd = {cd_stats['cd_median']:.3f} (IQR {cd_stats['cd_q25']:.3f}–{cd_stats['cd_q75']:.3f}) | "
        f"與轉速比 S 相關 r = {cd_stats['r_cd_S']:+.3f} | 與球速相關 r = {cd_stats['r_cd_speed']:+.3f}"
    )
    print("已輸出圖 8：fig8_empirical_cd.png 與表 3：table3_empirical_cd.csv")

    # 3. 基準誤差驗證（表 1，含 95% CI）與全程等效平均加速度輔助驗證（表 1b）
    print("正在執行基準逐球模擬（排除 COL）...")
    summary_df, sim_df = baseline_errors(df)
    summary_df.to_csv(PROCESSED_DIR / "table1_baseline_errors.csv", index=False, lineterminator="\n")
    print("\n=== 表 1：基準模型進壘點與位移誤差 ===")
    print(summary_df.to_string(index=False))

    accel_df = acceleration_validation(df, sim_df=sim_df)
    accel_df.to_csv(PROCESSED_DIR / "table1b_accel_validation.csv", index=False, lineterminator="\n")
    print("\n=== 表 1b：全程等效平均氣動加速度輔助驗證 (m/s^2) ===")
    print(accel_df.to_string(index=False))

    # 4. 實驗 1：旋轉效率 η 反推（圖 5，含 95% CI）、SSW 方向殘差拆解與 Sweeper 對決（圖 4）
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
    eta_df.to_csv(PROCESSED_DIR / "exp1_spin_efficiency.csv", index=False, lineterminator="\n")

    # 4a. 對照 Baseball Savant 官方 Active Spin %
    act_df, act_stats = None, None
    try:
        savant_act = fetch_active_spin(year=2026)
        act_df, act_stats = compare_active_spin(eta_df, savant_act)
        act_df.to_csv(PROCESSED_DIR / "exp1b_active_spin_compare.csv", index=False, lineterminator="\n")
        print("\n=== 實驗 1a：模型反推 η_eff vs. Baseball Savant 官方 Active Spin (%) ===")
        print(
            act_df[
                ["pitcher", "pitch_type", "eta_eff_pct", "active_spin_pct",
                 "eta_minus_active_pct", "diff_measured_inferred"]
            ].to_string(index=False)
        )
        print(
            f"相關檢驗 (N={act_stats['n_matched']}): Pearson r = {act_stats['pearson_r']:.3f}, "
            f"Spearman ρ_s = {act_stats['spearman_rho']:.3f} (p = {act_stats['spearman_p']:.2e}), "
            f"平均差值 = {act_stats['mean_gap_pct']:+.1f} 百分點"
        )
    except Exception as exc:
        print(f"提示：略過 Savant 官方 Active Spin 對照（{exc}）")

    plot_fig5_spin_efficiency(eta_df, active_compare_df=act_df, active_stats=act_stats)

    ssw_df = ssw_residual_decomposition(df, eta_df)
    ssw_df.to_csv(PROCESSED_DIR / "exp1_ssw_residuals.csv", index=False, lineterminator="\n")
    print("\n=== 實驗 1b：最佳 η 後之非馬格努斯 (SSW) 方向殘差拆解 ===")
    print(ssw_df.to_string(index=False))

    sw_df = sweeper_comparison(df, eta_df=eta_df)
    sw_df.to_csv(PROCESSED_DIR / "exp1_sweeper_comparison.csv", index=False, lineterminator="\n")
    plot_fig4_sweeper_comparison(sw_df, df=df)
    print("\n=== 實驗 1：大谷 vs. 鄧愷威 Sweeper 拆解 ===")
    print(sw_df.to_string(index=False))

    # 5. 實驗 2：環境干擾掃描（套用各球種 η_eff）＋Coors Field 實測對照（圖 6）
    eta_lookup = {
        (str(r["pitcher"]), str(r["pitch_type"])): float(r["eta_opt"])
        for _, r in eta_df.iterrows()
    }
    rep_pitches = {
        "山本 FF": representative_pitch(df, "yamamoto", "FF"),
        "山本 CU": representative_pitch(df, "yamamoto", "CU"),
        "大谷 ST": representative_pitch(df, "ohtani", "ST"),
        "Misiorowski FF": representative_pitch(df, "misiorowski", "FF"),
    }
    env_eta_map = {
        "山本 FF": eta_lookup.get(("yamamoto", "FF"), 1.0),
        "山本 CU": eta_lookup.get(("yamamoto", "CU"), 1.0),
        "大谷 ST": eta_lookup.get(("ohtani", "ST"), 1.0),
        "Misiorowski FF": eta_lookup.get(("misiorowski", "FF"), 1.0),
    }
    env_df = environment_scan(rep_pitches, eta_map=env_eta_map)
    env_df.to_csv(PROCESSED_DIR / "exp2_environment_scan.csv", index=False, lineterminator="\n")
    coors_real_df = coors_real_comparison(df)
    coors_real_df.to_csv(PROCESSED_DIR / "exp2_coors_real_vs_sim.csv", index=False, lineterminator="\n")
    print("\n=== 實驗 2 實測對照：Coors Field (COL) vs 非高海拔（含場次層級 z 分數與 95% CI） ===")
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
    print("\n=== 實驗 3：山本由伸共軌效應 ===")
    print(
        f"FF vs CU (理想共軌): 決策點 {tun_cu['dist_decision_cm']:.2f} cm -> 本壘 {tun_cu['dist_plate_cm']:.2f} cm "
        f"(剩餘 FF={tun_cu['remaining_time_a_ms']:.1f} ms / CU={tun_cu['remaining_time_b_ms']:.1f} ms) | "
        f"自然共放球: {tun_cu['untuned_dist_decision_cm']:.2f} -> {tun_cu['untuned_dist_plate_cm']:.2f} cm "
        f"(分離倍率 {tun_cu['separation_ratio']:.2f}×)"
    )
    print(
        f"FF vs FS (理想共軌): 決策點 {tun_fs['dist_decision_cm']:.2f} cm -> 本壘 {tun_fs['dist_plate_cm']:.2f} cm "
        f"(剩餘 FF={tun_fs['remaining_time_a_ms']:.1f} ms / FS={tun_fs['remaining_time_b_ms']:.1f} ms) | "
        f"自然共放球: {tun_fs['untuned_dist_decision_cm']:.2f} -> {tun_fs['untuned_dist_plate_cm']:.2f} cm "
        f"(分離倍率 {tun_fs['separation_ratio']:.2f}×)"
    )
    print("已輸出圖 7、圖 8。全部結果已儲存於 figures/ 與 data/processed/！")


if __name__ == "__main__":
    main()
