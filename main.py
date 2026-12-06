"""一鍵重現書面報告全部定量表格與 7 張主流程 300 DPI 圖表。"""

import pandas as pd

from src.analysis_gyro_env import (
    baseline_errors,
    environment_scan,
    estimate_empirical_cd,
    sweeper_comparison,
)
from src.analysis_tunnel import representative_pitch, tunnel_separation
from src.physics_core import verify_analytic_limits
from src.plotting import (
    plot_fig1_numerical_validation,
    plot_fig2_statcast_overview,
    plot_fig3_yamamoto_3d,
    plot_fig4_sweeper_comparison,
    plot_fig6_environment,
    plot_fig7_tunneling,
    plot_fig8_empirical_cd,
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

    # 1. 數值方法四重理想化 Verification（報告圖 2、表 4）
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
    print("已輸出：figures/fig1_numerical_validation.png")

    # 2. 四位投手實測位移總覽（報告圖 3）與山本 3D 軌跡（報告圖 4）
    plot_fig2_statcast_overview(df)
    plot_fig3_yamamoto_3d(df)
    print("已輸出：figures/fig2_statcast_overview.png、figures/fig3_yamamoto_3d_trajectories.png")

    # 3. 基準模型（η=1）本壘板中央進壘點誤差驗證（報告表 5）
    print("正在執行基準逐球模擬（排除 COL）...")
    summary_df, _ = baseline_errors(df)
    summary_df.to_csv(PROCESSED_DIR / "table1_baseline_errors.csv", index=False, lineterminator="\n")
    print("\n=== 基準模型本壘板中央進壘點誤差（含場次 Cluster Bootstrap 95% CI） ===")
    print(summary_df.to_string(index=False))

    # 4. y = 50 ft 同點反推局部有效阻力係數代理值 Cd_est_50ft（報告圖 6）
    cd_valid_df, cd_summary_df, cd_stats = estimate_empirical_cd(df)
    cd_summary_df.to_csv(PROCESSED_DIR / "table3_empirical_cd.csv", index=False, lineterminator="\n")
    plot_fig8_empirical_cd(cd_valid_df, cd_summary_df, cd_stats)
    print(f"\n=== y=50 ft 同點局部有效阻力係數代理值 Cd_est_50ft（非 COL，N={cd_stats['n_valid']}） ===")
    print(
        f"整體中位數 Cd_50ft = {cd_stats['cd_median']:.3f} (IQR {cd_stats['cd_q25']:.3f}–{cd_stats['cd_q75']:.3f}) | "
        f"與 S_total_50ft 相關 r = {cd_stats['r_cd_S']:+.3f} (斜率 {cd_stats['slope_cd_S']:+.3f}) | "
        f"與 |v50| 相關 r = {cd_stats['r_cd_speed']:+.3f}"
    )
    print("已輸出：figures/fig8_empirical_cd.png、data/processed/table3_empirical_cd.csv")

    # 5. 大谷翔平 vs. 鄧愷威 Sweeper 簡要對照（報告圖 7）
    sw_df = sweeper_comparison(df)
    sw_df.to_csv(PROCESSED_DIR / "exp1_sweeper_comparison.csv", index=False, lineterminator="\n")
    plot_fig4_sweeper_comparison(sw_df, df=df)
    print("\n=== 大谷 vs. 鄧愷威 Sweeper 模型反事實與實測 PFX 位移殘差對照 ===")
    print(sw_df.to_string(index=False))
    print("已輸出：figures/fig4_sweeper_comparison.png")

    # 6. 純物理環境干擾敏感度模擬（基準模型 η=1，報告圖 9、表 7）
    rep_pitches = {
        "山本 FF": representative_pitch(df, "yamamoto", "FF"),
        "山本 CU": representative_pitch(df, "yamamoto", "CU"),
        "大谷 ST": representative_pitch(df, "ohtani", "ST"),
        "Misiorowski FF": representative_pitch(df, "misiorowski", "FF"),
    }
    env_df = environment_scan(rep_pitches)
    env_df.to_csv(PROCESSED_DIR / "exp2_environment_scan.csv", index=False, lineterminator="\n")
    plot_fig6_environment(env_df)
    print("\n=== 純物理環境干擾模擬摘要（基準模型 η=1） ===")
    print(
        env_df[
            env_df["scenario"].isin(["Coors Field (1.010)", "順風 10 m/s", "逆風 10 m/s", "側風(+x) 10 m/s"])
        ].to_string(index=False)
    )
    print("已輸出：figures/fig6_environment_perturbation.png")

    # 7. 山本由伸自然共放球共軌幾何示範（無最佳化，報告圖 10、表 8）
    y_ff = representative_pitch(df, "yamamoto", "FF")
    y_cu = representative_pitch(df, "yamamoto", "CU")
    y_fs = representative_pitch(df, "yamamoto", "FS")
    tun_cu = tunnel_separation(y_ff, y_cu)
    tun_fs = tunnel_separation(y_ff, y_fs)
    plot_fig7_tunneling(tun_cu, tun_fs)
    print("\n=== 山本由伸自然共放球共軌幾何分離 ===")
    print(
        f"FF vs CU: 決策面 {tun_cu['dist_decision_cm']:.2f} cm -> 本壘 {tun_cu['dist_plate_cm']:.2f} cm "
        f"(垂直差 {tun_cu['plate_dz_cm']:.1f} cm, 分離倍率 {tun_cu['separation_ratio']:.2f}×, "
        f"剩餘 FF={tun_cu['remaining_time_a_ms']:.1f} / CU={tun_cu['remaining_time_b_ms']:.1f} ms)"
    )
    print(
        f"FF vs FS: 決策面 {tun_fs['dist_decision_cm']:.2f} cm -> 本壘 {tun_fs['dist_plate_cm']:.2f} cm "
        f"(垂直差 {tun_fs['plate_dz_cm']:.1f} cm, 分離倍率 {tun_fs['separation_ratio']:.2f}×, "
        f"剩餘 FF={tun_fs['remaining_time_a_ms']:.1f} / FS={tun_fs['remaining_time_b_ms']:.1f} ms)"
    )
    print("已輸出：figures/fig7_yamamoto_tunneling.png。全部核心結果已更新完成！")


if __name__ == "__main__":
    main()
