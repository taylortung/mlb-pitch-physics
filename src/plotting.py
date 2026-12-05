"""統一繪圖模組：輸出符合論文規範的 300 DPI PNG 圖表。"""

from pathlib import Path

from matplotlib.ticker import FuncFormatter
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.physics_core import (
    RHO_COORS,
    RHO_STANDARD,
    RHO_SUMMER,
    Y_DECISION,
    Y_PLATE,
    Environment,
    analytic_drag_only,
    derivatives,
    simulate_pitch,
    spin_axis_to_vector,
    step_euler,
    step_rk4,
    verify_analytic_limits,
)

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"

# 固定球種配色盤
PITCH_COLORS = {
    "FF": "#B22222",  # 四縫線：深紅
    "ST": "#FF7F0E",  # Sweeper：亮橘
    "CU": "#1F77B4",  # 曲球：寶藍
    "FS": "#2CA02C",  # 指叉球：翠綠
    "FC": "#9467BD",  # 卡特球：紫
    "SL": "#B8860B",  # 滑球：黃褐
    "SI": "#8C564B",  # 伸卡球：棕
    "CH": "#17BECF",  # 變速球：青
}

PITCHER_NAMES_ZH = {
    "yamamoto": "山本由伸",
    "ohtani": "大谷翔平",
    "teng": "鄧愷威",
    "misiorowski": "J. Misiorowski",
}


def setup_matplotlib():
    """設定中文字型、負號顯示與統一視覺風格。"""
    plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "PingFang TC", "DejaVu Sans"]
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 300


def plot_fig1_numerical_validation():
    """圖 1：雙重解析解極限驗證與 Euler vs. RK4 步長收斂對數圖（含 3D 速球）。"""
    setup_matplotlib()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    env = Environment(rho=RHO_SUMMER, use_magnus=False, use_gravity=False)
    v0 = 42.0
    lim = verify_analytic_limits()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    # 左圖：速度衰減解析解 vs RK4
    t_dense = np.linspace(0, 0.5, 200)
    _, v_exact = analytic_drag_only(t_dense, v0, env)
    dt_vis = 0.02
    s = np.array([0.0, 0.0, 0.0, 0.0, v0, 0.0])
    ts_rk4, vs_rk4 = [0.0], [v0]
    for step in range(int(0.5 / dt_vis)):
        s = step_rk4(derivatives, step * dt_vis, s, dt_vis, np.zeros(3), env)
        ts_rk4.append((step + 1) * dt_vis)
        vs_rk4.append(s[4])

    ax1.plot(t_dense, v_exact, "k-", lw=2, label="解析解 $v(t)=v_0/(1+kv_0 t)$")
    ax1.plot(ts_rk4, vs_rk4, "o", color="#B22222", ms=4, label="RK4 數值解 ($\\Delta t=0.02$ s)")
    ax1.text(
        0.03, 0.05,
        (
            f"解析與守恆律極限驗證 ($\\Delta t=10^{{-3}}$ s)：\n"
            f"• 驗證 A（無阻力拋體）：進壘誤差 = {lim['proj_err_norm_m']:.2e} m\n"
            f"• 驗證 C（力學能守恆）：相對漂移 = {lim['energy_rel_drift']:.2e}\n"
            f"• 驗證 D（圓周運動 $r={lim['circ_r_exact_m']:.1f}$ m）：半徑誤差 = {lim['circ_radius_err_m']:.2e} m"
        ),
        transform=ax1.transAxes, fontsize=7.6, va="bottom",
        bbox=dict(boxstyle="round,pad=0.35", fc="#F7F9FC", ec="#B0C4DE", alpha=0.93),
    )
    ax1.set_ylim(35.0, 42.6)
    ax1.set_xlabel("時間 t (s)")
    ax1.set_ylabel("速度 v (m/s)")
    ax1.set_title("(a) 純阻力解析解與守恆律極限驗證")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="upper right", fontsize=8.5)

    # 右圖：雙對數收斂圖（純阻力 1D + 完整 3D 四縫線速球）
    dts_1d = [0.2, 0.1, 0.05, 0.02, 0.01, 5e-3, 1e-3, 1e-4]
    errs_euler_1d, errs_rk4_1d = [], []
    _, v_ref = analytic_drag_only(0.4, v0, env)
    for dt in dts_1d:
        steps = int(round(0.4 / dt))
        for m, lst in [("euler", errs_euler_1d), ("rk4", errs_rk4_1d)]:
            stepper = step_rk4 if m == "rk4" else step_euler
            st = np.array([0.0, 0.0, 0.0, 0.0, v0, 0.0])
            for i in range(steps):
                st = stepper(derivatives, i * dt, st, dt, np.zeros(3), env)
            lst.append(max(abs(st[4] - v_ref), 1e-15))

    ax2.loglog(dts_1d, errs_euler_1d, "s--", color="#1F77B4", ms=4.5,
               label=f"純阻力 Euler (斜率 {lim['drag_slope_euler']:.2f})")
    ax2.loglog(dts_1d, errs_rk4_1d, "o-", color="#B22222", ms=4.5,
               label=f"純阻力 RK4 (斜率 {lim['drag_slope_rk4']:.2f})")

    # 3D 完整速球收斂曲線
    ax2.loglog(lim["ff3d_dts"], lim["ff3d_errs_euler"], "^:", color="#2CA02C", ms=4.5,
               label=f"3D 速球 Euler (斜率 {lim['ff3d_slope_euler']:.2f})")
    ax2.loglog(lim["ff3d_dts"], lim["ff3d_errs_rk4"], "D-", color="#FF7F0E", ms=4.5,
               label=f"3D 速球 RK4 (斜率 {lim['ff3d_slope_rk4']:.2f})")

    # 理論斜率參考虛線 O(dt) 與 O(dt^4)
    dt_ref = np.array([1e-3, 0.2])
    ax2.loglog(dt_ref, 0.9 * dt_ref, color="#777777", ls="--", lw=1.0, alpha=0.6, label="$O(\\Delta t)$ / $O(\\Delta t^4)$ 參考斜率")
    ax2.loglog(dt_ref, 3e-4 * (dt_ref ** 4), color="#777777", ls="--", lw=1.0, alpha=0.6)

    ax2.axhline(1e-14, color="#999999", ls="-.", lw=0.9, alpha=0.7)
    ax2.text(1.1e-4, 2.2e-15, "float64 浮點捨入下限 (~$10^{-14}$)", fontsize=7.5, color="#666666", ha="left", va="bottom")
    ax2.axvline(1e-3, color="gray", ls=":", label="選用步長 $\\Delta t=10^{-3}$ s")

    pow_fmt = FuncFormatter(lambda v, _: f"$10^{{{int(round(np.log10(v)))}}}$" if v > 0 else "")
    ax2.xaxis.set_major_formatter(pow_fmt)
    ax2.yaxis.set_major_formatter(pow_fmt)
    ax2.set_ylim(3e-16, 2.0)
    ax2.set_xlabel("時間步長 $\\Delta t$ (s)")
    ax2.set_ylabel("數值誤差（速度 m/s 或進壘點 m）")
    ax2.set_title("(b) Euler vs. RK4 步長收斂階數比較")
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(loc="lower right", fontsize=7.4, frameon=True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_numerical_validation.png", dpi=300)
    plt.close(fig)


def plot_fig2_statcast_overview(df: pd.DataFrame):
    """圖 2：2026 四位投手球種實測位移 (pfx_x vs pfx_z) 總覽。"""
    setup_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), sharex=True, sharey=True)
    order = ["yamamoto", "ohtani", "teng", "misiorowski"]

    for ax, pitcher in zip(axes.flat, order):
        sub = df[(df["pitcher"] == pitcher) & (df["home_team"] != "COL")]
        for pt, grp in sub.groupby("pitch_type"):
            color = PITCH_COLORS.get(pt, "#555555")
            ax.scatter(
                grp["pfx_x_m"] * 100.0, grp["pfx_z_m"] * 100.0,
                s=10, alpha=0.45, color=color, label=f"{pt} (N={len(grp)})",
            )
        ax.axhline(0, color="gray", lw=0.8, ls="--")
        ax.axvline(0, color="gray", lw=0.8, ls="--")
        ax.set_title(f"{PITCHER_NAMES_ZH[pitcher]} (2026 實測)")
        ax.grid(alpha=0.25)
        ax.legend(loc="best", fontsize=8, markerscale=1.5)

    fig.supxlabel("水平位移 pfx_x (cm，捕手視角 +x 朝一壘)")
    fig.supylabel("誘導垂直位移 pfx_z (cm)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_statcast_overview.png", dpi=300)
    plt.close(fig)


def plot_fig3_yamamoto_3d(df: pd.DataFrame):
    """圖 3：山本由伸代表球種 3D 軌跡與本壘板進壘點對照。"""
    setup_matplotlib()
    fig = plt.figure(figsize=(13, 5.4))
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax2d = fig.add_subplot(1, 2, 2)

    sub = df[(df["pitcher"] == "yamamoto") & (df["home_team"] != "COL")]
    env = Environment(rho=RHO_SUMMER)
    rel_pts = []
    plate_pts = []

    key_cols = ["x0", "y0", "z0", "vx0", "vy0", "vz0", "spin_rad_s", "spin_axis_deg"]
    for pt in ["FF", "CU", "FS", "FC"]:
        grp = sub[sub["pitch_type"] == pt]
        # 取最接近各欄位中位數的真實單球，確保初值與實測進壘點屬於同一顆球
        normed = (grp[key_cols] - grp[key_cols].median()) / grp[key_cols].std().replace(0, 1.0)
        med_pitch = grp.loc[(normed ** 2).sum(axis=1).idxmin()]

        s0 = med_pitch[["x0", "y0", "z0", "vx0", "vy0", "vz0"]].to_numpy(dtype=float)
        omega = spin_axis_to_vector(med_pitch["spin_axis_deg"], med_pitch["spin_rad_s"], efficiency=1.0)
        res = simulate_pitch(s0, omega, env=env, compute_pfx=False)
        traj = res["trajectory"]
        c = PITCH_COLORS[pt]

        ax3d.plot(traj[:, 1], traj[:, 2], traj[:, 3], color=c, lw=2.2, label=pt)
        rel_pts.append(traj[0, 1:4])
        plate_pts.append([res["plate_x"], Y_PLATE, res["plate_z"]])

        sx, sz = res["plate_x"] * 100, res["plate_z"] * 100
        rx, rz = med_pitch["plate_x_m"] * 100, med_pitch["plate_z_m"] * 100
        ax2d.plot([sx, rx], [sz, rz], color=c, ls="--", lw=1.3, alpha=0.75)
        ax2d.scatter(sx, sz, color=c, marker="o", s=85, zorder=4, label=f"{pt} 模擬")
        ax2d.scatter(rx, rz, color=c, marker="x", s=85, lw=2.2, zorder=4, label=f"{pt} 實測")

    rel_mean = np.mean(rel_pts, axis=0)
    ax3d.scatter([rel_mean[0]], [rel_mean[1]], [rel_mean[2]], color="black", marker="*", s=140, zorder=5)
    ax3d.text(rel_mean[0], rel_mean[1], rel_mean[2] + 0.10, f"投手放球點\n($y \\approx {rel_mean[1]:.1f}$ m)", fontsize=8.5, ha="center", fontweight="bold")

    # 本壘板／捕手位置標示
    ax3d.plot([-0.216, 0.216, 0.216, -0.216, -0.216], [Y_PLATE]*5, [0.46, 0.46, 1.07, 1.07, 0.46], "k--", lw=1.1, alpha=0.6)
    ax3d.text(0.05, Y_PLATE, 1.16, "本壘板 / 捕手視角 (y = 0.43 m)", fontsize=8.5, ha="center", fontweight="bold")

    ax3d.view_init(elev=18, azim=-55)
    ax3d.set_xlabel("x (m，+x 朝一壘)")
    ax3d.set_ylabel("y (m，往投手方向)")
    ax3d.set_zlabel("z (m，高度)")
    ax3d.set_title("(a) 山本由伸中位數代表球 3D 模擬軌跡")
    ax3d.legend(loc="upper left", fontsize=8.5)

    # 畫示意好球帶框（寬度約 43.2 cm，高度約 46~107 cm）
    ax2d.plot([-21.6, 21.6, 21.6, -21.6, -21.6], [46, 46, 107, 107, 46], "k--", lw=1.1, alpha=0.6, label="好球帶參考框")
    ax2d.set_xlim(-28, 28)
    ax2d.set_xlabel("plate_x (cm，捕手視角 +x 朝一壘)")
    ax2d.set_ylabel("plate_z (cm，離地高度)")
    ax2d.set_title("(b) 中位數代表球進壘點：基準模擬 (○) vs. 實測 (×)")
    ax2d.grid(alpha=0.3)
    ax2d.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8, frameon=True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_yamamoto_3d_trajectories.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_sweeper_comparison(sw_df: pd.DataFrame, df: pd.DataFrame | None = None):
    """圖 4：大谷翔平 vs. 鄧愷威 Sweeper 二階段物理拆解（Gyro Spin + SSW）與指標對比。"""
    setup_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.4), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # 左圖 (a)：二階段物理拆解路徑 (η=1 -> η_opt -> 實測)
    palette = {"ohtani": "#D95F02", "teng": "#1B9E77"}
    markers = {"ohtani": "o", "teng": "s"}

    if df is not None:
        for p in ["ohtani", "teng"]:
            sub = df[(df["pitcher"] == p) & (df["pitch_type"] == "ST") & (df["home_team"] != "COL")]
            ax1.scatter(
                sub["pfx_x_m"] * 100.0, sub["pfx_z_m"] * 100.0,
                s=12, alpha=0.18, color=palette[p], zorder=1,
            )

    for _, r in sw_df.iterrows():
        p = r["pitcher"]
        name = PITCHER_NAMES_ZH[p]
        c = palette[p]
        m = markers[p]

        # 三個階段座標
        x1, z1 = r["sim_pfx_x_eta1_cm"], r["sim_pfx_z_eta1_cm"]
        x2, z2 = r["sim_pfx_x_opt_cm"], r["sim_pfx_z_opt_cm"]
        xr, zr = r["real_pfx_x_cm"], r["real_pfx_z_cm"]

        ax1.scatter(x1, z1, s=110, marker=m, facecolors="white", edgecolor=c, lw=2, zorder=4)
        ax1.scatter(x2, z2, s=110, marker=m, color=c, alpha=0.5, edgecolor="k", lw=1.2, zorder=4)
        ax1.scatter(xr, zr, s=140, marker=m, color=c, edgecolor="k", lw=1.5, zorder=5,
                    label=f"{name} ({r['spin_rpm']:.0f} rpm, {r['spin_axis_deg']:.0f}°)")

        # 階段 1 箭頭：Gyro Spin 修正 (η=1 -> η_opt)
        ax1.annotate("", xy=(x2, z2), xytext=(x1, z1),
                     arrowprops=dict(arrowstyle="->", color=c, ls="--", lw=1.8, shrinkA=6, shrinkB=6))
        # 階段 2 箭頭：SSW 額外位移 (η_opt -> 實測)
        ax1.annotate("", xy=(xr, zr), xytext=(x2, z2),
                     arrowprops=dict(arrowstyle="->", color=c, ls="-", lw=2.2, shrinkA=6, shrinkB=6))

    # 加上階段圖例與動態文字註記
    eta_mean = float(sw_df["eta_opt"].mean())
    ssw_min = float(sw_df["ssw_z_gap_cm"].min())
    ssw_max = float(sw_df["ssw_z_gap_cm"].max())
    ax1.scatter([], [], s=90, marker="o", facecolors="white", edgecolor="gray", lw=2, label="① 純馬格努斯 ($\\eta=1$)")
    ax1.scatter([], [], s=90, marker="o", color="gray", alpha=0.5, edgecolor="k", lw=1, label=f"② 修正 Gyro Spin ($\\eta \\approx {eta_mean:.2f}$)")
    ax1.scatter([], [], s=110, marker="o", color="gray", edgecolor="k", lw=1.5, label="③ 2026 Statcast 實測")

    ax1.text(47.0, -17.0, "① 扣除螺旋自轉\n(Gyro Spin)", fontsize=8.5, ha="center", color="#444444",
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="lightgray", alpha=0.9))
    ax1.text(27.0, -3.5, f"② 非馬格努斯升力\n(SSW +{ssw_min:.1f}~{ssw_max:.1f} cm)", fontsize=8.5, ha="center", color="#B22222",
             bbox=dict(boxstyle="round,pad=0.25", fc="#FFF5F5", ec="#E0A0A0", alpha=0.9))

    ax1.axhline(0, color="gray", lw=0.9, ls=":")
    ax1.set_xlim(18, 60)
    ax1.set_ylim(-38, 22)
    ax1.set_xlabel("水平位移 pfx_x (cm)")
    ax1.set_ylabel("誘導垂直位移 pfx_z (cm)")
    ax1.set_title("(a) Sweeper 二階段物理拆解路徑")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower left", fontsize=7.8, frameon=True)

    # 右圖 (b)：大谷 vs. 鄧愷威核心位移指標並排長條圖
    metrics = ["實測水平\npfx_x", "實測垂直\npfx_z", "馬格努斯垂直\n(η_opt 預測)", "SSW 垂直\n升力落差"]
    o_row = sw_df[sw_df["pitcher"] == "ohtani"].iloc[0]
    t_row = sw_df[sw_df["pitcher"] == "teng"].iloc[0]
    o_vals = [o_row["real_pfx_x_cm"], o_row["real_pfx_z_cm"], o_row["sim_pfx_z_opt_cm"], o_row["ssw_z_gap_cm"]]
    t_vals = [t_row["real_pfx_x_cm"], t_row["real_pfx_z_cm"], t_row["sim_pfx_z_opt_cm"], t_row["ssw_z_gap_cm"]]

    x = np.arange(len(metrics))
    w = 0.35
    b1 = ax2.bar(x - w / 2, o_vals, width=w, color=palette["ohtani"], alpha=0.9, label="大谷翔平 ST")
    b2 = ax2.bar(x + w / 2, t_vals, width=w, color=palette["teng"], alpha=0.9, label="鄧愷威 ST")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            offset = 0.8 if h >= 0 else -0.8
            ax2.text(bar.get_x() + bar.get_width() / 2, h + offset, f"{h:+.1f}",
                     ha="center", va=va, fontsize=8.5, fontweight="bold")

    ax2.axhline(0, color="black", lw=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics, fontsize=8.8)
    ax2.set_ylim(-26, 46)
    ax2.set_ylabel("位移量 (cm)")
    ax2.set_title("(b) 大谷 vs. 鄧愷威 Sweeper 量化對比")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_sweeper_comparison.png", dpi=300)
    plt.close(fig)


def plot_fig5_spin_efficiency(
    eta_df: pd.DataFrame,
    active_compare_df: pd.DataFrame | None = None,
    active_stats: dict | None = None,
):
    """圖 5：各球種最佳等效旋轉效率 η（對照 Savant 官方 Active Spin %）與 RMSE 改善對比。"""
    setup_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2))

    short_names = {
        "yamamoto": "山本",
        "ohtani": "大谷",
        "teng": "鄧愷威",
        "misiorowski": "Misior.",
    }
    labels = [f"{short_names[r['pitcher']]}\n{r['pitch_type']}" for _, r in eta_df.iterrows()]
    x = np.arange(len(labels))
    colors = [PITCH_COLORS.get(r["pitch_type"], "#555555") for _, r in eta_df.iterrows()]

    eta_pct = eta_df["eta_opt"].to_numpy(dtype=float) * 100.0
    has_eta_ci = {"eta_ci_lo", "eta_ci_hi"}.issubset(eta_df.columns)
    if has_eta_ci:
        eta_yerr = np.vstack([
            np.maximum(eta_pct - eta_df["eta_ci_lo"].to_numpy(dtype=float) * 100.0, 0.0),
            np.maximum(eta_df["eta_ci_hi"].to_numpy(dtype=float) * 100.0 - eta_pct, 0.0),
        ])
    else:
        eta_yerr = None

    bars1 = ax1.bar(
        x, eta_pct, color=colors, alpha=0.86,
        yerr=eta_yerr, capsize=3.5, error_kw=dict(ecolor="#222222", lw=1.1),
        label="模型反推 $\\eta_{\\mathrm{eff}}$（含 95% CI）",
    )

    has_active = (
        active_compare_df is not None
        and not active_compare_df.empty
        and "active_spin_pct" in active_compare_df.columns
    )
    if has_active:
        act_lookup = {
            (str(r["pitcher"]), str(r["pitch_type"])): float(r["active_spin_pct"])
            for _, r in active_compare_df.iterrows()
            if pd.notna(r["active_spin_pct"])
        }
        act_vals = [act_lookup.get((str(r["pitcher"]), str(r["pitch_type"])), np.nan) for _, r in eta_df.iterrows()]
        ax1.plot(
            x, act_vals, marker="D", ms=6.8, ls="--", lw=1.3,
            color="#1B365D", mfc="#FFD700", mec="#1B365D", mew=1.3, zorder=6,
            label="Savant 官方 Active Spin (%)",
        )
        for idx_b, (b, av) in enumerate(zip(bars1, act_vals)):
            h = b.get_height()
            cx = b.get_x() + b.get_width() / 2
            # 柱子數值改標於柱內中上部（太矮則標在誤差棒上方），避免與上方官方菱形重疊
            if h >= 22.0:
                ax1.text(cx, h * 0.48, f"{h:.0f}%", ha="center", va="center",
                         fontsize=7.8, color="white", fontweight="bold")
            else:
                top_y = h + (float(eta_yerr[1, idx_b]) if eta_yerr is not None else 0.0)
                ax1.text(cx, top_y + 1.5, f"{h:.0f}%", ha="center", va="bottom",
                         fontsize=7.6, color="#222222", fontweight="bold")
            if np.isfinite(av):
                ax1.text(
                    cx, av + 2.8, f"{av:.0f}%", ha="center", va="bottom",
                    fontsize=7.6, color="#1B365D", fontweight="bold", zorder=7,
                    bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.82),
                )

        if active_stats and np.isfinite(active_stats.get("pearson_r", np.nan)):
            ax1.text(
                0.98, 0.96,
                f"與官方 Active Spin 相關：\nPearson $r = {active_stats['pearson_r']:.2f}$\nSpearman $\\rho_s = {active_stats['spearman_rho']:.2f}$",
                transform=ax1.transAxes, ha="right", va="top", fontsize=7.8,
                bbox=dict(boxstyle="round,pad=0.3", fc="#F7F9FC", ec="#B0C4DE", alpha=0.94),
            )
        ax1.set_ylim(0, 118)
        ax1.legend(loc="upper left", fontsize=7.6, frameon=True)
        ax1.set_title("(a) 模型反推 $\\eta_{\\mathrm{eff}}$ vs. Savant 官方 Active Spin (%)")
    else:
        for idx_b, b in enumerate(bars1):
            h = b.get_height()
            top_y = h + (float(eta_yerr[1, idx_b]) if eta_yerr is not None else 0.0)
            ax1.text(b.get_x() + b.get_width() / 2, top_y + 1.6, f"{h:.0f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax1.set_ylim(0, 108)
        ax1.set_title("(a) 等效旋轉效率 $\\eta_{\\mathrm{eff}}$（含 95% Bootstrap CI）")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("旋轉效率 / Active Spin (%)")
    ax1.grid(axis="y", alpha=0.3)

    w = 0.38
    ax2.bar(x - w / 2, eta_df["rmse_eta1_cm"], width=w, color="#888888", label="基準模型 ($\\eta = 1$)")
    rmse_opt = eta_df["rmse_opt_cm"].to_numpy(dtype=float)
    has_rmse_ci = {"rmse_opt_ci_lo_cm", "rmse_opt_ci_hi_cm"}.issubset(eta_df.columns)
    if has_rmse_ci:
        rmse_yerr = np.vstack([
            np.maximum(rmse_opt - eta_df["rmse_opt_ci_lo_cm"].to_numpy(dtype=float), 0.0),
            np.maximum(eta_df["rmse_opt_ci_hi_cm"].to_numpy(dtype=float) - rmse_opt, 0.0),
        ])
    else:
        rmse_yerr = None
    bars2 = ax2.bar(
        x + w / 2, rmse_opt, width=w, color="#B22222", label="最佳化 $\\eta_{\\mathrm{eff}}$ 後 (95% CI)",
        yerr=rmse_yerr, capsize=3.0, error_kw=dict(ecolor="#222222", lw=1.0),
    )
    for idx_b, b in enumerate(bars2):
        h = b.get_height()
        top_y = h + (float(rmse_yerr[1, idx_b]) if rmse_yerr is not None else 0.0)
        ax2.text(b.get_x() + b.get_width() / 2, top_y + 0.7, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5, color="#B22222", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylim(0, 48)
    ax2.set_ylabel("進壘點 RMSE (cm)")
    ax2.set_title("(b) 導入 $\\eta_{\\mathrm{eff}}$ 前後誤差比較 (殘差反映 SSW)")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_spin_efficiency.png", dpi=300)
    plt.close(fig)


def plot_fig6_environment(env_df: pd.DataFrame, coors_real_df: pd.DataFrame | None = None):
    """圖 6：高海拔空氣密度（含真實 COL 數據對照）與強風 (10 m/s) 對進壘點之偏移影響。"""
    setup_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    pitches = ["山本 FF", "山本 CU", "大谷 ST", "Misiorowski FF"]
    x = np.arange(len(pitches))
    w = 0.34

    # 左圖 (a)：Coors Field (1.010) 相較夏季海平面 (1.170) 的水平與垂直偏移
    coors = env_df[env_df["scenario"] == "Coors Field (1.010)"].set_index("pitch_label").loc[pitches]
    b_dx = ax1.bar(x - w / 2, coors["delta_x_cm"], width=w, color="#FF7F0E", alpha=0.9, label="模擬水平偏移 $\\Delta x$ (+x 朝一壘)")
    b_dz = ax1.bar(x + w / 2, coors["delta_z_cm"], width=w, color="#1F77B4", alpha=0.9, label="模擬垂直偏移 $\\Delta z$ (+z 朝上)")

    for bars in (b_dx, b_dz):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            off = 0.25 if h >= 0 else -0.25
            ax1.text(bar.get_x() + bar.get_width() / 2, h + off, f"{h:+.1f}",
                     ha="center", va=va, fontsize=8.5, fontweight="bold")

    # 疊加 2026 Coors Field 真實 Statcast 對照 (Misiorowski FF, 1場 N=62，含 95% CI)
    if coors_real_df is not None and not coors_real_df.empty:
        m_ff = coors_real_df[(coors_real_df["pitcher"] == "misiorowski") & (coors_real_df["pitch_type"] == "FF")]
        if not m_ff.empty:
            row = m_ff.iloc[0]
            rx, rz = float(row["delta_x_cm"]), float(row["delta_z_cm"])
            n_games = int(row.get("n_col_games", 1))
            z_sc = float(row.get("game_level_z_score", np.nan))
            z_note = f", 場次 $z={z_sc:.1f}\\sigma$" if np.isfinite(z_sc) else ""
            lbl_real = f"2026 COL 實測 ({n_games}場 N={int(row['N_col'])}{z_note})"

            has_ci = {"delta_x_ci_lo_cm", "delta_x_ci_hi_cm", "delta_z_ci_lo_cm", "delta_z_ci_hi_cm"}.issubset(row.index)
            if has_ci:
                yerr_real = np.array([
                    [max(rx - float(row["delta_x_ci_lo_cm"]), 0.0), max(rz - float(row["delta_z_ci_lo_cm"]), 0.0)],
                    [max(float(row["delta_x_ci_hi_cm"]) - rx, 0.0), max(float(row["delta_z_ci_hi_cm"]) - rz, 0.0)],
                ])
                ax1.errorbar(
                    [x[-1] - w / 2, x[-1] + w / 2], [rx, rz], yerr=yerr_real,
                    fmt="D", ms=7.5, mfc="#FFD700", mec="black", mew=1.3,
                    ecolor="#8B5A00", elinewidth=1.4, capsize=4.0, zorder=6, label=lbl_real,
                )
                rx_top = rx + float(yerr_real[1, 0])
                rz_bot = rz - float(yerr_real[0, 1])
            else:
                ax1.scatter(
                    [x[-1] - w / 2, x[-1] + w / 2], [rx, rz],
                    s=85, marker="D", color="#FFD700", edgecolor="black", lw=1.3, zorder=6, label=lbl_real,
                )
                rx_top, rz_bot = rx, rz
            ax1.text(x[-1] - w / 2, rx_top + 0.45, f"實測\n{rx:+.1f}", ha="center", va="bottom",
                     fontsize=7.6, color="#8B5A00", fontweight="bold")
            ax1.text(x[-1] + w / 2, rz_bot - 0.45, f"實測\n{rz:+.1f}", ha="center", va="top",
                     fontsize=7.6, color="#8B5A00", fontweight="bold")

    ax1.axhline(0, color="black", lw=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(pitches, fontsize=9)
    ax1.set_ylim(-13.2, 11.8)
    ax1.set_ylabel("相較非高海拔主場之偏移 (cm)")
    ax1.set_title("(a) 高海拔 Coors Field ($\\rho=1.01$ vs. $1.17$, 套用 $\\eta_{\\mathrm{eff}}$) 與實測對照")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(loc="upper left", fontsize=7.5)

    # 右圖 (b)：10 m/s 順風、逆風、側風對進壘點之總偏移距離
    wind_scs = [
        ("順風 10 m/s", "#2CA02C", "順風 10 m/s"),
        ("逆風 10 m/s", "#B22222", "逆風 10 m/s"),
        ("側風(+x) 10 m/s", "#9467BD", "側風 10 m/s"),
    ]
    w3 = 0.26
    for i, (sc_key, color, lbl) in enumerate(wind_scs):
        sub = env_df[env_df["scenario"] == sc_key].set_index("pitch_label").loc[pitches]
        tot = np.hypot(sub["delta_x_cm"], sub["delta_z_cm"])
        bars = ax2.bar(x + (i - 1) * w3, tot, width=w3, color=color, alpha=0.88, label=lbl)
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.7, f"{h:.1f}",
                     ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(pitches, fontsize=9)
    ax2.set_ylim(0, 47)
    ax2.set_ylabel("總進壘點偏移距離 (cm)")
    ax2.set_title("(b) 10 m/s 強風對各球種之總偏移比較")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_environment_perturbation.png", dpi=300)
    plt.close(fig)


def plot_fig7_tunneling(tun_cu: dict, tun_fs: dict):
    """圖 7：山本由伸共軌效應（FF vs CU 側面、FF vs FS 側面與打者視角三聯圖）。"""
    setup_matplotlib()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.8, 5.2))

    # (a) 側面視角 (y vs z)：FF vs CU
    t_ff = tun_cu["traj_a"]
    t_cu = tun_cu["traj_b"]
    ax1.plot(t_ff[:, 2], t_ff[:, 3] * 100, color=PITCH_COLORS["FF"], lw=2.4, label="四縫線 FF (上旋撐高)")
    ax1.plot(t_cu[:, 2], t_cu[:, 3] * 100, color=PITCH_COLORS["CU"], lw=2.4, label="曲球 CU (下旋急墜)")
    ax1.axvline(Y_DECISION, color="gray", ls="--", lw=1.2, label=f"決策點 y={Y_DECISION:.2f} m")

    ax1.scatter([t_ff[0, 2]], [t_ff[0, 3] * 100], color="black", marker="*", s=120, zorder=5)
    ax1.text(t_ff[0, 2] - 0.3, t_ff[0, 3] * 100 - 11, "相同放球點", fontsize=8.2, fontweight="bold")
    dec_z_cu = tun_cu["dec_pos_a_m"][1] * 100
    ax1.scatter([Y_DECISION], [dec_z_cu], color="black", s=45, zorder=5)
    ax1.annotate(
        f"決策點重疊\n({tun_cu['dist_decision_cm']:.2f} cm)",
        xy=(Y_DECISION, dec_z_cu),
        xytext=(Y_DECISION + 1.4, dec_z_cu - 24),
        fontsize=8.2,
        arrowprops=dict(arrowstyle="->", color="#444444", lw=1.1),
    )

    z_ff_end = t_ff[-1, 3] * 100
    z_cu_end = t_cu[-1, 3] * 100
    ax1.annotate("", xy=(Y_PLATE, z_ff_end), xytext=(Y_PLATE, z_cu_end),
                 arrowprops=dict(arrowstyle="<->", color="#B22222", lw=1.8))
    ax1.text(
        Y_PLATE + 0.55, (z_ff_end + z_cu_end) / 2,
        f"本壘垂直差 {abs(z_ff_end - z_cu_end):.1f} cm\n(本壘總距 {tun_cu['dist_plate_cm']:.1f} cm)",
        fontsize=8.2, color="#B22222", fontweight="bold", ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFF5F5", ec="#E0A0A0", alpha=0.9),
    )

    ax1.invert_xaxis()
    ax1.set_xlabel("距本壘距離 y (m，左為投手 $\\rightarrow$ 右為本壘)")
    ax1.set_ylabel("垂直高度 z (cm，離地高度)")
    ax1.set_title("(a) 側面視角：山本 FF vs. CU")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="lower left", fontsize=8.0)

    # (b) 側面視角 (y vs z)：FF vs FS（完整呈現指叉球急墜分叉）
    t_ff2 = tun_fs["traj_a"]
    t_fs = tun_fs["traj_b"]
    ax2.plot(t_ff2[:, 2], t_ff2[:, 3] * 100, color=PITCH_COLORS["FF"], lw=2.4, label="四縫線 FF")
    ax2.plot(t_fs[:, 2], t_fs[:, 3] * 100, color=PITCH_COLORS["FS"], lw=2.4, label="指叉球 FS (弱上旋下沉)")
    ax2.axvline(Y_DECISION, color="gray", ls="--", lw=1.2, label=f"決策點 y={Y_DECISION:.2f} m")

    ax2.scatter([t_ff2[0, 2]], [t_ff2[0, 3] * 100], color="black", marker="*", s=120, zorder=5)
    dec_z_fs = tun_fs["dec_pos_a_m"][1] * 100
    ax2.scatter([Y_DECISION], [dec_z_fs], color="black", s=45, zorder=5)
    y_mid_pre = 0.5 * (t_ff2[0, 2] + Y_DECISION)
    z_mid_pre = 0.5 * (t_ff2[0, 3] * 100 + dec_z_fs)
    ax2.text(
        y_mid_pre, z_mid_pre - 22.0,
        f"自然共放球分離倍率 {tun_fs['separation_ratio']:.2f}×\n(剩餘 {tun_fs['remaining_time_b_ms']:.1f} ms 急遽下墜)",
        fontsize=8.1, ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="lightgray", alpha=0.92),
    )

    z_ff2_end = t_ff2[-1, 3] * 100
    z_fs_end = t_fs[-1, 3] * 100
    ax2.annotate("", xy=(Y_PLATE, z_ff2_end), xytext=(Y_PLATE, z_fs_end),
                 arrowprops=dict(arrowstyle="<->", color="#2CA02C", lw=1.8))
    ax2.text(
        Y_PLATE + 0.55, z_fs_end - 8.5,
        f"本壘垂直差 {abs(z_ff2_end - z_fs_end):.1f} cm\n(本壘總距 {tun_fs['dist_plate_cm']:.1f} cm)",
        fontsize=8.2, color="#2CA02C", fontweight="bold", ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.25", fc="#F3FAF3", ec="#98D098", alpha=0.92),
    )

    ax2.set_ylim(ax1.get_ylim())
    ax2.invert_xaxis()
    ax2.set_xlabel("距本壘距離 y (m，左為投手 $\\rightarrow$ 右為本壘)")
    ax2.set_ylabel("垂直高度 z (cm，離地高度)")
    ax2.set_title("(b) 側面視角：山本 FF vs. FS")
    ax2.grid(alpha=0.3)
    ax2.legend(loc="lower left", fontsize=8.0)

    # (c) 打者視角 (x vs z)：放球點 -> 決策點 -> 本壘板投影軌跡
    ax3.plot([-21.6, 21.6, 21.6, -21.6, -21.6], [46, 46, 107, 107, 46], "k--", lw=1.0, alpha=0.55, label="好球帶參考框")
    for tr, color, lbl in [
        (t_ff, PITCH_COLORS["FF"], "FF 四縫線"),
        (t_fs, PITCH_COLORS["FS"], "FS 指叉球"),
        (t_cu, PITCH_COLORS["CU"], "CU 曲球"),
    ]:
        ax3.plot(tr[:, 1] * 100, tr[:, 3] * 100, color=color, lw=2.2, label=lbl)
        ax3.scatter([tr[-1, 1] * 100], [tr[-1, 3] * 100], color=color, s=55, edgecolor="k", lw=0.9, zorder=5)

    ax3.scatter([t_ff[0, 1] * 100], [t_ff[0, 3] * 100], color="black", marker="*", s=120, zorder=6, label="共用放球點")
    ax3.scatter([tun_cu["dec_pos_a_m"][0] * 100], [tun_cu["dec_pos_a_m"][1] * 100], color="black", s=50, zorder=6, label="共同決策點")
    ax3.set_xlabel("水平位置 x (cm，捕手視角 +x 朝一壘)")
    ax3.set_ylabel("垂直高度 z (cm，離地高度)")
    ax3.set_title("(c) 打者視角軌跡投影 (x vs. z)")
    ax3.grid(alpha=0.3)
    ax3.legend(loc="lower left", fontsize=7.8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig7_yamamoto_tunneling.png", dpi=300)
    plt.close(fig)


def plot_fig8_empirical_cd(
    cd_valid_df: pd.DataFrame, cd_summary_df: pd.DataFrame, cd_stats: dict
):
    """圖 8：由 2026 Statcast 實測減速度反推阻力係數 C_d 與轉速比 S 之關係。"""
    setup_matplotlib()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # 左圖 (a)：實測反推 C_d vs 總無因次旋轉參數 S = R * omega / v
    for pt, grp in cd_valid_df.groupby("pitch_type"):
        c = PITCH_COLORS.get(str(pt), "#777777")
        ax1.scatter(
            grp["S_total"], grp["Cd_est"],
            s=8, alpha=0.18, color=c, edgecolors="none", label=f"{pt} (N={len(grp)})",
        )

    s_line = np.linspace(float(cd_valid_df["S_total"].quantile(0.01)), float(cd_valid_df["S_total"].quantile(0.99)), 100)
    cd_fit = cd_stats["slope_cd_S"] * s_line + cd_stats["intercept_cd_S"]
    ax1.plot(s_line, cd_fit, color="#111111", lw=2.2, label=f"線性趨勢 ($r={cd_stats['r_cd_S']:+.2f}$)")
    ax1.axhline(0.346, color="#B22222", ls="--", lw=1.4, label="模型基準常數 $C_d = 0.346$")
    ax1.axhline(cd_stats["cd_median"], color="#1F77B4", ls=":", lw=1.5, label=f"實測中位數 $C_d = {cd_stats['cd_median']:.3f}$")

    ax1.text(
        0.03, 0.96,
        (
            f"有效樣本 N = {cd_stats['n_valid']:,}（非 COL）\n"
            f"中位數 = {cd_stats['cd_median']:.3f}（IQR {cd_stats['cd_q25']:.3f}–{cd_stats['cd_q75']:.3f}）\n"
            f"與轉速比 $S$ 相關 $r = {cd_stats['r_cd_S']:+.3f}$\n"
            f"與球速 $|v|$ 相關 $r = {cd_stats['r_cd_speed']:+.3f}$"
        ),
        transform=ax1.transAxes, fontsize=8.0, va="top",
        bbox=dict(boxstyle="round,pad=0.32", fc="#F7F9FC", ec="#B0C4DE", alpha=0.94),
    )
    ax1.set_ylim(0.22, 0.46)
    ax1.set_xlabel("總無因次旋轉參數 $S = R\\omega / |v|$")
    ax1.set_ylabel("實測反推阻力係數 $C_{d,\\mathrm{est}}$")
    ax1.set_title("(a) 實測阻力係數 $C_d$ 隨旋轉參數 $S$ 變化趨勢")
    ax1.grid(alpha=0.28)
    ax1.legend(loc="lower right", fontsize=7.4, ncol=2, frameon=True)

    # 右圖 (b)：10 個主力球種反推 C_d 中位數與 IQR
    short_names = {
        "yamamoto": "山本",
        "ohtani": "大谷",
        "teng": "鄧愷威",
        "misiorowski": "Misior.",
    }
    focus_pairs = [
        ("yamamoto", "CU"), ("ohtani", "CU"), ("teng", "SI"), ("teng", "FF"),
        ("misiorowski", "FF"), ("teng", "ST"), ("yamamoto", "FF"),
        ("ohtani", "ST"), ("ohtani", "FF"), ("yamamoto", "FS"),
        ("misiorowski", "SL"), ("yamamoto", "FC"),
    ]
    sub_rows = []
    for p, pt in focus_pairs:
        hit = cd_summary_df[(cd_summary_df["pitcher"] == p) & (cd_summary_df["pitch_type"] == pt)]
        if not hit.empty:
            sub_rows.append(hit.iloc[0])
    sub_df = pd.DataFrame(sub_rows).sort_values("Cd_median", ascending=True).reset_index(drop=True)

    y_pos = np.arange(len(sub_df))
    labels = [f"{short_names[r['pitcher']]} {r['pitch_type']}" for _, r in sub_df.iterrows()]
    colors = [PITCH_COLORS.get(str(r["pitch_type"]), "#555555") for _, r in sub_df.iterrows()]
    meds = sub_df["Cd_median"].to_numpy(dtype=float)
    xerr = np.vstack([
        np.maximum(meds - sub_df["Cd_q25"].to_numpy(dtype=float), 0.0),
        np.maximum(sub_df["Cd_q75"].to_numpy(dtype=float) - meds, 0.0),
    ])

    ax2.axvline(0.346, color="#B22222", ls="--", lw=1.4, label="模型常數 $C_d = 0.346$")
    ax2.axvline(cd_stats["cd_median"], color="#1F77B4", ls=":", lw=1.4, label=f"全體中位數 ({cd_stats['cd_median']:.3f})")
    for i in range(len(sub_df)):
        ax2.errorbar(
            meds[i], y_pos[i], xerr=[[xerr[0, i]], [xerr[1, i]]],
            fmt="o", color=colors[i], ecolor=colors[i], ms=6.8,
            elinewidth=2.0, capsize=3.5, zorder=4,
        )
        ax2.text(meds[i] + xerr[1, i] + 0.004, y_pos[i], f"{meds[i]:.3f}", va="center", ha="left", fontsize=7.8, fontweight="bold")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=8.5)
    ax2.set_xlim(0.26, 0.415)
    ax2.set_xlabel("實測反推阻力係數 $C_d$（點：中位數，誤差棒：IQR）")
    ax2.set_title("(b) 主力球種實測 $C_d$ 分布對比（高轉速曲球 > 滑球/卡特）")
    ax2.grid(axis="x", alpha=0.28)
    ax2.legend(loc="lower right", fontsize=8.0, frameon=True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig8_empirical_cd.png", dpi=300)
    plt.close(fig)
