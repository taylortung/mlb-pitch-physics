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
    analytic_projectile,
    simulate_pitch,
    spin_axis_to_vector,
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
    """圖 1：驗證 A（無阻力無旋轉拋體解析解）與 3D 速球 Euler vs. RK4 步長收斂對數圖。"""
    setup_matplotlib()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    lim = verify_analytic_limits()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    # 左圖：驗證 A 無阻力無旋轉拋體解析解 vs RK4
    env_vac = Environment(cd=0.0, use_magnus=False, use_gravity=True)
    s0_vac = np.array([-0.5, 16.5, 1.8, 0.5, -42.0, -1.0], dtype=float)
    t_exact = (Y_PLATE - s0_vac[1]) / s0_vac[4]
    t_dense = np.linspace(0.0, t_exact, 200)
    pos_exact = analytic_projectile(t_dense, s0_vac[:3], s0_vac[3:])

    res_vis = simulate_pitch(s0_vac, np.zeros(3), env=env_vac, method="rk4", dt=0.02, compute_pfx=False)
    traj_vis = res_vis["trajectory"]

    ax1.plot(t_dense, pos_exact[:, 2], "k-", lw=2.2, label="解析解 $z(t)=z_0+v_{z0}t-\\frac{1}{2}gt^2$")
    ax1.plot(traj_vis[:, 0], traj_vis[:, 3], "o", color="#B22222", ms=5.0, label="RK4 數值解 ($\\Delta t=0.02$ s)")
    ax1.text(
        0.03, 0.04,
        (
            f"驗證 A（無阻力無旋轉拋體，$\\Delta t=10^{{-3}}$ s）：\n"
            f"• 本壘進壘位置總誤差 = {lim['proj_err_norm_m']:.3e} m\n"
            f"• 終止求根殘差 |y - y_plate| = {abs(lim['proj_root_residual_m']):.2e} m\n"
            f"• 3D 速球 RK4 ($10^{{-3}}$ vs. $10^{{-5}}$ s) = {lim['ff3d_err_dt1e3_m']:.2e} m"
        ),
        transform=ax1.transAxes, fontsize=9.2, va="bottom",
        bbox=dict(boxstyle="round,pad=0.38", fc="#F7F9FC", ec="#B0C4DE", alpha=0.95),
    )
    ax1.set_xlim(-0.01, t_exact + 0.015)
    ax1.set_ylim(0.45, 1.94)
    ax1.set_xlabel("飛行時間 t (s)", fontsize=11.5)
    ax1.set_ylabel("垂直高度 z (m)", fontsize=11.5)
    ax1.set_title("(a) 驗證 A：無阻力無旋轉拋體解析解與 RK4 對照", fontsize=12.2, fontweight="bold")
    ax1.tick_params(labelsize=10.5)
    ax1.grid(alpha=0.3)
    ax1.legend(loc="upper right", fontsize=9.6, frameon=True)

    # 右圖：3D 完整四縫線速球雙對數步長收斂圖
    ax2.loglog(lim["ff3d_dts"], lim["ff3d_errs_euler"], "s--", color="#1F77B4", ms=5.5,
               label=f"3D 速球 Euler (斜率 {lim['ff3d_slope_euler']:.2f})")
    ax2.loglog(lim["ff3d_dts"], lim["ff3d_errs_rk4"], "o-", color="#B22222", ms=5.5,
               label=f"3D 速球 RK4 (斜率 {lim['ff3d_slope_rk4']:.2f})")

    # 理論斜率參考虛線 O(dt) 與 O(dt^4)
    dt_ref = np.array([1e-3, 0.06])
    ax2.loglog(dt_ref, 1.1 * dt_ref, color="#777777", ls="--", lw=1.1, alpha=0.65, label="$O(\\Delta t)$ / $O(\\Delta t^4)$ 參考斜率")
    ax2.loglog(dt_ref, 2.2e-3 * (dt_ref ** 4), color="#777777", ls="--", lw=1.1, alpha=0.65)

    ax2.axhline(1e-14, color="#999999", ls="-.", lw=1.0, alpha=0.7)
    ax2.text(1.45e-3, 1.5e-15, "float64 浮點捨入下限 (~$10^{-14}$ m)", fontsize=8.8, color="#555555", ha="left", va="bottom")
    ax2.axvline(1e-3, color="gray", ls=":", lw=1.4, label="正式選用步長 $\\Delta t=10^{-3}$ s")

    pow_fmt = FuncFormatter(lambda v, _: f"$10^{{{int(round(np.log10(v)))}}}$" if v > 0 else "")
    ax2.xaxis.set_major_formatter(pow_fmt)
    ax2.yaxis.set_major_formatter(pow_fmt)
    ax2.set_xlim(4e-4, 0.12)
    ax2.set_ylim(5e-16, 1.0)
    ax2.set_xlabel("時間步長 $\\Delta t$ (s)", fontsize=11.5)
    ax2.set_ylabel("本壘進壘位置數值誤差 (m)", fontsize=11.5)
    ax2.set_title("(b) 3D 速球 Euler vs. RK4 步長收斂階數比較", fontsize=12.2, fontweight="bold")
    ax2.tick_params(labelsize=10.5)
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(loc="lower right", fontsize=9.2, frameon=True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_numerical_validation.png", dpi=300)
    plt.close(fig)


def plot_fig2_statcast_overview(df: pd.DataFrame):
    """圖 2：2026 四位投手球種實測位移 (pfx_x vs pfx_z) 總覽。"""
    setup_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 8.6), sharex=True, sharey=True)
    order = ["yamamoto", "ohtani", "teng", "misiorowski"]

    for ax, pitcher in zip(axes.flat, order):
        sub = df[(df["pitcher"] == pitcher) & (df["home_team"] != "COL")]
        for pt, grp in sub.groupby("pitch_type"):
            color = PITCH_COLORS.get(pt, "#555555")
            ax.scatter(
                grp["pfx_x_m"] * 100.0, grp["pfx_z_m"] * 100.0,
                s=14, alpha=0.45, color=color, label=f"{pt} (N={len(grp)})",
            )
        ax.axhline(0, color="gray", lw=0.9, ls="--")
        ax.axvline(0, color="gray", lw=0.9, ls="--")
        ax.set_title(f"{PITCHER_NAMES_ZH[pitcher]} (2026 實測)", fontsize=13.5, fontweight="bold")
        ax.tick_params(labelsize=11.5)
        ax.grid(alpha=0.25)
        ax.legend(
            loc="best", fontsize=10.2, markerscale=1.6,
            frameon=True, framealpha=0.90, handletextpad=0.35, labelspacing=0.25,
        )

    fig.supxlabel("水平位移 pfx_x (cm，捕手視角 +x 朝一壘)", fontsize=13.5, fontweight="bold")
    fig.supylabel("誘導垂直位移 pfx_z (cm)", fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_statcast_overview.png", dpi=300)
    plt.close(fig)


def plot_fig3_yamamoto_3d(df: pd.DataFrame):
    """圖 3：山本由伸代表球種 3D 軌跡與本壘板進壘點對照。"""
    setup_matplotlib()
    fig = plt.figure(figsize=(12.4, 5.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.08, 1.0], wspace=0.42)
    ax3d = fig.add_subplot(gs[0, 0], projection="3d")
    ax2d = fig.add_subplot(gs[0, 1])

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

        ax3d.plot(traj[:, 1], traj[:, 2], traj[:, 3], color=c, lw=2.5, label=pt)
        rel_pts.append(traj[0, 1:4])
        plate_pts.append([res["plate_x"], Y_PLATE, res["plate_z"]])

        sx, sz = res["plate_x"] * 100, res["plate_z"] * 100
        rx, rz = med_pitch["plate_x_m"] * 100, med_pitch["plate_z_m"] * 100
        ax2d.plot([sx, rx], [sz, rz], color=c, ls="--", lw=1.6, alpha=0.80)
        ax2d.scatter(sx, sz, color=c, marker="o", s=105, zorder=4, label=f"{pt} 模擬")
        ax2d.scatter(rx, rz, color=c, marker="x", s=105, lw=2.5, zorder=4, label=f"{pt} 實測")

    rel_mean = np.mean(rel_pts, axis=0)
    ax3d.scatter([rel_mean[0]], [rel_mean[1]], [rel_mean[2]], color="black", marker="*", s=160, zorder=5)
    ax3d.text(rel_mean[0], rel_mean[1], rel_mean[2] + 0.16, f"投手放球點\n($y \\approx {rel_mean[1]:.1f}$ m)", fontsize=10.2, ha="center", va="bottom", fontweight="bold")

    # 本壘板／捕手位置標示（放於好球帶右側空白處，避免遮擋軌跡線）
    ax3d.plot([-0.216, 0.216, 0.216, -0.216, -0.216], [Y_PLATE]*5, [0.46, 0.46, 1.07, 1.07, 0.46], "k--", lw=1.2, alpha=0.65)
    ax3d.text(
        0.26, Y_PLATE, 0.78, f"本壘中央／捕手視角\n(y = {Y_PLATE:.2f} m)",
        fontsize=9.8, ha="left", va="center", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="none", alpha=0.82),
    )

    ax3d.view_init(elev=18, azim=-55)
    ax3d.set_xlabel("x (m，+x 朝一壘)", fontsize=11.0, labelpad=6)
    ax3d.set_ylabel("y (m，往投手方向)", fontsize=11.0, labelpad=6)
    ax3d.set_zlabel("z (m，高度)", fontsize=11.0, labelpad=6)
    ax3d.tick_params(labelsize=9.8)
    ax3d.set_title("(a) 山本由伸中位數代表球 3D 模擬軌跡", fontsize=12.6, fontweight="bold")
    ax3d.legend(loc="upper left", fontsize=10.2, frameon=True)

    # 畫示意好球帶框（寬度約 43.2 cm，高度約 46~107 cm）
    ax2d.plot([-21.6, 21.6, 21.6, -21.6, -21.6], [46, 46, 107, 107, 46], "k--", lw=1.3, alpha=0.65, label="好球帶參考框")
    ax2d.set_xlim(-28, 28)
    ax2d.set_ylim(40, 128)
    ax2d.set_xlabel("plate_x (cm，捕手視角 +x 朝一壘)", fontsize=12.0)
    ax2d.set_ylabel("plate_z (cm，離地高度)", fontsize=12.0)
    ax2d.tick_params(labelsize=11.0)
    ax2d.set_title("(b) 中位數代表球進壘點：模擬 (○) vs. 實測 (×)", fontsize=12.6, fontweight="bold")
    ax2d.grid(alpha=0.3)
    ax2d.legend(
        loc="upper center", ncol=3, fontsize=9.6, frameon=True,
        framealpha=0.94, handletextpad=0.3, columnspacing=0.8, labelspacing=0.28,
    )

    fig.savefig(FIG_DIR / "fig3_yamamoto_3d_trajectories.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_sweeper_comparison(sw_df: pd.DataFrame, df: pd.DataFrame | None = None):
    """圖 4：大谷翔平 vs. 鄧愷威 Sweeper 二階段物理拆解（Gyro Spin + SSW）與指標對比。"""
    setup_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.3), gridspec_kw={"width_ratios": [1.22, 1.0]})

    # 左圖 (a)：二階段物理拆解路徑 (η_eff=1 -> η_opt -> 實測)
    palette = {"ohtani": "#D95F02", "teng": "#1B9E77"}
    markers = {"ohtani": "o", "teng": "s"}

    if df is not None:
        for p in ["ohtani", "teng"]:
            sub = df[(df["pitcher"] == p) & (df["pitch_type"] == "ST") & (df["home_team"] != "COL")]
            ax1.scatter(
                sub["pfx_x_m"] * 100.0, sub["pfx_z_m"] * 100.0,
                s=14, alpha=0.18, color=palette[p], zorder=1,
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

        ax1.scatter(x1, z1, s=120, marker=m, facecolors="white", edgecolor=c, lw=2.2, zorder=4)
        ax1.scatter(x2, z2, s=120, marker=m, color=c, alpha=0.5, edgecolor="k", lw=1.3, zorder=4)
        ax1.scatter(xr, zr, s=150, marker=m, color=c, edgecolor="k", lw=1.6, zorder=5,
                    label=f"{name} ({r['spin_rpm']:.0f} rpm, {r['spin_axis_deg']:.1f}°)")

        # 階段 1 箭頭：模型等效旋轉縮放 (η_eff=1 -> η_opt)
        ax1.annotate("", xy=(x2, z2), xytext=(x1, z1),
                     arrowprops=dict(arrowstyle="->", color=c, ls="--", lw=2.0, shrinkA=6, shrinkB=6))
        # 階段 2 箭頭：描述性 PFX 位移差 (η_opt -> 實測)
        ax1.annotate("", xy=(xr, zr), xytext=(x2, z2),
                     arrowprops=dict(arrowstyle="->", color=c, ls="-", lw=2.4, shrinkA=6, shrinkB=6))

    # 加上階段圖例與動態文字註記
    eta_mean = float(sw_df["eta_opt"].mean())
    ssw_min = float(sw_df["ssw_z_gap_cm"].min())
    ssw_max = float(sw_df["ssw_z_gap_cm"].max())
    ax1.scatter([], [], s=95, marker="o", facecolors="white", edgecolor="gray", lw=2, label="① 純馬格努斯基準 ($\\eta_{\\mathrm{eff}}=1$)")
    ax1.scatter([], [], s=95, marker="o", color="gray", alpha=0.5, edgecolor="k", lw=1, label=f"② 樣本內等效縮放 ($\\eta_{{\\mathrm{{eff}}}} \\approx {eta_mean:.2f}$)")
    ax1.scatter([], [], s=115, marker="o", color="gray", edgecolor="k", lw=1.5, label="③ 2026 Statcast 實測 PFX")

    ax1.text(47.2, -16.5, "① 模型等效縮放\n(縮減有效旋轉)", fontsize=10.4, ha="center", color="#333333",
             bbox=dict(boxstyle="round,pad=0.30", fc="white", ec="lightgray", alpha=0.94))
    ax1.text(28.5, -2.5, f"② 描述性垂直 PFX 位移差\n(實測 - 反事實 +{ssw_min:.1f}~{ssw_max:.1f} cm)", fontsize=10.0, ha="center", color="#B22222",
             bbox=dict(boxstyle="round,pad=0.30", fc="#FFF5F5", ec="#E0A0A0", alpha=0.94))

    ax1.axhline(0, color="gray", lw=0.9, ls=":")
    ax1.set_xlim(18, 60)
    ax1.set_ylim(-38, 22)
    ax1.set_xlabel("水平位移 pfx_x (cm)", fontsize=12.4)
    ax1.set_ylabel("垂直位移 pfx_z (cm)", fontsize=12.4)
    ax1.set_title("(a) Sweeper 模型反事實與實測 PFX 路徑對比", fontsize=12.8, fontweight="bold")
    ax1.tick_params(labelsize=11.2)
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower left", fontsize=9.6, frameon=True, framealpha=0.94, labelspacing=0.28)

    # 右圖 (b)：大谷 vs. 鄧愷威核心位移指標並排長條圖
    metrics = ["實測水平\npfx_x", "實測垂直\npfx_z", "模型反事實垂直\n(η_eff 模擬)", "描述性 PFX\n垂直位移差"]
    o_row = sw_df[sw_df["pitcher"] == "ohtani"].iloc[0]
    t_row = sw_df[sw_df["pitcher"] == "teng"].iloc[0]
    o_vals = [o_row["real_pfx_x_cm"], o_row["real_pfx_z_cm"], o_row["sim_pfx_z_opt_cm"], o_row["ssw_z_gap_cm"]]
    t_vals = [t_row["real_pfx_x_cm"], t_row["real_pfx_z_cm"], t_row["sim_pfx_z_opt_cm"], t_row["ssw_z_gap_cm"]]

    x = np.arange(len(metrics))
    w = 0.36
    b1 = ax2.bar(x - w / 2, o_vals, width=w, color=palette["ohtani"], alpha=0.9, label="大谷翔平 ST")
    b2 = ax2.bar(x + w / 2, t_vals, width=w, color=palette["teng"], alpha=0.9, label="鄧愷威 ST")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            offset = 0.9 if h >= 0 else -0.9
            ax2.text(bar.get_x() + bar.get_width() / 2, h + offset, f"{h:+.1f}",
                     ha="center", va=va, fontsize=10.6, fontweight="bold")

    ax2.axhline(0, color="black", lw=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics, fontsize=10.6)
    ax2.set_ylim(-27, 48)
    ax2.set_ylabel("位移量 (cm)", fontsize=12.4)
    ax2.set_title("(b) 大谷 vs. 鄧愷威 Sweeper 量化對比", fontsize=12.8, fontweight="bold")
    ax2.tick_params(axis="y", labelsize=11.2)
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(loc="upper right", fontsize=10.6, frameon=True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_sweeper_comparison.png", dpi=300)
    plt.close(fig)


def plot_fig6_environment(env_df: pd.DataFrame):
    """圖 6：基準模型（η_eff=1）純物理環境敏感度模擬（代表性高海拔低密度與 10 m/s 強風）。"""
    setup_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2))

    pitches = ["山本 FF", "山本 CU", "大谷 ST", "Misiorowski FF"]
    pitches_lbl = ["山本 FF", "山本 CU", "大谷 ST", "Misior.\nFF"]
    x = np.arange(len(pitches))
    w = 0.35

    # 左圖 (a)：代表性高海拔低密度情境 (1.010) 相較夏季基準 (1.170) 的水平與垂直偏移
    coors = env_df[env_df["scenario"] == "Coors Field (1.010)"].set_index("pitch_label").loc[pitches]
    b_dx = ax1.bar(x - w / 2, coors["delta_x_cm"], width=w, color="#FF7F0E", alpha=0.9, label="模擬水平偏移 $\\Delta x$ (+x 朝一壘)")
    b_dz = ax1.bar(x + w / 2, coors["delta_z_cm"], width=w, color="#1F77B4", alpha=0.9, label="模擬垂直偏移 $\\Delta z$ (+z 朝上)")

    for bars in (b_dx, b_dz):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            off = 0.30 if h >= 0 else -0.30
            ax1.text(bar.get_x() + bar.get_width() / 2, h + off, f"{h:+.1f}",
                     ha="center", va=va, fontsize=10.6, fontweight="bold")

    ax1.axhline(0, color="black", lw=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(pitches_lbl, fontsize=11.0)
    y_lo = min(-9.5, float(min(coors["delta_x_cm"].min(), coors["delta_z_cm"].min())) - 2.8)
    y_hi = max(11.5, float(max(coors["delta_x_cm"].max(), coors["delta_z_cm"].max())) + 4.4)
    ax1.set_ylim(y_lo, y_hi)
    ax1.set_ylabel("相較夏季基準之模擬進壘偏移 (cm)", fontsize=12.2)
    ax1.set_title("(a) 低密度情境 ($\\rho=1.01$ vs. $1.17$ kg/m$^3$, $\\eta_{\\mathrm{eff}}=1$)", fontsize=12.4, fontweight="bold")
    ax1.tick_params(axis="y", labelsize=11.2)
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(loc="upper left", fontsize=10.4, frameon=True)

    # 右圖 (b)：10 m/s 順風、逆風、側風對進壘點之總偏移距離
    wind_scs = [
        ("順風 10 m/s", "#2CA02C", "順風 10 m/s"),
        ("逆風 10 m/s", "#B22222", "逆風 10 m/s"),
        ("側風(+x) 10 m/s", "#9467BD", "側風 10 m/s"),
    ]
    w3 = 0.27
    max_tot = 0.0
    for i, (sc_key, color, lbl) in enumerate(wind_scs):
        sub = env_df[env_df["scenario"] == sc_key].set_index("pitch_label").loc[pitches]
        tot = np.hypot(sub["delta_x_cm"], sub["delta_z_cm"])
        max_tot = max(max_tot, float(tot.max()))
        bars = ax2.bar(x + (i - 1) * w3, tot, width=w3, color=color, alpha=0.88, label=lbl)
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}",
                     ha="center", va="bottom", fontsize=10.2, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(pitches_lbl, fontsize=11.0)
    ax2.set_ylim(0, max(50.0, max_tot * 1.24))
    ax2.set_ylabel("總進壘點偏移距離 (cm)", fontsize=12.2)
    ax2.set_title("(b) 10 m/s 強風對各球種之總偏移比較 ($\\eta_{\\mathrm{eff}}=1$)", fontsize=12.4, fontweight="bold")
    ax2.tick_params(axis="y", labelsize=11.2)
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(loc="upper right", fontsize=10.6, frameon=True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_environment_perturbation.png", dpi=300)
    plt.close(fig)


def plot_fig7_tunneling(tun_cu: dict, tun_fs: dict):
    """圖 7：山本由伸「自然共放球」共軌效應三聯圖（FF vs CU、FF vs FS 側面與正面投影，無最佳化）。"""
    setup_matplotlib()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.4, 5.2))

    # (a) 側面視角 (y vs z)：FF vs CU（自然共放球）
    t_ff = tun_cu["traj_a"]
    t_cu_nat = tun_cu["traj_b"]
    ax1.plot(t_ff[:, 2], t_ff[:, 3] * 100, color=PITCH_COLORS["FF"], lw=2.8, label="四縫線 FF (後旋)")
    ax1.plot(t_cu_nat[:, 2], t_cu_nat[:, 3] * 100, color=PITCH_COLORS["CU"], lw=2.8, label="曲球 CU (自然共放球)")
    ax1.axvline(Y_DECISION, color="gray", ls="--", lw=1.5, label=f"決策面 y={Y_DECISION:.2f} m")

    ax1.scatter([t_ff[0, 2]], [t_ff[0, 3] * 100], color="black", marker="*", s=155, zorder=5)
    ax1.text(t_ff[0, 2] - 0.25, t_ff[0, 3] * 100 - 18.0, "共用放球點", fontsize=10.6, fontweight="bold", ha="left")
    dec_z_ff = tun_cu["dec_pos_a_m"][1] * 100
    dec_z_cu_nat = tun_cu["dec_pos_b_m"][1] * 100
    ax1.scatter([Y_DECISION, Y_DECISION], [dec_z_ff, dec_z_cu_nat], color=[PITCH_COLORS["FF"], PITCH_COLORS["CU"]], s=56, edgecolor="k", lw=1.0, zorder=5)
    rem_cu_nat = tun_cu["remaining_time_b_ms"]
    ax1.text(
        0.52 * (t_ff[0, 2] + Y_DECISION), min(dec_z_ff, dec_z_cu_nat) - 31.0,
        f"自然分離 {tun_cu['separation_ratio']:.2f}×\n({tun_cu['dist_decision_cm']:.1f} → {tun_cu['dist_plate_cm']:.1f} cm\nCU 剩餘 {rem_cu_nat:.1f} ms)",
        fontsize=10.2, ha="center",
        bbox=dict(boxstyle="round,pad=0.30", fc="white", ec="lightgray", alpha=0.95),
    )

    z_ff_end = t_ff[-1, 3] * 100
    z_cu_end = t_cu_nat[-1, 3] * 100
    ax1.annotate("", xy=(Y_PLATE, z_ff_end), xytext=(Y_PLATE, z_cu_end),
                 arrowprops=dict(arrowstyle="<->", color="#1F77B4", lw=2.2))
    ax1.text(
        Y_PLATE + 0.55, (z_ff_end + z_cu_end) / 2,
        f"垂直差 {abs(z_ff_end - z_cu_end):.1f} cm\n(總距 {tun_cu['dist_plate_cm']:.1f} cm)",
        fontsize=10.3, color="#1F77B4", fontweight="bold", ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.28", fc="#F2F7FC", ec="#99BBE0", alpha=0.95),
    )

    ax1.invert_xaxis()
    ax1.set_xlabel("距本壘距離 y (m，左投手 $\\rightarrow$ 右本壘)", fontsize=11.6)
    ax1.set_ylabel("垂直高度 z (cm，離地高度)", fontsize=11.6)
    ax1.set_title("(a) 側面：山本 FF vs. CU", fontsize=12.4, fontweight="bold")
    ax1.tick_params(labelsize=10.8)
    ax1.grid(alpha=0.3)
    ax1.legend(loc="lower left", fontsize=10.0, frameon=True)

    # (b) 側面視角 (y vs z)：FF vs FS（自然共放球）
    t_ff2 = tun_fs["traj_a"]
    t_fs_nat = tun_fs["traj_b"]
    ax2.plot(t_ff2[:, 2], t_ff2[:, 3] * 100, color=PITCH_COLORS["FF"], lw=2.8, label="四縫線 FF")
    ax2.plot(t_fs_nat[:, 2], t_fs_nat[:, 3] * 100, color=PITCH_COLORS["FS"], lw=2.8, label="指叉球 FS (自然共放球)")
    ax2.axvline(Y_DECISION, color="gray", ls="--", lw=1.5, label=f"決策面 y={Y_DECISION:.2f} m")

    ax2.scatter([t_ff2[0, 2]], [t_ff2[0, 3] * 100], color="black", marker="*", s=155, zorder=5)
    dec_z_fs_a = tun_fs["dec_pos_a_m"][1] * 100
    dec_z_fs_b = tun_fs["dec_pos_b_m"][1] * 100
    ax2.scatter([Y_DECISION, Y_DECISION], [dec_z_fs_a, dec_z_fs_b], color=[PITCH_COLORS["FF"], PITCH_COLORS["FS"]], s=56, edgecolor="k", lw=1.0, zorder=5)
    y_mid_pre = 0.52 * (t_ff2[0, 2] + Y_DECISION)
    z_mid_pre = 0.5 * (t_ff2[0, 3] * 100 + dec_z_fs_a)
    rem_fs_nat = tun_fs["remaining_time_b_ms"]
    ax2.text(
        y_mid_pre, z_mid_pre - 30.0,
        f"自然分離 {tun_fs['separation_ratio']:.2f}×\n({tun_fs['dist_decision_cm']:.1f} → {tun_fs['dist_plate_cm']:.1f} cm\nFS 剩餘 {rem_fs_nat:.1f} ms)",
        fontsize=10.2, ha="center",
        bbox=dict(boxstyle="round,pad=0.30", fc="white", ec="lightgray", alpha=0.95),
    )

    z_ff2_end = t_ff2[-1, 3] * 100
    z_fs_end = t_fs_nat[-1, 3] * 100
    ax2.annotate("", xy=(Y_PLATE, z_ff2_end), xytext=(Y_PLATE, z_fs_end),
                 arrowprops=dict(arrowstyle="<->", color="#2CA02C", lw=2.2))
    ax2.text(
        Y_PLATE + 0.55, z_fs_end - 9.5,
        f"垂直差 {abs(z_ff2_end - z_fs_end):.1f} cm\n(總距 {tun_fs['dist_plate_cm']:.1f} cm)",
        fontsize=10.3, color="#2CA02C", fontweight="bold", ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.28", fc="#F3FAF3", ec="#98D098", alpha=0.95),
    )

    y_lo = min(ax1.get_ylim()[0], ax2.get_ylim()[0]) - 8.0
    y_hi = max(ax1.get_ylim()[1], ax2.get_ylim()[1])
    ax1.set_ylim(y_lo, y_hi)
    ax2.set_ylim(y_lo, y_hi)
    ax2.invert_xaxis()
    ax2.set_xlabel("距本壘距離 y (m，左投手 $\\rightarrow$ 右本壘)", fontsize=11.6)
    ax2.set_ylabel("垂直高度 z (cm，離地高度)", fontsize=11.6)
    ax2.set_title("(b) 側面：山本 FF vs. FS", fontsize=12.4, fontweight="bold")
    ax2.tick_params(labelsize=10.8)
    ax2.grid(alpha=0.3)
    ax2.legend(loc="lower left", fontsize=10.0, frameon=True)

    # (c) 打者視角 (x vs z)：自然共放球投影軌跡（放球點 -> 決策參考面 -> 本壘中央）
    ax3.plot([-21.6, 21.6, 21.6, -21.6, -21.6], [46, 46, 107, 107, 46], "k--", lw=1.3, alpha=0.60, label="好球帶參考框")
    for tr, dec_pt, color, lbl in [
        (t_ff, tun_cu["dec_pos_a_m"], PITCH_COLORS["FF"], "FF 四縫線"),
        (t_fs_nat, tun_fs["dec_pos_b_m"], PITCH_COLORS["FS"], "FS 指叉球"),
        (t_cu_nat, tun_cu["dec_pos_b_m"], PITCH_COLORS["CU"], "CU 曲球"),
    ]:
        ax3.plot(tr[:, 1] * 100, tr[:, 3] * 100, color=color, lw=2.6, label=lbl)
        ax3.scatter([dec_pt[0] * 100], [dec_pt[1] * 100], marker="D", s=56, facecolors="white", edgecolor=color, lw=1.8, zorder=5)
        ax3.scatter([tr[-1, 1] * 100], [tr[-1, 3] * 100], color=color, s=72, edgecolor="k", lw=1.1, zorder=5)

    ax3.scatter([t_ff[0, 1] * 100], [t_ff[0, 3] * 100], color="black", marker="*", s=155, zorder=6, label="共用放球點")
    ax3.scatter([], [], marker="D", s=52, facecolors="white", edgecolor="#444444", lw=1.6, label="決策參考面")
    ax3.set_xlabel("水平位置 x (cm，捕手視角 +x 朝一壘)", fontsize=11.6)
    ax3.set_ylabel("垂直高度 z (cm，離地高度)", fontsize=11.6)
    ax3.set_title("(c) 打者視角投影 (x vs. z)", fontsize=12.4, fontweight="bold")
    ax3.tick_params(labelsize=10.8)
    ax3.grid(alpha=0.3)
    ax3.legend(loc="lower left", fontsize=9.8, frameon=True, labelspacing=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig7_yamamoto_tunneling.png", dpi=300)
    plt.close(fig)


def plot_fig8_empirical_cd(
    cd_valid_df: pd.DataFrame, cd_summary_df: pd.DataFrame, cd_stats: dict
):
    """圖 8：以 y = 50 ft 速度與常加速度擬合參數反推之有效阻力係數代理值 Cd_est_50ft。"""
    setup_matplotlib()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.5), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # 左圖 (a)：Cd_est_50ft vs S_total_50ft
    for pt, grp in cd_valid_df.groupby("pitch_type"):
        c = PITCH_COLORS.get(str(pt), "#777777")
        ax1.scatter(
            grp["S_total_50ft"], grp["Cd_est_50ft"],
            s=10, alpha=0.18, color=c, edgecolors="none", label=f"{pt} ({len(grp)})",
        )

    s_line = np.linspace(float(cd_valid_df["S_total_50ft"].quantile(0.01)), float(cd_valid_df["S_total_50ft"].quantile(0.99)), 100)
    cd_fit = cd_stats["slope_cd_S"] * s_line + cd_stats["intercept_cd_S"]
    ax1.plot(s_line, cd_fit, color="#111111", lw=2.4, label=f"線性趨勢 (r={cd_stats['r_cd_S']:+.2f})")
    ax1.axhline(0.346, color="#B22222", ls="--", lw=1.6, label="基準常數 0.346")
    ax1.axhline(cd_stats["cd_median"], color="#1F77B4", ls=":", lw=1.7, label=f"全體中位數 {cd_stats['cd_median']:.3f}")

    n_raw_cd = int(cd_stats.get("n_raw", cd_stats["n_valid"]))
    ax1.text(
        0.025, 0.965,
        (
            f"非 COL 樣本 N = {cd_stats['n_valid']:,} / {n_raw_cd:,}\n"
            f"中位數 = {cd_stats['cd_median']:.3f}（IQR {cd_stats['cd_q25']:.3f}–{cd_stats['cd_q75']:.3f}）\n"
            f"與 $S_{{\\mathrm{{total}},50\\mathrm{{ft}}}}$：$r={cd_stats['r_cd_S']:+.3f}$；與 $|\\vec{{v}}_{{50}}|$：$r={cd_stats['r_cd_speed']:+.3f}$\n"
            f"註：零風、$\\rho=1.17$ kg/m$^3$ 下 9P 擬合參數代理值"
        ),
        transform=ax1.transAxes, fontsize=9.8, va="top",
        bbox=dict(boxstyle="round,pad=0.34", fc="#F7F9FC", ec="#B0C4DE", alpha=0.95),
    )
    ax1.set_ylim(0.18, 0.46)
    ax1.set_xlabel("y=50 ft 總旋轉參數 $S_{\\mathrm{total},50\\mathrm{ft}} = r\\omega_{\\mathrm{total}} / |\\vec{v}_{50}|$", fontsize=12.0)
    ax1.set_ylabel("有效阻力係數代理值 $C_{d,\\mathrm{est},50\\mathrm{ft}}$", fontsize=12.0)
    ax1.set_title("(a) 有效阻力代理值與 $S_{\\mathrm{total},50\\mathrm{ft}}$ 關係", fontsize=12.6, fontweight="bold")
    ax1.tick_params(labelsize=11.0)
    ax1.grid(alpha=0.28)
    ax1.legend(
        loc="lower right", fontsize=9.2, ncol=2, frameon=True,
        framealpha=0.94, columnspacing=0.65, handletextpad=0.3, labelspacing=0.22,
    )

    # 右圖 (b)：12 個主力球種反推 Cd_50ft 中位數與 IQR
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
    sub_df = pd.DataFrame(sub_rows).sort_values("Cd_50ft_median", ascending=True).reset_index(drop=True)

    y_pos = np.arange(len(sub_df))
    labels = [f"{short_names[r['pitcher']]} {r['pitch_type']}" for _, r in sub_df.iterrows()]
    colors = [PITCH_COLORS.get(str(r["pitch_type"]), "#555555") for _, r in sub_df.iterrows()]
    meds = sub_df["Cd_50ft_median"].to_numpy(dtype=float)
    xerr = np.vstack([
        np.maximum(meds - sub_df["Cd_50ft_q25"].to_numpy(dtype=float), 0.0),
        np.maximum(sub_df["Cd_50ft_q75"].to_numpy(dtype=float) - meds, 0.0),
    ])

    ax2.axvline(0.346, color="#B22222", ls="--", lw=1.6, label="模型常數 $C_d = 0.346$")
    ax2.axvline(cd_stats["cd_median"], color="#1F77B4", ls=":", lw=1.6, label=f"全體中位數 ({cd_stats['cd_median']:.3f})")
    for i in range(len(sub_df)):
        ax2.errorbar(
            meds[i], y_pos[i], xerr=[[xerr[0, i]], [xerr[1, i]]],
            fmt="o", color=colors[i], ecolor=colors[i], ms=7.2,
            elinewidth=2.2, capsize=3.8, zorder=4,
        )
        ax2.text(meds[i] + xerr[1, i] + 0.004, y_pos[i], f"{meds[i]:.3f}", va="center", ha="left", fontsize=10.2, fontweight="bold")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=11.0)
    x_min = min(0.24, float((meds - xerr[0]).min()) - 0.02)
    x_max = max(0.425, float((meds + xerr[1]).max()) + 0.042)
    ax2.set_xlim(x_min, x_max)
    ax2.set_xlabel("有效阻力代理值 $C_{d,\\mathrm{est},50\\mathrm{ft}}$（點：中位數，線：IQR）", fontsize=11.8)
    ax2.set_title("(b) 12 主力球種有效 $C_d$ 代理值分布", fontsize=12.6, fontweight="bold")
    ax2.tick_params(axis="x", labelsize=11.0)
    ax2.grid(axis="x", alpha=0.28)
    ax2.legend(loc="lower right", fontsize=10.2, frameon=True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig8_empirical_cd.png", dpi=300)
    plt.close(fig)
