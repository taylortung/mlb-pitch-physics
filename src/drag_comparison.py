"""獨立物理模組：模擬球在有空氣阻力與無空氣阻力下的 3D 飛行軌跡差異。

設計原則：
- 一律採用 SI 制（m、m/s、rad/s、kg、J）與捕手視角右手座標系。
- 僅依賴既有 `src.physics_core`（與選用的 `src.analysis_tunnel`、`src.plotting`），
  不修改任何現有模組即可單獨併入主分支。
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis_tunnel import representative_pitch
from src.physics_core import (
    BALL_MASS,
    CD_DEFAULT,
    RHO_SUMMER,
    Y_PLATE,
    Environment,
    analytic_projectile,
    simulate_pitch,
    spin_axis_to_vector,
)
from src.plotting import FIG_DIR, PITCH_COLORS, setup_matplotlib

DEFAULT_TARGETS: list[tuple[str, str, str]] = [
    ("Misiorowski FF", "misiorowski", "FF"),
    ("山本 FF", "yamamoto", "FF"),
    ("大谷 ST", "ohtani", "ST"),
    ("山本 CU", "yamamoto", "CU"),
]


def simulate_drag_vs_nodrag(
    init_state: np.ndarray,
    omega_vec: np.ndarray | None = None,
    rho: float = RHO_SUMMER,
    cd: float = CD_DEFAULT,
    use_magnus: bool = False,
    dt: float = 1e-3,
    y_target: float = Y_PLATE,
) -> dict:
    """比較同一初狀態在「無空氣阻力 (Cd=0)」與「有空氣阻力 (Cd>0)」下的飛行軌跡與物理量差異。

    參數：
        init_state : 長度 6 陣列 [x0, y0, z0, vx0, vy0, vz0]（SI 制）
        omega_vec  : 有效角速度向量 [wx, wy, wz]（rad/s）；預設零向量
        rho        : 空氣密度（kg/m^3）
        cd         : 有阻力情境的阻力係數
        use_magnus : 是否同時開啟馬格努斯力（預設 False，專注理想拋體 vs. 空氣阻力）
        dt         : RK4 積分步長（s）
        y_target   : 目標平面（預設本壘板前緣 Y_PLATE）
    """
    s0 = np.asarray(init_state, dtype=float)
    if s0.shape != (6,):
        raise ValueError(f"init_state 必須為長度 6 的一維陣列，實際形狀為 {s0.shape}")

    omega = np.zeros(3, dtype=float) if omega_vec is None else np.asarray(omega_vec, dtype=float)
    if omega.shape != (3,):
        raise ValueError(f"omega_vec 必須為長度 3 的一維陣列，實際形狀為 {omega.shape}")

    env_nodrag = Environment(rho=rho, cd=0.0, use_magnus=use_magnus, use_gravity=True)
    env_drag = Environment(rho=rho, cd=cd, use_magnus=use_magnus, use_gravity=True)

    res_nodrag = simulate_pitch(s0, omega, env=env_nodrag, method="rk4", dt=dt, y_target=y_target, compute_pfx=False)
    res_drag = simulate_pitch(s0, omega, env=env_drag, method="rk4", dt=dt, y_target=y_target, compute_pfx=False)

    traj_nd = res_nodrag["trajectory"]
    traj_dg = res_drag["trajectory"]

    v0 = float(np.linalg.norm(s0[3:6]))
    v_plate_nd = float(np.linalg.norm(traj_nd[-1, 4:7]))
    v_plate_dg = float(np.linalg.norm(traj_dg[-1, 4:7]))
    speed_loss = v_plate_nd - v_plate_dg
    speed_loss_pct = (100.0 * speed_loss / v_plate_nd) if v_plate_nd > 0.0 else 0.0

    t_nd_ms = float(res_nodrag["flight_time"] * 1000.0)
    t_dg_ms = float(res_drag["flight_time"] * 1000.0)
    delta_t_ms = t_dg_ms - t_nd_ms
    delta_t_pct = (100.0 * delta_t_ms / t_nd_ms) if t_nd_ms > 0.0 else 0.0

    px_nd_cm = float(res_nodrag["plate_x"] * 100.0)
    pz_nd_cm = float(res_nodrag["plate_z"] * 100.0)
    px_dg_cm = float(res_drag["plate_x"] * 100.0)
    pz_dg_cm = float(res_drag["plate_z"] * 100.0)
    dx_cm = px_dg_cm - px_nd_cm
    dz_cm = pz_dg_cm - pz_nd_cm
    dist_cm = float(np.hypot(dx_cm, dz_cm))

    ke_nd = 0.5 * BALL_MASS * (v_plate_nd ** 2)
    ke_dg = 0.5 * BALL_MASS * (v_plate_dg ** 2)
    ke_loss = ke_nd - ke_dg
    ke_loss_pct = (100.0 * ke_loss / ke_nd) if ke_nd > 0.0 else 0.0

    analytic_err_m = np.nan
    if not use_magnus:
        t_exact = (y_target - s0[1]) / s0[4]
        pos_exact = analytic_projectile(t_exact, s0[:3], s0[3:6])[0]
        analytic_err_m = float(np.hypot(res_nodrag["plate_x"] - pos_exact[0], res_nodrag["plate_z"] - pos_exact[2]))

    return {
        "traj_nodrag": traj_nd,
        "traj_drag": traj_dg,
        "v0_m_s": v0,
        "v_plate_nodrag_m_s": v_plate_nd,
        "v_plate_drag_m_s": v_plate_dg,
        "speed_loss_m_s": float(speed_loss),
        "speed_loss_pct": float(speed_loss_pct),
        "flight_time_nodrag_ms": t_nd_ms,
        "flight_time_drag_ms": t_dg_ms,
        "delta_time_ms": float(delta_t_ms),
        "delta_time_pct": float(delta_t_pct),
        "plate_x_nodrag_cm": px_nd_cm,
        "plate_z_nodrag_cm": pz_nd_cm,
        "plate_x_drag_cm": px_dg_cm,
        "plate_z_drag_cm": pz_dg_cm,
        "delta_x_cm": float(dx_cm),
        "delta_z_cm": float(dz_cm),
        "delta_plate_dist_cm": dist_cm,
        "ke_nodrag_j": float(ke_nd),
        "ke_drag_j": float(ke_dg),
        "ke_loss_j": float(ke_loss),
        "ke_loss_pct": float(ke_loss_pct),
        "analytic_check_err_m": analytic_err_m,
    }


def build_summary_row(label: str, pitcher: str, pitch_type: str, sim: dict) -> dict:
    """將 simulate_drag_vs_nodrag 的結果字典精簡整理為摘要表的一列。"""
    return {
        "pitch_label": label,
        "pitcher": pitcher,
        "pitch_type": pitch_type,
        "v0_m_s": sim["v0_m_s"],
        "v_plate_nodrag_m_s": sim["v_plate_nodrag_m_s"],
        "v_plate_drag_m_s": sim["v_plate_drag_m_s"],
        "speed_loss_m_s": sim["speed_loss_m_s"],
        "speed_loss_pct": sim["speed_loss_pct"],
        "flight_time_nodrag_ms": sim["flight_time_nodrag_ms"],
        "flight_time_drag_ms": sim["flight_time_drag_ms"],
        "delta_time_ms": sim["delta_time_ms"],
        "delta_x_cm": sim["delta_x_cm"],
        "delta_z_cm": sim["delta_z_cm"],
        "delta_plate_dist_cm": sim["delta_plate_dist_cm"],
        "ke_loss_j": sim["ke_loss_j"],
        "ke_loss_pct": sim["ke_loss_pct"],
    }


def compare_pitches_drag_effect(
    df: pd.DataFrame,
    targets: list[tuple[str, str, str]] | None = None,
    use_magnus: bool = False,
    rho: float = RHO_SUMMER,
    cd: float = CD_DEFAULT,
    dt: float = 1e-3,
) -> tuple[pd.DataFrame, dict[str, dict]]:
    """對多組 Statcast 代表球比較有／無空氣阻力的軌跡與能量損耗差異。"""
    if targets is None:
        targets = DEFAULT_TARGETS

    rows: list[dict] = []
    results: dict[str, dict] = {}
    for label, pitcher, pt in targets:
        rep = representative_pitch(df, pitcher, pt)
        s0 = rep[["x0", "y0", "z0", "vx0", "vy0", "vz0"]].to_numpy(dtype=float)
        omega = spin_axis_to_vector(rep["spin_axis_deg"], rep["spin_rad_s"], efficiency=1.0)
        sim = simulate_drag_vs_nodrag(s0, omega_vec=omega, rho=rho, cd=cd, use_magnus=use_magnus, dt=dt)
        sim["pitch_type"] = pt
        results[label] = sim
        rows.append(build_summary_row(label, pitcher, pt, sim))

    return pd.DataFrame(rows), results


def plot_drag_comparison(
    summary_df: pd.DataFrame,
    results: dict[str, dict],
    out_path: Path | None = None,
) -> Path:
    """繪製有阻力 vs. 無阻力飛行軌跡對比圖與量化效應長條圖（300 DPI PNG）。"""
    setup_matplotlib()
    if out_path is None:
        out_path = FIG_DIR / "fig_drag_comparison.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # 左圖 (a)：高速球 vs 慢速球側面軌跡 (y vs z)
    labels = summary_df["pitch_label"].tolist()
    if len(labels) >= 2:
        # 選初速最高與初速最低兩顆作為視覺對比代表
        idx_fast = int(summary_df["v0_m_s"].idxmax())
        idx_slow = int(summary_df["v0_m_s"].idxmin())
        show_labels = [summary_df.loc[idx_fast, "pitch_label"]]
        if idx_slow != idx_fast:
            show_labels.append(summary_df.loc[idx_slow, "pitch_label"])
    else:
        show_labels = labels

    fallback_colors = ["#B22222", "#1F77B4"]
    all_z_vals: list[float] = []
    for i, lbl in enumerate(show_labels):
        res = results[lbl]
        pt = res.get("pitch_type", "FF")
        c = PITCH_COLORS.get(pt, fallback_colors[i % len(fallback_colors)])
        t_nd = res["traj_nodrag"]
        t_dg = res["traj_drag"]
        all_z_vals.extend([t_nd[:, 3].min() * 100, t_nd[:, 3].max() * 100, t_dg[:, 3].min() * 100, t_dg[:, 3].max() * 100])

        ax1.plot(t_nd[:, 2], t_nd[:, 3] * 100, color=c, ls="--", lw=1.8, alpha=0.8,
                 label=f"{lbl} 無阻力 ($v_0={res['v0_m_s']:.1f}$ m/s)")
        ax1.plot(t_dg[:, 2], t_dg[:, 3] * 100, color=c, ls="-", lw=2.3,
                 label=f"{lbl} 有阻力 ($v_{{plate}}={res['v_plate_drag_m_s']:.1f}$ m/s)")

        z_nd_end = t_nd[-1, 3] * 100
        z_dg_end = t_dg[-1, 3] * 100
        ax1.annotate(
            "", xy=(Y_PLATE, z_dg_end), xytext=(Y_PLATE, z_nd_end),
            arrowprops=dict(arrowstyle="<->", color=c, lw=1.6),
        )
        y_txt = Y_PLATE + 1.6 + i * 1.4
        z_txt = z_dg_end - 6.5 if i == 0 else z_dg_end - 7.0
        ax1.annotate(
            f"{lbl}\n$\\Delta z = {res['delta_z_cm']:+.1f}$ cm",
            xy=(Y_PLATE, 0.5 * (z_nd_end + z_dg_end)),
            xytext=(y_txt, z_txt),
            fontsize=8.0, color=c, fontweight="bold", ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=c, alpha=0.9),
            arrowprops=dict(arrowstyle="->", color=c, lw=1.1),
        )

    ax1.invert_xaxis()
    if all_z_vals:
        z_min, z_max = min(all_z_vals), max(all_z_vals)
        ax1.set_ylim(z_min - 14, z_max + 8)
    ax1.set_xlabel("距本壘距離 y (m，左為投手 $\\rightarrow$ 右為本壘)")
    ax1.set_ylabel("垂直高度 z (cm，離地高度)")
    ax1.set_title("(a) 側面飛行軌跡：無阻力 (虛線) vs. 有阻力 (實線)")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="lower left", fontsize=7.8, frameon=True)

    # 右圖 (b)：各球種阻力效應量化指標比較
    x = np.arange(len(summary_df))
    w = 0.26
    speed_pct = summary_df["speed_loss_pct"].to_numpy(dtype=float)
    drop_cm = summary_df["delta_z_cm"].abs().to_numpy(dtype=float)
    ke_pct = summary_df["ke_loss_pct"].to_numpy(dtype=float)

    b1 = ax2.bar(x - w, speed_pct, width=w, color="#1F77B4", alpha=0.9, label="末速衰減率 (%)")
    b2 = ax2.bar(x, drop_cm, width=w, color="#FF7F0E", alpha=0.9, label="額外垂直下墜 $|\\Delta z|$ (cm)")
    b3 = ax2.bar(x + w, ke_pct, width=w, color="#B22222", alpha=0.9, label="動能損耗率 (%)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2, h + 0.35, f"{h:.1f}",
                ha="center", va="bottom", fontsize=8.0, fontweight="bold",
            )

    y_top = max(float(np.max(speed_pct)), float(np.max(drop_cm)), float(np.max(ke_pct))) * 1.25
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.0)
    ax2.set_ylim(0, max(y_top, 10.0))
    ax2.set_ylabel("損耗百分比 (%) 或 額外下墜距離 (cm)")
    ax2.set_title("(b) 空氣阻力對末速、下墜與動能之量化影響")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(loc="upper right", fontsize=8.2, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path
