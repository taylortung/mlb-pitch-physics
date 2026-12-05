"""獨立物理模組：模擬球在有空氣阻力與無空氣阻力下的 3D 飛行軌跡差異。

設計原則：
- 一律採用 SI 制（m、m/s、rad/s、kg、J）與捕手視角右手座標系。
- 僅依賴既有 `src.physics_core`（與選用的 `src.analysis_tunnel`、`src.plotting`），
  不修改任何現有模組即可單獨併入主分支。
"""

from pathlib import Path

from matplotlib.animation import FuncAnimation, PillowWriter
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, RadioButtons, Slider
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
        "rho": float(rho),
        "cd": float(cd),
        "use_magnus": bool(use_magnus),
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


def _sample_state_at_time(traj: np.ndarray, t: float) -> tuple[np.ndarray, bool]:
    """依物理時間 t 對軌跡 [t, x, y, z, vx, vy, vz] 做線性內插，回傳 (state_6, arrived)。"""
    ts = traj[:, 0]
    if t <= ts[0]:
        return traj[0, 1:7].copy(), False
    if t >= ts[-1]:
        return traj[-1, 1:7].copy(), True

    idx = int(np.searchsorted(ts, t, side="right")) - 1
    idx = min(max(idx, 0), len(ts) - 2)
    dt_seg = ts[idx + 1] - ts[idx]
    alpha = (t - ts[idx]) / dt_seg if dt_seg > 0.0 else 0.0
    state = traj[idx, 1:7] + alpha * (traj[idx + 1, 1:7] - traj[idx, 1:7])
    return state, False


def _create_animation_artists(ax1, ax2) -> dict:
    """建立動畫雙子圖共用的所有 matplotlib Artists（供 GIF 匯出與互動視窗共用）。"""
    (bg_nd,) = ax1.plot([], [], color="#1F77B4", ls=":", lw=1.1, alpha=0.35)
    (bg_dg,) = ax1.plot([], [], color="#B22222", ls=":", lw=1.1, alpha=0.35)
    (line_nd,) = ax1.plot([], [], color="#1F77B4", ls="--", lw=2.0, label="無阻力 (Cd=0)")
    (line_dg,) = ax1.plot([], [], color="#B22222", ls="-", lw=2.4, label="有阻力 (真實空氣阻力)")
    (conn_line,) = ax1.plot([], [], color="#555555", ls="-", lw=1.2, alpha=0.7)
    (ball_nd,) = ax1.plot([], [], marker="o", ms=9.5, mfc="white", mec="#1F77B4", mew=2.2, zorder=6)
    (ball_dg,) = ax1.plot([], [], marker="o", ms=9.5, mfc="#B22222", mec="black", mew=1.0, zorder=6)
    ax1.axvline(Y_PLATE, color="#444444", ls="--", lw=1.1, alpha=0.65, label="本壘板前緣")
    end_box = ax1.text(
        0.97, 0.95, "",
        transform=ax1.transAxes, ha="right", va="top", fontsize=8.3, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF8F5", ec="#B22222", alpha=0.94),
        visible=False, zorder=7,
    )

    (v_bg_nd,) = ax2.plot([], [], color="#1F77B4", ls=":", lw=1.0, alpha=0.30)
    (v_bg_dg,) = ax2.plot([], [], color="#B22222", ls=":", lw=1.0, alpha=0.30)
    (v_line_nd,) = ax2.plot([], [], color="#1F77B4", ls="--", lw=2.0, label="無阻力速度 v(t)")
    (v_line_dg,) = ax2.plot([], [], color="#B22222", ls="-", lw=2.4, label="有阻力速度 v(t)")
    (v_dot_nd,) = ax2.plot([], [], marker="o", ms=7.5, mfc="white", mec="#1F77B4", mew=2.0, zorder=6)
    (v_dot_dg,) = ax2.plot([], [], marker="o", ms=7.5, mfc="#B22222", mec="black", mew=1.0, zorder=6)
    hud_box = ax2.text(
        0.03, 0.05, "",
        transform=ax2.transAxes, ha="left", va="bottom", fontsize=8.4,
        bbox=dict(boxstyle="round,pad=0.35", fc="#F7F9FC", ec="#B0C4DE", alpha=0.94),
        zorder=7,
    )

    ax1.invert_xaxis()
    ax1.set_xlabel("距本壘距離 y (m，左為投手 $\\rightarrow$ 右為本壘)")
    ax1.set_ylabel("垂直高度 z (cm，離地高度)")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="lower left", fontsize=8.0, frameon=True)

    ax2.set_xlabel("飛行時間 t (ms)")
    ax2.set_ylabel("瞬時球速 |v| (m/s)")
    ax2.grid(alpha=0.3)
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True)

    return {
        "bg_nd": bg_nd,
        "bg_dg": bg_dg,
        "line_nd": line_nd,
        "line_dg": line_dg,
        "conn_line": conn_line,
        "ball_nd": ball_nd,
        "ball_dg": ball_dg,
        "end_box": end_box,
        "v_bg_nd": v_bg_nd,
        "v_bg_dg": v_bg_dg,
        "v_line_nd": v_line_nd,
        "v_line_dg": v_line_dg,
        "v_dot_nd": v_dot_nd,
        "v_dot_dg": v_dot_dg,
        "hud_box": hud_box,
    }


def _setup_axes_for_sim(ax1, ax2, artists: dict, sim: dict, pitch_label: str) -> None:
    """依指定模擬結果更新背景參考曲線與座標軸範圍。"""
    t_nd = sim["traj_nodrag"]
    t_dg = sim["traj_drag"]
    v_nd = np.linalg.norm(t_nd[:, 4:7], axis=1)
    v_dg = np.linalg.norm(t_dg[:, 4:7], axis=1)

    artists["bg_nd"].set_data(t_nd[:, 2], t_nd[:, 3] * 100.0)
    artists["bg_dg"].set_data(t_dg[:, 2], t_dg[:, 3] * 100.0)
    artists["v_bg_nd"].set_data(t_nd[:, 0] * 1000.0, v_nd)
    artists["v_bg_dg"].set_data(t_dg[:, 0] * 1000.0, v_dg)

    y_max = max(float(t_nd[0, 2]), float(t_dg[0, 2])) + 0.6
    y_min = Y_PLATE - 0.6
    z_all = np.concatenate([t_nd[:, 3], t_dg[:, 3]]) * 100.0
    z_min, z_max = float(z_all.min()), float(z_all.max())
    ax1.set_xlim(y_max, y_min)
    ax1.set_ylim(z_min - 14.0, z_max + 10.0)
    ax1.set_title(
        f"(a) {pitch_label} 側面即時飛行（$C_d={sim['cd']:.3f}$, $\\rho={sim['rho']:.2f}$ kg/m$^3$）"
    )

    t_max_ms = max(sim["flight_time_nodrag_ms"], sim["flight_time_drag_ms"]) * 1.06
    v_min = min(float(v_nd.min()), float(v_dg.min()))
    v_max = max(float(v_nd.max()), float(v_dg.max()))
    v_span = max(v_max - v_min, 1.5)
    ax2.set_xlim(0.0, t_max_ms)
    ax2.set_ylim(v_min - 0.55 * v_span, v_max + 0.25 * v_span)
    ax2.set_title("(b) 即時速度衰減與物理狀態儀表板")


def _render_frame(artists: dict, sim: dict, t_curr: float) -> tuple:
    """繪製單一物理時刻 t_curr（s）的動畫狀態並回傳更新後的 Artists。"""
    t_nd = sim["traj_nodrag"]
    t_dg = sim["traj_drag"]

    s_nd, arr_nd = _sample_state_at_time(t_nd, t_curr)
    s_dg, arr_dg = _sample_state_at_time(t_dg, t_curr)

    mask_nd = t_nd[:, 0] <= t_curr
    mask_dg = t_dg[:, 0] <= t_curr
    ys_nd = np.append(t_nd[mask_nd, 2], s_nd[1])
    zs_nd = np.append(t_nd[mask_nd, 3], s_nd[2]) * 100.0
    ys_dg = np.append(t_dg[mask_dg, 2], s_dg[1])
    zs_dg = np.append(t_dg[mask_dg, 3], s_dg[2]) * 100.0

    artists["line_nd"].set_data(ys_nd, zs_nd)
    artists["line_dg"].set_data(ys_dg, zs_dg)
    artists["ball_nd"].set_data([s_nd[1]], [s_nd[2] * 100.0])
    artists["ball_dg"].set_data([s_dg[1]], [s_dg[2] * 100.0])
    artists["conn_line"].set_data([s_nd[1], s_dg[1]], [s_nd[2] * 100.0, s_dg[2] * 100.0])

    v_nd_arr = np.linalg.norm(t_nd[mask_nd, 4:7], axis=1)
    v_dg_arr = np.linalg.norm(t_dg[mask_dg, 4:7], axis=1)
    v_nd_now = float(np.linalg.norm(s_nd[3:6]))
    v_dg_now = float(np.linalg.norm(s_dg[3:6]))

    ts_nd_ms = np.append(t_nd[mask_nd, 0], min(t_curr, float(t_nd[-1, 0]))) * 1000.0
    ts_dg_ms = np.append(t_dg[mask_dg, 0], min(t_curr, float(t_dg[-1, 0]))) * 1000.0
    artists["v_line_nd"].set_data(ts_nd_ms, np.append(v_nd_arr, v_nd_now))
    artists["v_line_dg"].set_data(ts_dg_ms, np.append(v_dg_arr, v_dg_now))
    artists["v_dot_nd"].set_data([ts_nd_ms[-1]], [v_nd_now])
    artists["v_dot_dg"].set_data([ts_dg_ms[-1]], [v_dg_now])

    dv_now = v_nd_now - v_dg_now
    ke_loss_now = 0.5 * BALL_MASS * (v_nd_now ** 2 - v_dg_now ** 2)
    dz_now_cm = (s_dg[2] - s_nd[2]) * 100.0
    t_show_ms = min(t_curr * 1000.0, sim["flight_time_drag_ms"])
    artists["hud_box"].set_text(
        f"飛行時間 t = {t_show_ms:5.1f} ms\n"
        f"無阻力球速 = {v_nd_now:5.2f} m/s\n"
        f"有阻力球速 = {v_dg_now:5.2f} m/s (減速 {dv_now:+.2f})\n"
        f"動能損耗 ΔEk = {ke_loss_now:5.2f} J\n"
        f"同刻高度差 Δz = {dz_now_cm:+.2f} cm"
    )

    if arr_nd and arr_dg:
        artists["end_box"].set_text(
            f"抵達本壘結算：\n"
            f"額外下墜 Δz = {sim['delta_z_cm']:+.2f} cm\n"
            f"延遲進壘 Δt = {sim['delta_time_ms']:+.1f} ms"
        )
        artists["end_box"].set_visible(True)
    else:
        artists["end_box"].set_visible(False)

    return tuple(artists.values())


def save_drag_animation_gif(
    sim_result: dict,
    pitch_label: str,
    out_path: Path | None = None,
    fps: int = 25,
    n_frames: int = 65,
    pause_frames: int = 20,
) -> Path:
    """匯出「有阻力 vs. 無阻力」雙球同步飛行動態 GIF。"""
    setup_matplotlib()
    if out_path is None:
        out_path = FIG_DIR / "fig_drag_animation.gif"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.0))
    artists = _create_animation_artists(ax1, ax2)
    _setup_axes_for_sim(ax1, ax2, artists, sim_result, pitch_label)

    t_end = max(float(sim_result["traj_nodrag"][-1, 0]), float(sim_result["traj_drag"][-1, 0]))
    t_schedule = np.concatenate([
        np.linspace(0.0, t_end, n_frames),
        np.full(pause_frames, t_end),
    ])

    def _update(frame_idx: int):
        return _render_frame(artists, sim_result, float(t_schedule[frame_idx]))

    fig.tight_layout()
    anim = FuncAnimation(fig, _update, frames=len(t_schedule), interval=int(1000 / fps), blit=False)
    anim.save(out_path, writer=PillowWriter(fps=fps), dpi=130)
    plt.close(fig)
    return out_path


def launch_interactive_drag_simulator(
    pitch_specs: dict[str, dict],
    default_label: str | None = None,
    use_magnus: bool = False,
    show: bool = True,
):
    """開啟可互動即時動態模擬視窗（支援球種切換、Cd/ρ 滑桿、暫停與重播）。"""
    if not pitch_specs:
        raise ValueError("pitch_specs 不可為空")

    setup_matplotlib()
    labels = list(pitch_specs.keys())
    init_label = default_label if default_label in pitch_specs else labels[0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 6.8))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.90, bottom=0.31, wspace=0.25)
    artists = _create_animation_artists(ax1, ax2)

    n_play = 65
    n_pause = 20
    total_frames = n_play + n_pause

    state = {
        "label": init_label,
        "cd": float(CD_DEFAULT),
        "rho": float(RHO_SUMMER),
        "paused": False,
        "frame_idx": 0,
        "sim": None,
        "t_schedule": None,
    }

    def _recompute(reset_frame: bool = True):
        spec = pitch_specs[state["label"]]
        sim = simulate_drag_vs_nodrag(
            spec["init_state"],
            omega_vec=spec.get("omega_vec"),
            rho=state["rho"],
            cd=state["cd"],
            use_magnus=use_magnus,
        )
        t_end = max(float(sim["traj_nodrag"][-1, 0]), float(sim["traj_drag"][-1, 0]))
        state["sim"] = sim
        state["t_schedule"] = np.concatenate([
            np.linspace(0.0, t_end, n_play),
            np.full(n_pause, t_end),
        ])
        _setup_axes_for_sim(ax1, ax2, artists, sim, state["label"])
        if reset_frame:
            state["frame_idx"] = 0
        _render_frame(artists, sim, float(state["t_schedule"][state["frame_idx"]]))
        fig.canvas.draw_idle()

    # 底部互動控制元件
    ax_radio = fig.add_axes([0.06, 0.03, 0.21, 0.19], facecolor="#F7F9FC")
    radio_pitch = RadioButtons(ax_radio, labels, active=labels.index(init_label))

    ax_cd = fig.add_axes([0.41, 0.14, 0.30, 0.04])
    slider_cd = Slider(ax_cd, "阻力係數 Cd", 0.00, 0.60, valinit=CD_DEFAULT, valstep=0.01)

    ax_rho = fig.add_axes([0.41, 0.06, 0.30, 0.04])
    slider_rho = Slider(ax_rho, "空氣密度 ρ (kg/m³)", 0.80, 1.40, valinit=RHO_SUMMER, valstep=0.01)

    ax_toggle = fig.add_axes([0.80, 0.13, 0.15, 0.065])
    btn_toggle = Button(ax_toggle, "暫停")

    ax_replay = fig.add_axes([0.80, 0.045, 0.15, 0.065])
    btn_replay = Button(ax_replay, "重播")

    def _on_pitch_change(lbl: str):
        state["label"] = lbl
        _recompute(reset_frame=True)

    def _on_param_change(_val):
        state["cd"] = float(slider_cd.val)
        state["rho"] = float(slider_rho.val)
        _recompute(reset_frame=True)

    def _on_toggle(_event):
        state["paused"] = not state["paused"]
        btn_toggle.label.set_text("繼續" if state["paused"] else "暫停")
        fig.canvas.draw_idle()

    def _on_replay(_event):
        state["paused"] = False
        btn_toggle.label.set_text("暫停")
        state["frame_idx"] = 0
        _render_frame(artists, state["sim"], float(state["t_schedule"][0]))
        fig.canvas.draw_idle()

    radio_pitch.on_clicked(_on_pitch_change)
    slider_cd.on_changed(_on_param_change)
    slider_rho.on_changed(_on_param_change)
    btn_toggle.on_clicked(_on_toggle)
    btn_replay.on_clicked(_on_replay)

    _recompute(reset_frame=True)

    def _tick(_step):
        if not state["paused"]:
            state["frame_idx"] = (state["frame_idx"] + 1) % total_frames
        return _render_frame(artists, state["sim"], float(state["t_schedule"][state["frame_idx"]]))

    anim = FuncAnimation(fig, _tick, interval=35, blit=False, cache_frame_data=False)
    controls = {
        "radio_pitch": radio_pitch,
        "slider_cd": slider_cd,
        "slider_rho": slider_rho,
        "btn_toggle": btn_toggle,
        "btn_replay": btn_replay,
        "state": state,
        "render_frame": lambda idx: _render_frame(artists, state["sim"], float(state["t_schedule"][idx])),
    }
    # 防止 widget 與動畫物件在 plt.show() 前被 GC 回收
    fig._drag_sim_refs = (anim, controls)

    if show:
        plt.show()
    return fig, anim, controls
