"""獨立物理模組：大谷翔平 vs. 鄧愷威 Sweeper（ST）有／無縫線尾流效應（SSW）動態比較。

視角與設計原則：
- 左圖採「本壘板看向投手視角（Catcher's-Eye View，x vs. z）」，球體大小隨距離逼近動態放大。
- 右圖採類圖 4 之動態氣動位移演化圖（pfx_x vs. pfx_z），同步呈現無 SSW（修正 Gyro Spin）
  與有 SSW（含縫線尾流效應）之軌跡分岔，以及 2026 Statcast 實測落點分佈。
- 一律使用 SI 制（m、m/s、rad/s、kg），僅依賴既有 `src.*` 模組，不修改任何現有程式碼。
"""

from pathlib import Path

from matplotlib.animation import FuncAnimation, PillowWriter
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, CheckButtons, RadioButtons, Slider
import numpy as np
import pandas as pd

from src.analysis_gyro_env import circular_mean_deg, fit_spin_efficiency
from src.analysis_tunnel import representative_pitch
from src.physics_core import (
    BALL_AREA,
    BALL_MASS,
    BALL_RADIUS,
    G_VEC,
    RHO_SUMMER,
    Y_PLATE,
    Environment,
    lift_coefficient,
    simulate_pitch,
    spin_axis_to_vector,
)
from src.plotting import FIG_DIR, PITCHER_NAMES_ZH, setup_matplotlib
from src.statcast_io import PROCESSED_DIR

SWEEPER_PITCHERS = ["ohtani", "teng"]
SWEEPER_COLORS = {"ohtani": "#D95F02", "teng": "#1B9E77"}
SWEEPER_MARKERS = {"ohtani": "o", "teng": "s"}

MODE_LABELS = {
    "both": "兩人同場對比",
    "ohtani": "僅大谷翔平 ST",
    "teng": "僅鄧愷威 ST",
}
LABEL_TO_MODE = {v: k for k, v in MODE_LABELS.items()}


def _derivatives_with_ssw(
    state: np.ndarray,
    omega_vec: np.ndarray,
    env: Environment,
    c_ssw_x: float,
    c_ssw_z: float,
) -> np.ndarray:
    """計算含「重力 + 空氣阻力 + 馬格努斯力 + 非馬格努斯 SSW 升側力」的一階微商。"""
    vel = state[3:6]
    v_rel = vel - env.wind
    speed = float(np.linalg.norm(v_rel))
    acc = G_VEC.copy() if env.use_gravity else np.zeros(3, dtype=float)

    if speed > 0.0:
        coeff = 0.5 * env.rho * BALL_AREA / BALL_MASS
        acc -= coeff * env.cd * speed * v_rel

        omega_mag = float(np.linalg.norm(omega_vec))
        if env.use_magnus and omega_mag > 0.0:
            v_hat = v_rel / speed
            cross_vec = np.cross(omega_vec, v_hat)
            cross_norm = float(np.linalg.norm(cross_vec))
            if cross_norm > 0.0:
                s_param = BALL_RADIUS * cross_norm / speed
                cl = lift_coefficient(s_param)
                acc += coeff * cl * (speed ** 2) * (cross_vec / cross_norm)

        if c_ssw_x != 0.0 or c_ssw_z != 0.0:
            speed_sq = speed ** 2
            acc[0] += coeff * c_ssw_x * speed_sq
            acc[2] += coeff * c_ssw_z * speed_sq

    return np.concatenate([vel, acc])


def _step_rk4_ssw(
    state: np.ndarray,
    dt_step: float,
    omega_vec: np.ndarray,
    env: Environment,
    c_ssw_x: float,
    c_ssw_z: float,
) -> np.ndarray:
    """單步四階 Runge-Kutta 積分。"""
    k1 = _derivatives_with_ssw(state, omega_vec, env, c_ssw_x, c_ssw_z)
    k2 = _derivatives_with_ssw(state + 0.5 * dt_step * k1, omega_vec, env, c_ssw_x, c_ssw_z)
    k3 = _derivatives_with_ssw(state + 0.5 * dt_step * k2, omega_vec, env, c_ssw_x, c_ssw_z)
    k4 = _derivatives_with_ssw(state + dt_step * k3, omega_vec, env, c_ssw_x, c_ssw_z)
    return state + (dt_step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def _compute_pfx_series(traj: np.ndarray, traj_nomag: np.ndarray) -> np.ndarray:
    """沿正規化進度計算每時刻相對無旋轉 (CL=0, CSSW=0) 基準之累積氣動位移 (m)。"""
    n_pts = len(traj)
    t_end = float(traj[-1, 0])
    t_nomag_end = float(traj_nomag[-1, 0])
    if t_end <= 0.0 or t_nomag_end <= 0.0:
        return np.zeros((n_pts, 2), dtype=float)

    t_query = (traj[:, 0] / t_end) * t_nomag_end
    x_nomag = np.interp(t_query, traj_nomag[:, 0], traj_nomag[:, 1])
    z_nomag = np.interp(t_query, traj_nomag[:, 0], traj_nomag[:, 3])
    return np.column_stack([traj[:, 1] - x_nomag, traj[:, 3] - z_nomag])


def simulate_pitch_with_ssw(
    init_state: np.ndarray,
    omega_vec: np.ndarray,
    c_ssw_x: float = 0.0,
    c_ssw_z: float = 0.0,
    env: Environment | None = None,
    dt: float = 1e-3,
    y_target: float = Y_PLATE,
    nomag_traj: np.ndarray | None = None,
) -> dict:
    """以 RK4 與 Newton-Raphson 精確邊界終止積分單球軌跡（含可調 SSW 氣動係數）。"""
    if env is None:
        env = Environment(rho=RHO_SUMMER)

    s = np.asarray(init_state, dtype=float).copy()
    omega = np.asarray(omega_vec, dtype=float)
    if s.shape != (6,):
        raise ValueError(f"init_state 必須為長度 6 的陣列，實際為 {s.shape}")
    if omega.shape != (3,):
        raise ValueError(f"omega_vec 必須為長度 3 的陣列，實際為 {omega.shape}")

    t = 0.0
    max_steps = int(5.0 / dt) + 10
    rows = [np.concatenate([[t], s])]

    for _ in range(max_steps):
        if s[1] <= y_target:
            break
        s_next = _step_rk4_ssw(s, dt, omega, env, c_ssw_x, c_ssw_z)
        if s_next[1] < y_target:
            dt_rem = (y_target - s[1]) / s[4] if abs(s[4]) > 1e-12 else 0.5 * dt
            dt_rem = min(max(dt_rem, 0.0), dt)
            for _ in range(6):
                trial = _step_rk4_ssw(s, dt_rem, omega, env, c_ssw_x, c_ssw_z)
                err_y = trial[1] - y_target
                if abs(err_y) < 1e-12:
                    break
                vy_mid = trial[4] if abs(trial[4]) > 1e-12 else s[4]
                dt_rem = min(max(dt_rem - err_y / vy_mid, 0.0), dt)
            s_end = _step_rk4_ssw(s, dt_rem, omega, env, c_ssw_x, c_ssw_z)
            t += dt_rem
            rows.append(np.concatenate([[t], s_end]))
            s = s_end
            break
        s = s_next
        t += dt
        rows.append(np.concatenate([[t], s]))

    traj = np.asarray(rows, dtype=float)

    if nomag_traj is None:
        env_nomag = Environment(rho=env.rho, cd=env.cd, wind=env.wind, use_magnus=False, use_gravity=env.use_gravity)
        res_nomag = simulate_pitch(init_state, np.zeros(3), env=env_nomag, method="rk4", dt=dt, y_target=y_target, compute_pfx=False)
        nomag_traj = res_nomag["trajectory"]

    pfx_series = _compute_pfx_series(traj, nomag_traj)
    return {
        "trajectory": traj,
        "nomag_trajectory": nomag_traj,
        "pfx_series_m": pfx_series,
        "plate_x": float(traj[-1, 1]),
        "plate_z": float(traj[-1, 3]),
        "pfx_x": float(pfx_series[-1, 0]),
        "pfx_z": float(pfx_series[-1, 1]),
        "flight_time": float(traj[-1, 0]),
    }


def _load_eta_and_angle_maps() -> tuple[dict[str, float], dict[str, dict]]:
    """讀取既有實驗結果中已驗證的 η_opt 與加速度轉軸夾角差 Δφ。"""
    eta_map: dict[str, float] = {}
    sw_path = PROCESSED_DIR / "exp1_sweeper_comparison.csv"
    if sw_path.exists():
        sw_df = pd.read_csv(sw_path)
        for _, r in sw_df.iterrows():
            eta_map[str(r["pitcher"])] = float(r["eta_opt"])

    angle_map: dict[str, dict] = {}
    audit_path = PROCESSED_DIR / "table2_accel_ssw_audit.csv"
    if audit_path.exists():
        au_df = pd.read_csv(audit_path)
        st_rows = au_df[au_df["pitch_type"] == "ST"]
        for _, r in st_rows.iterrows():
            angle_map[str(r["pitcher"])] = {
                "inferred_axis_deg": float(r["inferred_axis_deg"]),
                "delta_phi_deg": float(r["delta_phi_deg"]),
            }
    return eta_map, angle_map


def _calibrate_ssw_coeffs(
    init_state: np.ndarray,
    omega_opt: np.ndarray,
    target_pfx_x_m: float,
    target_pfx_z_m: float,
    env: Environment,
    nomag_traj: np.ndarray,
) -> tuple[float, float]:
    """透過阻尼牛頓迭代反推使本壘 pfx 精準收斂至 Statcast 實測中位數的 (C_ssw_x, C_ssw_z)。"""
    res0 = simulate_pitch_with_ssw(init_state, omega_opt, 0.0, 0.0, env=env, nomag_traj=nomag_traj)
    t_flight = res0["flight_time"]
    v_avg = float(np.linalg.norm(init_state[3:6])) * 0.955
    coeff = 0.5 * env.rho * BALL_AREA / BALL_MASS
    scale = 0.5 * coeff * (v_avg ** 2) * (t_flight ** 2)

    cx = (target_pfx_x_m - res0["pfx_x"]) / scale
    cz = (target_pfx_z_m - res0["pfx_z"]) / scale

    for _ in range(5):
        res = simulate_pitch_with_ssw(init_state, omega_opt, cx, cz, env=env, nomag_traj=nomag_traj)
        ex = target_pfx_x_m - res["pfx_x"]
        ez = target_pfx_z_m - res["pfx_z"]
        if np.hypot(ex, ez) < 1e-4:
            break
        cx += 0.9 * ex / scale
        cz += 0.9 * ez / scale

    return float(cx), float(cz)


def calibrate_sweeper_ssw_specs(df: pd.DataFrame, env: Environment | None = None) -> dict[str, dict]:
    """由 2026 Statcast 資料建立大谷翔平與鄧愷威 Sweeper（ST）之有／無 SSW 基準規格與校準參數。"""
    if env is None:
        env = Environment(rho=RHO_SUMMER)

    eta_map, angle_map = _load_eta_and_angle_maps()
    specs: dict[str, dict] = {}

    for pitcher in SWEEPER_PITCHERS:
        sub = df[(df["pitcher"] == pitcher) & (df["pitch_type"] == "ST") & (df["home_team"] != "COL")]
        if sub.empty:
            raise ValueError(f"找不到 {pitcher} ST 的非 COL 資料")

        rep = representative_pitch(df, pitcher, "ST")
        s0 = rep[["x0", "y0", "z0", "vx0", "vy0", "vz0"]].to_numpy(dtype=float)
        spin_axis_deg = circular_mean_deg(sub["spin_axis_deg"])
        spin_rad_s = float(rep["spin_rad_s"])
        spin_rpm = float(spin_rad_s * 60.0 / (2.0 * np.pi))

        eta_opt = eta_map.get(pitcher)
        if eta_opt is None:
            eta_opt = float(fit_spin_efficiency(sub, env=env)["eta_opt"])

        omega_opt = spin_axis_to_vector(spin_axis_deg, spin_rad_s, efficiency=eta_opt)
        res_nomag = simulate_pitch(s0, np.zeros(3), env=Environment(rho=env.rho, use_magnus=False), compute_pfx=False)
        nomag_traj = res_nomag["trajectory"]

        target_pfx_x_m = float(rep["pfx_x_m"])
        target_pfx_z_m = float(rep["pfx_z_m"])
        cx, cz = _calibrate_ssw_coeffs(s0, omega_opt, target_pfx_x_m, target_pfx_z_m, env, nomag_traj)

        sim_no_ssw = simulate_pitch_with_ssw(s0, omega_opt, 0.0, 0.0, env=env, nomag_traj=nomag_traj)
        sim_with_ssw = simulate_pitch_with_ssw(s0, omega_opt, cx, cz, env=env, nomag_traj=nomag_traj)

        au_info = angle_map.get(pitcher, {})
        specs[pitcher] = {
            "pitcher": pitcher,
            "name_zh": PITCHER_NAMES_ZH[pitcher],
            "short_zh": "大谷" if pitcher == "ohtani" else "鄧愷威",
            "color": SWEEPER_COLORS[pitcher],
            "marker": SWEEPER_MARKERS[pitcher],
            "n_pitches": int(len(sub)),
            "init_state": s0,
            "spin_axis_deg": float(spin_axis_deg),
            "spin_rad_s": spin_rad_s,
            "spin_rpm": spin_rpm,
            "v0_m_s": float(np.linalg.norm(s0[3:6])),
            "eta_opt": float(eta_opt),
            "c_ssw_x": float(cx),
            "c_ssw_z": float(cz),
            "real_pfx_x_cm": target_pfx_x_m * 100.0,
            "real_pfx_z_cm": target_pfx_z_m * 100.0,
            "real_plate_x_cm": float(rep["plate_x_m"] * 100.0),
            "real_plate_z_cm": float(rep["plate_z_m"] * 100.0),
            "inferred_axis_deg": float(au_info.get("inferred_axis_deg", np.nan)),
            "delta_phi_deg": float(au_info.get("delta_phi_deg", np.nan)),
            "scatter_pfx_x_cm": (sub["pfx_x_m"].to_numpy(dtype=float) * 100.0),
            "scatter_pfx_z_cm": (sub["pfx_z_m"].to_numpy(dtype=float) * 100.0),
            "sim_no_ssw_default": sim_no_ssw,
            "sim_with_ssw_default": sim_with_ssw,
        }
    return specs


def run_pair_simulation(
    specs: dict[str, dict],
    ssw_scale: float = 1.0,
    eta_mult: float = 1.0,
    align_release: bool = False,
    include_eta1: bool = False,
    env: Environment | None = None,
) -> dict[str, dict]:
    """依互動參數重算兩位投手之「無 SSW」、「有 SSW」及選用「純馬格努斯 (η=1)」軌跡。"""
    if env is None:
        env = Environment(rho=RHO_SUMMER)

    ref_release = specs["ohtani"]["init_state"][:3].copy() if align_release else None
    out: dict[str, dict] = {}

    for pitcher, sp in specs.items():
        s0 = sp["init_state"].copy()
        if ref_release is not None:
            s0[:3] = ref_release

        eta_eff = float(np.clip(sp["eta_opt"] * eta_mult, 0.0, 1.0))
        omega_eff = spin_axis_to_vector(sp["spin_axis_deg"], sp["spin_rad_s"], efficiency=eta_eff)
        env_nomag = Environment(rho=env.rho, cd=env.cd, wind=env.wind, use_magnus=False, use_gravity=env.use_gravity)
        nomag_traj = simulate_pitch(s0, np.zeros(3), env=env_nomag, compute_pfx=False)["trajectory"]

        sim_no = simulate_pitch_with_ssw(s0, omega_eff, 0.0, 0.0, env=env, nomag_traj=nomag_traj)
        cx = sp["c_ssw_x"] * ssw_scale
        cz = sp["c_ssw_z"] * ssw_scale
        sim_yes = simulate_pitch_with_ssw(s0, omega_eff, cx, cz, env=env, nomag_traj=nomag_traj)

        sim_eta1 = None
        if include_eta1:
            omega_1 = spin_axis_to_vector(sp["spin_axis_deg"], sp["spin_rad_s"], efficiency=1.0)
            sim_eta1 = simulate_pitch_with_ssw(s0, omega_1, 0.0, 0.0, env=env, nomag_traj=nomag_traj)

        dx_ssw_cm = (sim_yes["pfx_x"] - sim_no["pfx_x"]) * 100.0
        dz_ssw_cm = (sim_yes["pfx_z"] - sim_no["pfx_z"]) * 100.0
        out[pitcher] = {
            "spec": sp,
            "eta_used": eta_eff,
            "no_ssw": sim_no,
            "with_ssw": sim_yes,
            "eta1": sim_eta1,
            "ssw_dx_cm": float(dx_ssw_cm),
            "ssw_dz_cm": float(dz_ssw_cm),
            "ssw_dist_cm": float(np.hypot(dx_ssw_cm, dz_ssw_cm)),
        }
    return out


def build_sweeper_ssw_summary(specs: dict[str, dict]) -> pd.DataFrame:
    """產出大谷翔平與鄧愷威 Sweeper 有／無 SSW 之量化對照摘要表。"""
    pair = run_pair_simulation(specs, ssw_scale=1.0, eta_mult=1.0, align_release=False)
    rows = []
    for p in SWEEPER_PITCHERS:
        item = pair[p]
        sp = item["spec"]
        no_ssw = item["no_ssw"]
        yes_ssw = item["with_ssw"]
        rows.append({
            "pitcher": p,
            "pitcher_zh": sp["name_zh"],
            "N": sp["n_pitches"],
            "v0_m_s": sp["v0_m_s"],
            "spin_rpm": sp["spin_rpm"],
            "spin_axis_deg": sp["spin_axis_deg"],
            "delta_phi_deg": sp["delta_phi_deg"],
            "eta_opt": sp["eta_opt"],
            "c_ssw_x": sp["c_ssw_x"],
            "c_ssw_z": sp["c_ssw_z"],
            "no_ssw_plate_x_cm": no_ssw["plate_x"] * 100.0,
            "no_ssw_plate_z_cm": no_ssw["plate_z"] * 100.0,
            "with_ssw_plate_x_cm": yes_ssw["plate_x"] * 100.0,
            "with_ssw_plate_z_cm": yes_ssw["plate_z"] * 100.0,
            "no_ssw_pfx_x_cm": no_ssw["pfx_x"] * 100.0,
            "no_ssw_pfx_z_cm": no_ssw["pfx_z"] * 100.0,
            "with_ssw_pfx_x_cm": yes_ssw["pfx_x"] * 100.0,
            "with_ssw_pfx_z_cm": yes_ssw["pfx_z"] * 100.0,
            "real_pfx_x_cm": sp["real_pfx_x_cm"],
            "real_pfx_z_cm": sp["real_pfx_z_cm"],
            "ssw_dx_cm": item["ssw_dx_cm"],
            "ssw_dz_cm": item["ssw_dz_cm"],
            "ssw_total_gap_cm": item["ssw_dist_cm"],
        })
    return pd.DataFrame(rows)


def _sample_state_at_time(sim: dict, t: float) -> tuple[np.ndarray, np.ndarray, bool]:
    """依物理時間 t 內插 [x, y, z, vx, vy, vz] 與累積 [pfx_x_m, pfx_z_m]。"""
    traj = sim["trajectory"]
    pfx = sim["pfx_series_m"]
    ts = traj[:, 0]
    if t <= ts[0]:
        return traj[0, 1:7].copy(), pfx[0].copy(), False
    if t >= ts[-1]:
        return traj[-1, 1:7].copy(), pfx[-1].copy(), True

    idx = int(np.searchsorted(ts, t, side="right")) - 1
    idx = min(max(idx, 0), len(ts) - 2)
    dt_seg = ts[idx + 1] - ts[idx]
    alpha = (t - ts[idx]) / dt_seg if dt_seg > 0.0 else 0.0
    st = traj[idx, 1:7] + alpha * (traj[idx + 1, 1:7] - traj[idx, 1:7])
    pfx_t = pfx[idx] + alpha * (pfx[idx + 1] - pfx[idx])
    return st, pfx_t, False


def _perspective_marker_size(y_m: float, y0_m: float) -> float:
    """本壘看向投手丘透視：球愈接近本壘（y 愈小），視覺尺寸愈大。"""
    span = max(y0_m - Y_PLATE, 1.0)
    progress = float(np.clip((y0_m - y_m) / span, 0.0, 1.0))
    return 4.5 + 8.5 * (progress ** 1.55)


def plot_sweeper_ssw_static(specs: dict[str, dict], out_path: Path | None = None) -> Path:
    """輸出 300 DPI 靜態圖：左為本壘看投手視角、右為類圖 4 氣動位移拆解對照。"""
    setup_matplotlib()
    if out_path is None:
        out_path = FIG_DIR / "fig_sweeper_ssw_comparison.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pair = run_pair_simulation(specs, ssw_scale=1.0, eta_mult=1.0, align_release=False, include_eta1=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.6), gridspec_kw={"width_ratios": [1.1, 1.2]})

    # 左圖 (a)：本壘板看向投手視角 (x vs z)
    ax1.plot([-21.6, 21.6, 21.6, -21.6, -21.6], [46, 46, 107, 107, 46], "k--", lw=1.2, alpha=0.65, label="好球帶參考框")
    for p in SWEEPER_PITCHERS:
        item = pair[p]
        sp = item["spec"]
        c = sp["color"]
        m = sp["marker"]
        t_no = item["no_ssw"]["trajectory"]
        t_yes = item["with_ssw"]["trajectory"]

        # 放球點標記
        ax1.scatter([t_yes[0, 1] * 100], [t_yes[0, 3] * 100], marker="*", s=110, color=c, edgecolor="k", lw=0.7, zorder=4)
        # 無 SSW（虛線）與有 SSW（實線）
        ax1.plot(t_no[:, 1] * 100, t_no[:, 3] * 100, color=c, ls="--", lw=1.8, alpha=0.82)
        ax1.plot(t_yes[:, 1] * 100, t_yes[:, 3] * 100, color=c, ls="-", lw=2.5, label=f"{sp['short_zh']} ST（實線：有 SSW）")

        nx, nz = item["no_ssw"]["plate_x"] * 100, item["no_ssw"]["plate_z"] * 100
        yx, yz = item["with_ssw"]["plate_x"] * 100, item["with_ssw"]["plate_z"] * 100
        ax1.scatter([nx], [nz], s=110, marker=m, facecolors="white", edgecolor=c, lw=2.0, zorder=5)
        ax1.scatter([yx], [yz], s=135, marker=m, color=c, edgecolor="k", lw=1.3, zorder=6)
        ax1.annotate("", xy=(yx, yz), xytext=(nx, nz), arrowprops=dict(arrowstyle="->", color=c, lw=1.8, shrinkA=5, shrinkB=5))

    ax1.plot([], [], color="#444444", ls="--", lw=1.8, label="虛線 / 空心：無 SSW（僅馬格努斯）")
    ax1.scatter([], [], s=85, marker="*", color="#666666", edgecolor="k", label="遠端投手放球點 ($y \\approx 16.4$ m)")
    ax1.text(
        0.97, 0.96,
        f"本壘板看向投手丘視角\n大谷 SSW 垂直落差：{pair['ohtani']['ssw_dz_cm']:+.1f} cm\n鄧愷威 SSW 垂直落差：{pair['teng']['ssw_dz_cm']:+.1f} cm",
        transform=ax1.transAxes, ha="right", va="top", fontsize=8.4,
        bbox=dict(boxstyle="round,pad=0.35", fc="#FFFDF8", ec="#C8C8C8", alpha=0.94),
    )
    ax1.set_xlim(-84, 42)
    ax1.set_ylim(15, 190)
    ax1.set_xlabel("水平位置 x (cm，捕手視角 +x 朝一壘 / 向右橫掃)")
    ax1.set_ylabel("離地高度 z (cm)")
    ax1.set_title("(a) 本壘板看向投手視角：大谷 vs. 鄧愷威 Sweeper")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower left", fontsize=7.8, frameon=True)

    # 右圖 (b)：類圖 4 動態氣動位移終點對照 (pfx_x vs pfx_z)
    for p in SWEEPER_PITCHERS:
        item = pair[p]
        sp = item["spec"]
        c = sp["color"]
        m = sp["marker"]
        ax2.scatter(sp["scatter_pfx_x_cm"], sp["scatter_pfx_z_cm"], s=12, alpha=0.18, color=c, zorder=1)

        p_no = item["no_ssw"]["pfx_series_m"] * 100.0
        p_yes = item["with_ssw"]["pfx_series_m"] * 100.0
        p_e1 = item["eta1"]["pfx_series_m"] * 100.0

        # 階段 ① 到 ② 參考虛線
        ax2.scatter([p_e1[-1, 0]], [p_e1[-1, 1]], s=95, marker=m, facecolors="white", edgecolor=c, lw=1.8, zorder=4)
        ax2.annotate("", xy=(p_no[-1, 0], p_no[-1, 1]), xytext=(p_e1[-1, 0], p_e1[-1, 1]),
                     arrowprops=dict(arrowstyle="->", color=c, ls=":", lw=1.5, shrinkA=5, shrinkB=5))

        # 自原點 (0,0) 出發的完整氣動位移演化軌跡
        ax2.plot(p_no[:, 0], p_no[:, 1], color=c, ls="--", lw=1.8, alpha=0.85)
        ax2.plot(p_yes[:, 0], p_yes[:, 1], color=c, ls="-", lw=2.5)
        ax2.scatter([p_no[-1, 0]], [p_no[-1, 1]], s=110, marker=m, color=c, alpha=0.5, edgecolor="k", lw=1.1, zorder=5)
        ax2.scatter([p_yes[-1, 0]], [p_yes[-1, 1]], s=140, marker=m, color=c, edgecolor="k", lw=1.4, zorder=6,
                    label=f"{sp['name_zh']} ({sp['spin_rpm']:.0f} rpm, {sp['spin_axis_deg']:.0f}°, Δφ={sp['delta_phi_deg']:+.1f}°)")
        ax2.annotate("", xy=(p_yes[-1, 0], p_yes[-1, 1]), xytext=(p_no[-1, 0], p_no[-1, 1]),
                     arrowprops=dict(arrowstyle="->", color=c, lw=2.2, shrinkA=5, shrinkB=5))

    ax2.scatter([], [], s=85, marker="o", facecolors="white", edgecolor="gray", lw=1.8, label="① 純馬格努斯 (η=1)")
    ax2.scatter([], [], s=85, marker="o", color="gray", alpha=0.5, edgecolor="k", label="② 無 SSW ($\\eta_{\\mathrm{eff}} \\approx 0.35$)")
    ax2.scatter([], [], s=105, marker="o", color="gray", edgecolor="k", lw=1.4, label="③ 有 SSW（對齊 2026 實測）")
    ax2.axhline(0, color="gray", lw=0.9, ls=":")
    ax2.axvline(0, color="gray", lw=0.9, ls=":")
    ax2.set_xlim(-4, 62)
    ax2.set_ylim(-38, 24)
    ax2.set_xlabel("水平誘導位移 pfx_x (cm)")
    ax2.set_ylabel("垂直誘導位移 pfx_z (cm)")
    ax2.set_title("(b) 類圖 4 氣動位移軌跡：無 SSW (下墜) vs. 有 SSW (上升浮力)")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower left", fontsize=7.6, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def _create_anim_artists(ax1, ax2, specs: dict[str, dict]) -> dict:
    """建立雙子圖共用的所有 matplotlib Artists（供 GIF 匯出與即時互動視窗共用）。"""
    # 左圖 (a)：好球帶參考框與放球點 / 軌跡 / 球體
    ax1.plot([-21.6, 21.6, 21.6, -21.6, -21.6], [46, 46, 107, 107, 46], "k--", lw=1.2, alpha=0.65, label="好球帶參考框")
    ax1.axhline(0, color="#CCCCCC", lw=0.8)

    # 右圖 (b)：2026 實測散佈點底圖 + 原點交叉線
    scatter_bg: dict[str, object] = {}
    for p in SWEEPER_PITCHERS:
        sp = specs[p]
        scatter_bg[p] = ax2.scatter(
            sp["scatter_pfx_x_cm"], sp["scatter_pfx_z_cm"],
            s=13, alpha=0.18, color=sp["color"], zorder=1,
        )
    ax2.axhline(0, color="gray", lw=0.9, ls=":")
    ax2.axvline(0, color="gray", lw=0.9, ls=":")

    pitcher_artists: dict[str, dict] = {}
    for p in SWEEPER_PITCHERS:
        sp = specs[p]
        c = sp["color"]
        m = sp["marker"]

        # ax1 (Catcher's eye view x vs z)
        (rel_star1,) = ax1.plot([], [], marker="*", ms=11.0, mfc=c, mec="black", mew=0.7, ls="None", zorder=4)
        (bg_no1,) = ax1.plot([], [], color=c, ls=":", lw=1.0, alpha=0.30)
        (bg_yes1,) = ax1.plot([], [], color=c, ls=":", lw=1.0, alpha=0.30)
        (line_no1,) = ax1.plot([], [], color=c, ls="--", lw=1.8, alpha=0.82)
        (line_yes1,) = ax1.plot([], [], color=c, ls="-", lw=2.5, label=f"{sp['short_zh']} ST（有 SSW）")
        (conn1,) = ax1.plot([], [], color=c, ls="-", lw=1.4, alpha=0.75)
        (ball_no1,) = ax1.plot([], [], marker=m, ms=7.0, mfc="white", mec=c, mew=2.0, ls="None", zorder=5)
        (ball_yes1,) = ax1.plot([], [], marker=m, ms=7.0, mfc=c, mec="black", mew=1.1, ls="None", zorder=6)

        # ax2 (pfx_x vs pfx_z like fig4)
        (bg_e1_2,) = ax2.plot([], [], color=c, ls=":", lw=1.1, alpha=0.45)
        (dot_e1_2,) = ax2.plot([], [], marker=m, ms=8.0, mfc="white", mec=c, mew=1.6, ls="None", zorder=4)
        (bg_no2,) = ax2.plot([], [], color=c, ls=":", lw=1.0, alpha=0.28)
        (bg_yes2,) = ax2.plot([], [], color=c, ls=":", lw=1.0, alpha=0.28)
        (line_no2,) = ax2.plot([], [], color=c, ls="--", lw=1.8, alpha=0.85)
        (line_yes2,) = ax2.plot([], [], color=c, ls="-", lw=2.5, label=f"{sp['name_zh']} ({sp['spin_rpm']:.0f} rpm, {sp['spin_axis_deg']:.0f}°)")
        (conn2,) = ax2.plot([], [], color=c, ls="-", lw=1.6, alpha=0.8)
        (ball_no2,) = ax2.plot([], [], marker=m, ms=8.5, mfc="white", mec=c, mew=2.0, ls="None", zorder=5)
        (ball_yes2,) = ax2.plot([], [], marker=m, ms=9.5, mfc=c, mec="black", mew=1.2, ls="None", zorder=6)

        pitcher_artists[p] = {
            "rel_star1": rel_star1,
            "bg_no1": bg_no1,
            "bg_yes1": bg_yes1,
            "line_no1": line_no1,
            "line_yes1": line_yes1,
            "conn1": conn1,
            "ball_no1": ball_no1,
            "ball_yes1": ball_yes1,
            "bg_e1_2": bg_e1_2,
            "dot_e1_2": dot_e1_2,
            "bg_no2": bg_no2,
            "bg_yes2": bg_yes2,
            "line_no2": line_no2,
            "line_yes2": line_yes2,
            "conn2": conn2,
            "ball_no2": ball_no2,
            "ball_yes2": ball_yes2,
        }

    ax1.plot([], [], color="#444444", ls="--", lw=1.8, label="虛線 / 空心：無 SSW（僅馬格努斯）")
    ax1.set_xlim(-84, 42)
    ax1.set_ylim(15, 190)
    ax1.set_xlabel("水平位置 x (cm，捕手視角 +x 朝一壘 / 向右橫掃)")
    ax1.set_ylabel("離地高度 z (cm)")
    ax1.set_title("(a) 本壘板看向投手視角：3D 飛行透視軌跡")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower left", fontsize=7.8, frameon=True)

    ax2.plot([], [], color="#444444", ls="--", lw=1.8, label="無 SSW ($\\eta_{\\mathrm{eff}}$ 修正 Gyro)")
    ax2.plot([], [], color="#444444", ls="-", lw=2.3, label="有 SSW（含縫線尾流升力）")
    ax2.set_xlim(-4, 62)
    ax2.set_ylim(-38, 24)
    ax2.set_xlabel("水平誘導位移 pfx_x (cm)")
    ax2.set_ylabel("垂直誘導位移 pfx_z (cm)")
    ax2.set_title("(b) 類圖 4 動態氣動位移演化 (pfx_x vs. pfx_z)")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower left", fontsize=7.5, frameon=True)

    hud1 = ax1.text(
        0.97, 0.96, "", transform=ax1.transAxes, ha="right", va="top", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.32", fc="#FFFDF8", ec="#C8C8C8", alpha=0.94),
        zorder=7,
    )
    hud2 = ax2.text(
        0.03, 0.96, "", transform=ax2.transAxes, ha="left", va="top", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", fc="#F7F9FC", ec="#B0C4DE", alpha=0.94),
        zorder=7,
    )

    return {
        "pitchers": pitcher_artists,
        "scatter_bg": scatter_bg,
        "hud1": hud1,
        "hud2": hud2,
    }


def _configure_pair_backgrounds(
    artists: dict,
    pair_res: dict[str, dict],
    active_pitchers: list[str],
    include_eta1: bool,
) -> None:
    """更新背景淡色完整軌跡與顯示/隱藏狀態。"""
    for p in SWEEPER_PITCHERS:
        visible = p in active_pitchers
        pa = artists["pitchers"][p]
        artists["scatter_bg"][p].set_visible(visible)

        if not visible:
            for art in pa.values():
                art.set_visible(False)
            continue

        for k, art in pa.items():
            if k in ("bg_e1_2", "dot_e1_2"):
                art.set_visible(include_eta1)
            else:
                art.set_visible(True)

        item = pair_res[p]
        t_no = item["no_ssw"]["trajectory"]
        t_yes = item["with_ssw"]["trajectory"]
        p_no = item["no_ssw"]["pfx_series_m"] * 100.0
        p_yes = item["with_ssw"]["pfx_series_m"] * 100.0

        pa["rel_star1"].set_data([t_yes[0, 1] * 100.0], [t_yes[0, 3] * 100.0])
        pa["bg_no1"].set_data(t_no[:, 1] * 100.0, t_no[:, 3] * 100.0)
        pa["bg_yes1"].set_data(t_yes[:, 1] * 100.0, t_yes[:, 3] * 100.0)
        pa["bg_no2"].set_data(p_no[:, 0], p_no[:, 1])
        pa["bg_yes2"].set_data(p_yes[:, 0], p_yes[:, 1])

        if include_eta1 and item["eta1"] is not None:
            p_e1 = item["eta1"]["pfx_series_m"] * 100.0
            pa["bg_e1_2"].set_data(p_e1[:, 0], p_e1[:, 1])
            pa["dot_e1_2"].set_data([p_e1[-1, 0]], [p_e1[-1, 1]])
        else:
            pa["bg_e1_2"].set_data([], [])
            pa["dot_e1_2"].set_data([], [])


def _render_pair_frame(
    artists: dict,
    pair_res: dict[str, dict],
    active_pitchers: list[str],
    t_curr: float,
    ssw_scale: float,
    eta_mult: float,
) -> tuple:
    """繪製單一物理時刻 t_curr（s）的雙子圖動畫影格並回傳更新後的 Artists。"""
    hud1_lines = [f"本壘看投手視角｜t = {t_curr * 1000.0:5.1f} ms"]
    hud2_lines = [f"SSW 強度 = {ssw_scale * 100:.0f}%  |  η 倍率 = {eta_mult:.2f}×"]
    all_arrived = True

    for p in active_pitchers:
        pa = artists["pitchers"][p]
        item = pair_res[p]
        sp = item["spec"]

        s_no, p_no_now, arr_no = _sample_state_at_time(item["no_ssw"], t_curr)
        s_yes, p_yes_now, arr_yes = _sample_state_at_time(item["with_ssw"], t_curr)
        all_arrived = all_arrived and arr_no and arr_yes

        t_no = item["no_ssw"]["trajectory"]
        t_yes = item["with_ssw"]["trajectory"]
        mask_no = t_no[:, 0] <= t_curr
        mask_yes = t_yes[:, 0] <= t_curr

        # ax1：x vs z 與距離相依球體尺寸
        xs_no = np.append(t_no[mask_no, 1], s_no[0]) * 100.0
        zs_no = np.append(t_no[mask_no, 3], s_no[2]) * 100.0
        xs_yes = np.append(t_yes[mask_yes, 1], s_yes[0]) * 100.0
        zs_yes = np.append(t_yes[mask_yes, 3], s_yes[2]) * 100.0

        pa["line_no1"].set_data(xs_no, zs_no)
        pa["line_yes1"].set_data(xs_yes, zs_yes)
        pa["conn1"].set_data([s_no[0] * 100.0, s_yes[0] * 100.0], [s_no[2] * 100.0, s_yes[2] * 100.0])
        pa["ball_no1"].set_data([s_no[0] * 100.0], [s_no[2] * 100.0])
        pa["ball_yes1"].set_data([s_yes[0] * 100.0], [s_yes[2] * 100.0])
        pa["ball_no1"].set_markersize(_perspective_marker_size(float(s_no[1]), float(t_no[0, 2])))
        pa["ball_yes1"].set_markersize(_perspective_marker_size(float(s_yes[1]), float(t_yes[0, 2])))

        # ax2：pfx_x vs pfx_z
        pfx_no_arr = item["no_ssw"]["pfx_series_m"]
        pfx_yes_arr = item["with_ssw"]["pfx_series_m"]
        px_no = np.append(pfx_no_arr[mask_no, 0], p_no_now[0]) * 100.0
        pz_no = np.append(pfx_no_arr[mask_no, 1], p_no_now[1]) * 100.0
        px_yes = np.append(pfx_yes_arr[mask_yes, 0], p_yes_now[0]) * 100.0
        pz_yes = np.append(pfx_yes_arr[mask_yes, 1], p_yes_now[1]) * 100.0

        pa["line_no2"].set_data(px_no, pz_no)
        pa["line_yes2"].set_data(px_yes, pz_yes)
        pa["conn2"].set_data([p_no_now[0] * 100.0, p_yes_now[0] * 100.0], [p_no_now[1] * 100.0, p_yes_now[1] * 100.0])
        pa["ball_no2"].set_data([p_no_now[0] * 100.0], [p_no_now[1] * 100.0])
        pa["ball_yes2"].set_data([p_yes_now[0] * 100.0], [p_yes_now[1] * 100.0])

        dz_now = (s_yes[2] - s_no[2]) * 100.0
        dx_now = (s_yes[0] - s_no[0]) * 100.0
        dpfx_z = (p_yes_now[1] - p_no_now[1]) * 100.0
        dpfx_x = (p_yes_now[0] - p_no_now[0]) * 100.0
        y_curr = float(s_yes[1])
        hud1_lines.append(f"{sp['short_zh']}: y={y_curr:4.1f} m | SSW即時高度差 Δz={dz_now:+5.1f} cm")
        hud2_lines.append(
            f"{sp['short_zh']}: SSW位移 (Δx={dpfx_x:+5.1f}, Δz={dpfx_z:+5.1f}) cm | Δφ={sp['delta_phi_deg']:+.1f}°"
        )

    if all_arrived:
        hud1_lines.append("（已抵達本壘板：空心＝無 SSW，實心＝有 SSW）")
    artists["hud1"].set_text("\n".join(hud1_lines))
    artists["hud2"].set_text("\n".join(hud2_lines))

    flat_artists = [artists["hud1"], artists["hud2"]]
    for p in SWEEPER_PITCHERS:
        flat_artists.extend(artists["pitchers"][p].values())
    return tuple(flat_artists)


def save_sweeper_ssw_animation_gif(
    specs: dict[str, dict],
    out_path: Path | None = None,
    fps: int = 25,
    n_frames: int = 70,
    pause_frames: int = 25,
) -> Path:
    """匯出大谷翔平 vs. 鄧愷威 Sweeper 有／無 SSW 雙子圖動態 GIF。"""
    setup_matplotlib()
    if out_path is None:
        out_path = FIG_DIR / "fig_sweeper_ssw_animation.gif"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pair_res = run_pair_simulation(specs, ssw_scale=1.0, eta_mult=1.0, align_release=False, include_eta1=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.3), gridspec_kw={"width_ratios": [1.08, 1.15]})
    artists = _create_anim_artists(ax1, ax2, specs)
    _configure_pair_backgrounds(artists, pair_res, SWEEPER_PITCHERS, include_eta1=True)

    t_end = max(
        float(pair_res[p]["with_ssw"]["flight_time"]) for p in SWEEPER_PITCHERS
    )
    t_schedule = np.concatenate([
        np.linspace(0.0, t_end, n_frames),
        np.full(pause_frames, t_end),
    ])

    def _update(frame_idx: int):
        return _render_pair_frame(artists, pair_res, SWEEPER_PITCHERS, float(t_schedule[frame_idx]), 1.0, 1.0)

    fig.tight_layout()
    anim = FuncAnimation(fig, _update, frames=len(t_schedule), interval=int(1000 / fps), blit=False)
    anim.save(out_path, writer=PillowWriter(fps=fps), dpi=130)
    plt.close(fig)
    return out_path


def launch_interactive_sweeper_ssw_simulator(
    specs: dict[str, dict],
    default_mode: str = "both",
    show: bool = True,
):
    """開啟「本壘板看向投手視角 + 類圖 4 位移圖」之即時互動 Sweeper SSW 動態模擬視窗。"""
    setup_matplotlib()
    if default_mode not in MODE_LABELS:
        default_mode = "both"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 7.4), gridspec_kw={"width_ratios": [1.08, 1.15]})
    fig.subplots_adjust(left=0.06, right=0.97, top=0.91, bottom=0.33, wspace=0.23)
    artists = _create_anim_artists(ax1, ax2, specs)

    n_play = 70
    n_pause = 25
    total_frames = n_play + n_pause

    state = {
        "mode": default_mode,
        "active_pitchers": SWEEPER_PITCHERS if default_mode == "both" else [default_mode],
        "ssw_scale": 1.0,
        "eta_mult": 1.0,
        "align_release": False,
        "include_eta1": False,
        "paused": False,
        "frame_idx": 0,
        "pair_res": None,
        "t_schedule": None,
    }

    def _recompute(reset_frame: bool = True):
        state["active_pitchers"] = SWEEPER_PITCHERS if state["mode"] == "both" else [state["mode"]]
        pair_res = run_pair_simulation(
            specs,
            ssw_scale=state["ssw_scale"],
            eta_mult=state["eta_mult"],
            align_release=state["align_release"],
            include_eta1=state["include_eta1"],
        )
        t_end = max(
            max(float(pair_res[p]["with_ssw"]["flight_time"]), float(pair_res[p]["no_ssw"]["flight_time"]))
            for p in state["active_pitchers"]
        )
        state["pair_res"] = pair_res
        state["t_schedule"] = np.concatenate([
            np.linspace(0.0, t_end, n_play),
            np.full(n_pause, t_end),
        ])
        _configure_pair_backgrounds(artists, pair_res, state["active_pitchers"], state["include_eta1"])
        if reset_frame:
            state["frame_idx"] = 0
        _render_pair_frame(
            artists,
            pair_res,
            state["active_pitchers"],
            float(state["t_schedule"][state["frame_idx"]]),
            state["ssw_scale"],
            state["eta_mult"],
        )
        fig.canvas.draw_idle()

    # 底部四欄控制列（版面清晰不重疊）
    mode_list = list(MODE_LABELS.values())
    ax_mode = fig.add_axes([0.05, 0.04, 0.16, 0.19], facecolor="#F7F9FC")
    ax_mode.set_title("顯示投手模式", fontsize=9.5, fontweight="bold")
    radio_mode = RadioButtons(ax_mode, mode_list, active=mode_list.index(MODE_LABELS[default_mode]))

    ax_ssw = fig.add_axes([0.33, 0.175, 0.25, 0.035])
    slider_ssw = Slider(ax_ssw, "SSW 縫線尾流強度 (%)", 0.0, 150.0, valinit=100.0, valstep=5.0)

    ax_eta = fig.add_axes([0.33, 0.11, 0.25, 0.035])
    slider_eta = Slider(ax_eta, "旋轉效率 η 倍率", 0.50, 2.00, valinit=1.00, valstep=0.05)

    ax_opts = fig.add_axes([0.62, 0.06, 0.20, 0.16], facecolor="#F7F9FC")
    ax_opts.set_title("實驗對照選項", fontsize=9.2, fontweight="bold")
    check_opts = CheckButtons(
        ax_opts,
        ["對齊共同放球點", "顯示純馬格努斯 (η=1)"],
        [state["align_release"], state["include_eta1"]],
    )

    ax_toggle = fig.add_axes([0.85, 0.17, 0.11, 0.055])
    btn_toggle = Button(ax_toggle, "暫停")

    ax_replay = fig.add_axes([0.85, 0.10, 0.11, 0.055])
    btn_replay = Button(ax_replay, "重播")

    ax_reset = fig.add_axes([0.85, 0.03, 0.11, 0.055])
    btn_reset = Button(ax_reset, "重設參數")

    def _on_mode_change(lbl: str):
        state["mode"] = LABEL_TO_MODE[lbl]
        _recompute(reset_frame=True)

    def _on_slider_change(_val):
        state["ssw_scale"] = float(slider_ssw.val) / 100.0
        state["eta_mult"] = float(slider_eta.val)
        _recompute(reset_frame=True)

    def _on_check_change(lbl: str):
        if lbl == "對齊共同放球點":
            state["align_release"] = not state["align_release"]
        elif lbl == "顯示純馬格努斯 (η=1)":
            state["include_eta1"] = not state["include_eta1"]
        _recompute(reset_frame=True)

    def _on_toggle(_event):
        state["paused"] = not state["paused"]
        btn_toggle.label.set_text("繼續" if state["paused"] else "暫停")
        fig.canvas.draw_idle()

    def _on_replay(_event):
        state["paused"] = False
        btn_toggle.label.set_text("暫停")
        state["frame_idx"] = 0
        _render_pair_frame(
            artists,
            state["pair_res"],
            state["active_pitchers"],
            float(state["t_schedule"][0]),
            state["ssw_scale"],
            state["eta_mult"],
        )
        fig.canvas.draw_idle()

    def _on_reset(_event):
        slider_ssw.set_val(100.0)
        slider_eta.set_val(1.00)
        if state["align_release"]:
            check_opts.set_active(0)
        if state["include_eta1"]:
            check_opts.set_active(1)
        _recompute(reset_frame=True)

    radio_mode.on_clicked(_on_mode_change)
    slider_ssw.on_changed(_on_slider_change)
    slider_eta.on_changed(_on_slider_change)
    check_opts.on_clicked(_on_check_change)
    btn_toggle.on_clicked(_on_toggle)
    btn_replay.on_clicked(_on_replay)
    btn_reset.on_clicked(_on_reset)

    controls = {
        "radio_mode": radio_mode,
        "slider_ssw": slider_ssw,
        "slider_eta": slider_eta,
        "check_opts": check_opts,
        "btn_toggle": btn_toggle,
        "btn_replay": btn_replay,
        "btn_reset": btn_reset,
        "state": state,
        "render_frame": lambda idx: _render_pair_frame(
            artists,
            state["pair_res"],
            state["active_pitchers"],
            float(state["t_schedule"][idx]),
            state["ssw_scale"],
            state["eta_mult"],
        ),
    }

    _recompute(reset_frame=True)

    def _tick(_step):
        if not state["paused"]:
            state["frame_idx"] = (state["frame_idx"] + 1) % total_frames
        return _render_pair_frame(
            artists,
            state["pair_res"],
            state["active_pitchers"],
            float(state["t_schedule"][state["frame_idx"]]),
            state["ssw_scale"],
            state["eta_mult"],
        )

    anim = FuncAnimation(fig, _tick, interval=35, blit=False, cache_frame_data=False)
    fig._sweeper_ssw_refs = (anim, controls)

    if show:
        plt.show()
    return fig, anim, controls
