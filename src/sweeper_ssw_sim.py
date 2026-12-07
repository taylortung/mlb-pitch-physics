"""獨立物理模組：大谷翔平 vs. 鄧愷威 Sweeper（ST）有／無縫線尾流效應（SSW）捕手視角動態比較。

視角與設計原則：
- 採用「真實捕手視角針孔透視投影（Catcher's-Eye Perspective）」：假設捕手蹲在本壘後方
  (y_eye = -2.2 m, z_eye = 0.85 m) 平視投手丘，將三維飛行軌跡投影至本壘中央平面 (y = Y_PLATE)。
- 在本壘處保持嚴格 1:1 真實公分比例（好球帶與進壘點即為真實公分座標），同時保留遠端投手丘、
  放球點與距離遞近的球體透視放大效應，清楚突顯純馬格努斯與樣本內現象學校準軌跡逾 20 cm 之描述性 PFX 位移差。
- 一律使用 SI 制，僅依賴既有 `src.*` 模組，不修改任何現有程式碼。
"""

from pathlib import Path

from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import FancyBboxPatch, Polygon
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

# 捕手眼位座標（本壘後方約 2.2 m、蹲姿眼高 0.85 m）
Y_EYE = -2.20
Z_EYE = 0.85
REPORT_TITLE = "大谷翔平 vs. 鄧愷威 Sweeper 捕手視角透視對比：純馬格努斯 vs. 現象學校準軌跡"


def _project_catcher_view(x_m: np.ndarray | float, y_m: np.ndarray | float, z_m: np.ndarray | float):
    """將 3D 空間座標 (m) 針孔透視投影至本壘中央平面 (y = Y_PLATE)，回傳 (X_cm, Z_cm, scale)。"""
    x_arr = np.asarray(x_m, dtype=float)
    y_arr = np.asarray(y_m, dtype=float)
    z_arr = np.asarray(z_m, dtype=float)
    denom = np.maximum(y_arr - Y_EYE, 0.25)
    scale = (Y_PLATE - Y_EYE) / denom
    x_proj_cm = scale * x_arr * 100.0
    z_proj_cm = (Z_EYE + scale * (z_arr - Z_EYE)) * 100.0
    return x_proj_cm, z_proj_cm, scale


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

    reached_target = False
    for _ in range(max_steps):
        if s[1] <= y_target:
            reached_target = True
            break
        s_next = _step_rk4_ssw(s, dt, omega, env, c_ssw_x, c_ssw_z)
        if s_next[1] < y_target:
            lo, hi = 0.0, dt
            f_lo = float(s[1] - y_target)
            f_hi = float(s_next[1] - y_target)
            if f_lo < 0.0 or f_hi > 0.0:
                raise RuntimeError(f"Sweeper 終止求根區間無效：f(0)={f_lo:.3e}, f(dt)={f_hi:.3e}")
            tau = min(max((y_target - s[1]) / s[4] if abs(s[4]) > 1e-12 else 0.5 * dt, lo), hi)
            trial = s
            err_y = f_lo
            for _ in range(50):
                trial = _step_rk4_ssw(s, tau, omega, env, c_ssw_x, c_ssw_z)
                err_y = float(trial[1] - y_target)
                if err_y > 0.0:
                    lo = tau
                else:
                    hi = tau
                if abs(err_y) < 1e-12 or ((hi - lo) < 1e-14 and abs(err_y) < 1e-10):
                    break
                vy_mid = float(trial[4])
                if abs(vy_mid) > 1e-12:
                    cand = tau - err_y / vy_mid
                    tau = cand if (lo < cand < hi) else 0.5 * (lo + hi)
                else:
                    tau = 0.5 * (lo + hi)
            if abs(err_y) >= 1e-10:
                raise RuntimeError(f"Sweeper 模擬本壘終止求根未收斂：residual={err_y:.3e} m")
            s_end = trial
            t += tau
            rows.append(np.concatenate([[t], s_end]))
            s = s_end
            reached_target = True
            break
        s = s_next
        t += dt
        rows.append(np.concatenate([[t], s]))
    if not reached_target:
        raise RuntimeError(f"Sweeper trajectory did not reach target plane y={y_target:.4f} m")

    traj = np.asarray(rows, dtype=float)

    if nomag_traj is None:
        env_nomag = Environment(rho=env.rho, cd=env.cd, wind=env.wind, use_magnus=False, use_gravity=env.use_gravity)
        res_nomag = simulate_pitch(init_state, np.zeros(3), env=env_nomag, method="rk4", dt=dt, y_target=y_target, compute_pfx=False)
        nomag_traj = res_nomag["trajectory"]

    pfx_series = _compute_pfx_series(traj, nomag_traj)
    proj_x_cm, proj_z_cm, proj_scale = _project_catcher_view(traj[:, 1], traj[:, 2], traj[:, 3])
    proj_series = np.column_stack([proj_x_cm, proj_z_cm, proj_scale])

    return {
        "trajectory": traj,
        "nomag_trajectory": nomag_traj,
        "pfx_series_m": pfx_series,
        "proj_series": proj_series,
        "plate_x": float(traj[-1, 1]),
        "plate_z": float(traj[-1, 3]),
        "pfx_x": float(pfx_series[-1, 0]),
        "pfx_z": float(pfx_series[-1, 1]),
        "flight_time": float(traj[-1, 0]),
    }


def _load_eta_map() -> dict[str, float]:
    """讀取 exp1_sweeper_comparison.csv 中之模型等效旋轉縮放參數 η_eff。"""
    eta_map: dict[str, float] = {}
    sw_path = PROCESSED_DIR / "exp1_sweeper_comparison.csv"
    if sw_path.exists():
        sw_df = pd.read_csv(sw_path)
        for _, r in sw_df.iterrows():
            eta_map[str(r["pitcher"])] = float(r["eta_opt"])
    return eta_map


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

    eta_map = _load_eta_map()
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
    """依互動參數重算兩位投手之「無 SSW」、「有 SSW」及選用「純馬格努斯 (η_eff=1)」軌跡。"""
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


def _sample_catcher_state_at_time(sim: dict, t: float) -> tuple[np.ndarray, float, float, float, bool]:
    """依時間 t 內插 [state_6], 投影 (X_cm, Z_cm, scale) 與抵達旗標。"""
    traj = sim["trajectory"]
    proj = sim["proj_series"]
    ts = traj[:, 0]
    if t <= ts[0]:
        return traj[0, 1:7].copy(), float(proj[0, 0]), float(proj[0, 1]), float(proj[0, 2]), False
    if t >= ts[-1]:
        return traj[-1, 1:7].copy(), float(proj[-1, 0]), float(proj[-1, 1]), float(proj[-1, 2]), True

    idx = int(np.searchsorted(ts, t, side="right")) - 1
    idx = min(max(idx, 0), len(ts) - 2)
    dt_seg = ts[idx + 1] - ts[idx]
    alpha = (t - ts[idx]) / dt_seg if dt_seg > 0.0 else 0.0
    st = traj[idx, 1:7] + alpha * (traj[idx + 1, 1:7] - traj[idx, 1:7])
    pr = proj[idx] + alpha * (proj[idx + 1] - proj[idx])
    return st, float(pr[0]), float(pr[1]), float(pr[2]), False


def _scale_to_markersize(scale: float) -> float:
    """將針孔透視倍率映射為視覺球體半徑（遠端約 6.5 pt，本壘板 19.5 pt，突顯進壘重點）。"""
    return float(np.clip(5.0 + 14.5 * scale, 6.0, 19.8))


def _draw_catcher_scene(ax, compact: bool = False) -> None:
    """繪製聚焦放大版捕手視角場景：1:1 大好球帶、透視投球走廊、遠端投手板與本壘板寬度基準座。"""
    ax.set_facecolor("#FAFBFD")

    # 遠景視平線參考（眼高 z = 0.85 m）
    ax.axhline(Z_EYE * 100.0, color="#E8ECF2", lw=1.0, zorder=0)

    # 投球土道透視梯形（y = 3.5 m ~ 18.44 m，柔和襯托縱深感）
    lane_x = np.array([-0.90, 0.90, 0.90, -0.90])
    lane_y = np.array([3.5, 3.5, 18.44, 18.44])
    lane_z = np.array([0.0, 0.0, 0.254, 0.254])
    lx, lz, _ = _project_catcher_view(lane_x, lane_y, lane_z)
    ax.add_patch(Polygon(np.column_stack([lx, lz]), closed=True, facecolor="#F4EFE6", edgecolor="none", alpha=0.52, zorder=0))
    ax.plot([lx[0], lx[3]], [lz[0], lz[3]], color="#CFC2B2", lw=1.1, zorder=1)
    ax.plot([lx[1], lx[2]], [lz[1], lz[2]], color="#CFC2B2", lw=1.1, zorder=1)

    # 深度距離導引線（y = 6, 10, 15 m）：保留乾淨透視橫線，只於左側外側空白帶標註 6 m 避免撞框或撞球路
    depth_fs = 7.4 if compact else 8.2
    for d_m in [6.0, 10.0, 15.0]:
        z_ground = 0.254 * max(0.0, (d_m - 12.0) / 6.44)
        gx, gz, _ = _project_catcher_view(np.array([-0.90, 0.90]), np.array([d_m, d_m]), np.array([z_ground, z_ground]))
        ax.plot(gx, gz, color="#D6CCC0", ls=":", lw=1.0, zorder=1)
        if d_m == 6.0:
            ax.text(gx[0] - 1.2, gz[0] + 0.8, "6 m", fontsize=depth_fs, color="#7D7266", va="bottom", ha="right", fontweight="bold")

    # 遠端投手板（寬 0.61 m，位於 y = 18.44 m, z = 0.254 m），標籤移至好球帶左外側大片空白並拉線指示
    rx, rz, _ = _project_catcher_view(np.array([-0.305, 0.305]), np.array([18.44, 18.44]), np.array([0.254, 0.254]))
    ax.plot(rx, rz, color="#444444", lw=4.0, solid_capstyle="butt", zorder=2)
    ax.annotate(
        "投手板\n(18.44 m)",
        xy=(float(rx[0]), float(rz[0])),
        xytext=(-23.5, float(rz[0])),
        fontsize=7.4 if compact else 8.2, color="#555555", ha="right", va="center", fontweight="bold",
        arrowprops=dict(arrowstyle="-", color="#999999", lw=0.9, ls=":"),
        zorder=2,
    )

    # 好球帶 1:1 真實公分框架（y = Y_PLATE 處 scale = 1.0，寬 43.2 cm × 高 61.0 cm）
    sz_left, sz_right = -21.6, 21.6
    sz_bot, sz_top = 46.0, 107.0
    ax.add_patch(
        Polygon(
            [[sz_left, sz_bot], [sz_right, sz_bot], [sz_right, sz_top], [sz_left, sz_top]],
            closed=True, facecolor="#FFFFFF", edgecolor="none", alpha=0.68, zorder=1,
        )
    )
    ax.plot(
        [sz_left, sz_right, sz_right, sz_left, sz_left],
        [sz_bot, sz_bot, sz_top, sz_top, sz_bot],
        color="#1A1A1A", ls="--", lw=2.2, zorder=3, label="好球帶（43.2 × 61.0 cm）",
    )
    ax.text(
        0.0, sz_top + 1.8, "好球帶 (43.2 × 61.0 cm)",
        fontsize=8.6 if compact else 9.6, fontweight="bold", color="#222222", ha="center", va="bottom", zorder=4,
    )
    # 清晰九宮格輔助線
    for x_grid in [sz_left + (sz_right - sz_left) / 3.0, sz_left + 2.0 * (sz_right - sz_left) / 3.0]:
        ax.plot([x_grid, x_grid], [sz_bot, sz_top], color="#AAB4C2", ls=":", lw=1.0, zorder=2)
    for z_grid in [sz_bot + (sz_top - sz_bot) / 3.0, sz_bot + 2.0 * (sz_top - sz_bot) / 3.0]:
        ax.plot([sz_left, sz_right], [z_grid, z_grid], color="#AAB4C2", ls=":", lw=1.0, zorder=2)

    # 好球帶正下方 1:1 等寬本壘板基準座（高度加大讓文字穩包框內）
    hp_poly = np.array([
        [sz_left, 34.0],
        [sz_right, 34.0],
        [sz_right, 29.6],
        [0.0, 25.0],
        [sz_left, 29.6],
    ])
    ax.plot([sz_left, sz_left], [34.0, sz_bot], color="#999999", ls=":", lw=1.0, zorder=1)
    ax.plot([sz_right, sz_right], [34.0, sz_bot], color="#999999", ls=":", lw=1.0, zorder=1)
    ax.add_patch(Polygon(hp_poly, closed=True, facecolor="white", edgecolor="#333333", lw=1.8, zorder=3))
    ax.text(
        0.0, 30.3, "本壘板 (43.2 cm)",
        fontsize=7.6 if compact else 8.4, fontweight="bold", color="#333333", ha="center", va="center", zorder=4,
    )

    # 聚焦放大好球帶與重點變化區（頂部留足空間避免好球帶標題頂框）
    ax.set_xlim(-46.5, 48.5)
    ax.set_ylim(23.0, 115.5)
    ax.set_aspect("equal", adjustable="box")
    if compact:
        ax.set_xlabel("水平位置 plate_x (cm，+x 朝一壘)", fontsize=9.0, fontweight="bold", labelpad=3)
        ax.set_ylabel("離地高度 plate_z (cm)", fontsize=9.0, fontweight="bold", labelpad=3)
        ax.tick_params(axis="both", labelsize=8.4)
    else:
        ax.set_xlabel("本壘板水平位置 plate_x (cm，捕手視角 +x 朝一壘側)", fontsize=10.6, fontweight="bold")
        ax.set_ylabel("本壘板離地高度 plate_z (cm)", fontsize=10.6, fontweight="bold")
        ax.tick_params(axis="both", labelsize=9.6)
    ax.grid(alpha=0.20)


def plot_sweeper_ssw_static(specs: dict[str, dict], out_path: Path | None = None) -> Path:
    """輸出單一張聚焦放大版捕手視角透視靜態對比圖（300 DPI PNG）。"""
    setup_matplotlib()
    if out_path is None:
        out_path = FIG_DIR / "fig_sweeper_ssw_comparison.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pair = run_pair_simulation(specs, ssw_scale=1.0, eta_mult=1.0, align_release=False, include_eta1=False)
    fig = plt.figure(figsize=(13.8, 7.9))
    ax = fig.add_axes([0.055, 0.095, 0.545, 0.815])
    fig.suptitle(REPORT_TITLE, fontsize=14.2, fontweight="bold", y=0.968)
    _draw_catcher_scene(ax)

    summary_blocks = []
    # 將重點標註框固定配置於好球帶左右外側空白帶，字體放大且絕不遮擋軌跡與深度線
    callout_Targets = {
        "ohtani": {"box_x": -23.0, "box_z": 49.5, "ha": "right"},
        "teng": {"box_x": +23.0, "box_z": 64.5, "ha": "left"},
    }

    for p in SWEEPER_PITCHERS:
        item = pair[p]
        sp = item["spec"]
        c = sp["color"]
        m = sp["marker"]
        pr_no = item["no_ssw"]["proj_series"]
        pr_yes = item["with_ssw"]["proj_series"]

        # 遠端放球點星號標記（放大）
        ax.scatter([pr_yes[0, 0]], [pr_yes[0, 1]], marker="*", s=185, color=c, edgecolor="black", lw=0.9, zorder=5)

        # 無 SSW（粗虛線＋大空心點）與有 SSW（特粗實線＋大實心點）透視軌跡
        ax.plot(pr_no[:, 0], pr_no[:, 1], color=c, ls="--", lw=2.6, alpha=0.90, zorder=4)
        ax.plot(
            pr_yes[:, 0], pr_yes[:, 1], color=c, ls="-", lw=3.8, zorder=5,
            label=f"{sp['name_zh']} ST（{sp['spin_rpm']:.0f} rpm, 轉軸 {sp['spin_axis_deg']:.1f}°）",
        )

        nx, nz = float(pr_no[-1, 0]), float(pr_no[-1, 1])
        yx, yz = float(pr_yes[-1, 0]), float(pr_yes[-1, 1])
        ax.scatter([nx], [nz], s=230, marker=m, facecolors="white", edgecolor=c, lw=2.6, zorder=6)
        ax.scatter([yx], [yz], s=285, marker=m, color=c, edgecolor="black", lw=1.7, zorder=7)
        ax.annotate(
            "", xy=(yx, yz), xytext=(nx, nz),
            arrowprops=dict(arrowstyle="-|>,head_width=0.55,head_length=0.88", color=c, lw=3.0, shrinkA=7, shrinkB=8),
            zorder=8,
        )

        co = callout_Targets[p]
        mid_x, mid_z = 0.5 * (nx + yx), 0.5 * (nz + yz)
        ax.annotate(
            f"{sp['short_zh']} 描述性 PFX 位移差\n垂直 Δz = {item['ssw_dz_cm']:+.1f} cm\n橫移 Δx = {item['ssw_dx_cm']:+.1f} cm",
            xy=(mid_x, mid_z),
            xytext=(co["box_x"], co["box_z"]),
            ha=co["ha"], va="center", fontsize=9.2, fontweight="bold", color=c,
            bbox=dict(boxstyle="round,pad=0.34", fc="white", ec=c, lw=1.7, alpha=0.96),
            arrowprops=dict(arrowstyle="->", color=c, lw=1.5, ls="--"),
            zorder=9,
        )

        summary_blocks.append(
            f"■ {sp['name_zh']} ST（N = {sp['n_pitches']}，η_eff = {sp['eta_opt']*100:.1f}%）\n"
            f"   • 初速 {sp['v0_m_s']:.1f} m/s ｜ 轉速 {sp['spin_rpm']:.0f} rpm ｜ 光學轉軸 {sp['spin_axis_deg']:.1f}°\n"
            f"   • 純馬格努斯進壘：({nx:+.1f}, {nz:.1f}) cm\n"
            f"   • 現象學校準進壘：({yx:+.1f}, {yz:.1f}) cm\n"
            f"   ★ 描述性 PFX 位移差總距：{item['ssw_dist_cm']:.1f} cm（垂直差 {item['ssw_dz_cm']:+.1f} cm）"
        )

    avg_eta = float(np.mean([specs[p]["eta_opt"] for p in SWEEPER_PITCHERS]))
    ax.plot([], [], color="#333333", ls="-", lw=3.5, label="實線 / 實心：現象學校準軌跡（對齊實測 PFX）")
    ax.plot([], [], color="#333333", ls="--", lw=2.5, label=f"虛線 / 空心：純馬格努斯軌跡（$\\eta_{{\\mathrm{{eff}}}} \\approx {avg_eta:.2f}$）")
    ax.scatter([], [], s=140, marker="*", color="#666666", edgecolor="black", label="遠端放球點 ($y \\approx 16.5$ m)")

    ax.legend(
        loc="upper left", bbox_to_anchor=(1.035, 1.00),
        fontsize=9.3, frameon=True, facecolor="white", edgecolor="#C8D0DC", borderpad=0.65, labelspacing=0.55,
    )
    ax.text(
        1.035, 0.61,
        "【描述性 PFX 位移差摘要（樣本內現象學校準）】\n\n" + "\n\n".join(summary_blocks),
        transform=ax.transAxes, ha="left", va="top", fontsize=9.3, linespacing=1.42,
        bbox=dict(boxstyle="round,pad=0.52", fc="#FFFDF7", ec="#B8C4D4", lw=1.4, alpha=0.98),
    )

    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def _create_catcher_anim_artists(
    ax, specs: dict[str, dict], compact: bool = False, panel_ax=None
) -> dict:
    """建立捕手視角動畫共用的 matplotlib Artists（供 GIF 匯出與互動視窗共用）。"""
    _draw_catcher_scene(ax, compact=compact)
    pitcher_artists: dict[str, dict] = {}

    for p in SWEEPER_PITCHERS:
        sp = specs[p]
        c = sp["color"]
        m = sp["marker"]

        (rel_star,) = ax.plot([], [], marker="*", ms=12.5 if compact else 13.5, mfc=c, mec="black", mew=0.9, ls="None", zorder=4)
        (bg_e1,) = ax.plot([], [], color=c, ls=":", lw=1.5 if compact else 1.6, alpha=0.50, zorder=2)
        (dot_e1,) = ax.plot([], [], marker=m, ms=10.0 if compact else 11.5, mfc="white", mec=c, mew=1.8, ls="None", zorder=4)
        (bg_no,) = ax.plot([], [], color=c, ls=":", lw=1.1, alpha=0.32, zorder=2)
        (bg_yes,) = ax.plot([], [], color=c, ls=":", lw=1.1, alpha=0.32, zorder=2)
        (line_no,) = ax.plot([], [], color=c, ls="--", lw=2.4 if compact else 2.5, alpha=0.90, zorder=4)
        lbl_txt = (
            f"{sp['name_zh']} ST（{sp['spin_rpm']:.0f} rpm, 轉軸 {sp['spin_axis_deg']:.1f}°, η_eff={sp['eta_opt']*100:.1f}%）"
            if panel_ax is not None
            else f"{sp['name_zh']} ST（{sp['spin_rpm']:.0f} rpm, 轉軸 {sp['spin_axis_deg']:.1f}°）"
        )
        (line_yes,) = ax.plot([], [], color=c, ls="-", lw=3.5 if compact else 3.6, zorder=5, label=lbl_txt)
        (conn,) = ax.plot([], [], color=c, ls="-", lw=2.4, alpha=0.88, zorder=6)
        (ball_no,) = ax.plot([], [], marker=m, ms=7.0, mfc="white", mec=c, mew=2.2, ls="None", zorder=7)
        (ball_yes,) = ax.plot([], [], marker=m, ms=7.0, mfc=c, mec="black", mew=1.3, ls="None", zorder=8)
        end_tag = ax.text(
            0.0, 0.0, "", fontsize=8.0 if compact else 8.6, fontweight="bold", color=c, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.24" if compact else "round,pad=0.26", fc="white", ec=c, lw=1.5, alpha=0.95),
            visible=False, clip_on=True, zorder=9,
        )

        pitcher_artists[p] = {
            "rel_star": rel_star,
            "bg_e1": bg_e1,
            "dot_e1": dot_e1,
            "bg_no": bg_no,
            "bg_yes": bg_yes,
            "line_no": line_no,
            "line_yes": line_yes,
            "conn": conn,
            "ball_no": ball_no,
            "ball_yes": ball_yes,
            "end_tag": end_tag,
        }

    ax.plot([], [], color="#333333", ls="-", lw=3.2, label="實線 / 實心：現象學校準軌跡（對齊實測 PFX）")
    ax.plot([], [], color="#333333", ls="--", lw=2.3, label="虛線 / 空心：純馬格努斯軌跡（固定模型 η_eff）")

    if panel_ax is not None:
        panel_ax.set_xlim(0.0, 1.0)
        panel_ax.set_ylim(0.0, 1.0)
        panel_ax.set_axis_off()

        # 上方：等寬圓角白底圖例卡（佔 y = 0.625 ~ 0.992）
        panel_ax.add_patch(
            FancyBboxPatch(
                (0.008, 0.625), 0.984, 0.367,
                boxstyle="round,pad=0.006,rounding_size=0.022",
                facecolor="white", edgecolor="#C8D0DC", linewidth=1.4, zorder=1,
            )
        )
        handles, labels = ax.get_legend_handles_labels()
        panel_ax.legend(
            handles, labels,
            loc="center left", bbox_to_anchor=(0.022, 0.808),
            fontsize=9.8, frameon=False, labelspacing=0.45, handlelength=2.2,
        )

        # 下方：等寬圓角即時物理狀態儀表板卡（佔 y = 0.008 ~ 0.585，與上卡鎖定安全間距絕不壓框）
        panel_ax.add_patch(
            FancyBboxPatch(
                (0.008, 0.008), 0.984, 0.577,
                boxstyle="round,pad=0.006,rounding_size=0.022",
                facecolor="#F7F9FC", edgecolor="#9EB4CC", linewidth=1.5, zorder=1,
            )
        )
        panel_ax.plot([0.032, 0.968], [0.478, 0.478], color="#CBD6E4", lw=1.1, zorder=2)

        hud_header = panel_ax.text(
            0.50, 0.532, "", transform=panel_ax.transAxes, ha="center", va="center",
            fontsize=10.6, fontweight="bold", color="#1A2B42", zorder=9,
        )
        hud = panel_ax.text(
            0.042, 0.243, "", transform=panel_ax.transAxes, ha="left", va="center",
            fontsize=10.3, linespacing=1.52, color="#1F2937", zorder=9,
        )
    elif compact:
        ax.legend(
            loc="upper left", bbox_to_anchor=(1.04, 1.00),
            fontsize=8.0, frameon=True, facecolor="white", edgecolor="#C8D0DC",
            borderpad=0.42, labelspacing=0.32, handlelength=2.0,
        )
        hud_header = None
        hud = ax.text(
            1.04, 0.52, "", transform=ax.transAxes, ha="left", va="top", fontsize=8.0, linespacing=1.24,
            bbox=dict(boxstyle="round,pad=0.38", fc="#F7F9FC", ec="#9EB4CC", lw=1.2, alpha=0.97),
            zorder=9,
        )
    else:
        ax.legend(
            loc="upper left", bbox_to_anchor=(1.03, 1.00),
            fontsize=11.0, frameon=True, facecolor="white", edgecolor="#C8D0DC",
            borderpad=0.72, labelspacing=0.56, handlelength=2.3,
        )
        hud_header = None
        hud = ax.text(
            1.03, 0.645, "", transform=ax.transAxes, ha="left", va="top", fontsize=11.4, linespacing=1.48,
            bbox=dict(boxstyle="round,pad=0.62", fc="#F7F9FC", ec="#9EB4CC", lw=1.5, alpha=0.97),
            zorder=9,
        )
    return {
        "pitchers": pitcher_artists,
        "hud": hud,
        "hud_header": hud_header,
        "compact": compact,
        "has_panel": panel_ax is not None,
    }


def _configure_catcher_backgrounds(
    artists: dict,
    pair_res: dict[str, dict],
    active_pitchers: list[str],
    include_eta1: bool,
) -> None:
    """更新捕手視角淡色預覽軌跡與顯示狀態。"""
    for p in SWEEPER_PITCHERS:
        visible = p in active_pitchers
        pa = artists["pitchers"][p]
        if not visible:
            for art in pa.values():
                art.set_visible(False)
            continue

        for k, art in pa.items():
            if k in ("bg_e1", "dot_e1"):
                art.set_visible(include_eta1)
            elif k == "end_tag":
                art.set_visible(False)
            else:
                art.set_visible(True)

        item = pair_res[p]
        pr_no = item["no_ssw"]["proj_series"]
        pr_yes = item["with_ssw"]["proj_series"]

        pa["rel_star"].set_data([pr_yes[0, 0]], [pr_yes[0, 1]])
        pa["bg_no"].set_data(pr_no[:, 0], pr_no[:, 1])
        pa["bg_yes"].set_data(pr_yes[:, 0], pr_yes[:, 1])

        if include_eta1 and item["eta1"] is not None:
            pr_e1 = item["eta1"]["proj_series"]
            pa["bg_e1"].set_data(pr_e1[:, 0], pr_e1[:, 1])
            pa["dot_e1"].set_data([pr_e1[-1, 0]], [pr_e1[-1, 1]])
        else:
            pa["bg_e1"].set_data([], [])
            pa["dot_e1"].set_data([], [])


def _render_catcher_frame(
    artists: dict,
    pair_res: dict[str, dict],
    active_pitchers: list[str],
    t_curr: float,
    ssw_scale: float,
    eta_mult: float = 1.0,
) -> tuple:
    """更新單一物理時刻 t_curr（s）的捕手視角透視影格並回傳 Artists。"""
    compact = bool(artists.get("compact", False))
    has_panel = bool(artists.get("has_panel", False))
    eta_str = " / ".join(
        f"{pair_res[p]['spec']['short_zh']} {float(np.clip(pair_res[p]['spec']['eta_opt'] * eta_mult, 0.0, 1.0)) * 100.0:.1f}%"
        for p in active_pitchers
    )
    if has_panel:
        if artists.get("hud_header") is not None:
            artists["hud_header"].set_text(
                f"【即時物理狀態儀表板】  t = {t_curr * 1000.0:5.1f} ms ｜ SSW 強度 = {ssw_scale * 100:.0f}%"
            )
        hud_lines = []
    elif compact:
        hud_lines = [
            f"【即時狀態】t = {t_curr * 1000.0:5.1f} ms ｜ SSW {ssw_scale * 100:.0f}% ｜ η：{eta_str}",
        ]
    else:
        hud_lines = [
            "【即時物理狀態儀表板】",
            f"飛行時間 t = {t_curr * 1000.0:5.1f} ms",
            f"SSW 強度 = {ssw_scale * 100:.0f}% ｜ 旋轉效率 η：{eta_str}",
            "",
        ]

    tag_positions = {
        "ohtani": (-22.6, 49.5, "right"),
        "teng": (+22.6, 64.5, "left"),
    }

    for p in active_pitchers:
        pa = artists["pitchers"][p]
        item = pair_res[p]
        sp = item["spec"]

        s_no, x_no, z_no, sc_no, arr_no = _sample_catcher_state_at_time(item["no_ssw"], t_curr)
        s_yes, x_yes, z_yes, sc_yes, arr_yes = _sample_catcher_state_at_time(item["with_ssw"], t_curr)

        t_no = item["no_ssw"]["trajectory"]
        t_yes = item["with_ssw"]["trajectory"]
        pr_no = item["no_ssw"]["proj_series"]
        pr_yes = item["with_ssw"]["proj_series"]

        mask_no = t_no[:, 0] <= t_curr
        mask_yes = t_yes[:, 0] <= t_curr

        pa["line_no"].set_data(np.append(pr_no[mask_no, 0], x_no), np.append(pr_no[mask_no, 1], z_no))
        pa["line_yes"].set_data(np.append(pr_yes[mask_yes, 0], x_yes), np.append(pr_yes[mask_yes, 1], z_yes))
        pa["conn"].set_data([x_no, x_yes], [z_no, z_yes])

        pa["ball_no"].set_data([x_no], [z_no])
        pa["ball_yes"].set_data([x_yes], [z_yes])
        pa["ball_no"].set_markersize(_scale_to_markersize(sc_no))
        pa["ball_yes"].set_markersize(_scale_to_markersize(sc_yes))

        dz_now = (s_yes[2] - s_no[2]) * 100.0
        dx_now = (s_yes[0] - s_no[0]) * 100.0
        eta_now_pct = float(np.clip(sp["eta_opt"] * eta_mult, 0.0, 1.0)) * 100.0
        if has_panel:
            hud_lines.append(
                f"■ {sp['name_zh']} ST（η = {eta_now_pct:.1f}%，距本壘 y = {s_yes[1]:4.1f} m）\n"
                f"   ★ SSW 偏移：Δz = {dz_now:+5.1f} cm,  Δx = {dx_now:+5.1f} cm\n"
                f"   • 有 SSW：({s_yes[0]*100:+5.1f}, {s_yes[2]*100:4.1f}) cm  ｜  無 SSW：({s_no[0]*100:+5.1f}, {s_no[2]*100:4.1f}) cm"
            )
        elif compact:
            hud_lines.append(
                f"■ {sp['short_zh']} ST（y={s_yes[1]:4.1f} m）★ Δz={dz_now:+5.1f}, Δx={dx_now:+5.1f} cm\n"
                f"   有SSW ({s_yes[0]*100:+5.1f}, {s_yes[2]*100:4.1f}) ｜ 無SSW ({s_no[0]*100:+5.1f}, {s_no[2]*100:4.1f})"
            )
        else:
            hud_lines.append(
                f"■ {sp['name_zh']} ST（距本壘 y = {s_yes[1]:4.1f} m）\n"
                f"   ★ SSW 偏移：Δz = {dz_now:+5.1f} cm, Δx = {dx_now:+5.1f} cm\n"
                f"   • 有 SSW 位置：({s_yes[0]*100:+5.1f}, {s_yes[2]*100:4.1f}) cm\n"
                f"   • 無 SSW 位置：({s_no[0]*100:+5.1f}, {s_no[2]*100:4.1f}) cm"
            )

        if arr_no and arr_yes:
            tx_pos, tz_pos, ha_align = tag_positions[p]
            pa["end_tag"].set_position((tx_pos, tz_pos))
            pa["end_tag"].set_ha(ha_align)
            pa["end_tag"].set_text(
                f"{sp['short_zh']} SSW\nΔz={item['ssw_dz_cm']:+.1f} cm\nΔx={item['ssw_dx_cm']:+.1f} cm"
                if compact
                else f"{sp['short_zh']} SSW 結算\nΔz = {item['ssw_dz_cm']:+.1f} cm\nΔx = {item['ssw_dx_cm']:+.1f} cm"
            )
            pa["end_tag"].set_visible(True)
        else:
            pa["end_tag"].set_visible(False)

    artists["hud"].set_text("\n".join(hud_lines))

    flat_artists = [artists["hud"]]
    if artists.get("hud_header") is not None:
        flat_artists.append(artists["hud_header"])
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
    """匯出聚焦放大版捕手視角之大谷翔平 vs. 鄧愷威 Sweeper 動態 GIF。"""
    setup_matplotlib()
    if out_path is None:
        out_path = FIG_DIR / "fig_sweeper_ssw_animation.gif"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pair_res = run_pair_simulation(specs, ssw_scale=1.0, eta_mult=1.0, align_release=False, include_eta1=False)
    fig = plt.figure(figsize=(13.6, 7.7))
    ax = fig.add_axes([0.055, 0.095, 0.515, 0.815])
    fig.suptitle(REPORT_TITLE, fontsize=13.8, fontweight="bold", y=0.968)
    artists = _create_catcher_anim_artists(ax, specs)
    _configure_catcher_backgrounds(artists, pair_res, SWEEPER_PITCHERS, include_eta1=False)

    t_end = max(
        max(float(pair_res[p]["with_ssw"]["flight_time"]), float(pair_res[p]["no_ssw"]["flight_time"]))
        for p in SWEEPER_PITCHERS
    )
    t_schedule = np.concatenate([
        np.linspace(0.0, t_end, n_frames),
        np.full(pause_frames, t_end),
    ])

    def _update(frame_idx: int):
        return _render_catcher_frame(artists, pair_res, SWEEPER_PITCHERS, float(t_schedule[frame_idx]), 1.0, 1.0)

    anim = FuncAnimation(fig, _update, frames=len(t_schedule), interval=int(1000 / fps), blit=False)
    anim.save(out_path, writer=PillowWriter(fps=fps), dpi=130)
    plt.close(fig)
    return out_path


def launch_interactive_sweeper_ssw_simulator(
    specs: dict[str, dict],
    default_mode: str = "both",
    show: bool = True,
):
    """開啟聚焦放大版捕手視角之即時互動 Sweeper SSW 動態模擬視窗（滿版零空白防重疊設計）。"""
    setup_matplotlib()
    if default_mode not in MODE_LABELS:
        default_mode = "both"

    fig = plt.figure(figsize=(11.2, 6.6))
    ax = fig.add_axes([0.068, 0.285, 0.405, 0.630])
    ax.set_anchor("E")
    ax_panel = fig.add_axes([0.495, 0.285, 0.460, 0.630])
    fig.suptitle(REPORT_TITLE, fontsize=13.0, fontweight="bold", y=0.968)
    artists = _create_catcher_anim_artists(ax, specs, compact=True, panel_ax=ax_panel)

    n_play = 70
    n_pause = 25
    total_frames = n_play + n_pause

    state = {
        "mode": default_mode,
        "active_pitchers": SWEEPER_PITCHERS if default_mode == "both" else [default_mode],
        "ssw_scale": 1.0,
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
            eta_mult=1.0,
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
        _configure_catcher_backgrounds(artists, pair_res, state["active_pitchers"], state["include_eta1"])
        if reset_frame:
            state["frame_idx"] = 0
        _render_catcher_frame(
            artists,
            pair_res,
            state["active_pitchers"],
            float(state["t_schedule"][state["frame_idx"]]),
            state["ssw_scale"],
        )
        fig.canvas.draw_idle()

    # 底部四欄控制列（左右邊界與上方主視覺對齊，固定實測 η_eff，專注操作 SSW 強度與對照模式）
    mode_list = list(MODE_LABELS.values())
    ax_mode = fig.add_axes([0.045, 0.024, 0.175, 0.142], facecolor="#F7F9FC")
    ax_mode.set_title("顯示投手模式", fontsize=9.2, fontweight="bold", pad=4)
    radio_mode = RadioButtons(
        ax_mode,
        mode_list,
        active=mode_list.index(MODE_LABELS[default_mode]),
        label_props={"fontsize": [9.0]},
    )

    ax_ssw = fig.add_axes([0.258, 0.086, 0.290, 0.036])
    slider_ssw = Slider(ax_ssw, "", 0.0, 150.0, valinit=100.0, valstep=5.0, valfmt="%.0f%%")
    slider_ssw.valtext.set_fontsize(9.4)
    slider_ssw.valtext.set_fontweight("bold")
    fig.text(
        0.403, 0.140, "SSW 縫線尾流強度 (%)",
        ha="center", va="bottom", fontsize=9.4, fontweight="bold", color="#222222",
    )
    o_eta = specs["ohtani"]["eta_opt"] * 100.0
    t_eta = specs["teng"]["eta_opt"] * 100.0
    fig.text(
        0.403, 0.040, f"固定實測等效旋轉效率：大谷 η = {o_eta:.1f}% ｜ 鄧愷威 η = {t_eta:.1f}%",
        ha="center", va="center", fontsize=8.4, color="#4A5568",
    )

    ax_opts = fig.add_axes([0.602, 0.024, 0.212, 0.142], facecolor="#F7F9FC")
    ax_opts.set_title("對照設定", fontsize=9.2, fontweight="bold", pad=4)
    check_opts = CheckButtons(
        ax_opts,
        ["對齊共同放球點", "顯示純馬格努斯 (η_eff=1)"],
        [state["align_release"], state["include_eta1"]],
        label_props={"fontsize": [8.9]},
    )

    ax_toggle = fig.add_axes([0.835, 0.125, 0.120, 0.043])
    btn_toggle = Button(ax_toggle, "暫停")
    btn_toggle.label.set_fontsize(9.0)

    ax_replay = fig.add_axes([0.835, 0.074, 0.120, 0.043])
    btn_replay = Button(ax_replay, "重播")
    btn_replay.label.set_fontsize(9.0)

    ax_reset = fig.add_axes([0.835, 0.023, 0.120, 0.043])
    btn_reset = Button(ax_reset, "重設參數")
    btn_reset.label.set_fontsize(9.0)

    def _on_mode_change(lbl: str):
        state["mode"] = LABEL_TO_MODE[lbl]
        _recompute(reset_frame=True)

    def _on_slider_change(_val):
        state["ssw_scale"] = float(slider_ssw.val) / 100.0
        _recompute(reset_frame=True)

    def _on_check_change(lbl: str):
        if lbl == "對齊共同放球點":
            state["align_release"] = not state["align_release"]
        elif lbl == "顯示純馬格努斯 (η_eff=1)":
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
        _render_catcher_frame(
            artists,
            state["pair_res"],
            state["active_pitchers"],
            float(state["t_schedule"][0]),
            state["ssw_scale"],
        )
        fig.canvas.draw_idle()

    def _on_reset(_event):
        slider_ssw.set_val(100.0)
        if state["align_release"]:
            check_opts.set_active(0)
        if state["include_eta1"]:
            check_opts.set_active(1)
        _recompute(reset_frame=True)

    radio_mode.on_clicked(_on_mode_change)
    slider_ssw.on_changed(_on_slider_change)
    check_opts.on_clicked(_on_check_change)
    btn_toggle.on_clicked(_on_toggle)
    btn_replay.on_clicked(_on_replay)
    btn_reset.on_clicked(_on_reset)

    controls = {
        "ax": ax,
        "ax_panel": ax_panel,
        "radio_mode": radio_mode,
        "slider_ssw": slider_ssw,
        "check_opts": check_opts,
        "btn_toggle": btn_toggle,
        "btn_replay": btn_replay,
        "btn_reset": btn_reset,
        "state": state,
        "render_frame": lambda idx: _render_catcher_frame(
            artists,
            state["pair_res"],
            state["active_pitchers"],
            float(state["t_schedule"][idx]),
            state["ssw_scale"],
        ),
    }

    _recompute(reset_frame=True)

    def _tick(_step):
        if not state["paused"]:
            state["frame_idx"] = (state["frame_idx"] + 1) % total_frames
        return _render_catcher_frame(
            artists,
            state["pair_res"],
            state["active_pitchers"],
            float(state["t_schedule"][state["frame_idx"]]),
            state["ssw_scale"],
        )

    anim = FuncAnimation(fig, _tick, interval=35, blit=False, cache_frame_data=False)
    fig._sweeper_ssw_refs = (anim, controls)

    if show:
        plt.show()
    return fig, anim, controls
