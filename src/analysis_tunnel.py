"""實驗 3：打者視角共軌效應（Pitch Tunneling）。"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.analysis_gyro_env import circular_mean_deg
from src.physics_core import (
    RHO_SUMMER,
    Y_DECISION,
    Y_PLATE,
    Environment,
    derivatives,
    simulate_pitch,
    spin_axis_to_vector,
    step_rk4,
)


def representative_pitch(df: pd.DataFrame, pitcher: str, pitch_type: str) -> pd.Series:
    """取該投手該球種 2026 球季（排除 COL）的中位數代表球作為初值。"""
    sub = df[(df["pitcher"] == pitcher) & (df["pitch_type"] == pitch_type) & (df["home_team"] != "COL")]
    if sub.empty:
        raise ValueError(f"找不到 {pitcher} {pitch_type} 的非 COL 數據")
    med = sub.median(numeric_only=True)
    med["spin_axis_deg"] = circular_mean_deg(sub["spin_axis_deg"])
    return med


def _state_at_y(
    traj: np.ndarray,
    y_val: float,
    omega_vec: np.ndarray | None = None,
    env: Environment | None = None,
) -> tuple[float, np.ndarray]:
    """從軌跡陣列 [t, x, y, z, vx, vy, vz] 取得 y = y_val 處的 (t, [x, z])。

    若提供 omega_vec 與 env，則由跨越點以 RK4 + Newton-Raphson 精確求根至 y = y_val
    （保留 O(dt^4) 精度）；否則退回線性內插。
    """
    ys = traj[:, 2]
    y_max, y_min = float(ys[0]), float(ys[-1])
    if not (y_min <= y_val <= y_max):
        raise ValueError(f"目標 y={y_val:.3f} m 超出軌跡範圍 [{y_min:.3f}, {y_max:.3f}] m")

    hits = np.where(ys[:-1] >= y_val)[0]
    if len(hits) == 0:
        return float(traj[-1, 0]), traj[-1, [1, 3]].copy()
    idx = int(hits[-1])
    if idx + 1 >= len(ys):
        return float(traj[-1, 0]), traj[-1, [1, 3]].copy()

    t_n = float(traj[idx, 0])
    dt_step = float(traj[idx + 1, 0] - t_n)
    dy = float(ys[idx] - ys[idx + 1])
    alpha = float((ys[idx] - y_val) / dy) if dy != 0.0 else 0.0

    if omega_vec is not None and env is not None and traj.shape[1] >= 7 and dt_step > 0.0:
        state_n = traj[idx, 1:7].astype(float)
        dt_rem = alpha * dt_step
        for _ in range(8):
            cand = step_rk4(derivatives, t_n, state_n, dt_rem, omega_vec, env)
            err_y = float(cand[1] - y_val)
            if abs(err_y) < 1e-12:
                return t_n + dt_rem, np.array([float(cand[0]), float(cand[2])], dtype=float)
            vy = float(cand[4])
            if abs(vy) < 1e-9:
                break
            dt_rem = float(np.clip(dt_rem - err_y / vy, 0.0, dt_step))
        cand = step_rk4(derivatives, t_n, state_n, dt_rem, omega_vec, env)
        return t_n + dt_rem, np.array([float(cand[0]), float(cand[2])], dtype=float)

    t_interp = float(t_n + alpha * dt_step)
    x = float(traj[idx, 1] + alpha * (traj[idx + 1, 1] - traj[idx, 1]))
    z = float(traj[idx, 3] + alpha * (traj[idx + 1, 3] - traj[idx, 3]))
    return t_interp, np.array([x, z], dtype=float)


def tunnel_separation(
    pitch_a: pd.Series,
    pitch_b: pd.Series,
    eta_a: float = 1.0,
    eta_b: float = 1.0,
    env: Environment | None = None,
) -> dict:
    """以相同放球點模擬兩球，比較「自然共放球」與「理想決策點重疊」下的共軌分離與剩餘時間。"""
    if env is None:
        env = Environment(rho=RHO_SUMMER)

    s0_a = pitch_a[["x0", "y0", "z0", "vx0", "vy0", "vz0"]].to_numpy(dtype=float)
    omega_a = spin_axis_to_vector(pitch_a["spin_axis_deg"], pitch_a["spin_rad_s"], efficiency=eta_a)
    res_a = simulate_pitch(s0_a, omega_a, env=env, compute_pfx=False)
    t_dec_a, dec_a = _state_at_y(res_a["trajectory"], Y_DECISION, omega_vec=omega_a, env=env)
    plate_a = np.array([res_a["plate_x"], res_a["plate_z"]])

    # 鎖定與 pitch_a 完全相同的放球點 (x0, y0, z0)
    s0_b_orig = pitch_b[["x0", "y0", "z0", "vx0", "vy0", "vz0"]].to_numpy(dtype=float, copy=True)
    s0_b_orig[:3] = s0_a[:3]
    omega_b = spin_axis_to_vector(pitch_b["spin_axis_deg"], pitch_b["spin_rad_s"], efficiency=eta_b)

    # 1) 自然共放球（不微調初速方向），計算決策點 -> 本壘之分離倍率
    res_b_untuned = simulate_pitch(s0_b_orig, omega_b, env=env, compute_pfx=False)
    t_dec_b_untuned, dec_b_untuned = _state_at_y(
        res_b_untuned["trajectory"], Y_DECISION, omega_vec=omega_b, env=env
    )
    plate_b_untuned = np.array([res_b_untuned["plate_x"], res_b_untuned["plate_z"]])
    untuned_dist_dec_cm = float(np.linalg.norm(dec_b_untuned - dec_a) * 100.0)
    untuned_dist_plate_cm = float(np.linalg.norm(plate_b_untuned - plate_a) * 100.0)
    untuned_plate_dz_cm = float(abs(plate_b_untuned[1] - plate_a[1]) * 100.0)
    untuned_rem_b_ms = float((res_b_untuned["flight_time"] - t_dec_b_untuned) * 1000.0)
    separation_ratio = (
        untuned_dist_plate_cm / untuned_dist_dec_cm if untuned_dist_dec_cm > 1e-9 else float("nan")
    )

    # 2) 理想共軌（保持 pitch_b 總球速大小不變，微調 vx0, vz0 使決策點與 pitch_a 重疊）
    v_b_mag = float(np.linalg.norm(pitch_b[["vx0", "vy0", "vz0"]].to_numpy(dtype=float)))

    def aim_b_state(vx_b: float, vz_b: float) -> np.ndarray:
        vy_b = -np.sqrt(max(v_b_mag**2 - vx_b**2 - vz_b**2, 1.0))
        return np.array([s0_a[0], s0_a[1], s0_a[2], vx_b, vy_b, vz_b], dtype=float)

    def objective(params):
        s_b = aim_b_state(params[0], params[1])
        res_b = simulate_pitch(s_b, omega_b, env=env, compute_pfx=False)
        _, dec_b = _state_at_y(res_b["trajectory"], Y_DECISION, omega_vec=omega_b, env=env)
        return float(np.sum((dec_b - dec_a) ** 2))

    opt = minimize(objective, x0=[float(pitch_b["vx0"]), float(pitch_b["vz0"])], method="Nelder-Mead", options={"xatol": 1e-4})
    s0_b_tuned = aim_b_state(opt.x[0], opt.x[1])
    res_b = simulate_pitch(s0_b_tuned, omega_b, env=env, compute_pfx=False)
    t_dec_b, dec_b = _state_at_y(res_b["trajectory"], Y_DECISION, omega_vec=omega_b, env=env)
    plate_b = np.array([res_b["plate_x"], res_b["plate_z"]])

    dist_decision_cm = float(np.linalg.norm(dec_b - dec_a) * 100.0)
    dist_plate_cm = float(np.linalg.norm(plate_b - plate_a) * 100.0)
    rem_a_ms = float((res_a["flight_time"] - t_dec_a) * 1000.0)
    rem_b_ms = float((res_b["flight_time"] - t_dec_b) * 1000.0)

    return {
        "traj_a": res_a["trajectory"],
        "traj_b": res_b["trajectory"],
        "traj_b_untuned": res_b_untuned["trajectory"],
        "dec_pos_a_m": dec_a,
        "dec_pos_b_m": dec_b,
        "dec_pos_b_untuned_m": dec_b_untuned,
        "plate_pos_a_m": plate_a,
        "plate_pos_b_m": plate_b,
        "plate_pos_b_untuned_m": plate_b_untuned,
        "dist_decision_cm": dist_decision_cm,
        "dist_plate_cm": dist_plate_cm,
        "untuned_dist_decision_cm": untuned_dist_dec_cm,
        "untuned_dist_plate_cm": untuned_dist_plate_cm,
        "untuned_plate_dz_cm": untuned_plate_dz_cm,
        "untuned_remaining_time_b_ms": untuned_rem_b_ms,
        "separation_ratio": float(separation_ratio),
        "remaining_time_a_ms": rem_a_ms,
        "remaining_time_b_ms": rem_b_ms,
        "remaining_time_ms": rem_b_ms,
    }
