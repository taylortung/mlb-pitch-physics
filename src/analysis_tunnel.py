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
    simulate_pitch,
    spin_axis_to_vector,
)


def representative_pitch(df: pd.DataFrame, pitcher: str, pitch_type: str) -> pd.Series:
    """取該投手該球種 2026 球季（排除 COL）的中位數代表球作為初值。"""
    sub = df[(df["pitcher"] == pitcher) & (df["pitch_type"] == pitch_type) & (df["home_team"] != "COL")]
    if sub.empty:
        raise ValueError(f"找不到 {pitcher} {pitch_type} 的非 COL 數據")
    med = sub.median(numeric_only=True)
    med["spin_axis_deg"] = circular_mean_deg(sub["spin_axis_deg"])
    return med


def _state_at_y(traj: np.ndarray, y_val: float) -> tuple[float, np.ndarray]:
    """從軌跡陣列 [t, x, y, z, ...] 線性內插取得 y = y_val 處的 (t, [x, z])。"""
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
    dy = ys[idx] - ys[idx + 1]
    alpha = (ys[idx] - y_val) / dy if dy != 0.0 else 0.0
    t_interp = float(traj[idx, 0] + alpha * (traj[idx + 1, 0] - traj[idx, 0]))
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
    t_dec_a, dec_a = _state_at_y(res_a["trajectory"], Y_DECISION)
    plate_a = np.array([res_a["plate_x"], res_a["plate_z"]])

    # 鎖定與 pitch_a 完全相同的放球點 (x0, y0, z0)
    s0_b_orig = pitch_b[["x0", "y0", "z0", "vx0", "vy0", "vz0"]].to_numpy(dtype=float, copy=True)
    s0_b_orig[:3] = s0_a[:3]
    omega_b = spin_axis_to_vector(pitch_b["spin_axis_deg"], pitch_b["spin_rad_s"], efficiency=eta_b)

    # 1) 自然共放球（不微調初速方向），計算決策點 -> 本壘之分離倍率
    res_b_untuned = simulate_pitch(s0_b_orig, omega_b, env=env, compute_pfx=False)
    _, dec_b_untuned = _state_at_y(res_b_untuned["trajectory"], Y_DECISION)
    plate_b_untuned = np.array([res_b_untuned["plate_x"], res_b_untuned["plate_z"]])
    untuned_dist_dec_cm = float(np.linalg.norm(dec_b_untuned - dec_a) * 100.0)
    untuned_dist_plate_cm = float(np.linalg.norm(plate_b_untuned - plate_a) * 100.0)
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
        _, dec_b = _state_at_y(res_b["trajectory"], Y_DECISION)
        return float(np.sum((dec_b - dec_a) ** 2))

    opt = minimize(objective, x0=[float(pitch_b["vx0"]), float(pitch_b["vz0"])], method="Nelder-Mead", options={"xatol": 1e-4})
    s0_b_tuned = aim_b_state(opt.x[0], opt.x[1])
    res_b = simulate_pitch(s0_b_tuned, omega_b, env=env, compute_pfx=False)
    t_dec_b, dec_b = _state_at_y(res_b["trajectory"], Y_DECISION)
    plate_b = np.array([res_b["plate_x"], res_b["plate_z"]])

    dist_decision_cm = float(np.linalg.norm(dec_b - dec_a) * 100.0)
    dist_plate_cm = float(np.linalg.norm(plate_b - plate_a) * 100.0)
    rem_a_ms = float((res_a["flight_time"] - t_dec_a) * 1000.0)
    rem_b_ms = float((res_b["flight_time"] - t_dec_b) * 1000.0)

    return {
        "traj_a": res_a["trajectory"],
        "traj_b": res_b["trajectory"],
        "dec_pos_a_m": dec_a,
        "dec_pos_b_m": dec_b,
        "plate_pos_a_m": plate_a,
        "plate_pos_b_m": plate_b,
        "dist_decision_cm": dist_decision_cm,
        "dist_plate_cm": dist_plate_cm,
        "untuned_dist_decision_cm": untuned_dist_dec_cm,
        "untuned_dist_plate_cm": untuned_dist_plate_cm,
        "separation_ratio": float(separation_ratio),
        "remaining_time_a_ms": rem_a_ms,
        "remaining_time_b_ms": rem_b_ms,
        "remaining_time_ms": rem_b_ms,
    }
