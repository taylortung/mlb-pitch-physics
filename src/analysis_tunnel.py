"""實驗 3：打者視角共軌效應（Pitch Tunneling）。"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize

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
    return sub.median(numeric_only=True)


def _pos_at_y(traj: np.ndarray, y_val: float) -> np.ndarray:
    """從軌跡陣列 [t, x, y, z, ...] 線性內插取得 y = y_val 處的 [x, z] 座標。"""
    ys = traj[:, 2]
    idx = np.where(ys[:-1] >= y_val)[0][-1]
    if idx + 1 >= len(ys):
        return traj[-1, [1, 3]]
    dy = ys[idx] - ys[idx + 1]
    alpha = (ys[idx] - y_val) / dy if dy != 0.0 else 0.0
    x = traj[idx, 1] + alpha * (traj[idx + 1, 1] - traj[idx, 1])
    z = traj[idx, 3] + alpha * (traj[idx + 1, 3] - traj[idx, 3])
    return np.array([x, z], dtype=float)


def tunnel_separation(
    pitch_a: pd.Series,
    pitch_b: pd.Series,
    eta_a: float = 1.0,
    eta_b: float = 1.0,
    env: Environment | None = None,
) -> dict:
    """以相同放球點模擬兩球，並微調 pitch_b 初速仰角使其在決策點 (y ≈ 7.25 m) 與 pitch_a 重疊，
    回傳決策點與本壘板的空間距離、軌跡與分離數據。
    """
    if env is None:
        env = Environment(rho=RHO_SUMMER)

    s0_a = pitch_a[["x0", "y0", "z0", "vx0", "vy0", "vz0"]].to_numpy(dtype=float)
    omega_a = spin_axis_to_vector(pitch_a["spin_axis_deg"], pitch_a["spin_rad_s"], efficiency=eta_a)
    res_a = simulate_pitch(s0_a, omega_a, env=env, compute_pfx=False)
    dec_a = _pos_at_y(res_a["trajectory"], Y_DECISION)
    plate_a = np.array([res_a["plate_x"], res_a["plate_z"]])

    # 鎖定與 pitch_a 完全相同的放球點 (x0, y0, z0)，保持 pitch_b 總球速大小不變，微調 vx0, vz0
    v_b_mag = float(np.linalg.norm(pitch_b[["vx0", "vy0", "vz0"]].to_numpy(dtype=float)))
    omega_b = spin_axis_to_vector(pitch_b["spin_axis_deg"], pitch_b["spin_rad_s"], efficiency=eta_b)

    def aim_b_state(vx_b: float, vz_b: float) -> np.ndarray:
        vy_b = -np.sqrt(max(v_b_mag**2 - vx_b**2 - vz_b**2, 1.0))
        return np.array([s0_a[0], s0_a[1], s0_a[2], vx_b, vy_b, vz_b], dtype=float)

    def objective(params):
        s_b = aim_b_state(params[0], params[1])
        res_b = simulate_pitch(s_b, omega_b, env=env, compute_pfx=False)
        dec_b = _pos_at_y(res_b["trajectory"], Y_DECISION)
        return float(np.sum((dec_b - dec_a) ** 2))

    opt = minimize(objective, x0=[float(pitch_b["vx0"]), float(pitch_b["vz0"])], method="Nelder-Mead", options={"xatol": 1e-4})
    s0_b_tuned = aim_b_state(opt.x[0], opt.x[1])
    res_b = simulate_pitch(s0_b_tuned, omega_b, env=env, compute_pfx=False)
    dec_b = _pos_at_y(res_b["trajectory"], Y_DECISION)
    plate_b = np.array([res_b["plate_x"], res_b["plate_z"]])

    dist_decision_cm = float(np.linalg.norm(dec_b - dec_a) * 100.0)
    dist_plate_cm = float(np.linalg.norm(plate_b - plate_a) * 100.0)

    # 計算決策點到本壘剩餘時間
    t_plate_b = res_b["flight_time"]
    ys_b = res_b["trajectory"][:, 2]
    idx_dec = np.where(ys_b[:-1] >= Y_DECISION)[0][-1]
    t_dec_b = res_b["trajectory"][idx_dec, 0]

    return {
        "traj_a": res_a["trajectory"],
        "traj_b": res_b["trajectory"],
        "dec_pos_a_m": dec_a,
        "dec_pos_b_m": dec_b,
        "plate_pos_a_m": plate_a,
        "plate_pos_b_m": plate_b,
        "dist_decision_cm": dist_decision_cm,
        "dist_plate_cm": dist_plate_cm,
        "remaining_time_ms": float((t_plate_b - t_dec_b) * 1000.0),
    }
