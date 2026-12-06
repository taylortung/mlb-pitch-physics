"""山本由伸「自然共放球」共軌效應（Pitch Tunneling）幾何示範模組。"""

import numpy as np
import pandas as pd

from src.analysis_gyro_env import circular_mean_deg
from src.physics_core import (
    RHO_SUMMER,
    Y_DECISION,
    Environment,
    derivatives,
    simulate_pitch,
    spin_axis_to_vector,
    step_rk4,
)


def representative_pitch(df: pd.DataFrame, pitcher: str, pitch_type: str) -> pd.Series:
    """取該投手該球種 2026 球季（排除 COL）的合成中位數代表球作為初值。"""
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

    若提供 omega_vec 與 env，則以具區間保護之 RK4 Newton-Raphson 精確求根並驗收殘差 (< 1e-10 m)。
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
        lo, hi = 0.0, dt_step
        f_lo = float(ys[idx] - y_val)
        f_hi = float(ys[idx + 1] - y_val)
        if f_lo < 0.0 or f_hi > 0.0:
            raise RuntimeError(f"決策面求根區間無效：f(0)={f_lo:.3e} m, f(dt)={f_hi:.3e} m")
        if f_lo == 0.0:
            return t_n, np.array([float(state_n[0]), float(state_n[2])], dtype=float)
        tau = float(np.clip(alpha * dt_step, lo, hi))
        cand = state_n
        err_y = f_lo
        for _ in range(50):
            cand = step_rk4(derivatives, t_n, state_n, tau, omega_vec, env)
            err_y = float(cand[1] - y_val)
            if err_y > 0.0:
                lo = tau
            else:
                hi = tau
            if abs(err_y) < 1e-12 or ((hi - lo) < 1e-14 and abs(err_y) < 1e-10):
                break
            vy = float(cand[4])
            if abs(vy) > 1e-12:
                next_tau = tau - err_y / vy
                tau = next_tau if (lo < next_tau < hi) else 0.5 * (lo + hi)
            else:
                tau = 0.5 * (lo + hi)
        if abs(err_y) >= 1e-10:
            raise RuntimeError(f"_state_at_y 求根未收斂至 y={y_val:.4f} m：residual={err_y:.3e} m")
        return t_n + tau, np.array([float(cand[0]), float(cand[2])], dtype=float)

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
    """以相同放球點執行「自然共放球」模擬（不進行角度最佳化），計算決策面至本壘中央之幾何分離。"""
    if env is None:
        env = Environment(rho=RHO_SUMMER)

    s0_a = pitch_a[["x0", "y0", "z0", "vx0", "vy0", "vz0"]].to_numpy(dtype=float)
    omega_a = spin_axis_to_vector(pitch_a["spin_axis_deg"], pitch_a["spin_rad_s"], efficiency=eta_a)
    res_a = simulate_pitch(s0_a, omega_a, env=env, compute_pfx=False)
    t_dec_a, dec_a = _state_at_y(res_a["trajectory"], Y_DECISION, omega_vec=omega_a, env=env)
    plate_a = np.array([res_a["plate_x"], res_a["plate_z"]])

    # 鎖定與 pitch_a 完全相同的放球點 (x0, y0, z0)，保留 pitch_b 原始初速大小與方向
    s0_b = pitch_b[["x0", "y0", "z0", "vx0", "vy0", "vz0"]].to_numpy(dtype=float, copy=True)
    s0_b[:3] = s0_a[:3]
    omega_b = spin_axis_to_vector(pitch_b["spin_axis_deg"], pitch_b["spin_rad_s"], efficiency=eta_b)

    res_b = simulate_pitch(s0_b, omega_b, env=env, compute_pfx=False)
    t_dec_b, dec_b = _state_at_y(res_b["trajectory"], Y_DECISION, omega_vec=omega_b, env=env)
    plate_b = np.array([res_b["plate_x"], res_b["plate_z"]])

    dist_dec_cm = float(np.linalg.norm(dec_b - dec_a) * 100.0)
    dist_plate_cm = float(np.linalg.norm(plate_b - plate_a) * 100.0)
    plate_dz_cm = float(abs(plate_b[1] - plate_a[1]) * 100.0)
    rem_a_ms = float((res_a["flight_time"] - t_dec_a) * 1000.0)
    rem_b_ms = float((res_b["flight_time"] - t_dec_b) * 1000.0)
    separation_ratio = dist_plate_cm / dist_dec_cm if dist_dec_cm > 1e-9 else float("nan")

    return {
        "traj_a": res_a["trajectory"],
        "traj_b": res_b["trajectory"],
        "dec_pos_a_m": dec_a,
        "dec_pos_b_m": dec_b,
        "plate_pos_a_m": plate_a,
        "plate_pos_b_m": plate_b,
        "dist_decision_cm": dist_dec_cm,
        "dist_plate_cm": dist_plate_cm,
        "plate_dz_cm": plate_dz_cm,
        "remaining_time_a_ms": rem_a_ms,
        "remaining_time_b_ms": rem_b_ms,
        "separation_ratio": float(separation_ratio),
    }
