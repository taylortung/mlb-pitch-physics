"""核心分析模組：基準進壘驗證、y=50 ft 局部 Cd 代理值、Sweeper 簡要對比與環境敏感度模擬。"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from src.physics_core import (
    BALL_AREA,
    BALL_MASS,
    BALL_RADIUS,
    FT,
    G,
    RHO_COORS,
    RHO_STANDARD,
    RHO_SUMMER,
    Environment,
    simulate_pitch,
    spin_axis_to_vector,
)

Y_REF_50FT = 50.0 * FT  # Statcast vx0/vy0/vz0 與 ax/ay/az 定義基準面（15.24 m）


def circular_mean_deg(angles_deg: pd.Series | np.ndarray) -> float:
    """計算角度（度）的圓平均，結果落於 [0, 360)，避免跨 0°/360° 失真。"""
    rad = np.deg2rad(np.asarray(angles_deg, dtype=float))
    return float(np.rad2deg(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())) % 360.0)


def _time_to_50ft_vec(y0: np.ndarray, vy0: np.ndarray, ay: np.ndarray) -> np.ndarray:
    """由回推後之放球初狀態反算精確回到 y = 50 ft (15.24 m) 的時間 t50（s）。"""
    dy = y0 - Y_REF_50FT
    disc = np.maximum(vy0 * vy0 - 2.0 * ay * dy, 0.0)
    sqrt_d = np.sqrt(disc)
    near_zero = np.abs(ay) < 1e-12
    safe_ay = np.where(near_zero, 1.0, ay)
    t_lin = np.where(np.abs(vy0) > 1e-12, -dy / vy0, 0.0)
    t_quad = (-vy0 - sqrt_d) / safe_ay
    return np.where(near_zero, t_lin, t_quad)


def _bootstrap_rmse_ci(
    sq_errs: np.ndarray,
    groups: np.ndarray | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """對平方誤差陣列進行場次層級（game_pk）cluster bootstrap，回傳 RMSE 之 95% CI。"""
    arr = np.asarray(sq_errs, dtype=float)
    n = len(arr)
    if n < 2:
        val = float(np.sqrt(arr.mean())) if n == 1 else np.nan
        return val, val
    rng = np.random.default_rng(seed)
    if groups is not None:
        grp_arr = np.asarray(groups)
        uniq, inv = np.unique(grp_arr, return_inverse=True)
        n_grp = len(uniq)
        if n_grp >= 3:
            grp_sse = np.bincount(inv, weights=arr, minlength=n_grp)
            grp_cnt = np.bincount(inv, minlength=n_grp).astype(float)
            boot_g = rng.integers(0, n_grp, size=(n_boot, n_grp))
            boot_mse = grp_sse[boot_g].sum(axis=1) / grp_cnt[boot_g].sum(axis=1)
            boot_rmse = np.sqrt(boot_mse)
            lo, hi = np.percentile(boot_rmse, [2.5, 97.5])
            return float(lo), float(hi)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_rmse = np.sqrt(arr[idx].mean(axis=1))
    lo, hi = np.percentile(boot_rmse, [2.5, 97.5])
    return float(lo), float(hi)


def simulate_dataframe(df: pd.DataFrame, env: Environment | None = None, efficiency: float = 1.0) -> pd.DataFrame:
    """對 DataFrame 中每一球執行 3D 模擬至 2026 本壘板中央，回傳含進壘點誤差的 DataFrame。"""
    if env is None:
        env = Environment(rho=RHO_SUMMER)

    states = df[["x0", "y0", "z0", "vx0", "vy0", "vz0"]].to_numpy(dtype=float)
    pitchers = df["pitcher"].to_numpy()
    pitch_types = df["pitch_type"].to_numpy()
    game_pks = df["game_pk"].to_numpy() if "game_pk" in df.columns else np.arange(len(df))
    spin_axes = df["spin_axis_deg"].to_numpy(dtype=float)
    spin_rads = df["spin_rad_s"].to_numpy(dtype=float)
    plate_xs = df["plate_x_m"].to_numpy(dtype=float)
    plate_zs = df["plate_z_m"].to_numpy(dtype=float)

    records = []
    for i in range(len(df)):
        s0 = states[i]
        omega = spin_axis_to_vector(spin_axes[i], spin_rads[i], efficiency=efficiency)
        res = simulate_pitch(s0, omega, env=env, compute_pfx=False)
        records.append({
            "pitcher": pitchers[i],
            "pitch_type": pitch_types[i],
            "game_pk": game_pks[i],
            "sim_plate_x_m": res["plate_x"],
            "sim_plate_z_m": res["plate_z"],
            "flight_time_s": res["flight_time"],
            "err_plate_x_cm": (res["plate_x"] - plate_xs[i]) * 100.0,
            "err_plate_z_cm": (res["plate_z"] - plate_zs[i]) * 100.0,
        })
    return pd.DataFrame(records)


def baseline_errors(df: pd.DataFrame, env: Environment | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """基準驗證（η_eff=1）：排除 COL 主場，逐球模擬並回傳本壘板中央進壘點摘要誤差表與逐球結果。"""
    clean_df = df[df["home_team"] != "COL"].reset_index(drop=True)
    sim_df = simulate_dataframe(clean_df, env=env, efficiency=1.0)
    sim_df["err_plate_dist_cm"] = np.hypot(sim_df["err_plate_x_cm"], sim_df["err_plate_z_cm"])

    summary_rows = []
    for (pitcher, pt), grp in sim_df.groupby(["pitcher", "pitch_type"]):
        plate_sq = (grp["err_plate_dist_cm"] ** 2).to_numpy(dtype=float)
        plate_rmse = float(np.sqrt(plate_sq.mean()))
        rmse_lo, rmse_hi = _bootstrap_rmse_ci(
            plate_sq, groups=grp["game_pk"].to_numpy(), n_boot=1000, seed=42
        )
        summary_rows.append({
            "pitcher": pitcher,
            "pitch_type": pt,
            "N": len(grp),
            "n_games": int(grp["game_pk"].nunique()),
            "plate_x_bias_cm": float(grp["err_plate_x_cm"].mean()),
            "plate_z_bias_cm": float(grp["err_plate_z_cm"].mean()),
            "plate_x_MAE_cm": float(grp["err_plate_x_cm"].abs().mean()),
            "plate_z_MAE_cm": float(grp["err_plate_z_cm"].abs().mean()),
            "plate_RMSE_cm": plate_rmse,
            "plate_RMSE_ci_lo_cm": rmse_lo,
            "plate_RMSE_ci_hi_cm": rmse_hi,
        })

    summary = pd.DataFrame(summary_rows).sort_values(["pitcher", "N"], ascending=[True, False]).reset_index(drop=True)
    return summary, sim_df


def fit_spin_efficiency(df_pitch_type: pd.DataFrame, env: Environment | None = None) -> dict:
    """以一維最佳化 minimize_scalar 在 η ∈ [0, 1] 校準模型等效旋轉縮放參數 η_eff。"""
    if env is None:
        env = Environment(rho=RHO_SUMMER)

    sub = df_pitch_type[df_pitch_type["home_team"] != "COL"].reset_index(drop=True)
    if sub.empty:
        raise ValueError("排除 COL 後無可用投球資料，無法校準模型等效旋轉縮放參數")

    states = sub[["x0", "y0", "z0", "vx0", "vy0", "vz0"]].to_numpy(dtype=float)
    axes = sub["spin_axis_deg"].to_numpy(dtype=float)
    spins = sub["spin_rad_s"].to_numpy(dtype=float)
    real_px = sub["plate_x_m"].to_numpy(dtype=float)
    real_pz = sub["plate_z_m"].to_numpy(dtype=float)

    def rmse_for_eta(eta: float) -> float:
        sq_sum = 0.0
        for i in range(len(sub)):
            omega = spin_axis_to_vector(axes[i], spins[i], efficiency=eta)
            res = simulate_pitch(states[i], omega, env=env, compute_pfx=False)
            dx = (res["plate_x"] - real_px[i]) * 100.0
            dz = (res["plate_z"] - real_pz[i]) * 100.0
            sq_sum += dx * dx + dz * dz
        return float(np.sqrt(sq_sum / len(sub)))

    rmse_eta1 = rmse_for_eta(1.0)
    opt = minimize_scalar(rmse_for_eta, bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-3})
    return {
        "eta_opt": float(opt.x),
        "rmse_eta1_cm": rmse_eta1,
        "rmse_opt_cm": float(opt.fun),
        "n_eval": len(sub),
    }


def sweeper_comparison(df: pd.DataFrame, env: Environment | None = None) -> pd.DataFrame:
    """大谷翔平 vs. 鄧愷威 Sweeper 簡要對照：比較純馬格努斯模型反事實 PFX 與 Statcast 實測 PFX 殘差。"""
    if env is None:
        env = Environment(rho=RHO_SUMMER)

    rows = []
    for pitcher in ["ohtani", "teng"]:
        sub = df[(df["pitcher"] == pitcher) & (df["pitch_type"] == "ST") & (df["home_team"] != "COL")]
        med = sub.median(numeric_only=True)
        spin_axis = circular_mean_deg(sub["spin_axis_deg"])
        eta_opt = float(fit_spin_efficiency(sub, env=env)["eta_opt"])

        s0 = med[["x0", "y0", "z0", "vx0", "vy0", "vz0"]].to_numpy(dtype=float)
        omega_1 = spin_axis_to_vector(spin_axis, med["spin_rad_s"], efficiency=1.0)
        omega_opt = spin_axis_to_vector(spin_axis, med["spin_rad_s"], efficiency=eta_opt)
        res_1 = simulate_pitch(s0, omega_1, env=env, compute_pfx=True)
        res_opt = simulate_pitch(s0, omega_opt, env=env, compute_pfx=True)

        rows.append({
            "pitcher": pitcher,
            "N": len(sub),
            "v0_m_s": float(np.linalg.norm(s0[3:6])),
            "spin_rpm": float(med["spin_rad_s"] * 60.0 / (2.0 * np.pi)),
            "spin_axis_deg": spin_axis,
            "real_pfx_x_cm": float(med["pfx_x_m"] * 100.0),
            "real_pfx_z_cm": float(med["pfx_z_m"] * 100.0),
            "sim_pfx_x_eta1_cm": res_1["pfx_x"] * 100.0,
            "sim_pfx_z_eta1_cm": res_1["pfx_z"] * 100.0,
            "eta_opt": eta_opt,
            "sim_pfx_x_opt_cm": res_opt["pfx_x"] * 100.0,
            "sim_pfx_z_opt_cm": res_opt["pfx_z"] * 100.0,
            "ssw_z_gap_cm": float(med["pfx_z_m"] * 100.0) - res_opt["pfx_z"] * 100.0,
        })
    return pd.DataFrame(rows)


def environment_scan(rep_pitches: dict[str, pd.Series]) -> pd.DataFrame:
    """基準模型（η_eff=1）純物理環境敏感度掃描：比較高海拔低密度情境與順、逆、側風之本壘偏移。"""
    scenarios = [
        ("海平面標準 (1.225)", Environment(rho=RHO_STANDARD)),
        ("海平面夏季 (1.170)", Environment(rho=RHO_SUMMER)),
        ("Coors Field (1.010)", Environment(rho=RHO_COORS)),
        ("順風 5 m/s", Environment(rho=RHO_SUMMER, wind=np.array([0.0, -5.0, 0.0]))),
        ("順風 10 m/s", Environment(rho=RHO_SUMMER, wind=np.array([0.0, -10.0, 0.0]))),
        ("逆風 5 m/s", Environment(rho=RHO_SUMMER, wind=np.array([0.0, +5.0, 0.0]))),
        ("逆風 10 m/s", Environment(rho=RHO_SUMMER, wind=np.array([0.0, +10.0, 0.0]))),
        ("側風(+x) 5 m/s", Environment(rho=RHO_SUMMER, wind=np.array([+5.0, 0.0, 0.0]))),
        ("側風(+x) 10 m/s", Environment(rho=RHO_SUMMER, wind=np.array([+10.0, 0.0, 0.0]))),
    ]

    records = []
    for label, row in rep_pitches.items():
        s0 = row[["x0", "y0", "z0", "vx0", "vy0", "vz0"]].to_numpy(dtype=float)
        omega = spin_axis_to_vector(row["spin_axis_deg"], row["spin_rad_s"], efficiency=1.0)
        base = simulate_pitch(s0, omega, env=Environment(rho=RHO_SUMMER), compute_pfx=True)

        for sc_name, env in scenarios:
            res = simulate_pitch(s0, omega, env=env, compute_pfx=True)
            records.append({
                "pitch_label": label,
                "scenario": sc_name,
                "plate_x_cm": res["plate_x"] * 100.0,
                "plate_z_cm": res["plate_z"] * 100.0,
                "delta_x_cm": (res["plate_x"] - base["plate_x"]) * 100.0,
                "delta_z_cm": (res["plate_z"] - base["plate_z"]) * 100.0,
                "pfx_x_cm": res["pfx_x"] * 100.0,
                "pfx_z_cm": res["pfx_z"] * 100.0,
                "flight_time_ms": res["flight_time"] * 1000.0,
            })
    return pd.DataFrame(records)


def estimate_empirical_cd(
    df: pd.DataFrame, rho: float = RHO_SUMMER
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """於同一位置 y = 50 ft (15.24 m) 反推局部有效阻力係數代理值 Cd_est_50ft（排除 COL）。

    在零風近似與固定代表性夏季密度 (rho = 1.17 kg/m^3) 下，同點使用 y = 50 ft 局部速度 v50
    與 Statcast 局部氣動加速度 a_aero50 = (ax, ay, az + g)：
        a_drag50 = -(a_aero50 · vhat50)
        Cd_est_50ft = 2 m a_drag50 / (rho A |v50|^2)
        S_total_50ft = r * omega_total / |v50|
    """
    nc = df[df["home_team"] != "COL"].copy().reset_index(drop=True)
    y0_arr = nc["y0"].to_numpy(dtype=float)
    vx0_arr = nc["vx0"].to_numpy(dtype=float)
    vy0_arr = nc["vy0"].to_numpy(dtype=float)
    vz0_arr = nc["vz0"].to_numpy(dtype=float)
    ax_arr = nc["ax_m_s2"].to_numpy(dtype=float)
    ay_arr = nc["ay_m_s2"].to_numpy(dtype=float)
    az_arr = nc["az_m_s2"].to_numpy(dtype=float)

    t50 = _time_to_50ft_vec(y0_arr, vy0_arr, ay_arr)
    v50 = np.stack([
        vx0_arr + ax_arr * t50,
        vy0_arr + ay_arr * t50,
        vz0_arr + az_arr * t50,
    ], axis=1)
    speed50 = np.linalg.norm(v50, axis=1)
    vhat50 = v50 / np.maximum(speed50[:, None], 1e-12)
    a_aero50 = np.stack([ax_arr, ay_arr, az_arr + G], axis=1)
    a_drag50 = -np.sum(a_aero50 * vhat50, axis=1)
    cd_est50 = (2.0 * BALL_MASS * a_drag50) / (rho * BALL_AREA * np.maximum(speed50 ** 2, 1e-12))
    spin_param_s50 = BALL_RADIUS * nc["spin_rad_s"].to_numpy(dtype=float) / np.maximum(speed50, 1e-12)

    per_pitch = pd.DataFrame({
        "pitcher": nc["pitcher"],
        "pitch_type": nc["pitch_type"],
        "v50_m_s": speed50,
        "spin_rpm": nc["spin_rad_s"].to_numpy(dtype=float) * 60.0 / (2.0 * np.pi),
        "S_total_50ft": spin_param_s50,
        "a_drag_50ft_m_s2": a_drag50,
        "Cd_est_50ft": cd_est50,
    })

    valid = per_pitch[(per_pitch["Cd_est_50ft"] >= 0.15) & (per_pitch["Cd_est_50ft"] <= 0.60)].copy()

    rows = []
    for (p, pt), grp in valid.groupby(["pitcher", "pitch_type"]):
        q25, med, q75 = np.percentile(grp["Cd_est_50ft"], [25, 50, 75])
        rows.append({
            "pitcher": p,
            "pitch_type": pt,
            "N": len(grp),
            "v50_med_m_s": float(grp["v50_m_s"].median()),
            "S_total_50ft_med": float(grp["S_total_50ft"].median()),
            "Cd_50ft_median": float(med),
            "Cd_50ft_q25": float(q25),
            "Cd_50ft_q75": float(q75),
        })
    summary_df = pd.DataFrame(rows).sort_values(["pitcher", "N"], ascending=[True, False]).reset_index(drop=True)

    r_speed = float(np.corrcoef(valid["v50_m_s"], valid["Cd_est_50ft"])[0, 1])
    r_s = float(np.corrcoef(valid["S_total_50ft"], valid["Cd_est_50ft"])[0, 1])
    slope_s, intercept_s = np.polyfit(valid["S_total_50ft"], valid["Cd_est_50ft"], 1)
    q25_all, med_all, q75_all = np.percentile(valid["Cd_est_50ft"], [25, 50, 75])

    global_stats = {
        "n_raw": int(len(per_pitch)),
        "n_valid": int(len(valid)),
        "n_excluded": int(len(per_pitch) - len(valid)),
        "excluded_pct": float(100.0 * (len(per_pitch) - len(valid)) / max(len(per_pitch), 1)),
        "cd_median": float(med_all),
        "cd_q25": float(q25_all),
        "cd_q75": float(q75_all),
        "r_cd_speed": r_speed,
        "r_cd_S": r_s,
        "slope_cd_S": float(slope_s),
        "intercept_cd_S": float(intercept_s),
    }
    return valid, summary_df, global_stats
