"""實驗 1：旋轉效率 η 反推與 Sweeper 對決；實驗 2：環境干擾（空氣密度、風速）。"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr

from src.physics_core import (
    BALL_AREA,
    BALL_MASS,
    BALL_RADIUS,
    G,
    RHO_COORS,
    RHO_STANDARD,
    RHO_SUMMER,
    Y_PLATE,
    Environment,
    lift_coefficient,
    simulate_pitch,
    spin_axis_to_vector,
)


def circular_mean_deg(angles_deg: pd.Series | np.ndarray) -> float:
    """計算角度（度）的圓平均，結果落於 [0, 360)，避免跨 0°/360° 失真。"""
    rad = np.deg2rad(np.asarray(angles_deg, dtype=float))
    return float(np.rad2deg(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())) % 360.0)


def circular_mean_signed_deg(angles_deg: pd.Series | np.ndarray) -> float:
    """計算有號角度差（度）的圓平均，結果落於 [-180, 180)。"""
    rad = np.deg2rad(np.asarray(angles_deg, dtype=float))
    return float(np.rad2deg(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())))


def circular_std_deg(angles_deg: pd.Series | np.ndarray) -> float:
    """計算方向統計學圓標準差（度）：sqrt(-2 ln R_bar)。"""
    rad = np.deg2rad(np.asarray(angles_deg, dtype=float))
    r_bar = float(np.hypot(np.sin(rad).mean(), np.cos(rad).mean()))
    r_bar = min(max(r_bar, 1e-12), 1.0)
    return float(np.rad2deg(np.sqrt(-2.0 * np.log(r_bar))))


def _equiv_const_acc(traj: np.ndarray) -> np.ndarray:
    """由模擬軌跡計算與 Statcast 等加速度擬合口徑一致之全程等效平均加速度 (ax, ay, az)。"""
    t_end = float(traj[-1, 0])
    if t_end <= 1e-12:
        return np.zeros(3, dtype=float)
    r0 = traj[0, 1:4]
    v0 = traj[0, 4:7]
    r_end = traj[-1, 1:4]
    return 2.0 * (r_end - r0 - v0 * t_end) / (t_end * t_end)


def _flight_time_const_acc_vec(
    y0: np.ndarray, vy0: np.ndarray, ay: np.ndarray, y_target: float = Y_PLATE
) -> np.ndarray:
    """以 Statcast 等加速度模型向量化求解放球點至 y_target 的正飛行時間 T（s）。"""
    a = 0.5 * ay
    b = vy0
    c = y0 - y_target
    disc = np.maximum(b * b - 4.0 * a * c, 0.0)
    sqrt_d = np.sqrt(disc)
    # 處理 ay 接近 0 的退化情況
    near_zero = np.abs(a) < 1e-12
    safe_a = np.where(near_zero, 1.0, a)
    t1 = (-b - sqrt_d) / (2.0 * safe_a)
    t2 = (-b + sqrt_d) / (2.0 * safe_a)
    t_lin = np.where(np.abs(b) > 1e-12, -c / b, np.nan)
    t_quad = np.where((t1 > 0) & (t2 > 0), np.minimum(t1, t2), np.where(t1 > 0, t1, t2))
    return np.where(near_zero, t_lin, t_quad)


def _bootstrap_rmse_ci(
    sq_errs: np.ndarray, n_boot: int = 1000, seed: int = 42
) -> tuple[float, float]:
    """對平方誤差陣列進行向量化 bootstrap，回傳 RMSE 之 95% 信賴區間。"""
    arr = np.asarray(sq_errs, dtype=float)
    n = len(arr)
    if n < 2:
        val = float(np.sqrt(arr.mean())) if n == 1 else np.nan
        return val, val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_rmse = np.sqrt(arr[idx].mean(axis=1))
    lo, hi = np.percentile(boot_rmse, [2.5, 97.5])
    return float(lo), float(hi)


def _row_to_init_state(row: pd.Series) -> np.ndarray:
    return row[["x0", "y0", "z0", "vx0", "vy0", "vz0"]].to_numpy(dtype=float)


def simulate_dataframe(df: pd.DataFrame, env: Environment | None = None, efficiency: float = 1.0) -> pd.DataFrame:
    """對 DataFrame 中每一球執行 3D 模擬，回傳含模擬結果與誤差欄位的 DataFrame。"""
    if env is None:
        env = Environment(rho=RHO_SUMMER)

    states = df[["x0", "y0", "z0", "vx0", "vy0", "vz0"]].to_numpy(dtype=float)
    pitchers = df["pitcher"].to_numpy()
    pitch_types = df["pitch_type"].to_numpy()
    spin_axes = df["spin_axis_deg"].to_numpy(dtype=float)
    spin_rads = df["spin_rad_s"].to_numpy(dtype=float)
    plate_xs = df["plate_x_m"].to_numpy(dtype=float)
    plate_zs = df["plate_z_m"].to_numpy(dtype=float)
    pfx_xs = df["pfx_x_m"].to_numpy(dtype=float)
    pfx_zs = df["pfx_z_m"].to_numpy(dtype=float)
    axs = df["ax_m_s2"].to_numpy(dtype=float)
    ays = df["ay_m_s2"].to_numpy(dtype=float)
    azs = df["az_m_s2"].to_numpy(dtype=float)

    records = []
    for i in range(len(df)):
        s0 = states[i]
        omega = spin_axis_to_vector(spin_axes[i], spin_rads[i], efficiency=efficiency)
        res = simulate_pitch(s0, omega, env=env, compute_pfx=True)
        a_avg = _equiv_const_acc(res["trajectory"])
        records.append({
            "pitcher": pitchers[i],
            "pitch_type": pitch_types[i],
            "sim_plate_x_m": res["plate_x"],
            "sim_plate_z_m": res["plate_z"],
            "sim_pfx_x_m": res["pfx_x"],
            "sim_pfx_z_m": res["pfx_z"],
            "flight_time_s": res["flight_time"],
            "err_plate_x_cm": (res["plate_x"] - plate_xs[i]) * 100.0,
            "err_plate_z_cm": (res["plate_z"] - plate_zs[i]) * 100.0,
            "err_pfx_x_cm": (res["pfx_x"] - pfx_xs[i]) * 100.0,
            "err_pfx_z_cm": (res["pfx_z"] - pfx_zs[i]) * 100.0,
            "real_pfx_dist_cm": float(np.hypot(pfx_xs[i], pfx_zs[i]) * 100.0),
            "dax": float(a_avg[0] - axs[i]),
            "day": float(a_avg[1] - ays[i]),
            "daz": float(a_avg[2] - azs[i]),
        })
    return pd.DataFrame(records)


def baseline_errors(df: pd.DataFrame, env: Environment | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """基準驗證：排除 COL 主場，全部逐球模擬，回傳 (摘要誤差表, 逐球結果)。"""
    clean_df = df[df["home_team"] != "COL"].reset_index(drop=True)
    sim_df = simulate_dataframe(clean_df, env=env, efficiency=1.0)

    sim_df["err_plate_dist_cm"] = np.hypot(sim_df["err_plate_x_cm"], sim_df["err_plate_z_cm"])
    sim_df["err_pfx_dist_cm"] = np.hypot(sim_df["err_pfx_x_cm"], sim_df["err_pfx_z_cm"])

    summary_rows = []
    for (pitcher, pt), grp in sim_df.groupby(["pitcher", "pitch_type"]):
        plate_sq = (grp["err_plate_dist_cm"] ** 2).to_numpy(dtype=float)
        plate_rmse = float(np.sqrt(plate_sq.mean()))
        rmse_lo, rmse_hi = _bootstrap_rmse_ci(plate_sq, n_boot=1000, seed=42)
        pfx_rmse = float(np.sqrt((grp["err_pfx_dist_cm"] ** 2).mean()))
        mean_real_pfx = float(grp["real_pfx_dist_cm"].mean())
        pfx_rel_pct = (100.0 * pfx_rmse / mean_real_pfx) if mean_real_pfx > 1e-9 else np.nan
        summary_rows.append({
            "pitcher": pitcher,
            "pitch_type": pt,
            "N": len(grp),
            "plate_x_MAE_cm": grp["err_plate_x_cm"].abs().mean(),
            "plate_z_MAE_cm": grp["err_plate_z_cm"].abs().mean(),
            "plate_RMSE_cm": plate_rmse,
            "plate_RMSE_ci_lo_cm": rmse_lo,
            "plate_RMSE_ci_hi_cm": rmse_hi,
            "pfx_x_MAE_cm": grp["err_pfx_x_cm"].abs().mean(),
            "pfx_z_MAE_cm": grp["err_pfx_z_cm"].abs().mean(),
            "pfx_RMSE_cm": pfx_rmse,
            "pfx_rel_err_pct": pfx_rel_pct,
        })

    summary = pd.DataFrame(summary_rows).sort_values(["pitcher", "N"], ascending=[True, False]).reset_index(drop=True)
    return summary, sim_df


def acceleration_validation(
    df: pd.DataFrame, env: Environment | None = None, sim_df: pd.DataFrame | None = None
) -> pd.DataFrame:
    """輔助物理驗證：比較模擬軌跡之全程等效平均加速度 (ax, ay, az) 與 Statcast 實測平均加速度。"""
    if sim_df is not None and {"dax", "day", "daz"}.issubset(sim_df.columns):
        acc_df = sim_df
    else:
        if env is None:
            env = Environment(rho=RHO_SUMMER)

        clean_df = df[df["home_team"] != "COL"].reset_index(drop=True)
        records = []
        for _, row in clean_df.iterrows():
            s0 = _row_to_init_state(row)
            omega = spin_axis_to_vector(row["spin_axis_deg"], row["spin_rad_s"], efficiency=1.0)
            res = simulate_pitch(s0, omega, env=env, compute_pfx=False)
            a_avg = _equiv_const_acc(res["trajectory"])
            records.append({
                "pitcher": row["pitcher"],
                "pitch_type": row["pitch_type"],
                "dax": float(a_avg[0] - row["ax_m_s2"]),
                "day": float(a_avg[1] - row["ay_m_s2"]),
                "daz": float(a_avg[2] - row["az_m_s2"]),
            })
        acc_df = pd.DataFrame(records)
    rows = []
    for (pitcher, pt), grp in acc_df.groupby(["pitcher", "pitch_type"]):
        rows.append({
            "pitcher": pitcher,
            "pitch_type": pt,
            "N": len(grp),
            "ax_MAE_m_s2": float(grp["dax"].abs().mean()),
            "ay_MAE_m_s2": float(grp["day"].abs().mean()),
            "az_MAE_m_s2": float(grp["daz"].abs().mean()),
            "a_xz_RMSE_m_s2": float(np.sqrt((grp["dax"] ** 2 + grp["daz"] ** 2).mean())),
        })
    return pd.DataFrame(rows).sort_values(["pitcher", "N"], ascending=[True, False]).reset_index(drop=True)


def fit_spin_efficiency(df_pitch_type: pd.DataFrame, env: Environment | None = None, max_sample: int = 80) -> dict:
    """以 scipy.optimize.minimize_scalar 在 η ∈ [0, 1] 反推最佳有效轉速比。

    為兼顧速度與統計代表性，若樣本數超過 max_sample，採固定隨機種子抽樣。
    """
    if env is None:
        env = Environment(rho=RHO_SUMMER)

    sub = df_pitch_type[df_pitch_type["home_team"] != "COL"]
    if sub.empty:
        raise ValueError("排除 COL 後無可用投球資料，無法反推旋轉效率 η")
    if len(sub) > max_sample:
        sub = sub.sample(n=max_sample, random_state=42)
    sub = sub.reset_index(drop=True)

    states = sub[["x0", "y0", "z0", "vx0", "vy0", "vz0"]].to_numpy(dtype=float)
    axes = sub["spin_axis_deg"].to_numpy(dtype=float)
    spins = sub["spin_rad_s"].to_numpy(dtype=float)
    real_px = sub["plate_x_m"].to_numpy(dtype=float)
    real_pz = sub["plate_z_m"].to_numpy(dtype=float)

    def _sq_errs_for_eta(eta: float) -> np.ndarray:
        sq_errs = np.empty(len(sub), dtype=float)
        for i in range(len(sub)):
            omega = spin_axis_to_vector(axes[i], spins[i], efficiency=eta)
            res = simulate_pitch(states[i], omega, env=env, compute_pfx=False)
            dx = (res["plate_x"] - real_px[i]) * 100.0
            dz = (res["plate_z"] - real_pz[i]) * 100.0
            sq_errs[i] = dx * dx + dz * dz
        return sq_errs

    def rmse_for_eta(eta: float) -> float:
        return float(np.sqrt(_sq_errs_for_eta(eta).mean()))

    rmse_eta1 = rmse_for_eta(1.0)
    opt = minimize_scalar(rmse_for_eta, bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-3})

    # 以格點預計算每球平方誤差 + 向量化 bootstrap 求 η 與最佳 RMSE 之 95% 信賴區間
    eta_grid = np.linspace(0.0, 1.0, 26)
    err2_mat = np.vstack([_sq_errs_for_eta(float(e)) for e in eta_grid])  # (26, n_eval)
    n_eval = len(sub)
    rng = np.random.default_rng(42)
    n_boot = 1000
    boot_idx = rng.integers(0, n_eval, size=(n_boot, n_eval))
    # 每個 bootstrap 樣本在各格點上的平均平方誤差 (n_boot, 26)
    boot_mse = np.empty((n_boot, len(eta_grid)), dtype=float)
    for k in range(len(eta_grid)):
        boot_mse[:, k] = err2_mat[k][boot_idx].mean(axis=1)
    best_k = np.argmin(boot_mse, axis=1)
    boot_eta = eta_grid[best_k].copy()
    # 內部格點做三點拋物線頂點內插，提升 CI 解析度
    interior = (best_k > 0) & (best_k < len(eta_grid) - 1)
    if np.any(interior):
        b_rows = np.where(interior)[0]
        ks = best_k[b_rows]
        y_m = boot_mse[b_rows, ks - 1]
        y_0 = boot_mse[b_rows, ks]
        y_p = boot_mse[b_rows, ks + 1]
        denom = y_m - 2.0 * y_0 + y_p
        step = float(eta_grid[1] - eta_grid[0])
        shift = np.where(denom > 1e-12, 0.5 * (y_m - y_p) / denom, 0.0)
        shift = np.clip(shift, -0.5, 0.5)
        boot_eta[b_rows] = np.clip(eta_grid[ks] + shift * step, 0.0, 1.0)
    boot_rmse_opt = np.sqrt(boot_mse[np.arange(n_boot), best_k])

    eta_ci_lo, eta_ci_hi = np.percentile(boot_eta, [2.5, 97.5])
    rmse_ci_lo, rmse_ci_hi = np.percentile(boot_rmse_opt, [2.5, 97.5])

    return {
        "eta_opt": float(opt.x),
        "eta_ci_lo": float(eta_ci_lo),
        "eta_ci_hi": float(eta_ci_hi),
        "rmse_eta1_cm": rmse_eta1,
        "rmse_opt_cm": float(opt.fun),
        "rmse_opt_ci_lo_cm": float(rmse_ci_lo),
        "rmse_opt_ci_hi_cm": float(rmse_ci_hi),
        "n_eval": n_eval,
    }


def ssw_residual_decomposition(
    df: pd.DataFrame, eta_df: pd.DataFrame, env: Environment | None = None
) -> pd.DataFrame:
    """將最佳 η 模擬後的位移殘差 (real - sim_opt) 分解為馬格努斯平行與垂直 (SSW) 分量。"""
    if env is None:
        env = Environment(rho=RHO_SUMMER)

    rows = []
    for _, er in eta_df.iterrows():
        p, pt, eta_opt = er["pitcher"], er["pitch_type"], float(er["eta_opt"])
        sub = df[(df["pitcher"] == p) & (df["pitch_type"] == pt) & (df["home_team"] != "COL")]
        if sub.empty:
            continue
        med = sub.median(numeric_only=True)
        spin_axis = circular_mean_deg(sub["spin_axis_deg"])
        s0 = _row_to_init_state(med)
        omega = spin_axis_to_vector(spin_axis, med["spin_rad_s"], efficiency=eta_opt)
        res = simulate_pitch(s0, omega, env=env, compute_pfx=True)

        real_vec = np.array([med["pfx_x_m"], med["pfx_z_m"]], dtype=float) * 100.0
        sim_vec = np.array([res["pfx_x"], res["pfx_z"]], dtype=float) * 100.0
        resid = real_vec - sim_vec
        sim_norm = float(np.linalg.norm(sim_vec))
        real_norm = float(np.linalg.norm(real_vec))

        if sim_norm > 1e-9:
            u_par = sim_vec / sim_norm
            u_perp = np.array([-u_par[1], u_par[0]], dtype=float)
            resid_par = float(np.dot(resid, u_par))
            resid_perp = float(np.dot(resid, u_perp))
            cos_th = float(np.clip(np.dot(real_vec, sim_vec) / (real_norm * sim_norm), -1.0, 1.0)) if real_norm > 1e-9 else 1.0
            angle_deg = float(np.rad2deg(np.arccos(cos_th)))
        else:
            resid_par, resid_perp, angle_deg = 0.0, float(np.linalg.norm(resid)), 0.0

        rows.append({
            "pitcher": p,
            "pitch_type": pt,
            "eta_opt": eta_opt,
            "real_pfx_x_cm": float(real_vec[0]),
            "real_pfx_z_cm": float(real_vec[1]),
            "sim_pfx_x_opt_cm": float(sim_vec[0]),
            "sim_pfx_z_opt_cm": float(sim_vec[1]),
            "resid_norm_cm": float(np.linalg.norm(resid)),
            "resid_parallel_cm": resid_par,
            "resid_perp_ssw_cm": resid_perp,
            "dir_angle_deg": angle_deg,
        })
    return pd.DataFrame(rows)


def sweeper_comparison(
    df: pd.DataFrame, env: Environment | None = None, eta_df: pd.DataFrame | None = None
) -> pd.DataFrame:
    """大谷翔平 vs. 鄧愷威 Sweeper：拆解初速、轉速、旋轉軸、η 與 SSW 垂直殘差。"""
    if env is None:
        env = Environment(rho=RHO_SUMMER)

    rows = []
    for pitcher in ["ohtani", "teng"]:
        sub = df[(df["pitcher"] == pitcher) & (df["pitch_type"] == "ST") & (df["home_team"] != "COL")]
        med = sub.median(numeric_only=True)
        spin_axis = circular_mean_deg(sub["spin_axis_deg"])

        eta_opt = None
        if eta_df is not None:
            matched = eta_df[(eta_df["pitcher"] == pitcher) & (eta_df["pitch_type"] == "ST")]
            if not matched.empty:
                eta_opt = float(matched.iloc[0]["eta_opt"])
        if eta_opt is None:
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


def environment_scan(rep_pitches: dict[str, pd.Series], eta_map: dict[str, float] | None = None) -> pd.DataFrame:
    """以代表球比較 ρ = 1.225 / 1.17 / 1.01，以及順、逆、側風 5、10 m/s 下的進壘點偏移。"""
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
        eta = 1.0 if eta_map is None else float(eta_map.get(label, 1.0))
        s0 = row[["x0", "y0", "z0", "vx0", "vy0", "vz0"]].to_numpy(dtype=float)
        omega = spin_axis_to_vector(row["spin_axis_deg"], row["spin_rad_s"], efficiency=eta)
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


def acceleration_angle_audit(df: pd.DataFrame, env: Environment | None = None) -> pd.DataFrame:
    """輔助物理驗證（對齊 Nathan & Smith 2020）：比較全程平均加速度與扣除阻力後之轉軸夾角差 Δφ。

    逐球依 Statcast 等加速度求飛行中點速度方向 v_hat，將氣動加速度 a_aero = (ax, ay, az + g)
    扣除平行速度的空氣阻力分量：a_perp = a_aero - (a_aero · v_hat) v_hat，
    再由垂直分量 (a_perp_x, a_perp_z) 反推運動轉軸 φ_obs，與光學轉軸 φ_spin 取逐球夾角差並做圓平均。
    當 |a_perp| < 2.0 m/s^2 時標記 angle_stable = False（如弱馬格努斯滑球），避免過度解讀角度雜訊。
    """
    if env is None:
        env = Environment(rho=RHO_SUMMER)

    targets = [
        ("yamamoto", "FF"), ("yamamoto", "CU"), ("yamamoto", "FS"), ("yamamoto", "FC"),
        ("ohtani", "FF"), ("ohtani", "ST"),
        ("teng", "FF"), ("teng", "ST"),
        ("misiorowski", "FF"), ("misiorowski", "SL"),
    ]
    rows = []
    for p, pt in targets:
        sub = df[(df["pitcher"] == p) & (df["pitch_type"] == pt) & (df["home_team"] != "COL")]
        if sub.empty:
            continue

        # 逐球扣除空氣阻力分量，反推垂直速度平面之橫向加速度 a_perp 與 φ_obs
        t_arr = _flight_time_const_acc_vec(
            sub["y0"].to_numpy(dtype=float),
            sub["vy0"].to_numpy(dtype=float),
            sub["ay_m_s2"].to_numpy(dtype=float),
        )
        vx_mid = sub["vx0"].to_numpy(dtype=float) + sub["ax_m_s2"].to_numpy(dtype=float) * (0.5 * t_arr)
        vy_mid = sub["vy0"].to_numpy(dtype=float) + sub["ay_m_s2"].to_numpy(dtype=float) * (0.5 * t_arr)
        vz_mid = sub["vz0"].to_numpy(dtype=float) + sub["az_m_s2"].to_numpy(dtype=float) * (0.5 * t_arr)
        v_mid = np.stack([vx_mid, vy_mid, vz_mid], axis=1)
        v_norm = np.linalg.norm(v_mid, axis=1, keepdims=True)
        v_hat = v_mid / np.maximum(v_norm, 1e-12)

        a_aero = np.stack([
            sub["ax_m_s2"].to_numpy(dtype=float),
            sub["ay_m_s2"].to_numpy(dtype=float),
            sub["az_m_s2"].to_numpy(dtype=float) + G,
        ], axis=1)
        a_par = np.sum(a_aero * v_hat, axis=1, keepdims=True) * v_hat
        a_perp = a_aero - a_par
        a_perp_mag = np.linalg.norm(a_perp, axis=1)

        phi_obs_arr = (np.rad2deg(np.arctan2(-a_perp[:, 0], a_perp[:, 2])) + 180.0) % 360.0
        phi_spin_arr = sub["spin_axis_deg"].to_numpy(dtype=float)
        dphi_arr = ((phi_obs_arr - phi_spin_arr + 180.0) % 360.0) - 180.0

        phi_spin = circular_mean_deg(phi_spin_arr)
        phi_obs = circular_mean_deg(phi_obs_arr)
        delta_phi = circular_mean_signed_deg(dphi_arr)
        delta_phi_std = circular_std_deg(dphi_arr)
        a_perp_med = float(np.median(a_perp_mag))

        # 以中位數代表球（採用圓平均 spin_axis）計算全程等效平均模擬加速度（對齊 Statcast 口徑）
        med = sub.median(numeric_only=True)
        s0 = med[["x0", "y0", "z0", "vx0", "vy0", "vz0"]].to_numpy(dtype=float)
        omega = spin_axis_to_vector(phi_spin, med["spin_rad_s"], efficiency=1.0)
        sim_res = simulate_pitch(s0, omega, env=env, compute_pfx=False)
        a_sim_avg = _equiv_const_acc(sim_res["trajectory"])

        speed = float(np.linalg.norm(s0[3:6]))
        S = BALL_RADIUS * float(med["spin_rad_s"]) / speed

        rows.append({
            "pitcher": p,
            "pitch_type": pt,
            "N": len(sub),
            "S": S,
            "C_L_eta1": lift_coefficient(S),
            "spin_axis_deg": phi_spin,
            "inferred_axis_deg": phi_obs,
            "delta_phi_deg": delta_phi,
            "delta_phi_std_deg": delta_phi_std,
            "a_perp_med_m_s2": a_perp_med,
            "angle_stable": bool(a_perp_med >= 2.0),
            "sim_ax_m_s2": float(a_sim_avg[0]),
            "real_ax_m_s2": float(med["ax_m_s2"]),
            "sim_ay_m_s2": float(a_sim_avg[1]),
            "real_ay_m_s2": float(med["ay_m_s2"]),
            "sim_az_net_m_s2": float(a_sim_avg[2]) + G,
            "real_az_net_m_s2": float(med["az_m_s2"]) + G,
        })
    return pd.DataFrame(rows)


def coors_real_comparison(df: pd.DataFrame, min_col_n: int = 15) -> pd.DataFrame:
    """萃取 2026 Statcast 中 Coors Field (COL) 真實出賽樣本，並提供場次層級 z 分數、混淆因子與 95% CI。"""
    col = df[df["home_team"] == "COL"]
    rows = []
    rng = np.random.default_rng(42)
    n_boot = 2000

    for (p, pt), grp in col.groupby(["pitcher", "pitch_type"]):
        if len(grp) < min_col_n:
            continue
        non = df[(df["pitcher"] == p) & (df["pitch_type"] == pt) & (df["home_team"] != "COL")]

        col_x_arr = grp["pfx_x_m"].to_numpy(dtype=float) * 100.0
        col_z_arr = grp["pfx_z_m"].to_numpy(dtype=float) * 100.0
        non_x_arr = non["pfx_x_m"].to_numpy(dtype=float) * 100.0
        non_z_arr = non["pfx_z_m"].to_numpy(dtype=float) * 100.0

        col_x = float(np.median(col_x_arr))
        col_z = float(np.median(col_z_arr))
        non_x = float(np.median(non_x_arr))
        non_z = float(np.median(non_z_arr))

        # 球數層級 bootstrap 95% CI
        idx_c = rng.integers(0, len(col_x_arr), size=(n_boot, len(col_x_arr)))
        idx_n = rng.integers(0, len(non_x_arr), size=(n_boot, len(non_x_arr)))
        dx_boot = np.median(col_x_arr[idx_c], axis=1) - np.median(non_x_arr[idx_n], axis=1)
        dz_boot = np.median(col_z_arr[idx_c], axis=1) - np.median(non_z_arr[idx_n], axis=1)
        dx_lo, dx_hi = np.percentile(dx_boot, [2.5, 97.5])
        dz_lo, dz_hi = np.percentile(dz_boot, [2.5, 97.5])

        # 場次層級統計（避免把同場多球誤當作獨立場次樣本）
        n_col_games = int(grp["game_pk"].nunique())
        col_dates = ",".join(sorted(grp["game_date"].astype(str).unique()))
        per_game_z = non.groupby("game_pk")["pfx_z_m"].median() * 100.0
        n_non_games = int(len(per_game_z))
        game_z_mean = float(per_game_z.mean())
        game_z_std = float(per_game_z.std(ddof=1)) if n_non_games > 1 else np.nan
        game_z_score = float((col_z - game_z_mean) / game_z_std) if (game_z_std and game_z_std > 1e-9) else np.nan

        # 混淆因子對照（初速、轉速、圓平均轉軸）
        col_v0 = float(np.median(np.sqrt(grp["vx0"] ** 2 + grp["vy0"] ** 2 + grp["vz0"] ** 2)))
        non_v0 = float(np.median(np.sqrt(non["vx0"] ** 2 + non["vy0"] ** 2 + non["vz0"] ** 2)))
        col_rpm = float(np.median(grp["spin_rad_s"]) * 60.0 / (2.0 * np.pi))
        non_rpm = float(np.median(non["spin_rad_s"]) * 60.0 / (2.0 * np.pi))
        col_axis = circular_mean_deg(grp["spin_axis_deg"])
        non_axis = circular_mean_deg(non["spin_axis_deg"])

        rows.append({
            "pitcher": p,
            "pitch_type": pt,
            "N_col": len(grp),
            "n_col_games": n_col_games,
            "col_dates": col_dates,
            "N_non_col": len(non),
            "n_non_col_games": n_non_games,
            "non_col_pfx_x_cm": non_x,
            "col_pfx_x_cm": col_x,
            "delta_x_cm": col_x - non_x,
            "delta_x_ci_lo_cm": float(dx_lo),
            "delta_x_ci_hi_cm": float(dx_hi),
            "non_col_pfx_z_cm": non_z,
            "col_pfx_z_cm": col_z,
            "delta_z_cm": col_z - non_z,
            "delta_z_ci_lo_cm": float(dz_lo),
            "delta_z_ci_hi_cm": float(dz_hi),
            "non_col_game_z_mean_cm": game_z_mean,
            "non_col_game_z_std_cm": game_z_std,
            "game_level_z_score": game_z_score,
            "non_col_v0_m_s": non_v0,
            "col_v0_m_s": col_v0,
            "non_col_rpm": non_rpm,
            "col_rpm": col_rpm,
            "non_col_axis_deg": non_axis,
            "col_axis_deg": col_axis,
        })
    return pd.DataFrame(rows)


def estimate_empirical_cd(
    df: pd.DataFrame, rho: float = RHO_SUMMER
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """由 Statcast 實測減速度反推每球阻力係數 C_d（排除 COL）。

    依據 Nathan 投影法：a_D = -(a_aero · v_hat)，C_d = 2 m a_D / (rho A v_mid^2)。
    回傳 (per_pitch_df, summary_by_pitch_type_df, global_stats)。
    """
    nc = df[df["home_team"] != "COL"].copy().reset_index(drop=True)
    t_arr = _flight_time_const_acc_vec(
        nc["y0"].to_numpy(dtype=float),
        nc["vy0"].to_numpy(dtype=float),
        nc["ay_m_s2"].to_numpy(dtype=float),
    )
    vmid = np.stack([
        nc["vx0"].to_numpy(dtype=float) + nc["ax_m_s2"].to_numpy(dtype=float) * (0.5 * t_arr),
        nc["vy0"].to_numpy(dtype=float) + nc["ay_m_s2"].to_numpy(dtype=float) * (0.5 * t_arr),
        nc["vz0"].to_numpy(dtype=float) + nc["az_m_s2"].to_numpy(dtype=float) * (0.5 * t_arr),
    ], axis=1)
    speed = np.linalg.norm(vmid, axis=1)
    v_hat = vmid / np.maximum(speed[:, None], 1e-12)
    a_aero = np.stack([
        nc["ax_m_s2"].to_numpy(dtype=float),
        nc["ay_m_s2"].to_numpy(dtype=float),
        nc["az_m_s2"].to_numpy(dtype=float) + G,
    ], axis=1)
    a_drag = -np.sum(a_aero * v_hat, axis=1)
    cd_est = (2.0 * BALL_MASS * a_drag) / (rho * BALL_AREA * np.maximum(speed ** 2, 1e-12))
    spin_param_s = BALL_RADIUS * nc["spin_rad_s"].to_numpy(dtype=float) / np.maximum(speed, 1e-12)

    per_pitch = pd.DataFrame({
        "pitcher": nc["pitcher"],
        "pitch_type": nc["pitch_type"],
        "v_mid_m_s": speed,
        "spin_rpm": nc["spin_rad_s"].to_numpy(dtype=float) * 60.0 / (2.0 * np.pi),
        "S_total": spin_param_s,
        "a_drag_m_s2": a_drag,
        "Cd_est": cd_est,
    })

    # 過濾極端感測雜訊點用於穩健統計（合理物理區間 0.15 ~ 0.60）
    valid = per_pitch[(per_pitch["Cd_est"] >= 0.15) & (per_pitch["Cd_est"] <= 0.60)].copy()

    rows = []
    for (p, pt), grp in valid.groupby(["pitcher", "pitch_type"]):
        q25, med, q75 = np.percentile(grp["Cd_est"], [25, 50, 75])
        rows.append({
            "pitcher": p,
            "pitch_type": pt,
            "N": len(grp),
            "v_mid_med_m_s": float(grp["v_mid_m_s"].median()),
            "S_total_med": float(grp["S_total"].median()),
            "Cd_median": float(med),
            "Cd_q25": float(q25),
            "Cd_q75": float(q75),
        })
    summary_df = pd.DataFrame(rows).sort_values(["pitcher", "N"], ascending=[True, False]).reset_index(drop=True)

    r_speed = float(np.corrcoef(valid["v_mid_m_s"], valid["Cd_est"])[0, 1])
    r_s = float(np.corrcoef(valid["S_total"], valid["Cd_est"])[0, 1])
    slope_s, intercept_s = np.polyfit(valid["S_total"], valid["Cd_est"], 1)
    q25_all, med_all, q75_all = np.percentile(valid["Cd_est"], [25, 50, 75])

    global_stats = {
        "n_valid": int(len(valid)),
        "cd_median": float(med_all),
        "cd_q25": float(q25_all),
        "cd_q75": float(q75_all),
        "r_cd_speed": r_speed,
        "r_cd_S": r_s,
        "slope_cd_S": float(slope_s),
        "intercept_cd_S": float(intercept_s),
    }
    return valid, summary_df, global_stats


def compare_active_spin(
    eta_df: pd.DataFrame, savant_df: pd.DataFrame
) -> tuple[pd.DataFrame, dict]:
    """將實驗 1 模型反推之 η_eff 與 Baseball Savant 官方實測 Active Spin % 逐球種比對。"""
    sav = savant_df.copy()
    if "pitch_type" not in sav.columns and "api_pitch_type" in sav.columns:
        sav["pitch_type"] = sav["api_pitch_type"].astype(str)

    keep_cols = [
        "pitcher", "pitch_type", "n_pitches",
        "active_spin", "alan_active_spin_pct",
        "hawkeye_measured", "movement_inferred", "diff_measured_inferred",
    ]
    avail_cols = [c for c in keep_cols if c in sav.columns]
    merged = eta_df.merge(sav[avail_cols], on=["pitcher", "pitch_type"], how="left")
    merged["eta_eff_pct"] = merged["eta_opt"] * 100.0
    merged["active_spin_pct"] = merged["active_spin"] * 100.0
    if "alan_active_spin_pct" in merged.columns:
        merged["alan_active_spin_pct_val"] = merged["alan_active_spin_pct"] * 100.0
    merged["eta_minus_active_pct"] = merged["eta_eff_pct"] - merged["active_spin_pct"]

    valid = merged.dropna(subset=["eta_eff_pct", "active_spin_pct"])
    if len(valid) >= 3:
        pearson_r = float(np.corrcoef(valid["eta_eff_pct"], valid["active_spin_pct"])[0, 1])
        sp_res = spearmanr(valid["eta_eff_pct"], valid["active_spin_pct"])
        spearman_rho = float(sp_res.statistic)
        spearman_p = float(sp_res.pvalue)
    else:
        pearson_r, spearman_rho, spearman_p = np.nan, np.nan, np.nan

    stats = {
        "n_matched": int(len(valid)),
        "pearson_r": pearson_r,
        "spearman_rho": spearman_rho,
        "spearman_p": spearman_p,
        "mean_gap_pct": float(valid["eta_minus_active_pct"].mean()) if not valid.empty else np.nan,
    }
    return merged, stats
