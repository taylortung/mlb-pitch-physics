"""實驗 1：旋轉效率 η 反推與 Sweeper 對決；實驗 2：環境干擾（空氣密度、風速）。"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from src.physics_core import (
    BALL_RADIUS,
    G,
    RHO_COORS,
    RHO_STANDARD,
    RHO_SUMMER,
    Environment,
    derivatives,
    lift_coefficient,
    simulate_pitch,
    spin_axis_to_vector,
)


def circular_mean_deg(angles_deg: pd.Series | np.ndarray) -> float:
    """計算角度（度）的圓平均，結果落於 [0, 360)，避免跨 0°/360° 失真。"""
    rad = np.deg2rad(np.asarray(angles_deg, dtype=float))
    return float(np.rad2deg(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())) % 360.0)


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
        traj = res["trajectory"]
        mid_row = traj[len(traj) // 2]
        deriv = derivatives(mid_row[0], mid_row[1:7], omega, env)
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
            "dax": float(deriv[3] - axs[i]),
            "day": float(deriv[4] - ays[i]),
            "daz": float(deriv[5] - azs[i]),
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
        pfx_rmse = float(np.sqrt((grp["err_pfx_dist_cm"] ** 2).mean()))
        mean_real_pfx = float(grp["real_pfx_dist_cm"].mean())
        pfx_rel_pct = (100.0 * pfx_rmse / mean_real_pfx) if mean_real_pfx > 1e-9 else np.nan
        summary_rows.append({
            "pitcher": pitcher,
            "pitch_type": pt,
            "N": len(grp),
            "plate_x_MAE_cm": grp["err_plate_x_cm"].abs().mean(),
            "plate_z_MAE_cm": grp["err_plate_z_cm"].abs().mean(),
            "plate_RMSE_cm": np.sqrt((grp["err_plate_dist_cm"] ** 2).mean()),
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
    """輔助物理驗證：比較軌跡中點之模型加速度 (ax, ay, az) 與 Statcast 實測平均加速度。"""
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
            traj = res["trajectory"]
            mid_row = traj[len(traj) // 2]
            deriv = derivatives(mid_row[0], mid_row[1:7], omega, env)
            records.append({
                "pitcher": row["pitcher"],
                "pitch_type": row["pitch_type"],
                "dax": deriv[3] - row["ax_m_s2"],
                "day": deriv[4] - row["ay_m_s2"],
                "daz": deriv[5] - row["az_m_s2"],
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

    def rmse_for_eta(eta: float) -> float:
        sq_errs = np.empty(len(sub), dtype=float)
        for i in range(len(sub)):
            omega = spin_axis_to_vector(axes[i], spins[i], efficiency=eta)
            res = simulate_pitch(states[i], omega, env=env, compute_pfx=False)
            dx = (res["plate_x"] - real_px[i]) * 100.0
            dz = (res["plate_z"] - real_pz[i]) * 100.0
            sq_errs[i] = dx * dx + dz * dz
        return float(np.sqrt(sq_errs.mean()))

    rmse_eta1 = rmse_for_eta(1.0)
    opt = minimize_scalar(rmse_for_eta, bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-3})
    return {
        "eta_opt": float(opt.x),
        "rmse_eta1_cm": rmse_eta1,
        "rmse_opt_cm": float(opt.fun),
        "n_eval": len(sub),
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
    """輔助物理驗證（對齊 Smith & Smith 2020）：比較模型加速度、Statcast 實測加速度與轉軸夾角差 Δφ。

    由實測氣動加速度 (ax, az + g) 反推運動推算轉軸角 φ_obs，
    與 Hawk-Eye 光學量測轉軸 spin_axis (φ_spin) 相減：Δφ = wrap(φ_obs - φ_spin)。
    非零 Δφ（如 Sweeper 的 +35°~+39°）即為縫線尾流效應（SSW）之直接方向證據。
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
        med = sub.median(numeric_only=True)
        s0 = med[["x0", "y0", "z0", "vx0", "vy0", "vz0"]].to_numpy(dtype=float)
        omega = spin_axis_to_vector(med["spin_axis_deg"], med["spin_rad_s"], efficiency=1.0)
        d = derivatives(0.0, s0, omega, env)

        ax_r = float(med["ax_m_s2"])
        ay_r = float(med["ay_m_s2"])
        az_net_r = float(med["az_m_s2"]) + G

        speed = float(np.linalg.norm(s0[3:6]))
        S = BALL_RADIUS * float(med["spin_rad_s"]) / speed

        # 因為純馬格努斯方向為 (-sin(φ), cos(φ)) 的反向（+ax 時 sin(φ)>0, +az_net 時 -cos(φ)>0），
        # 故 ax ∝ sin(φ), az_net ∝ -cos(φ) -> atan2(-ax, az_net) + 180° 即對應 φ_obs
        phi_obs = (np.rad2deg(np.arctan2(-ax_r, az_net_r)) + 180.0) % 360.0
        phi_spin = float(med["spin_axis_deg"])
        delta_phi = ((phi_obs - phi_spin + 180.0) % 360.0) - 180.0

        rows.append({
            "pitcher": p,
            "pitch_type": pt,
            "N": len(sub),
            "S": S,
            "C_L_eta1": lift_coefficient(S),
            "spin_axis_deg": phi_spin,
            "inferred_axis_deg": phi_obs,
            "delta_phi_deg": delta_phi,
            "sim_ax_m_s2": float(d[3]),
            "real_ax_m_s2": ax_r,
            "sim_ay_m_s2": float(d[4]),
            "real_ay_m_s2": ay_r,
            "sim_az_net_m_s2": float(d[5]) + G,
            "real_az_net_m_s2": az_net_r,
        })
    return pd.DataFrame(rows)


def coors_real_comparison(df: pd.DataFrame, min_col_n: int = 15) -> pd.DataFrame:
    """萃取 2026 Statcast 中 Coors Field (COL) 真實出賽樣本，與非 COL 主場中位數比較。"""
    col = df[df["home_team"] == "COL"]
    rows = []
    for (p, pt), grp in col.groupby(["pitcher", "pitch_type"]):
        if len(grp) < min_col_n:
            continue
        non = df[(df["pitcher"] == p) & (df["pitch_type"] == pt) & (df["home_team"] != "COL")]
        col_x = float(grp["pfx_x_m"].median() * 100.0)
        col_z = float(grp["pfx_z_m"].median() * 100.0)
        non_x = float(non["pfx_x_m"].median() * 100.0)
        non_z = float(non["pfx_z_m"].median() * 100.0)
        rows.append({
            "pitcher": p,
            "pitch_type": pt,
            "N_col": len(grp),
            "N_non_col": len(non),
            "non_col_pfx_x_cm": non_x,
            "col_pfx_x_cm": col_x,
            "delta_x_cm": col_x - non_x,
            "non_col_pfx_z_cm": non_z,
            "col_pfx_z_cm": col_z,
            "delta_z_cm": col_z - non_z,
        })
    return pd.DataFrame(rows)
