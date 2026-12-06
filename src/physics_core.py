"""物理引擎：3D 棒球飛行運動方程與數值積分器。

座標系（與 Statcast 一致，捕手視角右手座標系）：
    原點位於本壘板捕手側尖端之地面投影；+x 指向一壘側，+y 指向投手丘，+z 垂直向上。
    Y_PLATE = 8.5/12 ft (0.2159 m) 係由原點沿 +y 軸量至本壘板中央平面（2026 ABS 新制）。
單位：一律 SI 制。

運動方程：
    m dv/dt = m g - 1/2 rho A C_d |v_rel| v_rel
                  + 1/2 rho A C_L(S) |v_rel|^2 (omega_perp_hat x v_rel_hat)
    其中 v_rel = v - v_wind，S = r * omega_perp / |v_rel|。
"""

from dataclasses import dataclass, field

import numpy as np

# ---- 物理常數（SI 制）----
BALL_MASS = 0.145                  # kg
BALL_RADIUS = 0.0369               # m
BALL_AREA = np.pi * BALL_RADIUS**2 # m^2，約 4.28e-3
G = 9.81                           # m/s^2
G_VEC = np.array([0.0, 0.0, -G])
RHO_STANDARD = 1.225               # kg/m^3，海平面 15°C
RHO_SUMMER = 1.17                  # kg/m^3，海平面夏季近似值
RHO_COORS = 1.01                   # kg/m^3，Coors Field 近似值
CD_DEFAULT = 0.346                 # 阻力係數（常數一階近似）

# ---- 關鍵位置（m）----
FT = 0.3048
Y_PLATE = 8.5 / 12.0 * FT          # 2026 Statcast (ABS) 本壘板中央基準面，約 0.2159 m
Y_DECISION = 23.8 * FT             # 打者決策點，約 7.25 m


@dataclass
class Environment:
    """環境參數。"""
    rho: float = RHO_SUMMER
    wind: np.ndarray = field(default_factory=lambda: np.zeros(3))
    cd: float = CD_DEFAULT
    use_magnus: bool = True
    use_gravity: bool = True


def lift_coefficient(S: float) -> float:
    """馬格努斯升力係數 C_L(S) = 1 / (2.32 + 0.4 / S)。

    本研究採用 UIUC Physics of Baseball 3D Trajectory Calculator 的經驗參數化；
    請勿將此有理式直接標為 Nathan (2008) 論文的原始公式。
    """
    if S <= 0.0:
        return 0.0
    return 1.0 / (2.32 + 0.4 / S)


def spin_axis_to_vector(spin_axis_deg: float, spin_rad_s: float = 1.0, efficiency: float = 1.0) -> np.ndarray:
    """把 Statcast 二維 spin_axis（捕手視角 x-z 平面，180° = 純後旋 backspin）建立為 3D 近似有效旋轉向量（rad/s）。

    明確模型假設：令 omega_y = 0，將平行飛行方向之螺旋分量吸收於模型等效縮放參數 efficiency 中。
    捕手視角（球往 -y 飛）：
        omega_x = cos(phi), omega_z = sin(phi)
        180° -> (-1, 0, 0)，與 (0, -1, 0) 外積得 (0, 0, +1)（純後旋 backspin，向上升力）
        210° -> (-0.866, 0, -0.5)，外積得 (-0.5, 0, +0.866)（右投四縫線朝三壘側竄）
    """
    phi = np.deg2rad(spin_axis_deg)
    unit_axis = np.array([np.cos(phi), 0.0, np.sin(phi)], dtype=float)
    return efficiency * spin_rad_s * unit_axis


def derivatives(t: float, state: np.ndarray, omega_vec: np.ndarray, env: Environment) -> np.ndarray:
    """回傳 d(state)/dt，state = [x, y, z, vx, vy, vz]。"""
    vel = state[3:6]
    v_rel = vel - env.wind
    speed = np.linalg.norm(v_rel)

    acc = G_VEC.copy() if env.use_gravity else np.zeros(3)

    if speed > 0.0:
        coeff = 0.5 * env.rho * BALL_AREA / BALL_MASS
        # 空氣阻力
        acc -= coeff * env.cd * speed * v_rel

        # 馬格努斯力
        omega_mag = np.linalg.norm(omega_vec)
        if env.use_magnus and omega_mag > 0.0:
            v_hat = v_rel / speed
            cross_vec = np.cross(omega_vec, v_hat)
            cross_norm = np.linalg.norm(cross_vec)
            if cross_norm > 0.0:
                S = BALL_RADIUS * cross_norm / speed
                cl = lift_coefficient(S)
                acc += coeff * cl * (speed ** 2) * (cross_vec / cross_norm)

    return np.concatenate([vel, acc])


def step_euler(f, t: float, state: np.ndarray, dt: float, *args) -> np.ndarray:
    """Explicit Euler 單步。"""
    return state + dt * f(t, state, *args)


def step_rk4(f, t: float, state: np.ndarray, dt: float, *args) -> np.ndarray:
    """四階 Runge-Kutta 單步。"""
    k1 = f(t, state, *args)
    k2 = f(t + 0.5 * dt, state + 0.5 * dt * k1, *args)
    k3 = f(t + 0.5 * dt, state + 0.5 * dt * k2, *args)
    k4 = f(t + dt, state + dt * k3, *args)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def _rk4_step_fast(s, dt_step, ox, oy, oz, omega_mag, wx, wy, wz, coeff, cd, use_magnus, g_acc):
    """標量加速版 RK4 單步，供主迴圈與本壘板精確落地共用。"""
    x, y, z, vx, vy, vz = s
    half_dt = 0.5 * dt_step
    sixth_dt = dt_step / 6.0
    k10, k11, k12, k13, k14, k15 = _fast_deriv(s, ox, oy, oz, omega_mag, wx, wy, wz, coeff, cd, use_magnus, g_acc)
    k20, k21, k22, k23, k24, k25 = _fast_deriv(
        (x + half_dt * k10, y + half_dt * k11, z + half_dt * k12, vx + half_dt * k13, vy + half_dt * k14, vz + half_dt * k15),
        ox, oy, oz, omega_mag, wx, wy, wz, coeff, cd, use_magnus, g_acc,
    )
    k30, k31, k32, k33, k34, k35 = _fast_deriv(
        (x + half_dt * k20, y + half_dt * k21, z + half_dt * k22, vx + half_dt * k23, vy + half_dt * k24, vz + half_dt * k25),
        ox, oy, oz, omega_mag, wx, wy, wz, coeff, cd, use_magnus, g_acc,
    )
    k40, k41, k42, k43, k44, k45 = _fast_deriv(
        (x + dt_step * k30, y + dt_step * k31, z + dt_step * k32, vx + dt_step * k33, vy + dt_step * k34, vz + dt_step * k35),
        ox, oy, oz, omega_mag, wx, wy, wz, coeff, cd, use_magnus, g_acc,
    )
    return (
        x + sixth_dt * (k10 + 2.0 * k20 + 2.0 * k30 + k40),
        y + sixth_dt * (k11 + 2.0 * k21 + 2.0 * k31 + k41),
        z + sixth_dt * (k12 + 2.0 * k22 + 2.0 * k32 + k42),
        vx + sixth_dt * (k13 + 2.0 * k23 + 2.0 * k33 + k43),
        vy + sixth_dt * (k14 + 2.0 * k24 + 2.0 * k34 + k44),
        vz + sixth_dt * (k15 + 2.0 * k25 + 2.0 * k35 + k45),
    )


def _fast_deriv(state_tuple, ox, oy, oz, omega_mag, wx, wy, wz, coeff, cd, use_magnus, g_acc):
    """純標量加速版導數計算，避免迴圈內反覆配置小陣列。"""
    _, _, _, vx, vy, vz = state_tuple
    vrx = vx - wx
    vry = vy - wy
    vrz = vz - wz
    speed2 = vrx * vrx + vry * vry + vrz * vrz
    ax, ay, az = 0.0, 0.0, g_acc

    if speed2 > 0.0:
        speed = speed2 ** 0.5
        drag_f = coeff * cd * speed
        ax -= drag_f * vrx
        ay -= drag_f * vry
        az -= drag_f * vrz

        if use_magnus and omega_mag > 0.0:
            inv_s = 1.0 / speed
            vhx, vhy, vhz = vrx * inv_s, vry * inv_s, vrz * inv_s
            cx = oy * vhz - oz * vhy
            cy = oz * vhx - ox * vhz
            cz = ox * vhy - oy * vhx
            cnorm = (cx * cx + cy * cy + cz * cz) ** 0.5
            if cnorm > 0.0:
                S = BALL_RADIUS * cnorm * inv_s
                cl = 1.0 / (2.32 + 0.4 / S)
                mag_f = coeff * cl * speed2 / cnorm
                ax += mag_f * cx
                ay += mag_f * cy
                az += mag_f * cz

    return vx, vy, vz, ax, ay, az


def simulate_pitch(
    init_state: np.ndarray,
    omega_vec: np.ndarray,
    env: Environment | None = None,
    method: str = "rk4",
    dt: float = 1e-3,
    y_target: float = Y_PLATE,
    compute_pfx: bool = True,
) -> dict:
    """從初狀態積分到 y_target（預設 2026 Statcast 本壘板中央 y = 8.5/12 ft）。

    RK4 跨過目標平面時以 [0, dt] bracket 保護之 safeguarded Newton-Raphson 精確求根並驗收殘差
    （|y - y_target| < 1e-10 m），以維持 O(dt^4) 精度；若未收斂或未於步數內抵達目標平面則拋出 RuntimeError。
    Euler 則以線性插值終止。

    模型反事實位移 pfx_x / pfx_z 定義為自同一放球初狀態起算、完整馬格努斯軌跡與
    關閉馬格努斯力（C_L = 0、保留重力與阻力）對照軌跡於目標平面之進壘差值。

    回傳 dict：
        trajectory       : (N, 7) 陣列 [t, x, y, z, vx, vy, vz]
        plate_x, plate_z : 進壘點（m）
        flight_time      : 飛行時間（s）
        pfx_x, pfx_z     : 自放球點起算、扣除 C_L = 0 對照軌跡之反事實位移（m）
        root_residual_m  : 終止平面 y 軸求根殘差（m）
        root_iterations  : 終止平面求根迭代次數
        reached_target   : 是否成功抵達並收斂於 y_target
    """
    if env is None:
        env = Environment()
    method_l = method.lower()
    if method_l not in ("rk4", "euler"):
        raise ValueError(f"不支援的積分方法：{method}，請使用 'rk4' 或 'euler'")
    if dt <= 0.0:
        raise ValueError(f"時間步長 dt 必須大於 0，實際為 {dt}")
    use_rk4 = method_l == "rk4"

    init_arr = np.asarray(init_state, dtype=float)
    omega_arr = np.asarray(omega_vec, dtype=float)
    if init_arr.shape != (6,):
        raise ValueError(f"init_state 必須為長度 6 的一維陣列，實際形狀為 {init_arr.shape}")
    if omega_arr.shape != (3,):
        raise ValueError(f"omega_vec 必須為長度 3 的一維陣列，實際形狀為 {omega_arr.shape}")
    if init_arr[1] < y_target:
        raise ValueError(f"初始位置 y0={init_arr[1]:.4f} m 已小於目標平面 y_target={y_target:.4f} m")

    s = tuple(float(v) for v in init_arr)
    ox, oy, oz = float(omega_arr[0]), float(omega_arr[1]), float(omega_arr[2])
    omega_mag = (ox * ox + oy * oy + oz * oz) ** 0.5
    wx, wy, wz = float(env.wind[0]), float(env.wind[1]), float(env.wind[2])
    coeff = 0.5 * env.rho * BALL_AREA / BALL_MASS
    cd = float(env.cd)
    use_magnus = bool(env.use_magnus)
    g_acc = -G if env.use_gravity else 0.0

    t = 0.0
    max_steps = int(3.0 / dt) + 1
    records = [(t, *s)]
    reached_target = False
    root_residual_m = float("nan")
    root_iterations = 0

    for _ in range(max_steps):
        t_next = t + dt
        if use_rk4:
            s_next = _rk4_step_fast(s, dt, ox, oy, oz, omega_mag, wx, wy, wz, coeff, cd, use_magnus, g_acc)
        else:
            k1 = _fast_deriv(s, ox, oy, oz, omega_mag, wx, wy, wz, coeff, cd, use_magnus, g_acc)
            s_next = tuple(s[i] + dt * k1[i] for i in range(6))

        # 偵測是否跨過目標平面（本壘板中央）
        if s[1] >= y_target > s_next[1]:
            dy = s[1] - s_next[1]
            alpha = (s[1] - y_target) / dy if dy != 0.0 else 0.0
            if use_rk4:
                lo, hi = 0.0, dt
                f_lo = s[1] - y_target
                f_hi = s_next[1] - y_target
                if f_lo < 0.0 or f_hi > 0.0:
                    raise RuntimeError(
                        f"無效的求根區間：f(0)={f_lo:.3e} m, f(dt)={f_hi:.3e} m"
                    )
                if f_lo == 0.0:
                    s_end = s
                    t_end = t
                    root_residual_m = 0.0
                    root_iterations = 0
                else:
                    tau = min(max(alpha * dt, lo), hi)
                    s_try = s
                    f_val = f_lo
                    for it in range(1, 51):
                        root_iterations = it
                        s_try = _rk4_step_fast(
                            s, tau, ox, oy, oz, omega_mag, wx, wy, wz, coeff, cd, use_magnus, g_acc
                        )
                        f_val = s_try[1] - y_target
                        if f_val > 0.0:
                            lo = tau
                        else:
                            hi = tau
                        if abs(f_val) < 1e-12 or ((hi - lo) < 1e-14 and abs(f_val) < 1e-10):
                            break
                        vy = s_try[4]
                        if abs(vy) > 1e-12:
                            cand = tau - f_val / vy
                            tau = cand if (lo < cand < hi) else 0.5 * (lo + hi)
                        else:
                            tau = 0.5 * (lo + hi)
                    if abs(f_val) >= 1e-10:
                        raise RuntimeError(
                            f"RK4 本壘終止求根未收斂：residual={f_val:.3e} m, iterations={root_iterations}"
                        )
                    s_end = s_try
                    t_end = t + tau
                    root_residual_m = float(f_val)
            else:
                t_end = t + alpha * (t_next - t)
                s_end = tuple(s[i] + alpha * (s_next[i] - s[i]) for i in range(6))
                root_residual_m = float(s_end[1] - y_target)
                root_iterations = 1
            reached_target = True
            records.append((t_end, *s_end))
            break

        t, s = t_next, s_next
        records.append((t, *s))
    else:
        raise RuntimeError(
            f"trajectory did not reach target plane y={y_target:.4f} m within {max_steps * dt:.2f} s"
        )

    traj = np.asarray(records, dtype=float)

    pfx_x = np.nan
    pfx_z = np.nan
    if compute_pfx and env.use_magnus:
        env_no_spin = Environment(
            rho=env.rho, wind=env.wind, cd=env.cd,
            use_magnus=False, use_gravity=env.use_gravity,
        )
        no_spin_res = simulate_pitch(
            init_state, np.zeros(3), env=env_no_spin,
            method=method, dt=dt, y_target=y_target, compute_pfx=False,
        )
        pfx_x = float(s_end[0] - no_spin_res["plate_x"])
        pfx_z = float(s_end[2] - no_spin_res["plate_z"])

    return {
        "trajectory": traj,
        "plate_x": float(s_end[0]),
        "plate_z": float(s_end[2]),
        "flight_time": float(t_end),
        "pfx_x": pfx_x,
        "pfx_z": pfx_z,
        "root_residual_m": root_residual_m,
        "root_iterations": root_iterations,
        "reached_target": reached_target,
    }


# ---- 極限驗證（數值方法章節使用）----

def analytic_projectile(t: float | np.ndarray, pos0: np.ndarray, vel0: np.ndarray) -> np.ndarray:
    """驗證 A：無阻力無旋轉拋體解析解。"""
    t_arr = np.asarray(t, dtype=float)
    return pos0 + np.outer(t_arr, vel0) + 0.5 * np.outer(t_arr**2, G_VEC)


def analytic_drag_only(t: float | np.ndarray, v0: float, env: Environment | None = None):
    """驗證 B：純二次方阻力水平運動解析解。

    回傳 (x(t), v(t))，其中 k = rho * A * C_d / (2 * m)。
    """
    if env is None:
        env = Environment()
    k = 0.5 * env.rho * BALL_AREA * env.cd / BALL_MASS
    t_arr = np.asarray(t, dtype=float)
    v = v0 / (1.0 + k * v0 * t_arr)
    x = np.log(1.0 + k * v0 * t_arr) / k
    return x, v


def verify_analytic_limits(dt: float = 1e-3) -> dict:
    """執行解析解與守恆律極限驗證（驗證 A～D）與完整 3D 四縫線速球收斂測試。

    驗證 A：無阻力無旋轉拋體解析解
    驗證 B：純二次方阻力水平運動解析解與 Euler/RK4 收斂階數
    驗證 C：無阻力含重力＋馬格努斯力之力學能守恆（馬格努斯力垂直速度不做功）
    驗證 D：無重力無阻力純馬格努斯力之等速圓周運動解析半徑 r = 2m / (rho * A * C_L)
    """
    # 驗證 A：無阻力無旋轉拋體
    env_vac = Environment(cd=0.0, use_magnus=False, use_gravity=True)
    s0_vac = np.array([-0.5, 16.5, 1.8, 0.5, -42.0, -1.0], dtype=float)
    res_vac = simulate_pitch(s0_vac, np.zeros(3), env=env_vac, method="rk4", dt=dt, compute_pfx=False)
    t_exact = (Y_PLATE - s0_vac[1]) / s0_vac[4]
    pos_exact = analytic_projectile(t_exact, s0_vac[:3], s0_vac[3:])[0]
    err_x = float(abs(res_vac["plate_x"] - pos_exact[0]))
    err_z = float(abs(res_vac["plate_z"] - pos_exact[2]))
    err_norm = float(np.hypot(err_x, err_z))

    # 驗證 B：純二次方阻力水平運動 (t = 0.4 s)
    env_drag = Environment(rho=RHO_SUMMER, use_magnus=False, use_gravity=False)
    v0_drag = 42.0
    _, v_ref = analytic_drag_only(0.4, v0_drag, env_drag)

    def _drag_err(method_fn, dt_val: float) -> float:
        steps = int(round(0.4 / dt_val))
        st = np.array([0.0, 0.0, 0.0, 0.0, v0_drag, 0.0], dtype=float)
        for i in range(steps):
            st = method_fn(derivatives, i * dt_val, st, dt_val, np.zeros(3), env_drag)
        return float(abs(st[4] - v_ref))

    dts_euler_b = [1e-1, 1e-2, 1e-3, 1e-4]
    errs_euler_b = [_drag_err(step_euler, d) for d in dts_euler_b]
    slope_euler_b, _ = np.polyfit(np.log10(dts_euler_b), np.log10(errs_euler_b), 1)

    dts_rk4_b = [0.2, 0.1, 0.05, 0.02, 0.01]
    errs_rk4_b = [_drag_err(step_rk4, d) for d in dts_rk4_b]
    slope_rk4_b, _ = np.polyfit(np.log10(dts_rk4_b), np.log10(errs_rk4_b), 1)

    # 驗證 C：無阻力＋重力＋馬格努斯力 -> 力學能 E/m = 0.5*v^2 + g*z 守恆
    env_energy = Environment(rho=RHO_SUMMER, cd=0.0, use_magnus=True, use_gravity=True)
    s0_energy = np.array([-0.55, 16.5, 1.75, 1.0, -42.5, -1.2], dtype=float)
    omega_energy = spin_axis_to_vector(217.0, 240.0, efficiency=1.0)
    res_energy = simulate_pitch(s0_energy, omega_energy, env=env_energy, method="rk4", dt=dt, compute_pfx=False)
    tr_e = res_energy["trajectory"]
    v2_e = tr_e[:, 4] ** 2 + tr_e[:, 5] ** 2 + tr_e[:, 6] ** 2
    spec_e = 0.5 * v2_e + G * tr_e[:, 3]
    energy_rel_drift = float(np.max(np.abs(spec_e - spec_e[0])) / abs(spec_e[0]))

    # 驗證 D：無重力無阻力＋純垂直轉軸馬格努斯力 -> 等速圓周運動
    # v0 = (0, -40, 0), omega = (-240, 0, 0) => omega x v_hat = (0, 0, +240)，向心加速度朝 +z
    env_circ = Environment(rho=RHO_SUMMER, cd=0.0, use_magnus=True, use_gravity=False)
    v0_c = 40.0
    omega_c = 240.0
    S_c = BALL_RADIUS * omega_c / v0_c
    cl_c = lift_coefficient(S_c)
    r_exact_c = 2.0 * BALL_MASS / (env_circ.rho * BALL_AREA * cl_c)
    s0_c = np.array([0.0, 16.5, 0.0, 0.0, -v0_c, 0.0], dtype=float)
    omega_vec_c = np.array([-omega_c, 0.0, 0.0], dtype=float)
    res_circ = simulate_pitch(s0_c, omega_vec_c, env=env_circ, method="rk4", dt=dt, compute_pfx=False)
    tr_c = res_circ["trajectory"]
    # 圓心在 (x=0, y=16.5, z=+r_exact_c)
    radii_sim = np.hypot(tr_c[:, 2] - s0_c[1], tr_c[:, 3] - r_exact_c)
    circ_radius_err_m = float(np.max(np.abs(radii_sim - r_exact_c)))
    speeds_c = np.sqrt(tr_c[:, 4] ** 2 + tr_c[:, 5] ** 2 + tr_c[:, 6] ** 2)
    circ_speed_rel_err = float(np.max(np.abs(speeds_c - v0_c)) / v0_c)

    # 3D 完整四縫線速球收斂測試（以 RK4 dt=1e-5 為高精參考解）
    s0_3d = np.array([-0.55, 16.5, 1.75, 1.0, -42.5, -1.2], dtype=float)
    omega_3d = spin_axis_to_vector(217.0, 240.0, efficiency=1.0)
    env_3d = Environment(rho=RHO_SUMMER)
    ref_3d = simulate_pitch(s0_3d, omega_3d, env=env_3d, method="rk4", dt=1e-5, compute_pfx=False)
    ref_pos = np.array([ref_3d["plate_x"], ref_3d["plate_z"]])

    dts_3d = [0.05, 0.02, 0.01, 5e-3, 1e-3]
    errs_euler_3d, errs_rk4_3d = [], []
    for d in dts_3d:
        r_e = simulate_pitch(s0_3d, omega_3d, env=env_3d, method="euler", dt=d, compute_pfx=False)
        r_r = simulate_pitch(s0_3d, omega_3d, env=env_3d, method="rk4", dt=d, compute_pfx=False)
        errs_euler_3d.append(float(np.hypot(r_e["plate_x"] - ref_pos[0], r_e["plate_z"] - ref_pos[1])))
        errs_rk4_3d.append(float(np.hypot(r_r["plate_x"] - ref_pos[0], r_r["plate_z"] - ref_pos[1])))

    slope_euler_3d, _ = np.polyfit(np.log10(dts_3d), np.log10(errs_euler_3d), 1)
    slope_rk4_3d, _ = np.polyfit(np.log10(dts_3d[:-1]), np.log10(errs_rk4_3d[:-1]), 1)

    return {
        "proj_err_x_m": err_x,
        "proj_err_z_m": err_z,
        "proj_err_norm_m": err_norm,
        "proj_pass": err_norm < 1e-10,
        "drag_dts_euler": dts_euler_b,
        "drag_errs_euler": errs_euler_b,
        "drag_slope_euler": float(slope_euler_b),
        "drag_dts_rk4": dts_rk4_b,
        "drag_errs_rk4": errs_rk4_b,
        "drag_slope_rk4": float(slope_rk4_b),
        "energy_rel_drift": energy_rel_drift,
        "energy_pass": energy_rel_drift < 1e-10,
        "circ_r_exact_m": float(r_exact_c),
        "circ_radius_err_m": circ_radius_err_m,
        "circ_speed_rel_err": circ_speed_rel_err,
        "circ_pass": circ_radius_err_m < 1e-9 and circ_speed_rel_err < 1e-10,
        "ff3d_dts": dts_3d,
        "ff3d_errs_euler": errs_euler_3d,
        "ff3d_errs_rk4": errs_rk4_3d,
        "ff3d_slope_euler": float(slope_euler_3d),
        "ff3d_slope_rk4": float(slope_rk4_3d),
    }
