"""物理引擎：3D 棒球飛行運動方程與數值積分器。

座標系（與 Statcast 一致，捕手視角）：
    原點在本壘板尖端地面；+x 指向一壘側，+y 指向投手丘，+z 垂直向上。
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
Y_PLATE = 17.0 / 12.0 * FT         # 本壘板前緣，約 0.4318 m
Y_PFX_START = 40.0 * FT            # pfx 起算點，12.192 m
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
    """馬格努斯升力係數 C_L(S) = 1 / (2.32 + 0.4 / S)（Nathan 2008）。"""
    if S <= 0.0:
        return 0.0
    return 1.0 / (2.32 + 0.4 / S)


def spin_axis_to_vector(spin_axis_deg: float, spin_rad_s: float = 1.0, efficiency: float = 1.0) -> np.ndarray:
    """把 Statcast spin_axis（捕手視角，180° = 純上旋）轉成 3D 有效旋轉向量（rad/s）。

    捕手視角（球往 -y 飛）：
        omega_x = cos(phi), omega_z = sin(phi)
        180° -> (-1, 0, 0)，與 (0, -1, 0) 外積得 (0, 0, +1)（純上旋）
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
                S = BALL_RADIUS * omega_mag / speed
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


def _interpolate_at_y(t_prev: float, s_prev: np.ndarray, t_next: float, s_next: np.ndarray, y_target: float):
    """線性插值求出 y = y_target 瞬間的 (t, state)。"""
    dy = s_prev[1] - s_next[1]
    alpha = (s_prev[1] - y_target) / dy if dy != 0.0 else 0.0
    t_interp = t_prev + alpha * (t_next - t_prev)
    s_interp = s_prev + alpha * (s_next - s_prev)
    s_interp[1] = y_target
    return t_interp, s_interp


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
                S = BALL_RADIUS * omega_mag * inv_s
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
    """從初狀態積分到 y_target（預設本壘板前緣，線性插值精確終止）。

    回傳 dict：
        trajectory  : (N, 7) 陣列 [t, x, y, z, vx, vy, vz]
        plate_x, plate_z : 進壘點（m）
        flight_time : 飛行時間（s）
        pfx_x, pfx_z : 自放球點起算、扣除 C_L = 0 對照軌跡之理論位移（m）
    """
    if env is None:
        env = Environment()
    use_rk4 = method.lower() == "rk4"

    s = tuple(float(v) for v in init_state)
    ox, oy, oz = float(omega_vec[0]), float(omega_vec[1]), float(omega_vec[2])
    omega_mag = (ox * ox + oy * oy + oz * oz) ** 0.5
    wx, wy, wz = float(env.wind[0]), float(env.wind[1]), float(env.wind[2])
    coeff = 0.5 * env.rho * BALL_AREA / BALL_MASS
    cd = float(env.cd)
    use_magnus = bool(env.use_magnus)
    g_acc = -G if env.use_gravity else 0.0

    t = 0.0
    max_steps = int(3.0 / dt) + 1
    records = [(t, *s)]
    half_dt = 0.5 * dt
    sixth_dt = dt / 6.0

    for _ in range(max_steps):
        t_next = t + dt
        if use_rk4:
            k1 = _fast_deriv(s, ox, oy, oz, omega_mag, wx, wy, wz, coeff, cd, use_magnus, g_acc)
            s2 = tuple(s[i] + half_dt * k1[i] for i in range(6))
            k2 = _fast_deriv(s2, ox, oy, oz, omega_mag, wx, wy, wz, coeff, cd, use_magnus, g_acc)
            s3 = tuple(s[i] + half_dt * k2[i] for i in range(6))
            k3 = _fast_deriv(s3, ox, oy, oz, omega_mag, wx, wy, wz, coeff, cd, use_magnus, g_acc)
            s4 = tuple(s[i] + dt * k3[i] for i in range(6))
            k4 = _fast_deriv(s4, ox, oy, oz, omega_mag, wx, wy, wz, coeff, cd, use_magnus, g_acc)
            s_next = tuple(s[i] + sixth_dt * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) for i in range(6))
        else:
            k1 = _fast_deriv(s, ox, oy, oz, omega_mag, wx, wy, wz, coeff, cd, use_magnus, g_acc)
            s_next = tuple(s[i] + dt * k1[i] for i in range(6))

        # 偵測是否跨過目標平面（本壘板前緣）
        if s[1] >= y_target > s_next[1]:
            dy = s[1] - s_next[1]
            alpha = (s[1] - y_target) / dy if dy != 0.0 else 0.0
            t_end = t + alpha * (t_next - t)
            s_end = tuple(s[i] + alpha * (s_next[i] - s[i]) for i in range(6))
            s_end = (s_end[0], y_target, s_end[2], s_end[3], s_end[4], s_end[5])
            records.append((t_end, *s_end))
            break

        t, s = t_next, s_next
        records.append((t, *s))
    else:
        t_end, s_end = t, s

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
