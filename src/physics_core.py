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
BALL_MASS = 0.145          # kg
BALL_RADIUS = 0.0369       # m
BALL_AREA = np.pi * BALL_RADIUS**2  # m^2，約 4.28e-3
G = 9.81                   # m/s^2
RHO_STANDARD = 1.225       # kg/m^3，海平面 15°C
RHO_SUMMER = 1.17          # kg/m^3，海平面夏季近似值
RHO_COORS = 1.01           # kg/m^3，Coors Field 近似值
CD_DEFAULT = 0.346         # 阻力係數（常數一階近似）

# ---- 關鍵位置（m）----
FT = 0.3048
Y_PLATE = 17.0 / 12.0 * FT  # 本壘板前緣，約 0.4318 m
Y_PFX_START = 40.0 * FT     # pfx 起算點，12.192 m
Y_DECISION = 23.8 * FT      # 打者決策點，約 7.25 m


@dataclass
class Environment:
    """環境參數。"""
    rho: float = RHO_SUMMER
    wind: np.ndarray = field(default_factory=lambda: np.zeros(3))  # m/s
    cd: float = CD_DEFAULT


def lift_coefficient(S):
    """馬格努斯升力係數 C_L(S) = 1 / (2.32 + 0.4 / S)（Nathan 2008）。"""
    raise NotImplementedError


def spin_axis_to_vector(spin_axis_deg, efficiency=1.0):
    """把 Statcast spin_axis（捕手視角，180° = 純上旋）轉成 3D 有效旋轉單位向量。

    注意：正負號須用實際左/右投樣本與 pfx_x、pfx_z 對照驗證。
    """
    raise NotImplementedError


def derivatives(t, state, omega_vec, env):
    """回傳 d(state)/dt。

    state = [x, y, z, vx, vy, vz]（6 個一階聯立 ODE）
    omega_vec：有效旋轉角速度向量（rad/s）
    """
    raise NotImplementedError


def step_euler(f, t, state, dt, *args):
    """Explicit Euler 單步。"""
    raise NotImplementedError


def step_rk4(f, t, state, dt, *args):
    """四階 Runge-Kutta 單步。"""
    raise NotImplementedError


def simulate_pitch(init_state, omega_vec, env=None, method="rk4", dt=1e-3):
    """從放球點積分到本壘板前緣（線性插值精確終止）。

    回傳 dict：
        trajectory  : (N, 7) 陣列 [t, x, y, z, vx, vy, vz]
        plate_x, plate_z : 進壘點（m）
        flight_time : 飛行時間（s）
        pfx_x, pfx_z : 自 y = 40 ft 起算、扣除 C_L = 0 對照軌跡之理論位移（m）
    """
    raise NotImplementedError


# ---- 極限驗證（數值方法章節使用）----

def analytic_projectile(t, x0, v0):
    """驗證 A：無阻力無旋轉拋體解析解。"""
    raise NotImplementedError


def analytic_drag_only(t, v0, env=None):
    """驗證 B：純二次方阻力水平運動解析解。

    v(t) = v0 / (1 + k v0 t)，x(t) = ln(1 + k v0 t) / k，k = rho A C_d / (2 m)
    """
    raise NotImplementedError
