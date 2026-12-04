"""實驗 1：旋轉效率 η 反推與 Sweeper 對決；實驗 2：環境干擾（空氣密度、風速）。"""


def baseline_errors(df):
    """基準驗證：全部逐球模擬，回傳各投手各球種的 MAE / RMSE（cm）。"""
    raise NotImplementedError


def fit_spin_efficiency(df_pitch_type):
    """以 scipy.optimize.minimize_scalar 在 η ∈ [0, 1] 反推最佳有效轉速比。

    結果須與 Baseball Savant 官方 Active Spin 對照；η 數值相依於所採 C_L(S) 公式。
    """
    raise NotImplementedError


def sweeper_comparison(df):
    """大谷翔平 vs. 鄧愷威 Sweeper：拆解轉速、旋轉軸、η 對橫移的貢獻。"""
    raise NotImplementedError


def environment_scan(rep_pitches):
    """以代表球比較 ρ = 1.225 / 1.17 / 1.01，以及順、逆、側風 5、10 m/s 下的進壘點偏移。"""
    raise NotImplementedError
