"""Statcast 數據抓取、清洗與單位轉換。

程式中唯一允許出現英制單位的檔案；輸出一律為 SI 制。
"""

from pathlib import Path

import numpy as np
import pandas as pd

# ---- 單位轉換 ----
FT_TO_M = 0.3048
MPH_TO_MS = 0.44704
RPM_TO_RAD_S = 2.0 * np.pi / 60.0

# ---- 路徑 ----
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

SEASON_START = "2026-03-01"
SEASON_END = "2026-11-30"

# 研究對象（Baseball Savant MLBAM player_id）
PITCHERS = {
    "yamamoto": {"name": ("yamamoto", "yoshinobu"), "id": 808967},
    "ohtani": {"name": ("ohtani", "shohei"), "id": 660271},
    "teng": {"name": ("teng", "kai-wei"), "id": 678906},
    "misiorowski": {"name": ("misiorowski", "jacob"), "id": 694819},
}

# 清洗所需欄位：任一缺失即剔除
REQUIRED_COLUMNS = [
    "pitch_type", "p_throws", "game_pk", "game_date", "home_team",
    "release_pos_x", "release_pos_y", "release_pos_z",
    "vx0", "vy0", "vz0", "ax", "ay", "az",
    "release_speed", "release_spin_rate", "spin_axis",
    "plate_x", "plate_z", "pfx_x", "pfx_z",
]

OUTPUT_COLUMNS = [
    "pitcher", "p_throws", "game_pk", "game_date", "home_team", "pitch_type",
    "x0", "y0", "z0", "vx0", "vy0", "vz0",
    "ax_m_s2", "ay_m_s2", "az_m_s2",
    "spin_rad_s", "spin_axis_deg", "release_ext_m",
    "plate_x_m", "plate_z_m", "pfx_x_m", "pfx_z_m",
]

MIN_SPEED_MPH = 60.0
MIN_PITCHES_PER_TYPE = 30
MOUND_TO_PLATE_FT = 60.5
V0_REF_Y_FT = 50.0


def _lookup_mlbam_id(last_name: str, first_name: str) -> int:
    """以 pybaseball 查詢球員的 MLBAM ID。"""
    from pybaseball import playerid_lookup

    res = playerid_lookup(last_name, first_name)
    if res.empty:
        raise ValueError(f"找不到球員：{first_name} {last_name}")
    # 若有多筆同名，優先取最近有出賽紀錄且 key_mlbam 非空者
    res = res.dropna(subset=["key_mlbam"]).sort_values("mlb_played_last", ascending=False)
    if res.empty:
        raise ValueError(f"找不到有效 MLBAM ID：{first_name} {last_name}")
    return int(res.iloc[0]["key_mlbam"])


def fetch_raw(pitcher_key: str, overwrite: bool = False) -> pd.DataFrame:
    """以 pybaseball 抓取 2026 例行賽逐球數據，存到 data/raw/<pitcher>_2026.csv。"""
    if pitcher_key not in PITCHERS:
        raise KeyError(f"未知的投手鍵值：{pitcher_key}")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RAW_DIR / f"{pitcher_key}_2026.csv"
    if out_path.exists() and not overwrite:
        return pd.read_csv(out_path)

    from pybaseball import statcast_pitcher

    info = PITCHERS[pitcher_key]
    player_id = info["id"]
    if player_id is None:
        last_name, first_name = info["name"]
        player_id = _lookup_mlbam_id(last_name, first_name)
        info["id"] = player_id

    df = statcast_pitcher(SEASON_START, SEASON_END, player_id=player_id)
    if df is None or df.empty:
        raise RuntimeError(f"{pitcher_key} (id={player_id}) 在 {SEASON_START}~{SEASON_END} 無 Statcast 資料")

    df.to_csv(out_path, index=False)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """只保留例行賽，剔除缺失值、球速 < 60 mph、樣本數 < 30 的球種。"""
    out = df.copy()
    if "game_type" in out.columns:
        out = out[out["game_type"] == "R"]

    out = out.dropna(subset=REQUIRED_COLUMNS)
    out = out[out["release_speed"] >= MIN_SPEED_MPH]

    counts = out["pitch_type"].value_counts()
    valid_types = counts[counts >= MIN_PITCHES_PER_TYPE].index
    out = out[out["pitch_type"].isin(valid_types)].copy()
    return out.reset_index(drop=True)


def back_extrapolate_release(df: pd.DataFrame) -> pd.DataFrame:
    """把 y = 50 ft 處的 vx0/vy0/vz0 以等加速度回推到真實放球點。

    解 release_pos_y - 50 = vy0 * dt0 + 0.5 * ay * dt0^2，取最接近 0 的負根。
    """
    out = df.copy()
    dy = out["release_pos_y"].to_numpy(dtype=float) - V0_REF_Y_FT
    vx0 = out["vx0"].to_numpy(dtype=float)
    vy0 = out["vy0"].to_numpy(dtype=float)
    vz0 = out["vz0"].to_numpy(dtype=float)
    ax = out["ax"].to_numpy(dtype=float)
    ay = out["ay"].to_numpy(dtype=float)
    az = out["az"].to_numpy(dtype=float)

    dt0 = np.empty(len(out), dtype=float)
    for i in range(len(out)):
        if abs(dy[i]) < 1e-12:
            dt0[i] = 0.0
        elif abs(ay[i]) < 1e-9:
            dt0[i] = dy[i] / vy0[i]
        else:
            # 0.5 * ay * t^2 + vy0 * t - dy = 0
            disc = vy0[i] ** 2 + 2.0 * ay[i] * dy[i]
            if disc < 0:
                raise ValueError(f"第 {i} 筆判別式為負，無法回推放球點初速")
            sqrt_d = np.sqrt(disc)
            roots = [(-vy0[i] + sqrt_d) / ay[i], (-vy0[i] - sqrt_d) / ay[i]]
            neg_roots = [r for r in roots if r < 0]
            if not neg_roots:
                raise ValueError(f"第 {i} 筆找不到負根 dt0 < 0：roots={roots}")
            dt0[i] = max(neg_roots)  # 最接近 0 的負根

    out["vx_rel"] = vx0 + ax * dt0
    out["vy_rel"] = vy0 + ay * dt0
    out["vz_rel"] = vz0 + az * dt0
    return out


def to_si(df: pd.DataFrame, pitcher_key: str) -> pd.DataFrame:
    """英制轉 SI，輸出符合 pitches_si.csv 欄位契約的 DataFrame。"""
    fallback_ext = MOUND_TO_PLATE_FT - df["release_pos_y"].to_numpy(dtype=float)
    if "release_extension" in df.columns:
        ext_ft = df["release_extension"].to_numpy(dtype=float)
        ext_ft = np.where(np.isnan(ext_ft), fallback_ext, ext_ft)
    else:
        ext_ft = fallback_ext

    si = pd.DataFrame({
        "pitcher": pitcher_key,
        "p_throws": df["p_throws"].astype(str).to_numpy(),
        "game_pk": df["game_pk"].astype(int).to_numpy(),
        "game_date": df["game_date"].astype(str).to_numpy(),
        "home_team": df["home_team"].astype(str).to_numpy(),
        "pitch_type": df["pitch_type"].astype(str).to_numpy(),
        "x0": df["release_pos_x"].to_numpy(dtype=float) * FT_TO_M,
        "y0": df["release_pos_y"].to_numpy(dtype=float) * FT_TO_M,
        "z0": df["release_pos_z"].to_numpy(dtype=float) * FT_TO_M,
        "vx0": df["vx_rel"].to_numpy(dtype=float) * FT_TO_M,
        "vy0": df["vy_rel"].to_numpy(dtype=float) * FT_TO_M,
        "vz0": df["vz_rel"].to_numpy(dtype=float) * FT_TO_M,
        "ax_m_s2": df["ax"].to_numpy(dtype=float) * FT_TO_M,
        "ay_m_s2": df["ay"].to_numpy(dtype=float) * FT_TO_M,
        "az_m_s2": df["az"].to_numpy(dtype=float) * FT_TO_M,
        "spin_rad_s": df["release_spin_rate"].to_numpy(dtype=float) * RPM_TO_RAD_S,
        "spin_axis_deg": df["spin_axis"].to_numpy(dtype=float),
        "release_ext_m": ext_ft * FT_TO_M,
        "plate_x_m": df["plate_x"].to_numpy(dtype=float) * FT_TO_M,
        "plate_z_m": df["plate_z"].to_numpy(dtype=float) * FT_TO_M,
        "pfx_x_m": df["pfx_x"].to_numpy(dtype=float) * FT_TO_M,
        "pfx_z_m": df["pfx_z"].to_numpy(dtype=float) * FT_TO_M,
    })
    return si[OUTPUT_COLUMNS]


def build_processed(overwrite_raw: bool = False) -> pd.DataFrame:
    """讀取/抓取 4 位投手資料 → 清洗 → 回推 → 轉 SI → 存成 data/processed/pitches_si.csv。"""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    frames = []
    for key in PITCHERS:
        raw_df = fetch_raw(key, overwrite=overwrite_raw)
        cleaned = clean(raw_df)
        extrap = back_extrapolate_release(cleaned)
        frames.append(to_si(extrap, pitcher_key=key))

    all_si = pd.concat(frames, ignore_index=True)
    out_path = PROCESSED_DIR / "pitches_si.csv"
    all_si.to_csv(out_path, index=False, lineterminator="\n")
    return all_si


def fetch_active_spin(year: int = 2026, overwrite: bool = False) -> pd.DataFrame:
    """抓取 Baseball Savant 官方 Spin Direction / Active Spin 排行榜（四位目標投手）。

    結果快取至 data/raw/savant_active_spin_<year>.csv，確保離線可重現。
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RAW_DIR / f"savant_active_spin_{year}.csv"
    if out_path.exists() and not overwrite:
        return pd.read_csv(out_path)

    import io
    import requests

    id_to_key = {info["id"]: key for key, info in PITCHERS.items()}
    pitch_types = ["FF", "CU", "FS", "FC", "ST", "SL", "SI", "CH"]
    frames = []
    for pt in pitch_types:
        url = (
            "https://baseballsavant.mlb.com/leaderboard/spin-direction-pitches"
            f"?year={year}&min=10&sort=1&sortDir=asc&pitch_type={pt}"
            "&throws=&playerName=&team=&csv=true"
        )
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        df_pt = pd.read_csv(io.StringIO(resp.text))
        if df_pt.empty or "player_id" not in df_pt.columns:
            continue
        sub = df_pt[df_pt["player_id"].isin(id_to_key)].copy()
        if not sub.empty:
            sub["pitcher"] = sub["player_id"].map(id_to_key)
            sub["pitch_type"] = sub["api_pitch_type"].astype(str)
            frames.append(sub)

    if not frames:
        raise RuntimeError(f"無法自 Baseball Savant 取得 {year} 年四位投手之 Active Spin 資料")

    out_df = pd.concat(frames, ignore_index=True)
    out_df.to_csv(out_path, index=False, lineterminator="\n")
    return out_df
