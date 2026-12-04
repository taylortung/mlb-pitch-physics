"""Statcast 數據抓取、清洗與單位轉換。

程式中唯一允許出現英制單位的檔案；輸出一律為 SI 制。
"""

from pathlib import Path

import numpy as np

# ---- 單位轉換 ----
FT_TO_M = 0.3048
MPH_TO_MS = 0.44704
RPM_TO_RAD_S = 2 * np.pi / 60

# ---- 路徑 ----
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

SEASON_START = "2026-03-01"
SEASON_END = "2026-11-30"

# 研究對象（MLBAM player_id 於抓取時以 playerid_lookup 查詢後填入）
PITCHERS = {
    "yamamoto": {"name": ("yamamoto", "yoshinobu"), "id": None},
    "ohtani": {"name": ("ohtani", "shohei"), "id": None},
    "teng": {"name": ("teng", "kai-wei"), "id": None},
    "misiorowski": {"name": ("misiorowski", "jacob"), "id": None},
}

# 清洗所需欄位：任一缺失即剔除
REQUIRED_COLUMNS = [
    "release_pos_x", "release_pos_y", "release_pos_z",
    "vx0", "vy0", "vz0", "ax", "ay", "az",
    "release_spin_rate", "spin_axis",
    "plate_x", "plate_z", "pfx_x", "pfx_z",
]

MIN_SPEED_MPH = 60
MIN_PITCHES_PER_TYPE = 30


def fetch_raw(pitcher_key):
    """以 pybaseball 抓取 2026 例行賽逐球數據，存到 data/raw/<pitcher>_2026.csv。"""
    raise NotImplementedError


def clean(df):
    """剔除缺失值、球速 < 60 mph、樣本數 < 30 的球種，只保留例行賽。"""
    raise NotImplementedError


def back_extrapolate_release(df):
    """把 y = 50 ft 處的 vx0/vy0/vz0 以等加速度回推到真實放球點。

    解 release_pos_y - 50 = vy0 * dt0 + 0.5 * ay * dt0^2，取最接近 0 的負根。
    """
    raise NotImplementedError


def to_si(df):
    """英制轉 SI，輸出符合 pitches_si.csv 欄位契約的 DataFrame。

    欄位：pitcher, p_throws, game_pk, game_date, home_team, pitch_type,
          x0, y0, z0, vx0, vy0, vz0, ax_m_s2, ay_m_s2, az_m_s2,
          spin_rad_s, spin_axis_deg, release_ext_m,
          plate_x_m, plate_z_m, pfx_x_m, pfx_z_m
    """
    raise NotImplementedError


def build_processed():
    """讀取 data/raw 全部 CSV → 清洗 → 回推 → 轉 SI → 存成 data/processed/pitches_si.csv。"""
    raise NotImplementedError
