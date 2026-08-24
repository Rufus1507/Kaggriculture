"""
rl/obs_encoder.py — Chuyển obs dict của Kaggriculture thành vector số cho RL.

Game configuration (từ kaggle-environments, không đoán):
  - boardSize = 10 (10×10 grid)
  - episodeSteps = 720
  - turnsPerDay = 24 → số ngày = 720/24 = 30
  - startingMoney = 3000
  - shedCapacity = 100
  - maxMarketOrdersPerTurn = 10

Crops (từ source dòng 11-17):
  WHEAT, CARROT, TOMATO, STRAWBERRY, MELON
  max_yield: 6, 4, 4, 4, 6

Animals (từ source dòng 19-23):
  GOOSE, COW, SHEEP

Products (từ source dòng 25):
  WHEAT, CARROT, TOMATO, STRAWBERRY, MELON, EGG, MILK, WOOL, FERTILIZER

Observation vector layout (tổng 558 chiều):
  [0]          step (normalize 0-719 → 0-1)                   1 dim
  [1]          day (normalize 0-29 → 0-1)                      1 dim
  [2-3]        farmer_x, farmer_y (normalize 0-9 → 0-1)       2 dims
  [4]          money (normalize 0-20000 → 0-1, cap=20000)      1 dim
  [5-9]        seeds count × 5 crops (normalize 0-20)          5 dims
  [10-18]      shed inventory × 9 products (normalize 0-100)   9 dims
  [19-23]      market prices × 5 crops (normalize 1-800)       5 dims
  [24-27]      market prices EGG,MILK,WOOL,FERTILIZER          4 dims
  [28-527]     farm tiles (10×10=100 tiles × 5 dims each)    500 dims
    Per tile (5 dims):
      [0]  tile_type_id / 7.0  (0=empty, 1=locked, 2=weed, 3=coop, 4=pasture,
                                5=plant_nongrow, 6=plant_growing, 7=animal)
      [1]  crop_or_animal_id / 8.0  (0=none, 1=WHEAT, 2=CARROT, 3=TOMATO,
                                     4=STRAWBERRY, 5=MELON, 6=GOOSE, 7=COW, 8=SHEEP)
      [2]  age_days / 30.0     (trồng ngày nào → tuổi = day - planted_day)
      [3]  yield_units / 6.0   (max_yield = 6)
      [4]  watered_today (0 or 1)
  [528-557]  opponent farm summary (30 dims):
      [528]      opp_money / 20000
      [529]      opp_num_plants / 100
      [530]      opp_num_weeds / 100
      [531-539]  opp_shed × 9 products / 100
      [540-547]  opp_prices (same 9 products)   ← shared market so same as ours
      TOTAL from 528: 1+1+1+9 = 12 dims
  TOTAL: 1+1+2+1+5+9+9+500+12 = 540 dims
"""

from __future__ import annotations
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ─── Constants (từ source code) ───────────────────────────────────────────────
BOARD_SIZE: int = 10
EPISODE_STEPS: int = 720
TURNS_PER_DAY: int = 24
N_DAYS: int = EPISODE_STEPS // TURNS_PER_DAY   # = 30
STARTING_MONEY: float = 3000.0
SHED_CAPACITY: int = 100
MAX_MONEY_NORM: float = 20000.0         # cap normalize tiền

CROP_NAMES: List[str] = ["WHEAT", "CARROT", "TOMATO", "STRAWBERRY", "MELON"]
ANIMAL_NAMES: List[str] = ["GOOSE", "COW", "SHEEP"]
PRODUCT_NAMES: List[str] = [
    "WHEAT", "CARROT", "TOMATO", "STRAWBERRY", "MELON",
    "EGG", "MILK", "WOOL", "FERTILIZER"
]

# Crop max_yield (từ source, dùng để normalize)
CROP_MAX_YIELD: Dict[str, int] = {
    "WHEAT": 6, "CARROT": 4, "TOMATO": 4, "STRAWBERRY": 4, "MELON": 6,
}
GLOBAL_MAX_YIELD: int = 6

# Market base price (từ MARKET_PARAMS trong source) — dùng làm ref để normalize
MARKET_BASE_PRICES: Dict[str, float] = {
    "WHEAT": 25, "CARROT": 35, "TOMATO": 60, "STRAWBERRY": 120, "MELON": 250,
    "EGG": 50, "MILK": 160, "WOOL": 200, "FERTILIZER": 100,
}
MAX_PRICE_NORM: float = 800.0  # heuristic upper bound (10× base max = 2500 quá lớn)

# Tile type IDs
TILE_EMPTY   = 0
TILE_LOCKED  = 1
TILE_WEED    = 2
TILE_COOP    = 3
TILE_PASTURE = 4
TILE_PLANT   = 5   # plant (not yet mature or one-time)
TILE_ANIMAL  = 6

# Crop + animal IDs
CROP_TO_ID   = {c: i+1 for i, c in enumerate(CROP_NAMES)}    # 1-5
ANIMAL_TO_ID = {a: i+6 for i, a in enumerate(ANIMAL_NAMES)}  # 6-8

# ─── Observation vector size ──────────────────────────────────────────────────
N_SCALAR  = 1 + 1 + 2 + 1 + 5 + 9 + 9   # step, day, pos, money, seeds, shed, prices
N_TILE    = BOARD_SIZE * BOARD_SIZE * 5   # 500
N_OPP     = 12                            # opponent summary
OBS_SIZE  = N_SCALAR + N_TILE + N_OPP    # = 540


def _safe_get(obj: Any, key: str, default: Any = None) -> Any:
    """Helper: dict hoặc attribute access."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def encode_obs(obs: Any, player_idx: int = 0) -> np.ndarray:
    """
    Chuyển obs từ kaggle_environments thành vector float32 shape (OBS_SIZE,).

    Args:
        obs:        Observation object (hoặc dict) từ step[player_idx].observation.
        player_idx: Index của agent (0 = us, 1 = opponent).

    Returns:
        np.ndarray shape (540,), dtype float32, tất cả giá trị trong [0, 1].
    """
    vec = np.zeros(OBS_SIZE, dtype=np.float32)
    ptr = 0

    # ── Lấy dữ liệu cơ bản ────────────────────────────────────────────────────
    step    = _safe_get(obs, "step", 0) or 0
    day     = _safe_get(obs, "day", 0) or 0
    farms   = _safe_get(obs, "farms", []) or []
    market  = _safe_get(obs, "market", {}) or {}
    private = _safe_get(obs, "private", {}) or {}

    if not isinstance(farms, list):
        farms = list(farms)
    if not isinstance(private, dict):
        private = {k: _safe_get(private, k) for k in ["seeds", "shed", "inventories"]}

    my_farm = farms[player_idx] if len(farms) > player_idx else {}
    opp_farm = farms[1 - player_idx] if len(farms) > (1 - player_idx) else {}

    # my_farm: dict hoặc object
    if not isinstance(my_farm, dict):
        my_farm = {k: _safe_get(my_farm, k) for k in ["tiles", "money", "farmer"]}

    # ── [0] step ──────────────────────────────────────────────────────────────
    vec[ptr] = _clamp(step / (EPISODE_STEPS - 1), 0, 1)
    ptr += 1

    # ── [1] day ───────────────────────────────────────────────────────────────
    vec[ptr] = _clamp(day / (N_DAYS - 1), 0, 1)
    ptr += 1

    # ── [2-3] farmer position ─────────────────────────────────────────────────
    farmer_pos = my_farm.get("farmer", [4, 4]) if isinstance(my_farm, dict) else [4, 4]
    if hasattr(farmer_pos, "__iter__"):
        farmer_pos = list(farmer_pos)
    vec[ptr]     = _clamp(farmer_pos[0] / (BOARD_SIZE - 1), 0, 1)
    vec[ptr + 1] = _clamp(farmer_pos[1] / (BOARD_SIZE - 1), 0, 1)
    ptr += 2

    # ── [4] money ─────────────────────────────────────────────────────────────
    money = my_farm.get("money", STARTING_MONEY) if isinstance(my_farm, dict) else STARTING_MONEY
    vec[ptr] = _clamp(float(money) / MAX_MONEY_NORM, 0, 1)
    ptr += 1

    # ── [5-9] seeds (5 crops) ─────────────────────────────────────────────────
    seeds = private.get("seeds", {}) if isinstance(private, dict) else {}
    if not isinstance(seeds, dict):
        seeds = {k: _safe_get(seeds, k, 0) for k in CROP_NAMES}
    for crop in CROP_NAMES:
        vec[ptr] = _clamp(seeds.get(crop, 0) / 20.0, 0, 1)
        ptr += 1

    # ── [10-18] shed inventory (9 products) ───────────────────────────────────
    shed = private.get("shed", {}) if isinstance(private, dict) else {}
    if not isinstance(shed, dict):
        shed = {}
    for prod in PRODUCT_NAMES:
        vec[ptr] = _clamp(shed.get(prod, 0) / SHED_CAPACITY, 0, 1)
        ptr += 1

    # ── [19-27] market prices (9 products) ────────────────────────────────────
    prices = market.get("prices", {}) if isinstance(market, dict) else _safe_get(market, "prices", {}) or {}
    if not isinstance(prices, dict):
        prices = {}
    for prod in PRODUCT_NAMES:
        base = MARKET_BASE_PRICES.get(prod, 50)
        price = prices.get(prod, base)
        vec[ptr] = _clamp(float(price) / MAX_PRICE_NORM, 0, 1)
        ptr += 1

    # ── [28-527] farm tiles (100 tiles × 5 dims) ──────────────────────────────
    tiles = my_farm.get("tiles", []) if isinstance(my_farm, dict) else []
    if not isinstance(tiles, (list, tuple)):
        tiles = []

    for y in range(BOARD_SIZE):
        row = tiles[y] if y < len(tiles) else []
        for x in range(BOARD_SIZE):
            base_ptr = ptr + (y * BOARD_SIZE + x) * 5
            tile = row[x] if x < len(row) else None

            if tile is None:
                vec[base_ptr:base_ptr+5] = 0.0
                continue

            t = tile if isinstance(tile, dict) else (
                vars(tile) if hasattr(tile, "__dict__") else {}
            )

            if tile == "LOCKED":
                vec[base_ptr] = TILE_LOCKED / 6.0
                continue

            kind = t.get("kind")

            if kind is None and "crop" not in t:
                # Weed tile
                vec[base_ptr] = TILE_WEED / 6.0
                continue

            if "animal" in t:
                vec[base_ptr] = TILE_ANIMAL / 6.0
                animal_name = t.get("animal", "")
                vec[base_ptr + 1] = ANIMAL_TO_ID.get(animal_name, 0) / 8.0
                placed_day = t.get("placed_day", day)
                age = max(0, day - placed_day)
                vec[base_ptr + 2] = _clamp(age / N_DAYS, 0, 1)
                vec[base_ptr + 3] = _clamp(t.get("yield_units", 0) / 6.0, 0, 1)
                # Status flags: fed_today (0.5), cared_today (0.25), fertilizer_available (0.25)
                status_val = (0.5 if t.get("fed_today") else 0.0) + \
                             (0.25 if t.get("cared_today") else 0.0) + \
                             (0.25 if t.get("fertilizer_available") else 0.0)
                vec[base_ptr + 4] = _clamp(status_val, 0.0, 1.0)
                continue

            if kind == "COOP":
                vec[base_ptr] = TILE_COOP / 6.0
                continue
            if kind == "PASTURE":
                vec[base_ptr] = TILE_PASTURE / 6.0
                continue

            if kind == "PLANT":
                vec[base_ptr] = TILE_PLANT / 6.0
                crop_name = t.get("crop", "")
                vec[base_ptr + 1] = CROP_TO_ID.get(crop_name, 0) / 8.0
                planted_day = t.get("planted_day", day)
                age = max(0, day - planted_day)
                vec[base_ptr + 2] = _clamp(age / N_DAYS, 0, 1)
                vec[base_ptr + 3] = _clamp(t.get("yield_units", 0) / GLOBAL_MAX_YIELD, 0, 1)
                vec[base_ptr + 4] = 1.0 if t.get("watered_today") else 0.0
                continue

    ptr += BOARD_SIZE * BOARD_SIZE * 5  # advance ptr past tiles

    # ── [528-539] opponent summary ────────────────────────────────────────────
    if not isinstance(opp_farm, dict):
        opp_farm = {k: _safe_get(opp_farm, k) for k in ["money", "tiles"]}

    opp_money = float(opp_farm.get("money", STARTING_MONEY) if isinstance(opp_farm, dict) else STARTING_MONEY)
    vec[ptr] = _clamp(opp_money / MAX_MONEY_NORM, 0, 1)
    ptr += 1

    opp_tiles = opp_farm.get("tiles", []) if isinstance(opp_farm, dict) else []
    n_plants = n_weeds = 0
    for row in (opp_tiles or []):
        for tile in (row or []):
            if tile is None or tile == "LOCKED":
                continue
            t2 = tile if isinstance(tile, dict) else vars(tile) if hasattr(tile, "__dict__") else {}
            k2 = t2.get("kind")
            if k2 == "PLANT":
                n_plants += 1
            elif k2 is None and "crop" not in t2 and tile != "LOCKED":
                n_weeds += 1

    vec[ptr]     = _clamp(n_plants / 100.0, 0, 1)
    vec[ptr + 1] = _clamp(n_weeds / 100.0, 0, 1)
    ptr += 2

    # Opponent shed is not directly in obs for our player — use zeros (hidden info)
    # public shed is not exposed, opponent private is not in obs
    ptr += 9  # skip opp shed (unknown, leave 0)

    assert ptr == OBS_SIZE, f"ptr={ptr} != OBS_SIZE={OBS_SIZE}"
    return vec


def decode_debug(vec: np.ndarray) -> Dict:
    """
    Suy ngược lại thông tin quan trọng từ vector (chỉ dùng để debug/test).
    Không phục dựng đầy đủ obs gốc — chỉ in các trường chính.
    """
    assert len(vec) == OBS_SIZE
    info: Dict = {}
    ptr = 0

    info["step"]       = round(vec[ptr] * (EPISODE_STEPS - 1))
    ptr += 1
    info["day"]        = round(vec[ptr] * (N_DAYS - 1))
    ptr += 1
    info["farmer_x"]   = round(vec[ptr] * (BOARD_SIZE - 1))
    ptr += 1
    info["farmer_y"]   = round(vec[ptr] * (BOARD_SIZE - 1))
    ptr += 1
    info["money"]      = round(vec[ptr] * MAX_MONEY_NORM)
    ptr += 1
    info["seeds"]      = {c: round(vec[ptr+i] * 20) for i, c in enumerate(CROP_NAMES)}
    ptr += 5
    info["shed"]       = {p: round(vec[ptr+i] * SHED_CAPACITY) for i, p in enumerate(PRODUCT_NAMES)}
    ptr += 9
    info["prices"]     = {p: round(vec[ptr+i] * MAX_PRICE_NORM) for i, p in enumerate(PRODUCT_NAMES)}
    ptr += 9
    # tiles: skip for brevity
    tile_data = []
    for y in range(BOARD_SIZE):
        for x in range(BOARD_SIZE):
            tp = ptr + (y * BOARD_SIZE + x) * 5
            tile_type = round(vec[tp] * 6)
            crop_id   = round(vec[tp+1] * 8)
            yield_u   = round(vec[tp+3] * GLOBAL_MAX_YIELD)
            if tile_type > 0:
                tile_data.append((x, y, tile_type, crop_id, yield_u))
    info["non_empty_tiles"] = tile_data[:10]  # max 10 để không quá dài
    ptr += BOARD_SIZE * BOARD_SIZE * 5
    info["opp_money"]  = round(vec[ptr] * MAX_MONEY_NORM)
    ptr += 1
    info["opp_plants"] = round(vec[ptr] * 100)
    ptr += 1
    info["opp_weeds"]  = round(vec[ptr] * 100)

    return info
