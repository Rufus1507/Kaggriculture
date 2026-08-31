"""
rl/obs_encoder.py — Chuyển obs dict của Kaggriculture thành vector số cho RL.

Refactored to leverage declarative schema from rl/obs_schema.py while preserving
100% exact numerical equivalence and zero divergence with previous verified models.

Total Vector Size: 558 dimensions (8 canonical groups):
  1. Time (2 dims): step [0], day [1]
  2. Labor (2 + 3 = 5 dims): farmer_x, farmer_y [2-3], carried signals [554-556]
  3. Economy (1 dim): money [4]
  4. Farm (5 dims): seeds [5-9]
  5. Market (36 dims): shed [10-18], prices [19-27], trends [28-36], volatilities [37-45]
  6. Land / Farm / Livestock Grid (500 dims): 100 tiles x 5 channels [46-545]
  7. Livestock (part of grid + signals [557])
  8. Opponent (8 dims): opp summary [546-553]
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Import single-source-of-truth constants & schema definitions
from rl.obs_schema import (
    BOARD_SIZE,
    EPISODE_STEPS,
    TURNS_PER_DAY,
    N_DAYS,
    STARTING_MONEY,
    SHED_CAPACITY,
    MAX_MONEY_NORM,
    CROP_NAMES,
    ANIMAL_NAMES,
    PRODUCT_NAMES,
    CROP_MAX_YIELD,
    GLOBAL_MAX_YIELD,
    MARKET_BASE_PRICES,
    MAX_PRICE_NORM,
    MAX_TREND_NORM,
    MAX_VOLATILITY_NORM,
    TILE_EMPTY,
    TILE_LOCKED,
    TILE_WEED,
    TILE_COOP,
    TILE_PASTURE,
    TILE_PLANT,
    TILE_ANIMAL,
    CROP_TO_ID,
    ANIMAL_TO_ID,
    TOTAL_OBS_SIZE,
    OBS_SIZE,
    OBS_BLOCKS,
    BLOCK_MAP,
    get_block,
    validate_obs_vector,
    decode_obs_dict,
)

# ─── Dimensions breakdown ─────────────────────────────────────────────────────
# Scalars: step(1) + day(1) + pos(2) + money(1) + seeds(5) + shed(9) + prices(9) + trends(9) + volatilities(9) = 46
N_SCALAR: int = 1 + 1 + 2 + 1 + 5 + 9 + 9 + 9 + 9
N_TILE: int = BOARD_SIZE * BOARD_SIZE * 5       # 500
N_OPP: int = 12                                # 8 opp metrics + 4 livestock/labor signals
assert N_SCALAR + N_TILE + N_OPP == OBS_SIZE == 558


def _safe_get(obj: Any, key: str, default: Any = None) -> Any:
    """Helper: dict or attribute access."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _clamp(val: float, lo: float = 0.0, hi: float = 1.0) -> float:
    """Clamp float value into range [lo, hi]."""
    return max(lo, min(hi, val))


# ─── Modular Encoding Subroutines ─────────────────────────────────────────────

def _encode_time(obs: Any, vec: np.ndarray) -> None:
    """Encode step and day (2 dims: indices 0..1)."""
    step = _safe_get(obs, "step", 0) or 0
    day = _safe_get(obs, "day", 0) or 0
    vec[0] = _clamp(step / (EPISODE_STEPS - 1), 0.0, 1.0)
    vec[1] = _clamp(day / (N_DAYS - 1), 0.0, 1.0)


def _encode_labor_pos(my_farm: dict, vec: np.ndarray) -> None:
    """Encode farmer grid position (2 dims: indices 2..3)."""
    farmer_pos = my_farm.get("farmer", [4, 4]) if isinstance(my_farm, dict) else [4, 4]
    if hasattr(farmer_pos, "__iter__"):
        farmer_pos = list(farmer_pos)
    vec[2] = _clamp(farmer_pos[0] / (BOARD_SIZE - 1), 0.0, 1.0)
    vec[3] = _clamp(farmer_pos[1] / (BOARD_SIZE - 1), 0.0, 1.0)


def _encode_economy(my_farm: dict, vec: np.ndarray) -> None:
    """Encode liquid cash balance (1 dim: index 4)."""
    money = my_farm.get("money", STARTING_MONEY) if isinstance(my_farm, dict) else STARTING_MONEY
    vec[4] = _clamp(float(money) / MAX_MONEY_NORM, 0.0, 1.0)


def _encode_farm_seeds(private: dict, vec: np.ndarray) -> None:
    """Encode seed inventory for 5 crops (5 dims: indices 5..9)."""
    seeds = private.get("seeds", {}) if isinstance(private, dict) else {}
    if not isinstance(seeds, dict):
        seeds = {k: _safe_get(seeds, k, 0) for k in CROP_NAMES}
    ptr = 5
    for crop in CROP_NAMES:
        vec[ptr] = _clamp(seeds.get(crop, 0) / 20.0, 0.0, 1.0)
        ptr += 1


def _encode_market(
    private: dict,
    market: dict,
    price_tracker: Optional[Any],
    vec: np.ndarray,
) -> None:
    """Encode shed inventory (9), raw prices (9), trends (9), and volatilities (9) (36 dims: indices 10..45)."""
    # 1. Shed inventory [10..18]
    shed = private.get("shed", {}) if isinstance(private, dict) else {}
    if not isinstance(shed, dict):
        shed = {}
    ptr = 10
    for prod in PRODUCT_NAMES:
        vec[ptr] = _clamp(shed.get(prod, 0) / SHED_CAPACITY, 0.0, 1.0)
        ptr += 1

    # 2. Market raw prices [19..27]
    prices = market.get("prices", {}) if isinstance(market, dict) else _safe_get(market, "prices", {}) or {}
    if not isinstance(prices, dict):
        prices = {}
    for prod in PRODUCT_NAMES:
        base = MARKET_BASE_PRICES.get(prod, 50)
        price = prices.get(prod, base)
        vec[ptr] = _clamp(float(price) / MAX_PRICE_NORM, 0.0, 1.0)
        ptr += 1

    # 3. Market price trends [28..36]
    for prod in PRODUCT_NAMES:
        if price_tracker is not None and hasattr(price_tracker, "price_trend"):
            trend = price_tracker.price_trend(prod, window=TURNS_PER_DAY)
        else:
            trend = 0.0
        norm_trend = (trend / MAX_TREND_NORM) * 0.5 + 0.5
        vec[ptr] = _clamp(norm_trend, 0.0, 1.0)
        ptr += 1

    # 4. Market price volatilities [37..45]
    for prod in PRODUCT_NAMES:
        if price_tracker is not None and hasattr(price_tracker, "price_volatility"):
            vol = price_tracker.price_volatility(prod, window=TURNS_PER_DAY)
        else:
            vol = 0.0
        norm_vol = vol / MAX_VOLATILITY_NORM
        vec[ptr] = _clamp(norm_vol, 0.0, 1.0)
        ptr += 1


def _encode_farm_tiles(my_farm: dict, day: int, vec: np.ndarray) -> None:
    """Encode 100 grid tiles x 5 channels (500 dims: indices 46..545)."""
    tiles = my_farm.get("tiles", []) if isinstance(my_farm, dict) else []
    if not isinstance(tiles, (list, tuple)):
        tiles = []

    start_ptr = 46
    for y in range(BOARD_SIZE):
        row = tiles[y] if y < len(tiles) else []
        for x in range(BOARD_SIZE):
            base_ptr = start_ptr + (y * BOARD_SIZE + x) * 5
            tile = row[x] if x < len(row) else None

            if tile is None:
                vec[base_ptr:base_ptr + 5] = 0.0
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
                vec[base_ptr + 2] = _clamp(age / N_DAYS, 0.0, 1.0)
                vec[base_ptr + 3] = _clamp(t.get("yield_units", 0) / 6.0, 0.0, 1.0)
                # Status flags: fed_today (0.5), cared_today (0.25), fertilizer_available (0.25)
                status_val = (
                    (0.5 if t.get("fed_today") else 0.0)
                    + (0.25 if t.get("cared_today") else 0.0)
                    + (0.25 if t.get("fertilizer_available") else 0.0)
                )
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
                vec[base_ptr + 2] = _clamp(age / N_DAYS, 0.0, 1.0)
                vec[base_ptr + 3] = _clamp(t.get("yield_units", 0) / GLOBAL_MAX_YIELD, 0.0, 1.0)
                vec[base_ptr + 4] = 1.0 if t.get("watered_today") else 0.0
                continue


def _encode_opponent_and_signals(
    opp_farm: dict,
    private: dict,
    vec: np.ndarray,
) -> None:
    """Encode opponent summary (8 dims: 546..553) and livestock/labor signals (4 dims: 554..557)."""
    # Opponent money
    opp_money = float(opp_farm.get("money", STARTING_MONEY) if isinstance(opp_farm, dict) else STARTING_MONEY)
    vec[546] = _clamp(opp_money / MAX_MONEY_NORM, 0.0, 1.0)

    # Opponent tiles analysis
    opp_tiles = opp_farm.get("tiles", []) if isinstance(opp_farm, dict) else []
    n_plants = n_weeds = 0
    n_geese = n_cows = n_sheep = 0
    n_coops = n_pastures = 0

    for row in (opp_tiles or []):
        for tile in (row or []):
            if tile is None or tile == "LOCKED":
                continue
            t2 = tile if isinstance(tile, dict) else (vars(tile) if hasattr(tile, "__dict__") else {})
            k2 = t2.get("kind")
            if k2 == "PLANT":
                n_plants += 1
            elif k2 == "COOP":
                n_coops += 1
            elif k2 == "PASTURE":
                n_pastures += 1
            elif "animal" in t2:
                an = t2.get("animal")
                if an == "GOOSE":
                    n_geese += 1
                elif an == "COW":
                    n_cows += 1
                elif an == "SHEEP":
                    n_sheep += 1
            elif k2 is None and "crop" not in t2 and tile != "LOCKED":
                n_weeds += 1

    vec[547] = _clamp(n_plants / 100.0, 0.0, 1.0)
    vec[548] = _clamp(n_weeds / 100.0, 0.0, 1.0)
    vec[549] = _clamp(n_geese / 20.0, 0.0, 1.0)
    vec[550] = _clamp(n_cows / 20.0, 0.0, 1.0)
    vec[551] = _clamp(n_sheep / 20.0, 0.0, 1.0)
    vec[552] = _clamp(n_coops / 20.0, 0.0, 1.0)
    vec[553] = _clamp(n_pastures / 20.0, 0.0, 1.0)

    # 4 signals: [554-557] Farmer inventory & Shed livestock status
    invs = private.get("inventories", [{}]) if isinstance(private, dict) else [{}]
    farmer_inv = invs[0] if (isinstance(invs, list) and len(invs) > 0 and isinstance(invs[0], dict)) else {}
    shed_dict = private.get("shed", {}) if isinstance(private, dict) else {}

    vec[554] = 1.0 if farmer_inv.get("GOOSE", 0) > 0 else 0.0
    vec[555] = 1.0 if (farmer_inv.get("COW", 0) > 0 or farmer_inv.get("SHEEP", 0) > 0) else 0.0
    vec[556] = _clamp(float(farmer_inv.get("WHEAT", 0)) / 5.0, 0.0, 1.0)
    shed_animals = float(shed_dict.get("GOOSE", 0) + shed_dict.get("COW", 0) + shed_dict.get("SHEEP", 0))
    vec[557] = _clamp(shed_animals / 5.0, 0.0, 1.0)


# ─── Public API ───────────────────────────────────────────────────────────────

def encode_obs(
    obs: Any,
    player_idx: int = 0,
    price_tracker: Optional[Any] = None,
) -> np.ndarray:
    """
    Chuyển obs từ kaggle_environments thành vector float32 shape (OBS_SIZE,).

    Args:
        obs:           Observation object (hoặc dict) từ step[player_idx].observation.
        player_idx:    Index của agent (0 = us, 1 = opponent).
        price_tracker: Optional PriceTracker instance để tính trend & volatility.

    Returns:
        np.ndarray shape (558,), dtype float32, tất cả giá trị trong [0, 1].
    """
    vec = np.zeros(OBS_SIZE, dtype=np.float32)

    if price_tracker is None:
        price_tracker = getattr(obs, "price_tracker", None)

    # Dữ liệu cơ bản
    day = _safe_get(obs, "day", 0) or 0
    farms = _safe_get(obs, "farms", []) or []
    market = _safe_get(obs, "market", {}) or {}
    private = _safe_get(obs, "private", {}) or {}

    if not isinstance(farms, list):
        farms = list(farms)
    if not isinstance(private, dict):
        private = {k: _safe_get(private, k) for k in ["seeds", "shed", "inventories"]}

    my_farm = farms[player_idx] if len(farms) > player_idx else {}
    opp_farm = farms[1 - player_idx] if len(farms) > (1 - player_idx) else {}

    if not isinstance(my_farm, dict):
        my_farm = {k: _safe_get(my_farm, k) for k in ["tiles", "money", "farmer"]}
    if not isinstance(opp_farm, dict):
        opp_farm = {k: _safe_get(opp_farm, k) for k in ["money", "tiles"]}

    # Encode components
    _encode_time(obs, vec)
    _encode_labor_pos(my_farm, vec)
    _encode_economy(my_farm, vec)
    _encode_farm_seeds(private, vec)
    _encode_market(private, market, price_tracker, vec)
    _encode_farm_tiles(my_farm, day, vec)
    _encode_opponent_and_signals(opp_farm, private, vec)

    return vec


def decode_debug(vec: np.ndarray) -> Dict[str, Any]:
    """
    Suy ngược lại thông tin quan trọng từ vector (chỉ dùng để debug/test).
    Giữ backward compatibility với code test cũ.
    """
    assert len(vec) == OBS_SIZE, f"Length {len(vec)} != OBS_SIZE {OBS_SIZE}"
    decoded = decode_obs_dict(vec)

    # Bổ sung non_empty_tiles theo format cũ của decode_debug
    start_ptr = 46
    tile_data = []
    for y in range(BOARD_SIZE):
        for x in range(BOARD_SIZE):
            tp = start_ptr + (y * BOARD_SIZE + x) * 5
            tile_type = round(vec[tp] * 6)
            crop_id = round(vec[tp + 1] * 8)
            yield_u = round(vec[tp + 3] * GLOBAL_MAX_YIELD)
            if tile_type > 0:
                tile_data.append((x, y, tile_type, crop_id, yield_u))
    decoded["non_empty_tiles"] = tile_data[:10]

    return decoded
