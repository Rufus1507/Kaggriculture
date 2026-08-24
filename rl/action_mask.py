"""
rl/action_mask.py — Binary action mask cho discrete farmer actions.

action_mask(obs) → np.ndarray shape (N_FARMER_ACTIONS,), giá trị 0 hoặc 1.

Logic mask dùng cùng định nghĩa đã xác minh trong
analysis/wasted_action_counter.py (từ source _apply_unit_action()):
  - Action mask = 1 nếu action HỢP LỆ (sẽ có tác dụng thật)
  - Action mask = 0 nếu action là no-op (sẽ bị silent ignore)

Điều này tránh RL agent phí một turn để thực hiện action vô ích.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from rl.action_encoder import FARMER_ACTIONS, N_FARMER_ACTIONS, CROP_NAMES

# Constants từ source code
BOARD_SIZE = 10
SHED_TILES_SET = {(4, 4), (5, 4), (4, 5), (5, 5)}  # shed-access tiles (boardSize=10)


def _safe(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _get_tile(farms: Any, player_idx: int, x: int, y: int) -> Any:
    """Lấy tile tại (x, y) từ obs.farms[player_idx]."""
    try:
        farm = list(farms)[player_idx]
        tiles = farm.get("tiles", []) if isinstance(farm, dict) else getattr(farm, "tiles", [])
        row = list(tiles[y])
        tile = row[x]
        if isinstance(tile, dict):
            return tile
        if hasattr(tile, "__dict__"):
            return vars(tile)
        return tile
    except (IndexError, TypeError, AttributeError):
        return None


def _farmer_pos(farms: Any, player_idx: int) -> Optional[Tuple[int, int]]:
    try:
        farm = list(farms)[player_idx]
        pos = farm.get("farmer", [4, 4]) if isinstance(farm, dict) else getattr(farm, "farmer", [4, 4])
        pos = list(pos)
        return (int(pos[0]), int(pos[1]))
    except Exception:
        return None


def _seeds(private: Any) -> Dict[str, int]:
    try:
        priv = private if isinstance(private, dict) else {}
        s = priv.get("seeds", {})
        return s if isinstance(s, dict) else {}
    except Exception:
        return {}


def _farmer_inventory(private: Any) -> Dict[str, int]:
    try:
        priv = private if isinstance(private, dict) else {}
        invs = priv.get("inventories", [{}])
        if hasattr(invs, "__iter__") and not isinstance(invs, (str, dict)):
            invs = list(invs)
        inv = invs[0] if invs else {}
        return inv if isinstance(inv, dict) else {}
    except Exception:
        return {}


def action_mask(obs: Any, player_idx: int = 0) -> np.ndarray:
    """
    Tính binary action mask cho tất cả N_FARMER_ACTIONS actions.

    Args:
        obs:        Observation từ kaggle_environments step.
        player_idx: Player index (0 = us).

    Returns:
        np.ndarray shape (N_FARMER_ACTIONS,), dtype float32.
        1.0 = action hợp lệ, 0.0 = action sẽ là no-op.
    """
    mask = np.zeros(N_FARMER_ACTIONS, dtype=np.float32)

    farms   = _safe(obs, "farms", []) or []
    private = _safe(obs, "private", {}) or {}
    day     = _safe(obs, "day", 0) or 0

    # PASS luôn hợp lệ (ID 4)
    mask[4] = 1.0

    pos = _farmer_pos(farms, player_idx)
    if pos is None:
        return mask  # chỉ PASS hợp lệ

    fx, fy = pos

    # ── Di chuyển (ID 0-3: NORTH, SOUTH, EAST, WEST) ──────────────────────────
    for i, (name, dx, dy) in enumerate([
        ("NORTH", 0, -1), ("SOUTH", 0, 1), ("EAST", 1, 0), ("WEST", -1, 0)
    ]):
        nx, ny = fx + dx, fy + dy
        if 0 <= nx < BOARD_SIZE and 0 <= ny < BOARD_SIZE:
            mask[i] = 1.0

    tile_data = _get_tile(farms, player_idx, fx, fy)
    tile_dict = tile_data if isinstance(tile_data, dict) else {}
    tile_kind = tile_dict.get("kind") if isinstance(tile_dict, dict) else None
    is_locked = (tile_data == "LOCKED")

    # ── WATER (ID 5) ──────────────────────────────────────────────────────────
    # Hợp lệ: tile là PLANT và chưa watered_today
    if (tile_kind == "PLANT"
            and not tile_dict.get("watered_today", False)
            and not is_locked):
        mask[5] = 1.0

    # ── HARVEST (ID 6) ────────────────────────────────────────────────────────
    # Hợp lệ: tile có yield_units > 0
    if isinstance(tile_dict, dict) and tile_dict.get("yield_units", 0) > 0 and not is_locked:
        mask[6] = 1.0

    # ── DIG (ID 7) ────────────────────────────────────────────────────────────
    # Hợp lệ: tile không phải None, và không có animal
    if tile_data is not None and not is_locked and "animal" not in tile_dict:
        mask[7] = 1.0

    # ── DROP (ID 8) ───────────────────────────────────────────────────────────
    # Hợp lệ: đứng trên/kề shed, inventory không trống
    if (fx, fy) in SHED_TILES_SET:
        inv = _farmer_inventory(private)
        if sum(inv.values()) > 0:
            mask[8] = 1.0

    # ── PLANT <crop> (ID 9-13) ────────────────────────────────────────────────
    # Hợp lệ: tile là None (empty), không LOCKED, có seed loại đó
    if tile_data is None and not is_locked and (fx, fy) not in SHED_TILES_SET:
        seeds = _seeds(private)
        for i, crop in enumerate(CROP_NAMES):
            if seeds.get(crop, 0) > 0:
                mask[9 + i] = 1.0

    # ── FERTILIZE (ID 14) ─────────────────────────────────────────────────────
    # Hợp lệ: tile là PLANT, inventory có FERTILIZER
    if tile_kind == "PLANT" and not is_locked:
        inv = _farmer_inventory(private)
        if inv.get("FERTILIZER", 0) > 0:
            mask[14] = 1.0

    # ── BUILD_COOP (ID 15), BUILD_PASTURE (ID 16) ────────────────────────────
    # Hợp lệ: tile là None (empty, không locked)
    if tile_data is None and not is_locked and (fx, fy) not in SHED_TILES_SET:
        mask[15] = 1.0  # BUILD_COOP
        mask[16] = 1.0  # BUILD_PASTURE

    # ── CARE (ID 17) ──────────────────────────────────────────────────────────
    # Hợp lệ: tile có animal, chưa cared_today
    if isinstance(tile_dict, dict) and "animal" in tile_dict:
        if not tile_dict.get("cared_today", False):
            mask[17] = 1.0

    # ── FEED (ID 18) ──────────────────────────────────────────────────────────
    # Hợp lệ: tile có animal, inventory có WHEAT, chưa fed_today
    if isinstance(tile_dict, dict) and "animal" in tile_dict:
        if not tile_dict.get("fed_today", False):
            inv = _farmer_inventory(private)
            if inv.get("WHEAT", 0) > 0:
                mask[18] = 1.0

    # ── COLLECT_FERTILIZER (ID 19) ────────────────────────────────────────────
    # Hợp lệ: tile có animal, fertilizer_available=True
    if isinstance(tile_dict, dict) and "animal" in tile_dict:
        if tile_dict.get("fertilizer_available", False):
            mask[19] = 1.0

    return mask


def masked_action_ids(obs: Any, player_idx: int = 0) -> List[int]:
    """Trả về danh sách các action ID hợp lệ."""
    m = action_mask(obs, player_idx)
    return [i for i in range(N_FARMER_ACTIONS) if m[i] > 0]
