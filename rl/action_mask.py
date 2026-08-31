"""
rl/action_mask.py — Binary & Boolean action mask cho discrete farmer actions.

APIs:
  1. get_action_mask(state) -> np.ndarray(shape=(27,), dtype=bool)   [CANONICAL]
  2. action_mask(obs)       -> np.ndarray(shape=(27,), dtype=float32) [LEGACY ADAPTER]
  3. masked_action_ids(obs) -> List[int]

Logic mask tuân thủ 100% luật game engine từ
reference/kaggle-environments/kaggle_environments/envs/kaggriculture/kaggriculture.py (_apply_unit_action()):
  - True (1.0)  = Action HỢP LỆ (thực thi có tác dụng theo luật game)
  - False (0.0) = Action BẤT HỢP LỆ (sẽ bị silent ignore / no-op)
  - PASS (Action ID 4) luôn hợp lệ (True) trong mọi non-terminal state.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from rl.action_encoder import Action, FARMER_ACTIONS, N_FARMER_ACTIONS, CROP_NAMES

# Constants từ source code
BOARD_SIZE: int = 10
SHED_CAPACITY: int = 100
SHED_TILES_SET: Set[Tuple[int, int]] = {(4, 4), (5, 4), (4, 5), (5, 5)}  # shed-access tiles (boardSize=10)


def _safe_get(obj: Any, key: str, default: Any = None) -> Any:
    """Safely get property/key from dict or object."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _extract_farm_and_private(obs: Any, player_idx: int = 0) -> Tuple[Any, Any]:
    """Extract farm and private state from various observation container types."""
    # Check if obs is GameState from agent.state
    if hasattr(obs, "my_farm") and hasattr(obs, "private"):
        return obs.my_farm, obs.private

    # Raw kaggle env obs format
    farms = _safe_get(obs, "farms", []) or []
    if hasattr(farms, "__iter__") and not isinstance(farms, (str, dict)):
        farms = list(farms)
    my_farm = farms[player_idx] if len(farms) > player_idx else {}

    private = _safe_get(obs, "private", {}) or {}
    return my_farm, private


def _get_tile(my_farm: Any, x: int, y: int) -> Any:
    """Lấy tile tại (x, y) từ farm data."""
    try:
        if hasattr(my_farm, "get_tile"):
            tile_obj = my_farm.get_tile(x, y)
            if tile_obj is None:
                return None
            if hasattr(tile_obj, "to_dict"):
                return tile_obj.to_dict()
            if hasattr(tile_obj, "__dict__"):
                return vars(tile_obj)
            return tile_obj

        tiles = my_farm.get("tiles", []) if isinstance(my_farm, dict) else getattr(my_farm, "tiles", [])
        row = list(tiles[y])
        tile = row[x]
        if isinstance(tile, dict):
            return tile
        if hasattr(tile, "__dict__"):
            return vars(tile)
        return tile
    except (IndexError, TypeError, AttributeError):
        return None


def _farmer_pos(my_farm: Any) -> Optional[Tuple[int, int]]:
    """Get farmer position (x, y)."""
    try:
        if hasattr(my_farm, "farmer_pos"):
            pos = my_farm.farmer_pos
            return (int(pos[0]), int(pos[1]))
        pos = my_farm.get("farmer", [4, 4]) if isinstance(my_farm, dict) else getattr(my_farm, "farmer", [4, 4])
        pos = list(pos)
        return (int(pos[0]), int(pos[1]))
    except Exception:
        return None


def _seeds(private: Any) -> Dict[str, int]:
    """Get seeds dictionary."""
    try:
        if hasattr(private, "seeds"):
            s = private.seeds
            return s if isinstance(s, dict) else {}
        priv = private if isinstance(private, dict) else {}
        s = priv.get("seeds", {})
        return s if isinstance(s, dict) else {}
    except Exception:
        return {}


def _farmer_inventory(private: Any) -> Dict[str, int]:
    """Get farmer inventory (inventories[0])."""
    try:
        if hasattr(private, "farmer_inventory"):
            inv = private.farmer_inventory
            return inv if isinstance(inv, dict) else {}
        if hasattr(private, "inventories"):
            invs = private.inventories
        else:
            priv = private if isinstance(private, dict) else {}
            invs = priv.get("inventories", [{}])
        if hasattr(invs, "__iter__") and not isinstance(invs, (str, dict)):
            invs = list(invs)
        inv = invs[0] if invs else {}
        return inv if isinstance(inv, dict) else {}
    except Exception:
        return {}


def _shed(private: Any) -> Dict[str, int]:
    """Get shed inventory."""
    try:
        if hasattr(private, "shed"):
            s = private.shed
            return s if isinstance(s, dict) else {}
        priv = private if isinstance(private, dict) else {}
        s = priv.get("shed", {})
        return s if isinstance(s, dict) else {}
    except Exception:
        return {}


# ─── Primary Mask Implementations ────────────────────────────────────────────

def get_action_mask(state: Any, player_idx: int = 0) -> np.ndarray:
    """
    Compute a state-dependent Boolean action mask for all 27 Action IDs.

    Args:
        state:       GameState instance, kaggle env observation object, or observation dict.
        player_idx:  Player index (default: 0).

    Returns:
        np.ndarray shape (27,), dtype=bool.
        True  = action is currently legal and non-wasteful.
        False = action is illegal / no-op.
    """
    mask = np.zeros(N_FARMER_ACTIONS, dtype=bool)

    # PASS (Action ID 4) is always legal
    mask[int(Action.PASS)] = True

    my_farm, private = _extract_farm_and_private(state, player_idx)
    pos = _farmer_pos(my_farm)
    if pos is None:
        return mask

    fx, fy = pos

    # ── 1. Movement (ID 0-3: NORTH, SOUTH, EAST, WEST) ────────────────────────
    for i, (dx, dy) in enumerate([(0, -1), (0, 1), (1, 0), (-1, 0)]):
        nx, ny = fx + dx, fy + dy
        if 0 <= nx < BOARD_SIZE and 0 <= ny < BOARD_SIZE:
            mask[i] = True

    tile_data = _get_tile(my_farm, fx, fy)
    tile_dict = tile_data if isinstance(tile_data, dict) else {}
    tile_kind = tile_dict.get("kind") if isinstance(tile_dict, dict) else None
    is_locked = (tile_data == "LOCKED")

    # ── 2. WATER (ID 5) ───────────────────────────────────────────────────────
    # Legal: tile is PLANT, not watered today, and not LOCKED
    if (tile_kind == "PLANT"
            and not tile_dict.get("watered_today", False)
            and not is_locked):
        mask[int(Action.WATER)] = True

    # ── 3. HARVEST (ID 6) ─────────────────────────────────────────────────────
    # Legal: tile has yield_units > 0 (crop or animal) and not LOCKED
    if isinstance(tile_dict, dict) and tile_dict.get("yield_units", 0) > 0 and not is_locked:
        mask[int(Action.HARVEST)] = True

    # ── 4. DIG (ID 7) ─────────────────────────────────────────────────────────
    # Legal: tile is not empty, not LOCKED, and does not contain placed animal
    if tile_data is not None and not is_locked and "animal" not in tile_dict:
        mask[int(Action.DIG)] = True

    # ── 5. DROP (ID 8) ────────────────────────────────────────────────────────
    # Legal: standing on/adjacent to shed, farmer inventory not empty, shed has room
    shed = _shed(private)
    shed_total = sum(shed.values())
    if (fx, fy) in SHED_TILES_SET:
        inv = _farmer_inventory(private)
        if sum(inv.values()) > 0 and shed_total < SHED_CAPACITY:
            mask[int(Action.DROP)] = True

    # ── 6. PLANT <crop> (ID 9-13) ─────────────────────────────────────────────
    # Legal: tile is empty, not LOCKED, not on shed access tile, and seed count > 0
    if tile_data is None and not is_locked and (fx, fy) not in SHED_TILES_SET:
        seeds = _seeds(private)
        for i, crop in enumerate(CROP_NAMES):
            if seeds.get(crop, 0) > 0:
                mask[int(Action.PLANT_WHEAT) + i] = True

    # ── 7. FERTILIZE (ID 14) ──────────────────────────────────────────────────
    # Legal: tile is PLANT, not LOCKED, and farmer inventory has FERTILIZER
    if tile_kind == "PLANT" and not is_locked:
        inv = _farmer_inventory(private)
        if inv.get("FERTILIZER", 0) > 0:
            mask[int(Action.FERTILIZE)] = True

    # ── 8. BUILD_COOP (ID 15), BUILD_PASTURE (ID 16) ─────────────────────────
    # Legal: tile is empty, not LOCKED, and not on shed access tile
    if tile_data is None and not is_locked and (fx, fy) not in SHED_TILES_SET:
        mask[int(Action.BUILD_COOP)] = True
        mask[int(Action.BUILD_PASTURE)] = True

    # ── 9. CARE (ID 17) ───────────────────────────────────────────────────────
    # Legal: tile has animal, not cared today, and not LOCKED
    if isinstance(tile_dict, dict) and "animal" in tile_dict and not is_locked:
        if not tile_dict.get("cared_today", False):
            mask[int(Action.CARE)] = True

    # ── 10. FEED (ID 18) ──────────────────────────────────────────────────────
    # Legal: tile has animal, not fed today, farmer has WHEAT in inventory, not LOCKED
    if isinstance(tile_dict, dict) and "animal" in tile_dict and not is_locked:
        if not tile_dict.get("fed_today", False):
            inv = _farmer_inventory(private)
            if inv.get("WHEAT", 0) > 0:
                mask[int(Action.FEED)] = True

    # ── 11. COLLECT_FERTILIZER (ID 19) ────────────────────────────────────────
    # Legal: tile has animal, fertilizer_available is True, not LOCKED
    if isinstance(tile_dict, dict) and "animal" in tile_dict and not is_locked:
        if tile_dict.get("fertilizer_available", False):
            mask[int(Action.COLLECT_FERTILIZER)] = True

    # ── 12. PICKUP <WHEAT..SHEEP> (ID 20-23) ──────────────────────────────────
    if (fx, fy) in SHED_TILES_SET:
        inv = _farmer_inventory(private)
        inv_total = sum(inv.values())
        # ID 20: PICKUP WHEAT (shed has wheat and farmer not carrying animal)
        if shed.get("WHEAT", 0) > 0 and (inv_total == 0 or inv.get("WHEAT", 0) > 0):
            mask[int(Action.PICKUP_WHEAT)] = True
        # ID 21-23: PICKUP ANIMAL (requires completely empty inventory)
        if inv_total == 0:
            if shed.get("GOOSE", 0) > 0:
                mask[int(Action.PICKUP_GOOSE)] = True
            if shed.get("COW", 0) > 0:
                mask[int(Action.PICKUP_COW)] = True
            if shed.get("SHEEP", 0) > 0:
                mask[int(Action.PICKUP_SHEEP)] = True

    # ── 13. PLACE <GOOSE..SHEEP> (ID 24-26) ───────────────────────────────────
    inv = _farmer_inventory(private)
    # ID 24: PLACE GOOSE
    if inv.get("GOOSE", 0) > 0:
        if (tile_kind == "COOP" and "animal" not in tile_dict and not is_locked) or ((fx, fy) in SHED_TILES_SET and shed_total < SHED_CAPACITY):
            mask[int(Action.PLACE_GOOSE)] = True
    # ID 25: PLACE COW
    if inv.get("COW", 0) > 0:
        if (tile_kind == "PASTURE" and "animal" not in tile_dict and not is_locked) or ((fx, fy) in SHED_TILES_SET and shed_total < SHED_CAPACITY):
            mask[int(Action.PLACE_COW)] = True
    # ID 26: PLACE SHEEP
    if inv.get("SHEEP", 0) > 0:
        if (tile_kind == "PASTURE" and "animal" not in tile_dict and not is_locked) or ((fx, fy) in SHED_TILES_SET and shed_total < SHED_CAPACITY):
            mask[int(Action.PLACE_SHEEP)] = True

    return mask


def action_mask(obs: Any, player_idx: int = 0) -> np.ndarray:
    """
    Legacy compatibility adapter returning float32 array (1.0 = legal, 0.0 = illegal).
    Used by RL gym environment wrappers and vectorized environments.
    """
    return get_action_mask(obs, player_idx).astype(np.float32)


def masked_action_ids(obs: Any, player_idx: int = 0) -> List[int]:
    """Trả về danh sách integer Action IDs hợp lệ."""
    m = get_action_mask(obs, player_idx)
    return [i for i in range(N_FARMER_ACTIONS) if m[i]]
