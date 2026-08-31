"""
rl/action_encoder.py — Discrete action space cho Kaggriculture RL.

Toàn bộ action space của farmer được liệt kê thành một list cố định 27 discrete actions,
mỗi action có một integer ID từ 0 đến 26 tương ứng với Action IntEnum.

Source: reference/kaggle-environments/kaggle_environments/envs/kaggriculture/kaggriculture.py
  - FARMER_MOVES: NORTH, SOUTH, EAST, WEST
  - Farmer ops: PASS, WATER, HARVEST, DIG, DROP, PLANT <crop>, FERTILIZE, ...
  - Livestock ops: BUILD_COOP, BUILD_PASTURE, CARE, FEED, COLLECT_FERTILIZER, PICKUP, PLACE

Mapping Action IDs (CỐ ĐỊNH & BẢO TOÀN TƯƠNG THÍCH):
  0..3   : NORTH, SOUTH, EAST, WEST
  4      : PASS
  5..6   : WATER, HARVEST
  7      : DIG
  8      : DROP
  9..13  : PLANT_WHEAT, PLANT_CARROT, PLANT_TOMATO, PLANT_STRAWBERRY, PLANT_MELON
  14     : FERTILIZE
  15..16 : BUILD_COOP, BUILD_PASTURE
  17..19 : CARE, FEED, COLLECT_FERTILIZER
  20..23 : PICKUP_WHEAT, PICKUP_GOOSE, PICKUP_COW, PICKUP_SHEEP
  24..26 : PLACE_GOOSE, PLACE_COW, PLACE_SHEEP

Note on COLLECT_MILK:
  In the Kaggle Kaggriculture engine, animal product harvesting (EGG, MILK, WOOL)
  is performed through the canonical HARVEST action (Action ID 6) on an animal tile
  with yield_units > 0. There is no separate COLLECT_MILK engine opcode.
"""

from __future__ import annotations

from enum import IntEnum
from typing import Any, Dict, List, Optional, Tuple, Union

# ─── Danh sách tất cả crops & animals (từ source code) ────────────────────────
CROP_NAMES: List[str] = ["WHEAT", "CARROT", "TOMATO", "STRAWBERRY", "MELON"]
ANIMAL_NAMES: List[str] = ["GOOSE", "COW", "SHEEP"]


# ─── Action Enum Definition (Fixed ID Space 0..26) ───────────────────────────

class Action(IntEnum):
    """Canonical Action Enum for Kaggriculture discrete farmer actions."""
    # 0..3: Movement
    NORTH = 0
    SOUTH = 1
    EAST = 2
    WEST = 3

    # 4: Pass / Control
    PASS = 4

    # 5..6: Basic Farming Ops
    WATER = 5
    HARVEST = 6

    # 7: Dig
    DIG = 7

    # 8: Shed Drop
    DROP = 8

    # 9..13: Crop Planting
    PLANT_WHEAT = 9
    PLANT_CARROT = 10
    PLANT_TOMATO = 11
    PLANT_STRAWBERRY = 12
    PLANT_MELON = 13

    # 14: Fertilize
    FERTILIZE = 14

    # 15..16: Livestock Infrastructure
    BUILD_COOP = 15
    BUILD_PASTURE = 16

    # 17..19: Livestock Routine
    CARE = 17
    FEED = 18
    COLLECT_FERTILIZER = 19

    # 20..23: Shed Pickup
    PICKUP_WHEAT = 20
    PICKUP_GOOSE = 21
    PICKUP_COW = 22
    PICKUP_SHEEP = 23

    # 24..26: Animal Placement
    PLACE_GOOSE = 24
    PLACE_COW = 25
    PLACE_SHEEP = 26


# ─── Canonical Action List (Exact 1-to-1 Mapping with Action Enum) ────────────

FARMER_ACTIONS: List[List[str]] = [
    # ID 0–3: Di chuyển
    ["NORTH"],
    ["SOUTH"],
    ["EAST"],
    ["WEST"],
    # ID 4: Pass
    ["PASS"],
    # ID 5–6: Tưới + thu hoạch
    ["WATER"],
    ["HARVEST"],
    # ID 7: Đào
    ["DIG"],
    # ID 8: Đổ inventory
    ["DROP"],
    # ID 9–13: Trồng từng loại cây
    ["PLANT", "WHEAT"],
    ["PLANT", "CARROT"],
    ["PLANT", "TOMATO"],
    ["PLANT", "STRAWBERRY"],
    ["PLANT", "MELON"],
    # ID 14: Bón phân
    ["FERTILIZE"],
    # ID 15-16: Xây chuồng
    ["BUILD_COOP"],
    ["BUILD_PASTURE"],
    # ID 17-19: Chăm sóc animal
    ["CARE"],
    ["FEED"],
    ["COLLECT_FERTILIZER"],
    # ID 20-23: Nhặt item / animal từ shed
    ["PICKUP", "WHEAT"],
    ["PICKUP", "GOOSE"],
    ["PICKUP", "COW"],
    ["PICKUP", "SHEEP"],
    # ID 24-26: Đặt animal vào chuồng / shed
    ["PLACE", "GOOSE"],
    ["PLACE", "COW"],
    ["PLACE", "SHEEP"],
]

# Số lượng discrete farmer actions
N_FARMER_ACTIONS: int = len(FARMER_ACTIONS)  # = 27
assert N_FARMER_ACTIONS == 27, f"Expected 27 actions, got {N_FARMER_ACTIONS}"
assert len(Action) == 27, f"Expected 27 Action Enum entries, got {len(Action)}"
assert len(set(a.value for a in Action)) == 27, "Duplicate Action Enum values detected!"

# Mapping: action list string → ID
_ACTION_TO_ID: Dict[str, int] = {
    str(a): i for i, a in enumerate(FARMER_ACTIONS)
}


# ─── Encoding & Decoding Functions ───────────────────────────────────────────

def encode_farmer_action(action: Any) -> int:
    """
    Chuyển farmer action list / tuple thành discrete integer ID.

    Args:
        action: Farmer action list, ví dụ ["WATER"], ["PLANT", "WHEAT"], ["PICKUP", "WHEAT", 2], ["PLACE", "GOOSE"].

    Returns:
        Discrete action ID (0..N_FARMER_ACTIONS-1).
        Trả về ID của PASS (4) nếu action không nhận ra.
    """
    if not action or not isinstance(action, (list, tuple)):
        return int(Action.PASS)
    action_list = list(action)
    if not action_list:
        return int(Action.PASS)

    op = str(action_list[0]).upper()
    if op == "PLANT" and len(action_list) >= 2:
        crop = str(action_list[1]).upper()
        return _ACTION_TO_ID.get(str(["PLANT", crop]), int(Action.PASS))
    if op == "PICKUP":
        item = str(action_list[1]).upper() if len(action_list) >= 2 else "WHEAT"
        return _ACTION_TO_ID.get(str(["PICKUP", item]), int(Action.PASS))
    if op == "PLACE":
        item = str(action_list[1]).upper() if len(action_list) >= 2 else "GOOSE"
        return _ACTION_TO_ID.get(str(["PLACE", item]), int(Action.PASS))

    key = str([op])
    return _ACTION_TO_ID.get(key, int(Action.PASS))


# Canonical alias
encode_action = encode_farmer_action


def decode_farmer_action(action_id: int, strict: bool = False) -> List[str]:
    """
    Chuyển discrete integer ID thành farmer action list theo chuẩn Kaggle Kaggriculture.

    Args:
        action_id: Integer trong khoảng [0, N_FARMER_ACTIONS).
        strict:    Nếu True, raise ValueError khi action_id không hợp lệ.
                   Nếu False (mặc định), fallback về ["PASS"] để giữ backward compatibility.

    Returns:
        Farmer action list, ví dụ ["WATER"], ["PLANT", "WHEAT"], ["PICKUP", "WHEAT"], ["PLACE", "GOOSE"].
    """
    if 0 <= action_id < N_FARMER_ACTIONS:
        return list(FARMER_ACTIONS[action_id])
    if strict:
        raise ValueError(f"Invalid action_id {action_id}. Must be in range [0, {N_FARMER_ACTIONS}).")
    return ["PASS"]


# Canonical alias
decode_action = decode_farmer_action


def is_valid_action_id(action_id: Any) -> bool:
    """Check if action_id is a valid integer within the action space [0, 27)."""
    if isinstance(action_id, (int, Action)):
        return 0 <= int(action_id) < N_FARMER_ACTIONS
    return False


def get_action_name(action_id: int) -> str:
    """Return readable name of the Action ID."""
    if is_valid_action_id(action_id):
        return Action(action_id).name
    return "UNKNOWN"


def print_action_table() -> None:
    """In bảng mapping action ID ↔ action để kiểm tra."""
    print(f"{'ID':>3}  {'Enum Name':<20}  {'Action Format'}")
    print("─" * 50)
    for i, a in enumerate(FARMER_ACTIONS):
        enum_name = Action(i).name
        print(f"  {i:>2}  {enum_name:<20}  {a}")


if __name__ == "__main__":
    print_action_table()
    print(f"\nTotal: {N_FARMER_ACTIONS} discrete farmer actions")
