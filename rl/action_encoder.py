"""
rl/action_encoder.py — Discrete action space cho Kaggriculture RL.

Toàn bộ action space của farmer được liệt kê thành một list cố định,
mỗi action có một integer ID. Điều này cho phép RL agent chọn một số nguyên
thay vì phải tạo dict phức tạp.

Source: reference/kaggle-environments/kaggle_environments/envs/kaggriculture/kaggriculture.py
  - FARMER_MOVES: NORTH, SOUTH, EAST, WEST
  - Farmer ops: PASS, WATER, HARVEST, DIG, DROP, PLANT <crop>, FERTILIZE, ...
  - Market ops: BUY_SEED <crop>, SELL <item>, BUY_LAND ...

Chú ý: Market orders được xử lý RIÊNG khỏi farmer action trong game gốc.
Ở đây ta chỉ encode FARMER ACTION (vì đây là action RL agent cần chọn mỗi turn).
Market orders sẽ được quy tắc cố định (heuristic) hoặc là một action space riêng.

Giai đoạn này: Chỉ encode farmer action (single discrete action per turn).
"""

from __future__ import annotations
from typing import Dict, List, Optional, Tuple

# ─── Danh sách tất cả crops (từ source code dòng 11-17) ──────────────────────
CROP_NAMES: List[str] = ["WHEAT", "CARROT", "TOMATO", "STRAWBERRY", "MELON"]

# ─── Danh sách action hợp lệ của farmer (từ source code) ─────────────────────
#
# Farmer actions theo source _apply_unit_action():
#   NORTH, SOUTH, EAST, WEST    — di chuyển
#   PASS                         — không làm gì
#   WATER                        — tưới cây tại ô đang đứng
#   HARVEST                      — thu hoạch tại ô đang đứng
#   DIG                          — phá tile tại ô đang đứng (cỏ, cây, coop...)
#   DROP                         — đổ inventory vào shed (nếu kề shed)
#   PLANT <crop>                 — trồng crop tại ô đang đứng (5 loại)
#   FERTILIZE                    — bón phân tại ô đang đứng (cần FERTILIZER in inv)
#   BUILD_COOP                   — xây chuồng gà tại ô đang đứng
#   BUILD_PASTURE                — xây chuồng gia súc tại ô đang đứng
#   CARE                         — chăm sóc animal tại ô đang đứng
#   FEED                         — cho animal ăn (dùng WHEAT)
#   COLLECT_FERTILIZER           — thu phân từ animal

# Action list: thứ tự này CỐ ĐỊNH và là phần của interface RL
FARMER_ACTIONS: List[List[str]] = [
    # ID 0–4: Di chuyển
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
]

# Số lượng discrete farmer actions
N_FARMER_ACTIONS: int = len(FARMER_ACTIONS)  # = 20

# Mapping: action list → ID
_ACTION_TO_ID: Dict[str, int] = {
    str(a): i for i, a in enumerate(FARMER_ACTIONS)
}


def encode_farmer_action(action: List[str]) -> int:
    """
    Chuyển farmer action list thành discrete integer ID.

    Args:
        action: Farmer action list, ví dụ ["WATER"], ["PLANT", "WHEAT"].

    Returns:
        Discrete action ID (0..N_FARMER_ACTIONS-1).
        Trả về ID của PASS (4) nếu action không nhận ra.
    """
    key = str(action)
    return _ACTION_TO_ID.get(key, 4)  # default: PASS


def decode_farmer_action(action_id: int) -> List[str]:
    """
    Chuyển discrete integer ID thành farmer action list.

    Args:
        action_id: Integer trong khoảng [0, N_FARMER_ACTIONS).

    Returns:
        Farmer action list, ví dụ ["WATER"], ["PLANT", "WHEAT"].
    """
    if 0 <= action_id < N_FARMER_ACTIONS:
        return FARMER_ACTIONS[action_id]
    return ["PASS"]


def print_action_table() -> None:
    """In bảng mapping action ID ↔ action để kiểm tra."""
    print(f"{'ID':>3}  {'Action':}")
    print("─" * 30)
    for i, a in enumerate(FARMER_ACTIONS):
        print(f"  {i:>2}  {a}")


if __name__ == "__main__":
    print_action_table()
    print(f"\nTotal: {N_FARMER_ACTIONS} discrete farmer actions")
