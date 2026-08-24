"""
analysis/wasted_action_counter.py — Đếm wasted/invalid farmer actions.

Định nghĩa wasted_action (từ source code kaggriculture.py dòng 312-530):
  Một farmer action là "wasted" (no-op) khi:
    1. WATER   — đứng trên ô không phải PLANT, HOẶC tile.watered_today=True
    2. HARVEST — đứng trên ô không có yield_units > 0, HOẶC cây chưa đủ tuổi
    3. PLANT   — đứng trên ô đã có tile (không phải None), HOẶC không có seed
    4. DIG     — đứng trên ô None (không có gì để đào)
    5. DROP    — đứng trên ô không kề shed, HOẶC inventory trống
    6. NORTH/SOUTH/EAST/WEST — đi ra ngoài bảng (0..9)

  Không tính PASS (luôn hợp lệ).
  Không tính lệnh market (không thể đo từ obs dễ dàng).

Cách đo: wrap agent function, sau mỗi turn kiểm tra obs trước + action sau
để xác định có wasted hay không.
"""

from __future__ import annotations
import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger("kaggriculture.wasted_counter")

BOARD_SIZE = 10

# Shed-access tiles (boardSize=10)
SHED_TILES_SET = {(4, 4), (5, 4), (4, 5), (5, 5)}


def _safe_get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _get_tile(obs: Any, player: int, x: int, y: int) -> Any:
    """Lấy tile tại (x, y) từ obs."""
    try:
        farms = _safe_get(obs, "farms", [])
        if hasattr(farms, "__iter__") and not isinstance(farms, (str, dict)):
            farms = list(farms)
        if len(farms) <= player:
            return None
        farm = farms[player]
        tiles = _safe_get(farm, "tiles", [])
        if hasattr(tiles, "__iter__") and not isinstance(tiles, (str, dict)):
            tiles = list(tiles)
        row = list(tiles[y]) if hasattr(tiles[y], "__iter__") else []
        tile = row[x]
        # Convert to dict nếu cần
        if isinstance(tile, dict):
            return tile
        if hasattr(tile, "__dict__"):
            return vars(tile)
        return tile
    except (IndexError, TypeError, AttributeError):
        return None


def _farmer_pos(obs: Any, player: int) -> Optional[Tuple[int, int]]:
    """Lấy vị trí farmer từ obs."""
    try:
        farms = list(_safe_get(obs, "farms", []))
        farm = farms[player]
        pos = _safe_get(farm, "farmer", [4, 4])
        if hasattr(pos, "__iter__"):
            pos = list(pos)
        return (int(pos[0]), int(pos[1]))
    except Exception:
        return None


def _farmer_inventory(obs: Any, player: int) -> Dict[str, int]:
    """Lấy inventory của farmer từ obs."""
    try:
        priv = _safe_get(obs, "private", {})
        if not isinstance(priv, dict):
            priv = vars(priv) if hasattr(priv, "__dict__") else {}
        invs = priv.get("inventories", [{}])
        if hasattr(invs, "__iter__"):
            invs = list(invs)
        if not invs:
            return {}
        inv = invs[0]
        if isinstance(inv, dict):
            return inv
        return vars(inv) if hasattr(inv, "__dict__") else {}
    except Exception:
        return {}


def _seeds(obs: Any) -> Dict[str, int]:
    """Lấy seeds từ private obs."""
    try:
        priv = _safe_get(obs, "private", {})
        if not isinstance(priv, dict):
            priv = vars(priv) if hasattr(priv, "__dict__") else {}
        seeds = priv.get("seeds", {})
        if isinstance(seeds, dict):
            return seeds
        return vars(seeds) if hasattr(seeds, "__dict__") else {}
    except Exception:
        return {}


def is_wasted_action(obs: Any, action: List, player: int = 0) -> bool:
    """
    Kiểm tra xem farmer action có phải no-op (wasted) không.

    Args:
        obs:    Observation TRƯỚC khi action được thực hiện.
        action: Farmer action list (ví dụ ["WATER"], ["PLANT", "WHEAT"], ...).
        player: Player index (0 = our agent).

    Returns:
        True nếu action là no-op (wasted), False nếu hợp lệ.
    """
    if not action or not isinstance(action, list):
        return False

    op = action[0]

    if op == "PASS":
        return False  # PASS luôn hợp lệ

    pos = _farmer_pos(obs, player)
    if pos is None:
        return False

    fx, fy = pos

    if op in ("NORTH", "SOUTH", "EAST", "WEST"):
        dx, dy = {"NORTH": (0, -1), "SOUTH": (0, 1), "EAST": (1, 0), "WEST": (-1, 0)}[op]
        nx, ny = fx + dx, fy + dy
        if not (0 <= nx < BOARD_SIZE and 0 <= ny < BOARD_SIZE):
            return True  # Ra ngoài bảng → no-op
        return False

    # Các action dưới đây cần tile
    tile = _get_tile(obs, player, fx, fy)
    tile_dict = tile if isinstance(tile, dict) else {}
    tile_kind = tile_dict.get("kind") if isinstance(tile_dict, dict) else None

    if op == "WATER":
        # no-op nếu không phải PLANT tile
        if tile_kind != "PLANT":
            return True
        # no-op nếu đã tưới hôm nay
        if tile_dict.get("watered_today", False):
            return True
        return False

    if op == "HARVEST":
        # no-op nếu không có tile hoặc yield_units = 0
        if not isinstance(tile_dict, dict):
            return True
        if tile_dict.get("yield_units", 0) <= 0:
            return True
        return False

    if op == "PLANT":
        # no-op nếu tile không phải None (đã có gì đó)
        if tile is not None and tile != "LOCKED":
            return True
        # no-op nếu tile là LOCKED
        if tile == "LOCKED":
            return True
        # no-op nếu không có seed
        if len(action) < 2:
            return True
        crop = action[1]
        seeds = _seeds(obs)
        if seeds.get(crop, 0) <= 0:
            return True
        return False

    if op == "DIG":
        # no-op nếu tile là None
        if tile is None:
            return True
        # no-op nếu tile có animal (DIG không xóa animal)
        if isinstance(tile_dict, dict) and "animal" in tile_dict:
            return True
        return False

    if op == "DROP":
        # no-op nếu không kề shed
        if (fx, fy) not in SHED_TILES_SET:
            return True
        # no-op nếu inventory trống
        inv = _farmer_inventory(obs, player)
        if sum(inv.values()) <= 0:
            return True
        return False

    # Các action khác (FERTILIZE, FEED, BUILD_COOP, ...) — không tính wasted
    return False


class WastedActionCountingAgent:
    """
    Agent wrapper đếm wasted actions trong một episode.

    Usage:
        wrapped = WastedActionCountingAgent(base_agent_fn)
        env.run([wrapped, "random"])
        print(wrapped.wasted_count)
    """

    def __init__(self, base_fn: Callable, player: int = 0) -> None:
        """
        Args:
            base_fn: Agent function gốc (obs, config) -> action dict.
            player:  Player index của agent (0 để obs nhìn đúng farm).
        """
        self.base_fn = base_fn
        self.player = player
        self.wasted_count: int = 0
        self._last_obs: Any = None

    def reset(self) -> None:
        """Reset counter giữa episodes."""
        self.wasted_count = 0
        self._last_obs = None

    def __call__(self, obs: Any, config: Any = None) -> Dict:
        action = self.base_fn(obs, config)
        farmer_action = action.get("farmer", ["PASS"]) if isinstance(action, dict) else ["PASS"]

        if is_wasted_action(obs, farmer_action, self.player):
            self.wasted_count += 1
            logger.debug(
                "Wasted action #%d: %s at step=%s",
                self.wasted_count,
                farmer_action,
                _safe_get(obs, "step", "?"),
            )

        return action
