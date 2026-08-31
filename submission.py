"""
Kaggriculture Competition Submission
Agent: Planner (Economic Optimization & Livestock Management - Goose Only)
Self-contained submission file for Kaggle Environments.
"""
from __future__ import annotations

import logging
import math
import random
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("kaggriculture.agent")
logger.setLevel(logging.WARNING)


# ============================================================================
# 1. STATE & DATA STRUCTURES
# ============================================================================
"""
agent/state.py — Parse observation thành GameState object có field rõ ràng.

Xác nhận từ source code kaggriculture.py:
  - obs.farms[i]: money, tiles (10×10), farmer [x,y], hands, unlocked_quadrants, hires_today
  - obs.private: shed {item: int}, seeds {crop: int}, inventories [{item: int}]
  - obs.market: inventory {item: int}, prices {item: int}
  - obs.town: unlocked_shops [str]
  - obs.day, obs.hour, obs.step, obs.player
"""



# ─── Constants (từ source code kaggriculture.py) ────────────────────────────
CROPS = {
    "WHEAT":      {"seed": 10,  "first_yield_day": 2,  "max_yield_day": 4,  "interval": 0, "max_yield": 6, "ongoing": False},
    "CARROT":     {"seed": 20,  "first_yield_day": 2,  "max_yield_day": 3,  "interval": 0, "max_yield": 4, "ongoing": False},
    "TOMATO":     {"seed": 50,  "first_yield_day": 8,  "max_yield_day": 8,  "interval": 1, "max_yield": 4, "ongoing": True},
    "STRAWBERRY": {"seed": 100, "first_yield_day": 10, "max_yield_day": 10, "interval": 2, "max_yield": 4, "ongoing": True},
    "MELON":      {"seed": 80,  "first_yield_day": 10, "max_yield_day": 12, "interval": 0, "max_yield": 6, "ongoing": False},
}

ANIMALS = {
    "GOOSE": {"cost": 300, "structure": "COOP",    "first_yield_day": 4, "interval": 1, "max_held": 4, "product": "EGG"},
    "COW":   {"cost": 400, "structure": "PASTURE", "first_yield_day": 8, "interval": 2, "max_held": 6, "product": "MILK"},
    "SHEEP": {"cost": 500, "structure": "PASTURE", "first_yield_day": 6, "interval": 3, "max_held": 6, "product": "WOOL"},
}

PRODUCTS = ["WHEAT", "CARROT", "TOMATO", "STRAWBERRY", "MELON", "EGG", "MILK", "WOOL", "FERTILIZER"]
BOARD_SIZE = 10
HALF = BOARD_SIZE // 2  # 5

# Shed-access tiles (boardSize=10): (4,4),(5,4),(4,5),(5,5) = inner 4 corners
SHED_TILES: List[Tuple[int, int]] = [
    (HALF - 1, HALF - 1),  # (4, 4)
    (HALF,     HALF - 1),  # (5, 4)
    (HALF - 1, HALF),      # (4, 5)
    (HALF,     HALF),      # (5, 5)
]
SHED_TILES_SET = set(SHED_TILES)

# Farmer default spawn = first NW shed-access tile = (4,4)
FARMER_DEFAULT_SPAWN: Tuple[int, int] = (4, 4)


def _safe_get(obj: Any, key: str, default: Any = None) -> Any:
    """Lấy field từ dict hoặc object một cách an toàn."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _to_dict(obj: Any) -> Any:
    """Chuyển Namespace/AttrDict về plain dict/list."""
    if obj is None:
        return None
    if isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, (list, tuple)):
        return [_to_dict(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _to_dict(v) for k, v in obj.items()}
    if hasattr(obj, "__dict__"):
        return {k: _to_dict(v) for k, v in vars(obj).items()}
    return obj


# ─── Tile wrappers ────────────────────────────────────────────────────────────

@dataclass
class PlantTile:
    """Ô đất có cây đang trồng."""
    crop: str
    planted_day: int
    watered_today: bool
    consecutive_unwatered: int
    yield_units: int
    max_lifespan_step: int
    fertilized_until_day: int

    @classmethod
    def from_dict(cls, d: Dict) -> "PlantTile":
        return cls(
            crop=d["crop"],
            planted_day=d["planted_day"],
            watered_today=d.get("watered_today", False),
            consecutive_unwatered=d.get("consecutive_unwatered", 0),
            yield_units=d.get("yield_units", 0),
            max_lifespan_step=d.get("max_lifespan_step", -1),
            fertilized_until_day=d.get("fertilized_until_day", -1),
        )

    def needs_water(self) -> bool:
        """Cần tưới hôm nay không?"""
        return not self.watered_today

    def ready_to_harvest(self, current_day: int) -> bool:
        """Sẵn sàng thu hoạch chưa?"""
        cd = CROPS.get(self.crop, {})
        return (
            self.yield_units > 0
            and current_day - self.planted_day >= cd.get("first_yield_day", 0)
        )

    def is_in_bonus_window(self, current_day: int) -> bool:
        """Có nằm trong khung thưởng tưới nước không (cho one-time crops)?"""
        cd = CROPS.get(self.crop, {})
        if cd.get("ongoing"):
            return False
        age = current_day - self.planted_day
        window_start = (cd["max_yield_day"] + 1) // 2
        return window_start <= age <= cd["max_yield_day"]

    def days_until_harvest(self, current_day: int) -> int:
        """Ước tính số ngày còn lại đến lần thu hoạch đầu tiên."""
        cd = CROPS.get(self.crop, {})
        age = current_day - self.planted_day
        remaining = max(0, cd.get("first_yield_day", 0) - age)
        return remaining


@dataclass
class WeedTile:
    """Ô đất có cỏ dại."""
    pass


@dataclass
class AnimalTile:
    """Ô đất có cấu trúc (COOP/PASTURE) và có thể có động vật."""
    kind: str           # "COOP" hoặc "PASTURE"
    animal: Optional[str] = None
    placed_day: int = 0
    yield_units: int = 0
    fed_today: bool = False
    consecutive_unfed: int = 0
    cared_today: bool = False
    fertilizer_available: bool = False
    pending_care_bonus: int = 0

    @classmethod
    def from_dict(cls, d: Dict) -> "AnimalTile":
        return cls(
            kind=d.get("kind", "COOP"),
            animal=d.get("animal"),
            placed_day=d.get("placed_day", 0),
            yield_units=d.get("yield_units", 0),
            fed_today=d.get("fed_today", False),
            consecutive_unfed=d.get("consecutive_unfed", 0),
            cared_today=d.get("cared_today", False),
            fertilizer_available=d.get("fertilizer_available", False),
            pending_care_bonus=d.get("pending_care_bonus", 0),
        )

    def needs_feed(self) -> bool:
        return bool(self.animal) and not self.fed_today

    def ready_to_harvest(self, current_day: int) -> bool:
        if not self.animal:
            return False
        a = ANIMALS.get(self.animal, {})
        return (
            self.yield_units > 0
            and current_day - self.placed_day >= a.get("first_yield_day", 0)
        )


# ─── Farm wrapper ─────────────────────────────────────────────────────────────

@dataclass
class FarmState:
    """Trạng thái một farm (public — cả đối thủ đều có thể thấy)."""
    money: float
    tiles: List[List[Any]]           # parsed PlantTile / WeedTile / AnimalTile / None / "LOCKED"
    farmer_pos: Tuple[int, int]      # (x, y)
    hands_pos: List[Tuple[int, int]]
    unlocked_quadrants: List[str]
    hires_today: int

    @classmethod
    def from_dict(cls, d: Dict) -> "FarmState":
        raw_tiles = d.get("tiles", [])
        parsed_tiles = []
        for row in raw_tiles:
            parsed_row = []
            for tile in row:
                parsed_row.append(cls._parse_tile(tile))
            parsed_tiles.append(parsed_row)
        farmer = tuple(d.get("farmer", [4, 4]))
        hands = [tuple(h) for h in d.get("hands", [])]
        return cls(
            money=float(d.get("money", 0)),
            tiles=parsed_tiles,
            farmer_pos=farmer,
            hands_pos=hands,
            unlocked_quadrants=d.get("unlocked_quadrants", ["NW"]),
            hires_today=d.get("hires_today", 0),
        )

    @staticmethod
    def _parse_tile(tile: Any) -> Any:
        if tile is None:
            return None
        if tile == "LOCKED":
            return "LOCKED"
        if not isinstance(tile, dict):
            return None
        kind = tile.get("kind")
        if kind == "PLANT":
            return PlantTile.from_dict(tile)
        if kind == "WEED":
            return WeedTile()
        if kind in ("COOP", "PASTURE"):
            return AnimalTile.from_dict(tile)
        return None

    def get_tile(self, x: int, y: int) -> Any:
        """Lấy tile tại (x, y). y là row, x là column."""
        if 0 <= y < len(self.tiles) and 0 <= x < len(self.tiles[y]):
            return self.tiles[y][x]
        return None

    def all_plant_positions(self) -> List[Tuple[Tuple[int, int], PlantTile]]:
        """Tất cả vị trí có cây trồng."""
        result = []
        for y, row in enumerate(self.tiles):
            for x, tile in enumerate(row):
                if isinstance(tile, PlantTile):
                    result.append(((x, y), tile))
        return result

    def empty_unlocked_positions(self) -> List[Tuple[int, int]]:
        """Tất cả ô trống và đã mở khóa (không phải shed)."""
        result = []
        for y, row in enumerate(self.tiles):
            for x, tile in enumerate(row):
                if tile is None and (x, y) not in SHED_TILES_SET:
                    result.append((x, y))
        return result

    def weed_positions(self) -> List[Tuple[int, int]]:
        """Tất cả ô có cỏ dại."""
        result = []
        for y, row in enumerate(self.tiles):
            for x, tile in enumerate(row):
                if isinstance(tile, WeedTile):
                    result.append((x, y))
        return result

    def animal_positions(self) -> List[Tuple[Tuple[int, int], AnimalTile]]:
        """Tất cả vị trí có cấu trúc động vật."""
        result = []
        for y, row in enumerate(self.tiles):
            for x, tile in enumerate(row):
                if isinstance(tile, AnimalTile):
                    result.append(((x, y), tile))
        return result

    def can_expand(self) -> bool:
        """Có thể mua thêm đất không?"""
        return len(self.unlocked_quadrants) < 4


@dataclass
class PrivateState:
    """Trạng thái riêng tư của player."""
    shed: Dict[str, int]
    seeds: Dict[str, int]
    inventories: List[Dict[str, int]]

    @classmethod
    def from_dict(cls, d: Dict) -> "PrivateState":
        return cls(
            shed=dict(d.get("shed", {})),
            seeds=dict(d.get("seeds", {})),
            inventories=[dict(inv) for inv in d.get("inventories", [{}])],
        )

    def farmer_inventory(self) -> Dict[str, int]:
        """Inventory của farmer chính (index 0)."""
        if self.inventories:
            return self.inventories[0]
        return {}

    def shed_total(self) -> int:
        """Tổng số items trong shed."""
        return sum(self.shed.values())

    def has_seed(self, crop: str) -> bool:
        return self.seeds.get(crop, 0) > 0

    def seed_count(self, crop: str) -> int:
        return self.seeds.get(crop, 0)


@dataclass
class MarketState:
    """Trạng thái thị trường."""
    inventory: Dict[str, int]
    prices: Dict[str, int]

    @classmethod
    def from_dict(cls, d: Dict) -> "MarketState":
        return cls(
            inventory=dict(d.get("inventory", {})),
            prices=dict(d.get("prices", {})),
        )

    def sell_price(self, item: str) -> int:
        return self.prices.get(item, 0)


@dataclass
class GameState:
    """
    Trạng thái game đầy đủ, parsed từ obs.

    Attributes:
        step:     Turn hiện tại (0-indexed).
        day:      Ngày hiện tại (0-indexed, 0..29).
        hour:     Turn trong ngày (0-indexed, 0..23).
        player:   Player index của agent này (0 hoặc 1).
        my_farm:  FarmState của player này.
        opp_farm: FarmState của đối thủ.
        private:  PrivateState (shed, seeds, inventories).
        market:   MarketState.
        town_shops: Danh sách cửa hàng đã mở.
    """
    step: int
    day: int
    hour: int
    player: int
    my_farm: FarmState
    opp_farm: FarmState
    private: PrivateState
    market: MarketState
    town_shops: List[str]

    @classmethod
    def from_obs(cls, obs: Any) -> "GameState":
        """
        Tạo GameState từ observation object của kaggle-environments.

        Args:
            obs: dict hoặc Namespace từ env.

        Returns:
            GameState instance.
        """
        step   = int(_safe_get(obs, "step", 0))
        day    = int(_safe_get(obs, "day", 0))
        hour   = int(_safe_get(obs, "hour", 0))
        player = int(_safe_get(obs, "player", 0))

        farms_raw = _safe_get(obs, "farms", [])
        if not isinstance(farms_raw, list):
            farms_raw = _to_dict(farms_raw) or []

        farms_raw = [_to_dict(f) for f in farms_raw]
        num_farms = len(farms_raw)

        my_farm_raw  = farms_raw[player]  if player < num_farms else {}
        opp_idx = 1 - player
        opp_farm_raw = farms_raw[opp_idx] if opp_idx < num_farms else {}

        private_raw = _safe_get(obs, "private", {})
        if not isinstance(private_raw, dict):
            private_raw = _to_dict(private_raw) or {}

        market_raw = _safe_get(obs, "market", {})
        if not isinstance(market_raw, dict):
            market_raw = _to_dict(market_raw) or {}

        town_raw = _safe_get(obs, "town", {})
        if not isinstance(town_raw, dict):
            town_raw = _to_dict(town_raw) or {}

        return cls(
            step=step,
            day=day,
            hour=hour,
            player=player,
            my_farm=FarmState.from_dict(my_farm_raw),
            opp_farm=FarmState.from_dict(opp_farm_raw),
            private=PrivateState.from_dict(private_raw),
            market=MarketState.from_dict(market_raw),
            town_shops=list(town_raw.get("unlocked_shops", [])),
        )

    @property
    def money(self) -> float:
        return self.my_farm.money

    @property
    def farmer_pos(self) -> Tuple[int, int]:
        return self.my_farm.farmer_pos

    @property
    def turns_left(self) -> int:
        """Số turns còn lại trong game."""
        return max(0, 720 - self.step)

    @property
    def days_left(self) -> int:
        """Số ngày còn lại."""
        return max(0, 30 - self.day)

    def is_last_day(self) -> bool:
        return self.day >= 28

    def is_shed_adjacent(self, pos: Tuple[int, int]) -> bool:
        return pos in SHED_TILES_SET

# ============================================================================
# 2. PATHFINDING & BFS
# ============================================================================
"""
agent/pathfinding.py — BFS tìm đường ngắn nhất trên bản đồ 10×10.

- Farmer có thể đi qua LOCKED tiles (nhưng không thể thực hiện tile actions ở đó).
- Chỉ 4 hướng: NORTH, SOUTH, EAST, WEST.
- Sơ đồ: tiles[y][x], y tăng xuống (SOUTH), x tăng sang phải (EAST).
"""




# Tên action → (dx, dy)  — từ source code: NORTH=(0,-1), SOUTH=(0,1), EAST=(1,0), WEST=(-1,0)
MOVES: Dict[str, Tuple[int, int]] = {
    "NORTH": (0, -1),
    "SOUTH": (0,  1),
    "EAST":  (1,  0),
    "WEST":  (-1, 0),
}


def bfs_path(
    start: Tuple[int, int],
    goal: Tuple[int, int],
    board_size: int = BOARD_SIZE,
) -> Optional[List[str]]:
    """
    Tìm đường ngắn nhất từ start đến goal bằng BFS.

    Farmer được phép đi qua mọi tile (kể cả LOCKED) — từ source:
    "Movement onto LOCKED tiles is allowed".

    Args:
        start:      (x, y) điểm xuất phát.
        goal:       (x, y) điểm đích.
        board_size: Kích thước bản đồ (mặc định 10).

    Returns:
        List[str] danh sách action di chuyển, hoặc None nếu không tìm được.
        Nếu start == goal, trả về [].
    """
    if start == goal:
        return []

    visited: set = {start}
    # Queue: (current_pos, path_so_far)
    queue: deque = deque([(start, [])])

    while queue:
        (cx, cy), path = queue.popleft()

        for action, (dx, dy) in MOVES.items():
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < board_size and 0 <= ny < board_size):
                continue
            npos = (nx, ny)
            if npos in visited:
                continue
            new_path = path + [action]
            if npos == goal:
                return new_path
            visited.add(npos)
            queue.append((npos, new_path))

    logger.debug("BFS: không tìm được đường từ %s đến %s", start, goal)
    return None


def next_step_toward(
    start: Tuple[int, int],
    goal: Tuple[int, int],
    board_size: int = BOARD_SIZE,
) -> Optional[str]:
    """
    Trả về action đầu tiên cần thực hiện để đi từ start đến goal.

    Args:
        start:      (x, y) vị trí hiện tại.
        goal:       (x, y) vị trí đích.
        board_size: Kích thước bản đồ.

    Returns:
        Tên action ("NORTH"/"SOUTH"/"EAST"/"WEST"), hoặc None nếu không tìm được,
        hoặc "PASS" nếu đã ở đích.
    """
    if start == goal:
        return "PASS"
    path = bfs_path(start, goal, board_size)
    if path:
        return path[0]
    return None


def nearest_target(
    start: Tuple[int, int],
    targets: List[Tuple[int, int]],
    board_size: int = BOARD_SIZE,
) -> Optional[Tuple[Tuple[int, int], List[str]]]:
    """
    Tìm target gần nhất (Manhattan distance) và đường đi đến đó.

    Args:
        start:   Vị trí hiện tại.
        targets: Danh sách các vị trí đích có thể.

    Returns:
        (target_pos, path) hoặc None nếu không có target.
    """
    if not targets:
        return None

    # Sắp xếp theo Manhattan distance trước để BFS ưu tiên target gần nhất
    sorted_targets = sorted(
        targets,
        key=lambda t: abs(t[0] - start[0]) + abs(t[1] - start[1])
    )

    for target in sorted_targets:
        path = bfs_path(start, target, board_size)
        if path is not None:
            return (target, path)

    return None


def manhattan_distance(a: Tuple[int, int], b: Tuple[int, int]) -> int:
    """Khoảng cách Manhattan giữa 2 điểm."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

# ============================================================================
# 3. DYNAMIC PRICE TRACKER
# ============================================================================
"""
agent/price_tracker.py — Theo dõi lịch sử giá thị trường và tính trend.

Xác nhận từ source code: thị trường CÓ giá động (dynamic pricing).
  - price(inventory) = phi tuyến theo tồn kho
  - Bán nhiều → inventory tăng → giá giảm
  - Town/shops hút hàng → inventory giảm → giá tăng

Tracker này ghi lại giá theo turn và tính:
  - Trend (giá đang tăng hay giảm?)
  - Volatility (giá biến động nhiều không?)
  - Gợi ý bán hay tích trữ
"""




# Số turn gần nhất để tính trend
TREND_WINDOW = 24   # 1 ngày
MAX_HISTORY  = 120  # Giữ tối đa 5 ngày


class PriceTracker:
    """
    Theo dõi lịch sử giá và tính trend/volatility.

    Attributes:
        history: {item: deque[(step, price)]} — lịch sử giá từng sản phẩm.
    """

    def __init__(self) -> None:
        self.history: Dict[str, deque] = {
            item: deque(maxlen=MAX_HISTORY)
            for item in PRODUCTS
        }
        self._last_step: int = -1

    def update(self, state: Any) -> None:
        """
        Cập nhật giá từ GameState hoặc raw obs.

        Args:
            state: GameState hoặc raw obs dict/object chứa market.prices.
        """
        if hasattr(state, "step") and hasattr(state, "market"):
            step = state.step
            m = state.market
            prices = m.prices if hasattr(m, "prices") else (m.get("prices", {}) if isinstance(m, dict) else {})
        elif isinstance(state, dict):
            step = state.get("step", 0)
            m = state.get("market", {})
            prices = m.get("prices", {}) if isinstance(m, dict) else getattr(m, "prices", {})
        else:
            step = getattr(state, "step", 0) or 0
            m = getattr(state, "market", {}) or {}
            prices = getattr(m, "prices", {}) if hasattr(m, "prices") else (m.get("prices", {}) if isinstance(m, dict) else {})

        if step == self._last_step:
            return  # Tránh cập nhật 2 lần cùng turn
        self._last_step = step

        if isinstance(prices, dict):
            for item, price in prices.items():
                if item in self.history and price is not None:
                    self.history[item].append((step, int(price)))

    def current_price(self, item: str, state: Any) -> int:
        """Giá hiện tại (từ obs/state, không từ history)."""
        if hasattr(state, "market"):
            m = state.market
            prices = m.prices if hasattr(m, "prices") else (m.get("prices", {}) if isinstance(m, dict) else {})
        elif isinstance(state, dict):
            m = state.get("market", {})
            prices = m.get("prices", {}) if isinstance(m, dict) else getattr(m, "prices", {})
        else:
            prices = {}
        return int(prices.get(item, 0)) if isinstance(prices, dict) else 0

    def price_trend(
        self,
        item: str,
        window: int = TREND_WINDOW,
    ) -> float:
        """
        Tính xu hướng giá trong `window` bước gần nhất.

        Returns:
            Dương = giá đang tăng ($/turn),
            Âm    = giá đang giảm,
            0     = không đủ dữ liệu.
        """
        hist = self.history.get(item, deque())
        if len(hist) < 2:
            return 0.0

        # Lấy window bước cuối
        recent = list(hist)[-min(window, len(hist)):]
        if len(recent) < 2:
            return 0.0

        # Simple linear trend: (price_last - price_first) / n_steps
        price_first = recent[0][1]
        price_last  = recent[-1][1]
        n_steps     = recent[-1][0] - recent[0][0]
        if n_steps == 0:
            return 0.0
        return (price_last - price_first) / n_steps

    def price_volatility(
        self,
        item: str,
        window: int = TREND_WINDOW,
    ) -> float:
        """
        Tính độ biến động giá (std dev / mean).

        Returns:
            Volatility ratio (0 = ổn định, >0.1 = biến động nhiều).
        """
        hist = self.history.get(item, deque())
        recent = list(hist)[-min(window, len(hist)):]
        if len(recent) < 3:
            return 0.0

        prices = [p for _, p in recent]
        mean = sum(prices) / len(prices)
        if mean == 0:
            return 0.0
        variance = sum((p - mean) ** 2 for p in prices) / len(prices)
        std = variance ** 0.5
        return std / mean

    def should_sell_now(
        self,
        item: str,
        state: GameState,
        threshold_trend: float = -0.05,
    ) -> bool:
        """
        Gợi ý bán ngay không (dựa trên trend).

        Logic:
          - Bán ngay nếu giá đang GIẢM (trend âm) → tránh bán rẻ hơn
          - Bán ngay nếu còn < 5 ngày (cuối game)
          - Bán ngay nếu giá hiện tại > base price
          - Giữ nếu giá đang TĂNG và còn nhiều thời gian

        Args:
            threshold_trend: Ngưỡng trend âm để trigger bán.
        """
        if state.days_left <= 5:
            return True  # Cuối game: bán tất cả

        trend = self.price_trend(item)
        current = self.current_price(item, state)

        # Giá đang giảm → bán ngay
        if trend < threshold_trend:
            return True

        # Giá đang tăng và còn nhiều ngày → giữ (nhưng max 1 ngày)
        if trend > 0.05 and state.days_left > 10:
            return False

        return True  # Default: bán

    def best_item_to_sell(
        self,
        state: GameState,
        available_items: Dict[str, int],
    ) -> Optional[str]:
        """
        Chọn loại hàng tốt nhất để bán trong lượt này.

        Args:
            available_items: {item: quantity} trong shed.

        Returns:
            Tên item nên bán trước, hoặc None.
        """
        if not available_items:
            return None

        # Sắp xếp theo (trend > 0 → hold, giá cao → bán trước)
        def sell_score(item: str) -> float:
            current = self.current_price(item, state)
            trend = self.price_trend(item)
            # Điểm cao = nên bán: giá cao, trend âm (sắp giảm)
            return current - trend * 10

        candidates = [item for item, qty in available_items.items() if qty > 0]
        if not candidates:
            return None
        return max(candidates, key=sell_score)

    def price_summary(self, state: GameState) -> str:
        """Tóm tắt giá thị trường hiện tại để debug."""
        lines = []
        for item in ["WHEAT", "CARROT", "TOMATO", "MELON", "STRAWBERRY"]:
            price = self.current_price(item, state)
            trend = self.price_trend(item)
            arrow = "↑" if trend > 0.01 else ("↓" if trend < -0.01 else "→")
            lines.append(f"{item[:4]}=${price}{arrow}")
        return " | ".join(lines)

    def stats_for_item(self, item: str) -> Dict:
        """Thống kê lịch sử giá cho 1 sản phẩm."""
        hist = list(self.history.get(item, deque()))
        if not hist:
            return {}
        prices = [p for _, p in hist]
        return {
            "n_samples":  len(prices),
            "min_price":  min(prices),
            "max_price":  max(prices),
            "avg_price":  sum(prices) / len(prices),
            "trend_24":   self.price_trend(item, 24),
            "volatility": self.price_volatility(item),
        }

# ============================================================================
# 4. CROP MANAGER & ROI TABLE
# ============================================================================
"""
agent/crop_manager.py — Theo dõi và phân tích trạng thái cây trồng (v2).

Mở rộng từ v1:
  - Bảng ROI thực tế từ source code kaggriculture.py
  - Hàm expected_profit = expected_revenue - seed_cost - travel_cost
  - profit_per_day cho từng loại cây
  - Season phase awareness (early/mid/late)

Thông tin cây (từ source code, không đoán):
  WHEAT:      seed=10, first=2, max_yield_day=4, max_yield=6 (4 unferti), one-time
  CARROT:     seed=20, first=2, max_yield_day=3, max_yield=4 (3 unferti), one-time
  TOMATO:     seed=50, first=8, interval=1, max_yield=4, ongoing
  STRAWBERRY: seed=100, first=10, interval=2, max_yield=4, ongoing
  MELON:      seed=80, first=10, max_yield_day=12, max_yield=6, one-time
"""




# ─── Base market prices (từ source code MARKET_PARAMS) ───────────────────────
BASE_PRICES: Dict[str, int] = {
    "WHEAT": 25, "CARROT": 35, "TOMATO": 60,
    "STRAWBERRY": 120, "MELON": 250,
    "EGG": 50, "MILK": 160, "WOOL": 200, "FERTILIZER": 100,
}

# Mỗi watering action = 1 turn cost ≈ travel overhead
WATER_ACTION_COST_TURNS = 1
TURNS_PER_DAY = 24


@dataclass
class CropROI:
    """
    Thông số ROI của một loại cây — tính từ source code, không đoán.

    Giả định: tưới hàng ngày, không bón phân (conservative estimate),
    thu hoạch đúng thời điểm tối ưu.
    """
    crop: str
    seed_cost: int
    first_yield_day: int     # Ngày đầu tiên có thể thu hoạch
    max_yield_day: int       # Ngày đạt yield tối đa
    max_yield: int           # Số lượng tối đa (không phân bón)
    base_price: int          # Giá cơ sở từ source code
    ongoing: bool

    @property
    def days_to_occupy(self) -> int:
        """Số ngày chiếm dụng ô đất (đến khi thu hoạch xong)."""
        if self.ongoing:
            # Ongoing: chiếm mãi, nhưng tính đến khi hết max_yield
            return self.first_yield_day + self.max_yield
        return self.max_yield_day + 1  # +1 cho ngày thu hoạch

    @property
    def expected_revenue(self) -> float:
        """Doanh thu ước tính tại giá base (không phân bón)."""
        if self.ongoing:
            # 4 lần thu hoạch × base_price (mỗi lần 1 đơn vị, không fertilize)
            return self.max_yield * self.base_price
        else:
            # One-time: yield = max_yield nếu tưới đủ từ window_start
            # Window start = ceil(max_yield_day/2), mỗi ngày +1
            # Không bón phân: WHEAT=4, CARROT=3, MELON=6 (tính đúng từ README)
            unferti_yield = {
                "WHEAT": 4, "CARROT": 3, "MELON": 6,
            }.get(self.crop, self.max_yield)
            return unferti_yield * self.base_price

    @property
    def expected_profit(self) -> float:
        """Lợi nhuận ước tính = revenue - seed_cost."""
        return self.expected_revenue - self.seed_cost

    @property
    def profit_per_day(self) -> float:
        """Lợi nhuận trên mỗi ngày chiếm dụng ô đất."""
        days = max(1, self.days_to_occupy)
        return self.expected_profit / days

    def profit_per_day_at_price(self, current_price: int) -> float:
        """profit_per_day với giá thị trường thực tế hiện tại."""
        if self.ongoing:
            rev = self.max_yield * current_price
        else:
            unferti_yield = {"WHEAT": 4, "CARROT": 3, "MELON": 6}.get(self.crop, self.max_yield)
            rev = unferti_yield * current_price
        profit = rev - self.seed_cost
        return profit / max(1, self.days_to_occupy)

    def viable_at_day(self, current_day: int, days_left: int) -> bool:
        """Cây này có kịp thu hoạch ít nhất 1 lần không?"""
        days_needed = self.first_yield_day + 1
        return days_left >= days_needed


# ─── Build ROI table từ source code constants ────────────────────────────────
CROP_ROI_TABLE: Dict[str, CropROI] = {
    crop: CropROI(
        crop=crop,
        seed_cost=cd["seed"],
        first_yield_day=cd["first_yield_day"],
        max_yield_day=cd.get("max_yield_day", cd["first_yield_day"]),
        max_yield=cd["max_yield"],
        base_price=BASE_PRICES.get(crop, 0),
        ongoing=cd["ongoing"],
    )
    for crop, cd in CROPS.items()
}


@dataclass
class CropTask:
    """Một nhiệm vụ liên quan đến cây trồng."""
    action: str
    pos: Tuple[int, int]
    priority: int
    crop: Optional[str] = None
    reason: str = ""

    def __lt__(self, other: "CropTask") -> bool:
        return self.priority < other.priority


class CropManager:
    """
    Quản lý và phân tích trạng thái cây trồng (v2).

    Cung cấp:
    - Danh sách tile cần tưới, thu hoạch, dọn cỏ
    - ROI table từ source code thực tế
    - Gợi ý loại cây theo phase (early/mid/late)
    - Ước tính lợi nhuận với giá thị trường thực tế
    """

    PRIORITY_WATER       = 10
    PRIORITY_HARVEST     = 20
    PRIORITY_DIG         = 30
    PRIORITY_URGENT_WATER = 5   # Sắp thành cỏ

    def __init__(self) -> None:
        pass

    # ─── Core task generation ─────────────────────────────────────────────

    def get_tasks(self, state: GameState) -> List[CropTask]:
        """Phân tích farm và trả về danh sách nhiệm vụ."""
        tasks: List[CropTask] = []
        day = state.day

        for pos, tile in state.my_farm.all_plant_positions():
            if tile.needs_water():
                urgency = (
                    self.PRIORITY_URGENT_WATER
                    if tile.consecutive_unwatered >= 1
                    else self.PRIORITY_WATER
                )
                tasks.append(CropTask("WATER", pos, urgency,
                                      reason=f"unwatered={tile.consecutive_unwatered}"))

            if tile.ready_to_harvest(day):
                cd = CROPS.get(tile.crop, {})
                if cd.get("ongoing") or day - tile.planted_day >= cd.get("max_yield_day", 0):
                    tasks.append(CropTask("HARVEST", pos, self.PRIORITY_HARVEST,
                                          reason=f"yield={tile.yield_units}"))

        for wpos in state.my_farm.weed_positions():
            if wpos not in SHED_TILES_SET:
                tasks.append(CropTask("DIG", wpos, self.PRIORITY_DIG, reason="weed"))

        tasks.sort(key=lambda t: t.priority)
        return tasks

    def tiles_needing_water(
        self, state: GameState
    ) -> List[Tuple[Tuple[int, int], PlantTile]]:
        """Danh sách (pos, tile) cần tưới, sắp theo urgency."""
        result = []
        for pos, tile in state.my_farm.all_plant_positions():
            if tile.needs_water():
                result.append((pos, tile))
        result.sort(key=lambda x: -x[1].consecutive_unwatered)
        return result

    def tiles_ready_harvest(
        self, state: GameState
    ) -> List[Tuple[Tuple[int, int], PlantTile]]:
        """Danh sách (pos, tile) sẵn sàng thu hoạch."""
        result = []
        for pos, tile in state.my_farm.all_plant_positions():
            if tile.ready_to_harvest(state.day):
                cd = CROPS.get(tile.crop, {})
                if not cd.get("ongoing"):
                    if state.day - tile.planted_day >= cd.get("max_yield_day", 0):
                        result.append((pos, tile))
                else:
                    result.append((pos, tile))
        return result

    # ─── ROI Analysis ─────────────────────────────────────────────────────

    def print_roi_table(self) -> None:
        """In bảng ROI để debug/tham khảo."""
        print(f"\n{'─'*70}")
        print(f"{'Crop':<12} {'Seed':>6} {'Days':>5} {'Revenue':>8} {'Profit':>8} {'$/day':>7}")
        print(f"{'─'*70}")
        for crop, roi in sorted(CROP_ROI_TABLE.items(), key=lambda x: -x[1].profit_per_day):
            print(f"{crop:<12} {roi.seed_cost:>6} {roi.days_to_occupy:>5} "
                  f"{roi.expected_revenue:>8.0f} {roi.expected_profit:>8.0f} "
                  f"{roi.profit_per_day:>7.1f}")
        print(f"{'─'*70}")

    def ranked_crops_by_roi(
        self,
        state: GameState,
        available_only: bool = True,
    ) -> List[Tuple[str, float]]:
        """
        Xếp hạng cây trồng theo profit_per_day với giá thị trường thực tế.

        Args:
            state:          GameState hiện tại.
            available_only: Chỉ trả về cây còn seed và đủ thời gian.

        Returns:
            List[(crop_name, profit_per_day)] sắp xếp giảm dần.
        """
        results = []
        for crop, roi in CROP_ROI_TABLE.items():
            if available_only:
                if not state.private.has_seed(crop):
                    continue
                if not roi.viable_at_day(state.day, state.days_left):
                    continue
            current_price = state.market.prices.get(crop, roi.base_price)
            ppd = roi.profit_per_day_at_price(current_price)
            results.append((crop, ppd))

        results.sort(key=lambda x: -x[1])
        return results

    def best_crop_to_plant(self, state: GameState) -> Optional[str]:
        """
        Chọn loại cây tốt nhất để trồng (v2: dùng ROI thực tế + phase aware).

        Phase logic:
          - Early (day 0-9):  Ưu tiên cây nhanh (WHEAT, CARROT)
          - Mid (day 10-19):  Ưu tiên cây có ROI cao nhất
          - Late (day 20-29): CHỈ trồng cây kịp thu hoạch trước khi hết game
        """
        days_left = state.days_left
        private = state.private

        # Lọc cây còn seed
        has_seed = {crop for crop, cnt in private.seeds.items() if cnt > 0}
        if not has_seed:
            return None

        # Late game: filter chặt hơn
        if state.is_last_day():
            # Chỉ trồng cây kịp ít nhất 1 lần thu hoạch
            viable = [
                (c, ppd) for c, ppd in self.ranked_crops_by_roi(state)
                if c in has_seed and CROP_ROI_TABLE[c].viable_at_day(state.day, days_left)
                   and days_left >= CROPS[c]["first_yield_day"] + 1
            ]
        else:
            viable = [
                (c, ppd) for c, ppd in self.ranked_crops_by_roi(state)
                if c in has_seed
            ]

        if not viable:
            # Fallback: cây có first_yield_day ngắn nhất
            short_crops = sorted(
                [c for c in has_seed if CROP_ROI_TABLE[c].viable_at_day(state.day, days_left)],
                key=lambda c: CROPS[c]["first_yield_day"]
            )
            return short_crops[0] if short_crops else None

        return viable[0][0]

    def best_seed_to_buy(self, state: GameState) -> Optional[str]:
        """
        Chọn loại seed tốt nhất cần mua dựa trên ROI + giá thị trường.

        Returns:
            Tên cây, hoặc None nếu không nên mua.
        """
        if state.days_left < 5:
            return None

        # Xếp hạng TẤT CẢ cây theo ROI (không yêu cầu có seed)
        results = []
        for crop, roi in CROP_ROI_TABLE.items():
            if not roi.viable_at_day(state.day, state.days_left):
                continue
            current_price = state.market.prices.get(crop, roi.base_price)
            ppd = roi.profit_per_day_at_price(current_price)
            seed_cost = roi.seed_cost
            # Bỏ qua nếu không đủ tiền (với buffer $200)
            if state.money - seed_cost < 200:
                continue
            results.append((crop, ppd, seed_cost))

        if not results:
            return None

        # Ưu tiên cây có ROI cao nhất
        results.sort(key=lambda x: -x[1])
        return results[0][0]

    def opportunity_cost_analysis(self, state: GameState) -> Dict[str, float]:
        """
        Phân tích opportunity cost: mua seed ngay vs tích tiền mua đất.

        Returns:
            dict {"buy_seed_now": float, "save_for_land": float}
            Giá trị cao hơn = nên chọn phương án đó.
        """
        days_left = state.days_left
        money = state.money

        # Giá trị nếu mua seed ngay và trồng
        best_crop = self.best_seed_to_buy(state)
        buy_seed_value = 0.0
        if best_crop:
            roi = CROP_ROI_TABLE[best_crop]
            current_price = state.market.prices.get(best_crop, roi.base_price)
            buy_seed_value = roi.profit_per_day_at_price(current_price) * days_left

        # Giá trị nếu mua đất (tăng số ô canh tác)
        # Chỉ có ý nghĩa khi đất canh tác thực sự sắp hết (< 5 ô trống)
        n_extra = len(state.my_farm.unlocked_quadrants) - 1
        LAND_PRICES = [1000, 2000, 4000]
        empty_tiles = len(state.my_farm.empty_unlocked_positions())
        save_for_land_value = 0.0
        
        # Chỉ cân nhắc mua đất nếu còn dưới 5 ô trống và còn đủ ngày thu hoạch
        if empty_tiles < 5 and n_extra < len(LAND_PRICES) and days_left > 12:
            land_cost = LAND_PRICES[n_extra]
            if money >= land_cost:
                # 25 ô × profit_per_day
                avg_ppd = sum(r.profit_per_day for r in CROP_ROI_TABLE.values()) / len(CROP_ROI_TABLE)
                save_for_land_value = min(10, 25 - empty_tiles) * avg_ppd * max(0, days_left - 3)

        return {
            "buy_seed_now": buy_seed_value,
            "save_for_land": save_for_land_value,
        }

    # ─── Season Planning ──────────────────────────────────────────────────

    def game_phase(self, state: GameState) -> str:
        """
        Xác định phase hiện tại của game.

        Returns:
            "early"  (day 0-9)
            "mid"    (day 10-19)
            "late"   (day 20-29)
        """
        if state.day < 10:
            return "early"
        if state.day < 20:
            return "mid"
        return "late"

    def season_strategy(self, state: GameState) -> Dict:
        """
        Trả về gợi ý chiến lược theo phase.

        Returns:
            dict với các flag: prefer_fast_crops, can_buy_land,
                               harvest_aggressively, sell_all_now
        """
        phase = self.game_phase(state)
        return {
            "phase": phase,
            "prefer_fast_crops":     phase in ("early", "late"),
            "can_buy_land":          phase == "early" and state.days_left > 18,
            "harvest_aggressively":  phase == "late",
            "sell_all_now":          state.days_left <= 3,
            "target_crop":           self.best_crop_to_plant(state),
        }

    # ─── Helpers ─────────────────────────────────────────────────────────

    def estimate_profit(self, crop: str, state: GameState) -> float:
        """Lợi nhuận ước tính với giá thị trường hiện tại."""
        roi = CROP_ROI_TABLE.get(crop)
        if not roi:
            return 0.0
        current_price = state.market.prices.get(crop, roi.base_price)
        if roi.ongoing:
            return roi.max_yield * current_price - roi.seed_cost
        unferti = {"WHEAT": 4, "CARROT": 3, "MELON": 6}.get(crop, roi.max_yield)
        return unferti * current_price - roi.seed_cost

    def count_planted(self, state: GameState) -> int:
        return len(state.my_farm.all_plant_positions())

    def count_empty(self, state: GameState) -> int:
        return len(state.my_farm.empty_unlocked_positions())

# ============================================================================
# 5. LIVESTOCK MANAGER & ANIMAL ROI TABLE
# ============================================================================
"""
agent/livestock_manager.py — Theo dõi và phân tích trạng thái chăn nuôi.

Tương tự crop_manager.py nhưng cho livestock.

Thông tin động vật (từ source code kaggriculture.py dòng 19-23):
  GOOSE: cost=300, structure=COOP,    first_yield_day=4, interval=1, max_held=4, product=EGG
  COW:   cost=400, structure=PASTURE, first_yield_day=8, interval=2, max_held=6, product=MILK
  SHEEP: cost=500, structure=PASTURE, first_yield_day=6, interval=3, max_held=6, product=WOOL

Base prices (từ MARKET_PARAMS trong source code dòng 47-49):
  EGG:  base=50
  MILK: base=160
  WOOL: base=200

Lifecycle (từ _daily_refresh_animals() dòng 805-833):
  - Mỗi ngày: nếu fed_today=True → consecutive_unfed=0, nếu không → consecutive_unfed+=1
  - consecutive_unfed >= 2 → animal bỏ trốn (structure còn lại, không có animal)
  - Sản xuất: days_since_first = next_day - placed_day - first_yield_day
              nếu days_since_first >= 0 và days_since_first % interval == 0
              → yield_units += 1 (+ care bonus nếu cả fed và cared)
  - Care bonus: nếu cared_today AND fed_today → pending_care_bonus += 1
                pending_care_bonus được tiêu thụ vào production day tiếp theo (nếu fed)
  - fertilizer_available = True mỗi cuối ngày (nếu có animal)
  - fed_today, cared_today reset về False mỗi cuối ngày

Quy trình chăn nuôi:
  1. Mua animal qua market: [\"BUY_ANIMAL\", \"GOOSE\"/\"COW\"/\"SHEEP\", n]
     → animal vào private.shed (không phải seeds)
  2. Xây chuồng: [\"BUILD_COOP\"] hoặc [\"BUILD_PASTURE\"] trên tile trống
  3. PICKUP animal từ shed: [\"PICKUP\", \"GOOSE\"/\"COW\"/\"SHEEP\", 1]
     → vào farmer inventory
  4. PLACE animal: [\"PLACE\", \"GOOSE\"] khi đứng trên chuồng phù hợp chưa có animal
  5. Mỗi ngày: PICKUP WHEAT → đến tile → FEED (cần WHEAT trong inventory)
  6. Mỗi ngày: CARE (không cần vật dụng gì)
  7. Thu hoạch: HARVEST khi yield_units > 0 và age >= first_yield_day
  8. Thu phân: COLLECT_FERTILIZER khi fertilizer_available=True
"""




# ─── Base market prices (từ MARKET_PARAMS trong source code) ─────────────────
BASE_PRICES: Dict[str, int] = {
    "EGG": 50, "MILK": 160, "WOOL": 200,
}


@dataclass
class AnimalROI:
    """
    Thông số ROI của một loại động vật — tính từ source code thật.

    Giả định conservative: không CARE (không có care bonus).
    Thu hoạch mỗi interval ngày kể từ first_yield_day.
    Cần 1 WHEAT/ngày để duy trì.
    """
    animal: str
    cost: int               # Chi phí mua (market BUY_ANIMAL)
    structure: str          # "COOP" hoặc "PASTURE"
    first_yield_day: int    # Ngày đầu có sản phẩm (từ placed_day)
    interval: int           # Mỗi interval ngày cho 1 sản phẩm
    max_held: int           # Tối đa yield_units tích lũy
    product: str            # Sản phẩm: "EGG", "MILK", "WOOL"
    base_price: int         # Giá base từ MARKET_PARAMS

    @property
    def harvests_in_30_days(self) -> int:
        """Số lần thu hoạch trong 30 ngày (kể từ khi đặt)."""
        if self.interval <= 0:
            return 0
        available_days = 30 - self.first_yield_day
        if available_days <= 0:
            return 0
        return (available_days // self.interval) + 1

    def harvests_in_remaining(self, placed_day: int, current_day: int, days_left: int) -> int:
        """Số lần thu hoạch còn lại từ ngày hiện tại đến hết game."""
        if self.interval <= 0:
            return 0
        total_days = current_day + days_left
        # Ngày đầu tiên có sản phẩm
        first_prod_day = placed_day + self.first_yield_day
        # Ngày sản xuất tiếp theo (nếu đã bắt đầu)
        if total_days < first_prod_day:
            return 0
        days_since_first = total_days - first_prod_day
        return (days_since_first // self.interval) + 1

    @property
    def wheat_cost_per_day(self) -> int:
        """Chi phí WHEAT mỗi ngày (1 WHEAT = giá market ~$25 base)."""
        return 25  # Giá base WHEAT

    @property
    def expected_revenue_30d(self) -> float:
        """Doanh thu ước tính 30 ngày tại giá base."""
        return self.harvests_in_30_days * self.base_price

    @property
    def wheat_total_cost_30d(self) -> float:
        """Chi phí WHEAT 30 ngày."""
        return 30 * self.wheat_cost_per_day

    @property
    def expected_profit_30d(self) -> float:
        """Lợi nhuận 30 ngày = revenue - cost_mua - wheat_cost."""
        return self.expected_revenue_30d - self.cost - self.wheat_total_cost_30d

    @property
    def profit_per_day_30d(self) -> float:
        """Lợi nhuận trên ngày (conservative, 30-day window)."""
        return self.expected_profit_30d / 30.0

    def profit_per_day_at_price(self, current_price: int) -> float:
        """profit_per_day với giá thị trường thực tế."""
        revenue = self.harvests_in_30_days * current_price
        wheat_cost = 30 * self.wheat_cost_per_day
        profit = revenue - self.cost - wheat_cost
        return profit / 30.0

    def viable_at_day(self, current_day: int, days_left: int) -> bool:
        """Có đủ thời gian để thu hoạch ít nhất 1 lần không?"""
        return days_left > self.first_yield_day + 1  # +1 ngày buffer


# ─── Build ROI table từ source code constants ─────────────────────────────────
ANIMAL_ROI_TABLE: Dict[str, AnimalROI] = {
    animal: AnimalROI(
        animal=animal,
        cost=ad["cost"],
        structure=ad["structure"],
        first_yield_day=ad["first_yield_day"],
        interval=ad["interval"],
        max_held=ad["max_held"],
        product=ad["product"],
        base_price=BASE_PRICES.get(ad["product"], 50),
    )
    for animal, ad in ANIMALS.items()
}


@dataclass
class LivestockTask:
    """Một nhiệm vụ liên quan đến chăn nuôi."""
    action: str         # "FEED", "CARE", "HARVEST", "COLLECT_FERTILIZER", "PLACE", "PICKUP_WHEAT"
    pos: Tuple[int, int]
    priority: int
    animal: Optional[str] = None
    reason: str = ""

    def __lt__(self, other: "LivestockTask") -> bool:
        return self.priority < other.priority


class LivestockManager:
    """
    Quản lý và phân tích trạng thái chăn nuôi.

    Cung cấp:
    - Danh sách task: FEED (hàng ngày), CARE (hàng ngày), HARVEST, COLLECT_FERTILIZER
    - Theo dõi: đã cho ăn hôm nay chưa, đã chăm sóc chưa, có sản phẩm sẵn sàng chưa
    - ROI analysis: so sánh livestock vs crop theo cùng thang đo profit_per_day
    - Gợi ý: có nên mua animal, xây chuồng không
    """

    # Priority constants (ngang với crop, "duy trì sự sống" hàng ngày)
    PRIORITY_FEED        = 8    # Ngang WATER khẩn cấp — không feed 2 ngày → mất animal
    PRIORITY_CARE        = 15   # Sau WATER nhưng trước HARVEST (bonus tùy chọn)
    PRIORITY_HARVEST     = 20   # Ngang crop harvest
    PRIORITY_COLLECT_FERT = 35  # Sau DIG cỏ — phân bón là bonus, không khẩn cấp
    PRIORITY_PLACE       = 45   # Sau PLANT — thả animal vào chuồng
    PRIORITY_PICKUP_WHEAT = 7   # Trước FEED — cần pickup WHEAT trước khi feed

    def __init__(self) -> None:
        pass

    # ─── Core task generation ─────────────────────────────────────────────

    def get_tasks(self, state: GameState) -> List[LivestockTask]:
        """
        Phân tích farm và trả về danh sách task chăn nuôi.

        Task được tạo ra dựa trên trạng thái thực tế của từng animal tile.
        """
        tasks: List[LivestockTask] = []
        day = state.day
        farmer_inv = state.private.farmer_inventory()
        has_wheat_in_inv = farmer_inv.get("WHEAT", 0) > 0
        wheat_in_shed = state.private.shed.get("WHEAT", 0)

        for pos, tile in state.my_farm.animal_positions():
            if not tile.animal:
                # Chuồng trống — không cần làm gì trừ PLACE nếu có animal trong shed
                for animal_name in ANIMALS:
                    ad = ANIMALS[animal_name]
                    if ad["structure"] == tile.kind:
                        if state.private.shed.get(animal_name, 0) > 0:
                            tasks.append(LivestockTask(
                                "PLACE", pos, self.PRIORITY_PLACE,
                                animal=animal_name,
                                reason=f"{animal_name} in shed, {tile.kind} empty"
                            ))
                continue

            animal = tile.animal

            # Task FEED (ưu tiên cao — không feed 2 ngày liên tiếp → mất animal)
            if tile.needs_feed():
                if has_wheat_in_inv:
                    tasks.append(LivestockTask(
                        "FEED", pos, self.PRIORITY_FEED,
                        animal=animal,
                        reason=f"consecutive_unfed={tile.consecutive_unfed}"
                    ))
                elif wheat_in_shed > 0:
                    # Cần PICKUP WHEAT trước
                    tasks.append(LivestockTask(
                        "PICKUP_WHEAT", pos, self.PRIORITY_PICKUP_WHEAT,
                        animal=animal,
                        reason=f"need wheat from shed to feed {animal}"
                    ))
                else:
                    # Không có WHEAT nào → phải mua
                    logger.warning("No WHEAT available to feed %s at %s (consecutive_unfed=%d)",
                                   animal, pos, tile.consecutive_unfed)

            # Task CARE (tùy chọn nhưng tăng yield — không bắt buộc)
            if not tile.cared_today and tile.animal:
                tasks.append(LivestockTask(
                    "CARE", pos, self.PRIORITY_CARE,
                    animal=animal,
                    reason="care bonus for next production"
                ))

            # Task HARVEST (khi có sản phẩm và đủ ngày)
            if tile.ready_to_harvest(day):
                tasks.append(LivestockTask(
                    "HARVEST", pos, self.PRIORITY_HARVEST,
                    animal=animal,
                    reason=f"yield_units={tile.yield_units}"
                ))

            # Task COLLECT_FERTILIZER (bonus — thu phân)
            if tile.fertilizer_available:
                tasks.append(LivestockTask(
                    "COLLECT_FERTILIZER", pos, self.PRIORITY_COLLECT_FERT,
                    animal=animal,
                    reason="fertilizer available"
                ))

        tasks.sort(key=lambda t: t.priority)
        return tasks

    def animal_positions_needing_feed(
        self, state: GameState
    ) -> List[Tuple[Tuple[int, int], AnimalTile]]:
        """Danh sách (pos, tile) cần cho ăn hôm nay."""
        result = []
        for pos, tile in state.my_farm.animal_positions():
            if tile.needs_feed():
                result.append((pos, tile))
        # Ưu tiên animal gần chết đói hơn
        result.sort(key=lambda x: -x[1].consecutive_unfed)
        return result

    def animal_positions_ready_harvest(
        self, state: GameState
    ) -> List[Tuple[Tuple[int, int], AnimalTile]]:
        """Danh sách (pos, tile) sẵn sàng thu hoạch."""
        result = []
        for pos, tile in state.my_farm.animal_positions():
            if tile.ready_to_harvest(state.day):
                result.append((pos, tile))
        return result

    def animal_positions_need_care(
        self, state: GameState
    ) -> List[Tuple[Tuple[int, int], AnimalTile]]:
        """Danh sách (pos, tile) chưa được chăm sóc hôm nay."""
        result = []
        for pos, tile in state.my_farm.animal_positions():
            if tile.animal and not tile.cared_today:
                result.append((pos, tile))
        return result

    def positions_with_fertilizer(
        self, state: GameState
    ) -> List[Tuple[int, int]]:
        """Vị trí có fertilizer có thể thu."""
        result = []
        for pos, tile in state.my_farm.animal_positions():
            if tile.fertilizer_available:
                result.append(pos)
        return result

    def empty_structure_positions(
        self, state: GameState
    ) -> List[Tuple[Tuple[int, int], AnimalTile]]:
        """Chuồng trống (chưa có animal)."""
        result = []
        for pos, tile in state.my_farm.animal_positions():
            if not tile.animal:
                result.append((pos, tile))
        return result

    def count_animals(self, state: GameState) -> Dict[str, int]:
        """Đếm số lượng từng loại animal đang trong chuồng."""
        counts: Dict[str, int] = {}
        for pos, tile in state.my_farm.animal_positions():
            if tile.animal:
                counts[tile.animal] = counts.get(tile.animal, 0) + 1
        return counts

    # ─── ROI Analysis ─────────────────────────────────────────────────────

    def ranked_animals_by_roi(
        self,
        state: GameState,
        available_only: bool = True,
        use_composite: bool = True,
    ) -> List[Tuple[str, float]]:
        """
        Xếp hạng động vật theo composite_score (hoặc profit_per_day nếu use_composite=False).

        Composite score = adjusted_ppd - turn_cost_per_day
        Tránh circular import bằng cách tính inline thay vì import EconomicModel.

        Args:
            state:          GameState hiện tại.
            available_only: Chỉ trả về animal đủ thời gian thu hoạch.
            use_composite:  Nếu True dùng composite score (Giai đoạn 4), nếu False dùng PPD thuần.

        Returns:
            List[(animal_name, score)] sắp xếp giảm dần.
        """
        # Hằng số từ economic_model (copy để tránh circular import)
        TURNS_PER_DAY = 24
        TURNS_PER_DAY_PER_ANIMAL = {"GOOSE": 2.5, "COW": 3.5, "SHEEP": 3.0}
        PAYBACK_WEIGHT = 1.0

        results = []
        for animal, roi in ANIMAL_ROI_TABLE.items():
            if available_only:
                if not roi.viable_at_day(state.day, state.days_left):
                    continue

            product = roi.product
            current_price = state.market.prices.get(product, roi.base_price)
            wheat_price = state.market.prices.get("WHEAT", 25)
            days_left = state.days_left

            # Tính PPD thuần
            days_after_first = max(0, days_left - roi.first_yield_day)
            harvests = (days_after_first // roi.interval) + 1 if days_left >= roi.first_yield_day + 1 else 0
            revenue = harvests * current_price
            wheat_cost = days_left * wheat_price
            profit = revenue - roi.cost - wheat_cost
            ppd = profit / max(1, days_left)

            if not use_composite:
                results.append((animal, ppd))
                continue

            # Tính Composite Score
            # 1. Shadow price per turn = best viable crop PPD / 24 turns
            best_crop_ppd = 0.0
            for crop_name, crop_roi in CROP_ROI_TABLE.items():
                if not crop_roi.viable_at_day(state.day, days_left):
                    continue
                cp = state.market.prices.get(crop_name, crop_roi.base_price)
                crop_ppd = crop_roi.profit_per_day_at_price(cp)
                if crop_ppd > best_crop_ppd:
                    best_crop_ppd = crop_ppd
            shadow_price = best_crop_ppd / TURNS_PER_DAY

            # 2. Adjusted PPD (payback horizon discount)
            days_remaining = max(1, days_left)
            discount = 1.0 + PAYBACK_WEIGHT * (roi.first_yield_day / days_remaining)
            adj_ppd = ppd / discount

            # 3. Turn-Opportunity-Cost
            turns_needed = TURNS_PER_DAY_PER_ANIMAL.get(animal, 3.0)
            turn_cost = turns_needed * shadow_price

            score = adj_ppd - turn_cost
            results.append((animal, score))

        results.sort(key=lambda x: -x[1])
        return results

    def best_animal_to_buy(self, state: GameState) -> Optional[str]:
        """
        Chọn loại animal tốt nhất để mua.

        Điều kiện:
        - Còn đủ ngày để thu hoạch ít nhất 1 lần
        - Đủ tiền mua (với buffer $500)
        - Có hoặc có thể xây chuồng phù hợp

        Returns:
            Tên animal, hoặc None nếu không nên mua.
        """
        if state.days_left < 10:  # Cần ít nhất 10 ngày (COW first_yield=8)
            return None

        results = self.ranked_animals_by_roi(state, available_only=True)
        for animal, ppd in results:
            roi = ANIMAL_ROI_TABLE[animal]
            # Kiểm tra đủ tiền (với buffer $500 để còn làm việc khác)
            if state.money - roi.cost < 500:
                continue
            # ppd > 0: có lợi nhuận
            if ppd <= 0:
                continue
            return animal

        return None

    def should_build_structure(self, state: GameState, structure: str) -> bool:
        """
        Có nên xây thêm chuồng không?

        Logic:
        - Nếu có animal trong shed chờ được đặt → nên xây
        - Nếu còn đủ ngày và đủ tiền mua animal → nên xây sẵn
        """
        # Kiểm tra xem có animal trong shed cần chuồng không
        for animal, ad in ANIMALS.items():
            if ad["structure"] == structure:
                if state.private.shed.get(animal, 0) > 0:
                    return True

        return False

    def print_roi_table(self) -> None:
        """In bảng ROI livestock để debug."""
        print(f"\n{'─'*75}")
        print(f"{'Animal':<10} {'Cost':>6} {'Product':<8} {'First':>6} {'Interval':>8} "
              f"{'Rev30d':>8} {'Profit30d':>9} {'$/day':>7}")
        print(f"{'─'*75}")
        for animal, roi in sorted(ANIMAL_ROI_TABLE.items(), key=lambda x: -x[1].profit_per_day_30d):
            print(f"{animal:<10} {roi.cost:>6} {roi.product:<8} {roi.first_yield_day:>6} "
                  f"{roi.interval:>8} {roi.expected_revenue_30d:>8.0f} "
                  f"{roi.expected_profit_30d:>9.0f} {roi.profit_per_day_30d:>7.1f}")
        print(f"{'─'*75}")

    # ─── Market orders ────────────────────────────────────────────────────

    def animal_buy_orders(self, state: GameState) -> List[List]:
        """
        Tạo market orders để mua animal.

        Ưu tiên:
        1. Đang có chuồng trống → mua animal phù hợp ngay
        2. ROI dương và đủ tiền → mua animal + sẽ xây chuồng
        """
        if state.days_left < 10:
            return []

        orders = []

        # Kiểm tra chuồng trống hiện có
        empty_coops = sum(
            1 for _, t in state.my_farm.animal_positions()
            if not t.animal and t.kind == "COOP"
        )
        empty_pastures = sum(
            1 for _, t in state.my_farm.animal_positions()
            if not t.animal and t.kind == "PASTURE"
        )
        goose_in_shed = state.private.shed.get("GOOSE", 0)
        cow_in_shed = state.private.shed.get("COW", 0)
        sheep_in_shed = state.private.shed.get("SHEEP", 0)

        # Mua cho chuồng gà trống
        need_goose = max(0, empty_coops - goose_in_shed)
        if need_goose > 0 and state.days_left >= 5:
            roi = ANIMAL_ROI_TABLE["GOOSE"]
            if state.money - roi.cost * need_goose > 300:
                orders.append(["BUY_ANIMAL", "GOOSE", need_goose])

        # Mua cho chuồng trâu trống (COW hoặc SHEEP — chọn ROI tốt hơn)
        if empty_pastures > (cow_in_shed + sheep_in_shed):
            need_pasture_animal = empty_pastures - (cow_in_shed + sheep_in_shed)
            ranked = self.ranked_animals_by_roi(state, available_only=True)
            for animal, ppd in ranked:
                if ANIMALS[animal]["structure"] != "PASTURE":
                    continue
                if ppd <= 0:
                    break
                roi = ANIMAL_ROI_TABLE[animal]
                if state.money - roi.cost < 300:
                    continue
                orders.append(["BUY_ANIMAL", animal, need_pasture_animal])
                break

        return orders

    def wheat_buy_orders_for_feed(self, state: GameState) -> List[List]:
        """
        Mua WHEAT từ market nếu không đủ cho animal.

        Tính: số animal cần feed hôm nay × 1 WHEAT mỗi con.
        """
        animals_needing_feed = sum(
            1 for _, t in state.my_farm.animal_positions()
            if t.needs_feed()
        )
        if animals_needing_feed == 0:
            return []

        wheat_in_shed = state.private.shed.get("WHEAT", 0)
        wheat_in_inv = state.private.farmer_inventory().get("WHEAT", 0)
        wheat_available = wheat_in_shed + wheat_in_inv
        wheat_needed = max(0, animals_needing_feed - wheat_available)

        if wheat_needed <= 0:
            return []

        # Mua thêm 1 buffer
        wheat_to_buy = wheat_needed + 1
        if state.money < wheat_to_buy * 25:  # giá WHEAT ~$25
            wheat_to_buy = max(0, int(state.money // 30))

        if wheat_to_buy <= 0:
            return []

        return [["BUY_PRODUCT", "WHEAT", wheat_to_buy]]

# ============================================================================
# 6. MONEY MANAGER
# ============================================================================
"""
agent/money_manager.py — Kiểm soát tài chính, ngăn cash âm.

Đảm bảo:
- Không BUY khi không đủ tiền
- Không HIRE khi sẽ làm cạn ngân sách cần thiết
- Dự trữ buffer tối thiểu
"""




# Tham số từ source code (kaggriculture.py)
LAND_PRICES = [1000, 2000, 4000]


def _fib(n: int) -> int:
    """Fibonacci (0-indexed): fib(0)=1, fib(1)=1, fib(2)=2, ..."""
    a, b = 1, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def hire_cost(hires_today: int, mult: int = 1) -> int:
    """Chi phí HIRE thứ n+1 trong ngày."""
    return mult * _fib(hires_today)


class MoneyManager:
    """
    Quản lý tài chính của agent.

    Attributes:
        min_reserve: Số tiền tối thiểu luôn giữ lại (buffer).
    """

    def __init__(self, min_reserve: float = 100.0) -> None:
        """
        Args:
            min_reserve: Buffer tối thiểu. Agent sẽ không chi tiêu
                         nếu làm tiền xuống dưới mức này.
        """
        self.min_reserve = min_reserve

    def can_afford(self, state: GameState, cost: float) -> bool:
        """
        Kiểm tra có đủ tiền không (sau khi trừ chi phí vẫn trên buffer).

        Args:
            state: GameState hiện tại.
            cost:  Chi phí muốn chi.

        Returns:
            True nếu có thể chi, False nếu không đủ tiền.
        """
        return state.money - cost >= self.min_reserve

    def can_buy_seed(self, state: GameState, crop: str, n: int = 1) -> bool:
        """Kiểm tra có đủ tiền mua `n` seed loại `crop` không."""
        cd = CROPS.get(crop, {})
        cost = cd.get("seed", 0) * n
        return self.can_afford(state, cost)

    def can_hire(self, state: GameState) -> bool:
        """Kiểm tra có đủ tiền thuê thêm farm hand không."""
        hires = state.my_farm.hires_today
        cost = hire_cost(hires)
        return self.can_afford(state, cost)

    def can_buy_land(self, state: GameState) -> bool:
        """Kiểm tra có đủ tiền mua thêm đất không."""
        n_extra = len(state.my_farm.unlocked_quadrants) - 1
        if n_extra >= len(LAND_PRICES):
            return False
        cost = LAND_PRICES[n_extra]
        return self.can_afford(state, cost)

    def next_buy_land_cost(self, state: GameState) -> Optional[int]:
        """Chi phí của lần mua đất tiếp theo. None nếu đã mua hết."""
        n_extra = len(state.my_farm.unlocked_quadrants) - 1
        if n_extra >= len(LAND_PRICES):
            return None
        return LAND_PRICES[n_extra]

    def seed_buy_orders(
        self,
        state: GameState,
        crop: str,
        n: int,
    ) -> List[List]:
        """
        Tạo market orders để mua seed nếu đủ tiền.

        Args:
            state: GameState.
            crop:  Tên cây.
            n:     Số lượng muốn mua.

        Returns:
            List[List] orders (có thể rỗng nếu không đủ tiền).
        """
        cd = CROPS.get(crop, {})
        unit_cost = cd.get("seed", 0)
        if unit_cost <= 0:
            return []
        # Tính số lượng thực tế có thể mua
        affordable_n = min(n, int((state.money - self.min_reserve) / unit_cost))
        if affordable_n <= 0:
            return []
        return [["BUY_SEED", crop, affordable_n]]

    def sell_orders(
        self,
        state: GameState,
        max_orders: int = 5,
    ) -> List[List]:
        """
        Tạo market orders để bán tất cả sản phẩm trong shed.

        Args:
            state:      GameState.
            max_orders: Số orders tối đa (tránh vượt limit 10/turn).

        Returns:
            List[List] sell orders.
        """
        orders = []
        shed = state.private.shed
        for item in ["WHEAT", "CARROT", "TOMATO", "STRAWBERRY", "MELON",
                     "EGG", "MILK", "WOOL"]:
            qty = shed.get(item, 0)
            if qty > 0:
                orders.append(["SELL", item, qty])
                if len(orders) >= max_orders:
                    break
        return orders

    def should_buy_more_land(self, state: GameState) -> bool:
        """
        Quyết định có nên mua thêm đất không.

        Logic đơn giản: mua nếu:
        - Còn > 10 ngày
        - Đã trồng hết đất hiện có (< 2 ô trống)
        - Đủ tiền (sau buffer)
        """
        if state.days_left <= 10:
            return False
        empty = len(state.my_farm.empty_unlocked_positions())
        if empty > 3:
            return False
        return self.can_buy_land(state)

    def log_budget(self, state: GameState) -> None:
        """Log thông tin tài chính hiện tại."""
        logger.debug(
            "Money=%.0f | Seeds=%s | Shed_total=%d | Days_left=%d",
            state.money,
            dict(state.private.seeds),
            state.private.shed_total(),
            state.days_left,
        )

# ============================================================================
# 7. ECONOMIC OPTIMIZATION PLANNER
# ============================================================================
"""
agent/planner.py — Planner v2: Economic Optimization Agent.

Nâng cấp từ v1:
  - ROI-based crop selection (profit_per_day thực tế)
  - Season planning: early/mid/late
  - Price history + trend → quyết định bán thông minh
  - Opportunity cost: mua seed ngay vs tích tiền mua đất
  - Land expansion strategy (early game)
  - Tránh trồng cây không kịp thu hoạch cuối game

Priority order (giữ nguyên từ v1, đã hoạt động tốt):
    WATER (khẩn cấp) > WATER > HARVEST > DROP > SELL > DIG > PLANT > BUY_SEED > BUY_LAND > MOVE
"""




# Tham số điều chỉnh
MIN_RESERVE        = 50.0    # Buffer tiền tối thiểu
SEED_TARGET        = 5       # Số seed muốn có ở mỗi loại (tổng)
MAX_SEEDS_TOTAL    = 20      # Không mua thêm nếu đã có tổng này
LAND_BUY_THRESHOLD = 5       # Mua đất nếu ô trống < ngưỡng này


class Planner:
    """
    Planner v2 — Economic Optimization Agent.

    Mỗi turn:
    1. Update price tracker
    2. Analyze season phase
    3. Build market orders (sell smart + buy ROI-based seeds)
    4. Choose farmer action (water > harvest > plant > move)
    """

    def __init__(self, bootstrap_mode: str = "goose_only") -> None:
        self.crop_manager  = CropManager()
        self.money_manager = MoneyManager(min_reserve=MIN_RESERVE)
        self.price_tracker = PriceTracker()
        self.livestock_manager = LivestockManager()
        self.bootstrap_mode: str = bootstrap_mode
        self._last_pos: Optional[Tuple[int, int]] = None
        self._stuck_count: int = 0
        self._turn_count: int  = 0

    def decide(self, obs: Any) -> Dict:
        """
        Entry point: quyết định action cho 1 turn.

        Returns:
            dict: {"farmer": [...], "hands": [], "market": [...]}
        """
        try:
            state = GameState.from_obs(obs)
            return self._plan(state)
        except Exception as e:
            logger.error("Planner error: %s — PASS", e, exc_info=True)
            return {"farmer": ["PASS"], "hands": [], "market": []}

    # ─── Main planning logic ──────────────────────────────────────────────

    def _plan(self, state: GameState) -> Dict:
        self._turn_count += 1
        self.price_tracker.update(state)
        strategy = self.crop_manager.season_strategy(state)
        phase = strategy["phase"]

        # ─── Market orders ─────────────────────────────────────────────
        market_orders: List[List] = []

        # 1. Bán hàng trong shed (smart sell)
        sell_orders = self._smart_sell_orders(state)
        market_orders.extend(sell_orders)

        # 2. Mua WHEAT nếu cần feed animal (ưu tiên trước seed)
        remaining = 10 - len(market_orders)
        wheat_orders = self.livestock_manager.wheat_buy_orders_for_feed(state)
        market_orders.extend(wheat_orders[:remaining])

        # 3. Mua animal theo ROI (nếu có chuồng trống hoặc ROI dương)
        remaining = 10 - len(market_orders)
        animal_orders = self._roi_buy_animal_orders(state, strategy)
        market_orders.extend(animal_orders[:remaining])

        # 4. Mua seed theo ROI
        remaining = 10 - len(market_orders)
        buy_orders = self._roi_buy_orders(state, strategy)
        market_orders.extend(buy_orders[:remaining])

        # 5. Mua đất (early/mid game nếu cần)
        remaining = 10 - len(market_orders)
        if remaining > 0 and self._should_buy_land(state, strategy):
            market_orders.append(["BUY_LAND"])
            logger.info("[%s] BUY_LAND | money=%.0f empty=%d",
                        phase, state.money, len(state.my_farm.empty_unlocked_positions()))

        # ─── Farmer action ─────────────────────────────────────────────
        farmer_action = self._choose_farmer_action(state, strategy)

        # ─── Detect + unstuck ──────────────────────────────────────────
        pos = state.farmer_pos
        if self._last_pos == pos and farmer_action == ["PASS"]:
            self._stuck_count += 1
            if self._stuck_count > 3:
                farmer_action = self._unstuck(pos)
                self._stuck_count = 0
        else:
            self._stuck_count = 0
        self._last_pos = pos

        if self._turn_count % 24 == 0:  # Log 1 lần/ngày
            logger.info(
                "[day%d %s] pos=%s money=%.0f seeds=%s prices=%s",
                state.day, phase, pos, state.money,
                {k: v for k, v in state.private.seeds.items() if v > 0},
                self.price_tracker.price_summary(state),
            )

        return {
            "farmer": farmer_action,
            "hands":  [],
            "market": market_orders,
        }

    # ─── Market order builders ────────────────────────────────────────────

    def _smart_sell_orders(self, state: GameState) -> List[List]:
        """
        Bán hàng trong shed, ưu tiên theo trend giá.

        - Cuối game (days_left ≤ 5): bán tất cả ngay
        - Giá đang giảm: bán ngay
        - Giá đang tăng + còn nhiều ngày: giữ (nhưng max 3 ngày)
        """
        orders = []
        shed = state.private.shed
        # Sắp xếp theo giá hiện tại (cao → thấp), ưu tiên bán đắt trước
        items_to_check = sorted(
            [item for item in ["WHEAT","CARROT","TOMATO","STRAWBERRY","MELON",
                               "EGG","MILK","WOOL"] if shed.get(item, 0) > 0],
            key=lambda i: -state.market.prices.get(i, 0)
        )
        for item in items_to_check:
            qty = shed.get(item, 0)
            if qty <= 0:
                continue
            if self.price_tracker.should_sell_now(item, state):
                orders.append(["SELL", item, qty])
                if len(orders) >= 8:
                    break
        return orders

    def _roi_buy_orders(self, state: GameState, strategy: Dict) -> List[List]:
        """
        Mua seed theo thứ tự ROI (profit_per_day cao nhất trước).

        Không mua nếu:
          - days_left < 5
          - Tổng seeds >= MAX_SEEDS_TOTAL
          - Không đủ tiền (sau buffer)
        """
        if state.days_left < 5:
            return []

        total_seeds = sum(state.private.seeds.values())
        if total_seeds >= MAX_SEEDS_TOTAL:
            return []

        orders = []
        need   = max(0, SEED_TARGET - total_seeds)
        if need <= 0:
            return []

        # Xếp hạng theo ROI thực tế
        ranked = [
            (crop, ppd)
            for crop, ppd in self.crop_manager.ranked_crops_by_roi(state, available_only=False)
            if CROP_ROI_TABLE[crop].viable_at_day(state.day, state.days_left)
        ]

        # Opportunity cost check: nếu đáng mua đất hơn, chỉ hoãn mua thêm hạt giống khi ĐÃ CÓ ít nhất 3 hạt giống
        opp = self.crop_manager.opportunity_cost_analysis(state)
        if total_seeds >= 3 and opp["save_for_land"] > opp["buy_seed_now"] * 1.5:
            return []  # Tích tiền mua đất nhưng vẫn duy trì hạt giống đang có

        for crop, ppd in ranked:
            if need <= 0 or len(orders) >= 3:
                break
            if ppd <= 0:
                continue
            seed_cost = CROP_ROI_TABLE[crop].seed_cost
            if not self.money_manager.can_buy_seed(state, crop, 1):
                continue
            # Không mua nếu đã có đủ loại này
            current_seeds = state.private.seeds.get(crop, 0)
            if current_seeds >= 5:
                continue

            buy_n = min(need, 3 - current_seeds)
            buy_n = max(1, buy_n)
            orders.extend(self.money_manager.seed_buy_orders(state, crop, buy_n))
            need -= buy_n

        return orders

    def _roi_buy_animal_orders(self, state: GameState, strategy: Dict) -> List[List]:
        """
        Mua animal theo ROI v2 (Giai đoạn 4):
        - Production default: Variant A (GOOSE bootstrap heuristic) để đảm bảo an toàn hiệu năng ($12,051).
        - Tối đa 2 con animal toàn farm để tránh quá tải lượt farmer.
        - Kiểm tra cả shed và farmer inventory để tránh mua trùng lặp.
        """
        if state.days_left < 10:
            return []

        # Đếm tổng số animal hiện có trên toàn farm (trong chuồng + trong shed + trên tay farmer)
        total_in_structures = sum(1 for _, t in state.my_farm.animal_positions() if t.animal)
        goose_in_shed = state.private.shed.get("GOOSE", 0)
        cow_in_shed = state.private.shed.get("COW", 0)
        sheep_in_shed = state.private.shed.get("SHEEP", 0)
        inv = state.private.farmer_inventory()
        goose_in_inv = inv.get("GOOSE", 0)
        cow_in_inv = inv.get("COW", 0)
        sheep_in_inv = inv.get("SHEEP", 0)

        total_all_animals = (
            total_in_structures
            + goose_in_shed + cow_in_shed + sheep_in_shed
            + goose_in_inv + cow_in_inv + sheep_in_inv
        )
        if total_all_animals >= 2:
            return []

        orders = []

        # Đếm số chuồng trống hiện có
        empty_coops = sum(1 for _, t in state.my_farm.animal_positions() if not t.animal and t.kind == "COOP")
        empty_pastures = sum(1 for _, t in state.my_farm.animal_positions() if not t.animal and t.kind == "PASTURE")

        # 1. Nếu có COOP trống -> mua GOOSE
        if empty_coops > (goose_in_shed + goose_in_inv):
            roi = ANIMAL_ROI_TABLE["GOOSE"]
            if state.money - roi.cost > 300:
                orders.append(["BUY_ANIMAL", "GOOSE", 1])
                return orders

        # 2. Nếu có PASTURE trống -> mua COW hoặc SHEEP theo ranking
        if empty_pastures > (cow_in_shed + sheep_in_shed + cow_in_inv + sheep_in_inv):
            ranked = self.livestock_manager.ranked_animals_by_roi(state, available_only=True, use_composite=False)
            for animal, ppd in ranked:
                if ANIMALS[animal]["structure"] == "PASTURE" and ppd > 0:
                    roi = ANIMAL_ROI_TABLE[animal]
                    if state.money - roi.cost > 300:
                        orders.append(["BUY_ANIMAL", animal, 1])
                        return orders

        # 3. Bootstrap: chưa có chuồng nào -> Mặc định mua GOOSE (Variant A Production Default)
        #    Nếu có cấu hình bootstrap_mode thì tuân theo mode đó
        bootstrap_mode = getattr(self, "bootstrap_mode", strategy.get("bootstrap_mode", "goose_only"))
        if total_in_structures < 2 and (goose_in_shed + cow_in_shed + sheep_in_shed + goose_in_inv + cow_in_inv + sheep_in_inv) == 0:
            empty_land = len(state.my_farm.empty_unlocked_positions())
            if empty_land >= 10 and state.money > 1200 and state.days_left >= 15:
                if bootstrap_mode == "goose_only":
                    roi = ANIMAL_ROI_TABLE["GOOSE"]
                    if state.money - roi.cost > 300:
                        orders.append(["BUY_ANIMAL", "GOOSE", 1])
                elif bootstrap_mode == "ppd":
                    ranked = self.livestock_manager.ranked_animals_by_roi(state, available_only=True, use_composite=False)
                    if ranked:
                        best_animal, _ = ranked[0]
                        roi = ANIMAL_ROI_TABLE[best_animal]
                        if state.money - roi.cost > 300:
                            orders.append(["BUY_ANIMAL", best_animal, 1])
                elif bootstrap_mode == "composite_v1":
                    ranked = self.livestock_manager.ranked_animals_by_roi(state, available_only=True, use_composite=True)
                    if ranked:
                        best_animal, _ = ranked[0]
                        roi = ANIMAL_ROI_TABLE[best_animal]
                        if state.money - roi.cost > 300:
                            orders.append(["BUY_ANIMAL", best_animal, 1])
                elif bootstrap_mode == "composite_v2":
                    ranked = self.livestock_manager.ranked_animals_by_roi(state, available_only=True, use_composite=True)
                    if ranked:
                        best_animal, _ = ranked[0]
                        roi = ANIMAL_ROI_TABLE[best_animal]
                        if state.money - roi.cost > 300:
                            orders.append(["BUY_ANIMAL", best_animal, 1])

        return orders


    def _should_buy_land(self, state: GameState, strategy: Dict) -> bool:
        """Quyết định mua đất hay không."""
        if not strategy.get("can_buy_land", False):
            return False
        if not self.money_manager.can_buy_land(state):
            return False
        empty = len(state.my_farm.empty_unlocked_positions())
        if empty >= LAND_BUY_THRESHOLD:
            return False  # Còn đủ đất
        return True

    # ─── Farmer action selection ──────────────────────────────────────────

    def _choose_farmer_action(self, state: GameState, strategy: Dict) -> List:
        """Chọn farmer action theo priority (v2 — có livestock)."""
        pos  = state.farmer_pos
        tile = state.my_farm.get_tile(pos[0], pos[1])
        farmer_inv = state.private.farmer_inventory()

        # ── A0. PICKUP WHEAT nếu cần feed animal ──────────────────────────
        animals_need_feed = self.livestock_manager.animal_positions_needing_feed(state)
        if animals_need_feed and farmer_inv.get("WHEAT", 0) == 0:
            wheat_in_shed = state.private.shed.get("WHEAT", 0)
            if wheat_in_shed > 0:
                if pos in SHED_TILES_SET:
                    return ["PICKUP", "WHEAT", min(len(animals_need_feed) + 1, wheat_in_shed)]
                shed_target = self._nearest(pos, list(SHED_TILES_SET))
                if shed_target:
                    step = next_step_toward(pos, shed_target)
                    if step and step != "PASS":
                        return [step]

        # ── A1. FEED animal khẩn cấp ──────────────────────────────────────
        if animals_need_feed and farmer_inv.get("WHEAT", 0) > 0:
            nearest_feed = self._nearest(pos, [p for p, _ in animals_need_feed])
            if nearest_feed == pos:
                return ["FEED"]
            step = next_step_toward(pos, nearest_feed)
            if step and step != "PASS":
                return [step]

        # ── A2. WATER khẩn cấp (đứng trên plant sắp chết) ─────────────────
        if isinstance(tile, PlantTile) and tile.needs_water():
            if tile.consecutive_unwatered >= 1:
                logger.debug("URGENT WATER at %s", pos)
                return ["WATER"]

        # ── B. WATER bình thường ──────────────────────────────────────────
        water_targets = [p for p, t in self.crop_manager.tiles_needing_water(state)]
        if water_targets:
            nearest = self._nearest(pos, water_targets)
            if nearest == pos:
                return ["WATER"]
            step = next_step_toward(pos, nearest)
            if step and step != "PASS":
                return [step]

        # ── C. CARE animal (bonus yield) ──────────────────────────────────
        care_targets = self.livestock_manager.animal_positions_need_care(state)
        if care_targets:
            nearest_care = self._nearest(pos, [p for p, _ in care_targets])
            if nearest_care == pos:
                return ["CARE"]
            step = next_step_toward(pos, nearest_care)
            if step and step != "PASS":
                return [step]

        # ── D. HARVEST (crop và animal) ────────────────────────────────────
        # Cuối game: thu hoạch aggressively kể cả ongoing chưa đầy
        harvest_targets = self._get_harvest_targets(state, strategy)
        # Thêm animal harvest
        animal_harvest = [
            p for p, t in self.livestock_manager.animal_positions_ready_harvest(state)
        ]
        all_harvest = harvest_targets + animal_harvest
        if all_harvest:
            nearest = self._nearest(pos, all_harvest)
            if nearest == pos:
                return ["HARVEST"]
            step = next_step_toward(pos, nearest)
            if step and step != "PASS":
                return [step]

        # ── I1. BUILD chuồng nếu có animal trong shed nhưng chưa có chuồng ──
        build_action = self._try_build_and_place(state, pos, tile)
        if build_action:
            return build_action

        # ── I. PLACE animal vào chuồng trống ──────────────────────────────
        place_action = self._try_place_animal(state, pos, tile)
        if place_action:
            return place_action

        # ── E. DROP inventory vào shed ────────────────────────────────────
        holding_placeable = self._is_holding_placeable_animal(state, farmer_inv)
        if sum(farmer_inv.values()) > 0 and not holding_placeable:
            if pos in SHED_TILES_SET:
                return ["DROP"]
            shed_target = self._nearest(pos, list(SHED_TILES_SET))
            if shed_target:
                step = next_step_toward(pos, shed_target)
                if step and step != "PASS":
                    return [step]

        # ── F. DIG cỏ đang đứng ──────────────────────────────────────────
        if isinstance(tile, WeedTile):
            return ["DIG"]

        # ── G. COLLECT_FERTILIZER (sau DIG, trước PLANT) ──────────────────
        fert_positions = self.livestock_manager.positions_with_fertilizer(state)
        if fert_positions:
            nearest_fert = self._nearest(pos, fert_positions)
            if nearest_fert == pos:
                return ["COLLECT_FERTILIZER"]
            step = next_step_toward(pos, nearest_fert)
            if step and step != "PASS":
                return [step]

        # ── H. PLANT ─────────────────────────────────────────────────────
        best_seed = self.crop_manager.best_crop_to_plant(state)
        if best_seed and state.private.has_seed(best_seed):
            if tile is None and pos not in SHED_TILES_SET:
                logger.debug("PLANT %s at %s (phase=%s)", best_seed, pos, strategy["phase"])
                return ["PLANT", best_seed]

            empty_tiles = [
                p for p in state.my_farm.empty_unlocked_positions()
                if p not in SHED_TILES_SET
            ]
            if empty_tiles:
                nearest = self._nearest(pos, empty_tiles)
                if nearest == pos:
                    return ["PLANT", best_seed]
                step = next_step_toward(pos, nearest)
                if step and step != "PASS":
                    return [step]

        # ── J. DIG cỏ gần nhất ───────────────────────────────────────────
        weed_positions = state.my_farm.weed_positions()
        if weed_positions:
            nearest_weed = self._nearest(pos, weed_positions)
            if nearest_weed == pos:
                return ["DIG"]
            step = next_step_toward(pos, nearest_weed)
            if step and step != "PASS":
                return [step]

        # ── K. Di chuyển về shed (default) ───────────────────────────────
        if pos not in SHED_TILES_SET:
            step = next_step_toward(pos, SHED_TILES[0])
            if step and step != "PASS":
                return [step]

        return ["PASS"]

    def _is_holding_placeable_animal(self, state: GameState, farmer_inv: Dict) -> bool:
        """True nếu farmer đang cầm 1 animal mà hiện có chuồng trống khớp để đặt."""
        for animal, ad in ANIMALS.items():
            if farmer_inv.get(animal, 0) <= 0:
                continue
            has_empty = any(
                not t.animal and t.kind == ad["structure"]
                for _, t in state.my_farm.animal_positions()
            )
            if has_empty:
                return True
        return False

    def _try_build_and_place(self, state: GameState, pos: Tuple[int, int], tile: Any) -> Optional[List]:
        """
        Xây chuồng nếu có animal trong shed và chưa có chuồng phù hợp.
        """
        need_coop = state.private.shed.get("GOOSE", 0) > 0
        need_pasture = (
            state.private.shed.get("COW", 0) > 0
            or state.private.shed.get("SHEEP", 0) > 0
        )

        if not need_coop and not need_pasture:
            return None

        # Kiểm tra xem đã có chuồng phù hợp chưa
        has_empty_coop = any(
            not t.animal and t.kind == "COOP"
            for _, t in state.my_farm.animal_positions()
        )
        has_empty_pasture = any(
            not t.animal and t.kind == "PASTURE"
            for _, t in state.my_farm.animal_positions()
        )

        # Xây COOP nếu cần
        if need_coop and not has_empty_coop:
            if tile is None and pos not in SHED_TILES_SET:
                return ["BUILD_COOP"]
            empty_tiles = [
                p for p in state.my_farm.empty_unlocked_positions()
                if p not in SHED_TILES_SET
            ]
            if empty_tiles:
                nearest = self._nearest(pos, empty_tiles)
                if nearest == pos:
                    return ["BUILD_COOP"]
                step = next_step_toward(pos, nearest)
                if step and step != "PASS":
                    return [step]

        # Xây PASTURE nếu cần
        if need_pasture and not has_empty_pasture:
            if tile is None and pos not in SHED_TILES_SET:
                return ["BUILD_PASTURE"]
            empty_tiles = [
                p for p in state.my_farm.empty_unlocked_positions()
                if p not in SHED_TILES_SET
            ]
            if empty_tiles:
                nearest = self._nearest(pos, empty_tiles)
                if nearest == pos:
                    return ["BUILD_PASTURE"]
                step = next_step_toward(pos, nearest)
                if step and step != "PASS":
                    return [step]

        return None

    def _try_place_animal(self, state: GameState, pos: Tuple[int, int], tile: Any) -> Optional[List]:
        """Thử PLACE animal vào chuồng trống (v2: reuse logic từ v1)."""
        farmer_inv = state.private.farmer_inventory()

        for animal, ad in ANIMALS.items():
            if farmer_inv.get(animal, 0) <= 0:
                continue
            for apos, atile in state.my_farm.animal_positions():
                if not atile.animal and atile.kind == ad["structure"]:
                    if apos == pos:
                        return ["PLACE", animal]
                    step = next_step_toward(pos, apos)
                    if step and step != "PASS":
                        return [step]

        for animal, ad in ANIMALS.items():
            if state.private.shed.get(animal, 0) <= 0:
                continue
            has_empty = any(
                not atile.animal and atile.kind == ad["structure"]
                for _, atile in state.my_farm.animal_positions()
            )
            if has_empty:
                if pos in SHED_TILES_SET:
                    return ["PICKUP", animal, 1]
                shed_target = self._nearest(pos, list(SHED_TILES_SET))
                if shed_target:
                    step = next_step_toward(pos, shed_target)
                    if step and step != "PASS":
                        return [step]

        return None

    def _get_harvest_targets(
        self, state: GameState, strategy: Dict
    ) -> List[Tuple[int, int]]:
        """
        Lấy danh sách ô cần thu hoạch theo phase.

        Late game: harvest cả ongoing (kể cả yield_units=1).
        """
        targets = []
        harvest_aggressively = strategy.get("harvest_aggressively", False)

        for pos, tile in state.my_farm.all_plant_positions():
            if not isinstance(tile, PlantTile):
                continue
            cd = CROPS.get(tile.crop, {})
            age = state.day - tile.planted_day
            ready_age = cd.get("first_yield_day", 0)

            if tile.yield_units <= 0:
                continue
            if age < ready_age:
                continue

            if cd.get("ongoing"):
                # Ongoing: harvest khi có yield
                if harvest_aggressively or tile.yield_units > 0:
                    targets.append(pos)
            else:
                # One-time: harvest khi đạt max_yield_day
                if age >= cd.get("max_yield_day", 0) or harvest_aggressively:
                    targets.append(pos)

        return targets

    # ─── Utilities ────────────────────────────────────────────────────────

    def _nearest(
        self,
        pos: Tuple[int, int],
        targets: List[Tuple[int, int]],
    ) -> Optional[Tuple[int, int]]:
        if not targets:
            return None
        return min(targets, key=lambda t: manhattan_distance(pos, t))

    def _unstuck(self, pos: Tuple[int, int]) -> List:
        import random
        moves = ["NORTH", "SOUTH", "EAST", "WEST"]
        random.shuffle(moves)
        x, y = pos
        for move in moves:
            if move == "NORTH" and y > 0:     return [move]
            if move == "SOUTH" and y < 9:     return [move]
            if move == "EAST"  and x < 9:     return [move]
            if move == "WEST"  and x > 0:     return [move]
        return ["PASS"]

# ============================================================================
# 8. KAGGLE COMPETITION ENTRY POINT
# ============================================================================

# ─── Entry Point for Kaggle Environments ───────────────────────────────────────

_planner: Optional[Planner] = None


def agent(obs: Any, config: Any = None) -> Dict[str, Any]:
    """
    Entry point for Kaggle Environments competition runner.

    Args:
        obs:    Observation dictionary/object provided by kaggle-environments.
        config: Configuration dictionary/object (optional).

    Returns:
        dict: {"farmer": [...], "hands": [...], "market": [...]}
    """
    global _planner
    # Reset planner on new episode
    day = obs.get("day", 0) if isinstance(obs, dict) else getattr(obs, "day", 0)
    hour = obs.get("hour", 0) if isinstance(obs, dict) else getattr(obs, "hour", 0)
    step = obs.get("step", 0) if isinstance(obs, dict) else getattr(obs, "step", 0)
    if _planner is None or step == 0 or (day == 0 and hour == 0):
        _planner = Planner(bootstrap_mode="goose_only")

    return _planner.decide(obs)
