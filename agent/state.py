"""
agent/state.py — Parse observation thành GameState object có field rõ ràng.

Xác nhận từ source code kaggriculture.py:
  - obs.farms[i]: money, tiles (10×10), farmer [x,y], hands, unlocked_quadrants, hires_today
  - obs.private: shed {item: int}, seeds {crop: int}, inventories [{item: int}]
  - obs.market: inventory {item: int}, prices {item: int}
  - obs.town: unlocked_shops [str]
  - obs.day, obs.hour, obs.step, obs.player
"""

from __future__ import annotations
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("kaggriculture.state")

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
