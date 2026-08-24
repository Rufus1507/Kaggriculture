"""
agent/planner_v1.py — Planner v1: Rule-based thuần (Giai đoạn 2).

KHÔNG có economic optimization:
  - Không ROI table, không profit_per_day, không season phase
  - Không price tracking, không smart sell
  - Không opportunity cost, không land expansion
  - Chọn seed: mua loại rẻ nhất có thể, bất kỳ cây nào cần trồng thì trồng

Priority order (Giai đoạn 2 — sau retrofit livestock):
    PICKUP_WHEAT > FEED_ANIMAL > WATER (khẩn cấp) > WATER > CARE_ANIMAL
    > HARVEST (crop+animal) > DROP > DIG > COLLECT_FERT > PLANT
    > PLACE_ANIMAL > BUY_SEED (cheapest) > MOVE
"""

from __future__ import annotations
import logging
from typing import Any, Dict, List, Optional, Tuple

from agent.state import (
    CROPS, ANIMALS, GameState, PlantTile, WeedTile, AnimalTile,
    SHED_TILES, SHED_TILES_SET, BOARD_SIZE
)
from agent.money_manager import MoneyManager
from agent.pathfinding import next_step_toward, manhattan_distance
from agent.livestock_manager import LivestockManager, ANIMAL_ROI_TABLE

logger = logging.getLogger("kaggriculture.planner_v1")

MIN_RESERVE = 50.0

# Thứ tự ưu tiên seed mua: rẻ nhất trước (không tính ROI)
_SEED_PRIORITY_V1 = ["WHEAT", "CARROT", "TOMATO", "MELON", "STRAWBERRY"]


class PlannerV1:
    """
    Planner v1 — Rule-based thuần Giai đoạn 2.

    Không có bất kỳ economic optimization nào từ Giai đoạn 3.
    Dùng để làm baseline so sánh với Agent v2.
    """

    def __init__(self) -> None:
        self.money_manager = MoneyManager(min_reserve=MIN_RESERVE)
        self.livestock_manager = LivestockManager()
        self._last_pos: Optional[Tuple[int, int]] = None
        self._stuck_count: int = 0
        self._turn_count: int = 0

    def decide(self, obs: Any) -> Dict:
        """Entry point: quyết định action cho 1 turn."""
        try:
            state = GameState.from_obs(obs)
            return self._plan(state)
        except Exception as e:
            logger.error("PlannerV1 error: %s — PASS", e, exc_info=True)
            return {"farmer": ["PASS"], "hands": [], "market": []}

    def _plan(self, state: GameState) -> Dict:
        self._turn_count += 1

        # ── Market orders: bán tất cả ngay (không tính trend) ──────────────
        market_orders: List[List] = []

        # Bán hết shed không cần tính gì
        sell_orders = self._simple_sell_orders(state)
        market_orders.extend(sell_orders)

        # Mua WHEAT nếu cần cho ăn animal và không có (ưu tiên trước seed)
        remaining = 10 - len(market_orders)
        wheat_orders = self.livestock_manager.wheat_buy_orders_for_feed(state)
        market_orders.extend(wheat_orders[:remaining])

        # Mua animal nếu có chuồng trống và đủ điều kiện (v1: đơn giản)
        remaining = 10 - len(market_orders)
        animal_orders = self._simple_buy_animal_orders(state)
        market_orders.extend(animal_orders[:remaining])

        # Mua seed loại rẻ nhất nếu thiếu (không tính ROI)
        remaining = 10 - len(market_orders)
        buy_orders = self._simple_buy_orders(state)
        market_orders.extend(buy_orders[:remaining])

        # ── Farmer action ───────────────────────────────────────────────────
        farmer_action = self._choose_farmer_action(state)

        # Unstuck
        pos = state.farmer_pos
        if self._last_pos == pos and farmer_action == ["PASS"]:
            self._stuck_count += 1
            if self._stuck_count > 3:
                farmer_action = self._unstuck(pos)
                self._stuck_count = 0
        else:
            self._stuck_count = 0
        self._last_pos = pos

        return {
            "farmer": farmer_action,
            "hands":  [],
            "market": market_orders,
        }

    # ─── Market helpers (v1: đơn giản, không tính trend) ──────────────────

    def _simple_sell_orders(self, state: GameState) -> List[List]:
        """Bán tất cả trong shed ngay (không tính giá trend)."""
        orders = []
        shed = state.private.shed
        for item in ["WHEAT", "CARROT", "TOMATO", "STRAWBERRY", "MELON",
                     "EGG", "MILK", "WOOL"]:
            qty = shed.get(item, 0)
            if qty > 0:
                orders.append(["SELL", item, qty])
                if len(orders) >= 8:
                    break
        return orders

    def _simple_buy_orders(self, state: GameState) -> List[List]:
        """
        Mua seed theo thứ tự rẻ nhất (không tính ROI, không tính viable_at_day).

        Logic v1 thuần: có tiền + chưa đủ seed → mua, không quan tâm loại nào
        hiệu quả nhất.
        """
        if state.days_left < 3:
            return []

        total_seeds = sum(state.private.seeds.values())
        if total_seeds >= 10:  # Đủ rồi, không mua thêm
            return []

        orders = []
        for crop in _SEED_PRIORITY_V1:
            if len(orders) >= 2:
                break
            current = state.private.seeds.get(crop, 0)
            if current >= 3:
                continue
            if not self.money_manager.can_buy_seed(state, crop, 1):
                continue
            buy_n = min(2, 3 - current)
            orders.extend(self.money_manager.seed_buy_orders(state, crop, buy_n))

        return orders

    def _simple_buy_animal_orders(self, state: GameState) -> List[List]:
        """
        Mua animal theo logic v1 đơn giản:
        - Nếu có chuồng trống (COOP/PASTURE) và không có animal sẵn trong shed
        - Còn đủ ngày (>=5) và đủ tiền (cost + buffer $300)
        - GOOSE ưu tiên vì rẻ và nhanh nhất
        """
        if state.days_left < 5:
            return []

        orders = []
        # Đếm chuồng trống và animal đang chờ trong shed
        empty_coops = 0
        empty_pastures = 0
        for _, t in state.my_farm.animal_positions():
            if not t.animal:
                if t.kind == "COOP":
                    empty_coops += 1
                elif t.kind == "PASTURE":
                    empty_pastures += 1

        goose_in_shed = state.private.shed.get("GOOSE", 0)
        cow_in_shed = state.private.shed.get("COW", 0)
        sheep_in_shed = state.private.shed.get("SHEEP", 0)

        # Mua GOOSE cho chuồng gà trống
        need_goose = max(0, empty_coops - goose_in_shed)
        if need_goose > 0:
            roi = ANIMAL_ROI_TABLE["GOOSE"]
            if state.money - roi.cost > 300:
                orders.append(["BUY_ANIMAL", "GOOSE", need_goose])

        # Mua COW (rẻ hơn SHEEP) cho chuồng trâu trống
        need_pasture = max(0, empty_pastures - (cow_in_shed + sheep_in_shed))
        if need_pasture > 0 and state.days_left >= 10:
            roi = ANIMAL_ROI_TABLE["COW"]
            if state.money - roi.cost > 300:
                orders.append(["BUY_ANIMAL", "COW", need_pasture])

        return orders

    # ─── Farmer action (v1: same priority order as task.md G2) ───────────

    def _choose_farmer_action(self, state: GameState) -> List:
        """
        Priority (sau retrofit livestock):
        PICKUP_WHEAT > FEED_ANIMAL > WATER (urgent) > WATER > CARE_ANIMAL
        > HARVEST (crop+animal) > DROP > DIG > COLLECT_FERT > PLANT
        > PLACE_ANIMAL > MOVE

        Không có season phase, không tính ROI khi chọn cây trồng.
        """
        pos = state.farmer_pos
        tile = state.my_farm.get_tile(pos[0], pos[1])
        farmer_inv = state.private.farmer_inventory()

        # ── A0. PICKUP WHEAT nếu cần feed animal nhưng chưa có WHEAT ──────
        animals_need_feed = self.livestock_manager.animal_positions_needing_feed(state)
        if animals_need_feed and farmer_inv.get("WHEAT", 0) == 0:
            wheat_in_shed = state.private.shed.get("WHEAT", 0)
            if wheat_in_shed > 0:
                # Phải đứng kề shed để PICKUP
                if pos in SHED_TILES_SET:
                    return ["PICKUP", "WHEAT", min(len(animals_need_feed) + 1, wheat_in_shed)]
                shed_target = self._nearest(pos, list(SHED_TILES_SET))
                if shed_target:
                    step = next_step_toward(pos, shed_target)
                    if step and step != "PASS":
                        return [step]

        # ── A1. FEED animal khẩn cấp (không feed 2 ngày → mất animal) ────
        if animals_need_feed and farmer_inv.get("WHEAT", 0) > 0:
            nearest_feed = self._nearest(pos, [p for p, _ in animals_need_feed])
            if nearest_feed == pos:
                return ["FEED"]
            step = next_step_toward(pos, nearest_feed)
            if step and step != "PASS":
                return [step]

        # ── A2. WATER khẩn cấp ─────────────────────────────────────────────
        if isinstance(tile, PlantTile) and tile.needs_water():
            if tile.consecutive_unwatered >= 1:
                return ["WATER"]

        # ── B. WATER bình thường ───────────────────────────────────────────
        water_targets = self._tiles_needing_water(state)
        if water_targets:
            nearest = self._nearest(pos, water_targets)
            if nearest == pos:
                return ["WATER"]
            step = next_step_toward(pos, nearest)
            if step and step != "PASS":
                return [step]

        # ── C. CARE animal (bonus yield — sau water) ───────────────────────
        care_targets = self.livestock_manager.animal_positions_need_care(state)
        if care_targets:
            nearest_care = self._nearest(pos, [p for p, _ in care_targets])
            if nearest_care == pos:
                return ["CARE"]
            step = next_step_toward(pos, nearest_care)
            if step and step != "PASS":
                return [step]

        # ── D. HARVEST (crop và animal) ────────────────────────────────────
        harvest_targets = self._tiles_ready_harvest(state)
        # Thêm animal harvest
        animal_harvest = [
            pos for pos, t in self.livestock_manager.animal_positions_ready_harvest(state)
        ]
        all_harvest = harvest_targets + animal_harvest
        if all_harvest:
            nearest = self._nearest(pos, all_harvest)
            if nearest == pos:
                return ["HARVEST"]
            step = next_step_toward(pos, nearest)
            if step and step != "PASS":
                return [step]

        # ── E. DROP vào shed ───────────────────────────────────────────────
        if sum(farmer_inv.values()) > 0:
            if pos in SHED_TILES_SET:
                return ["DROP"]
            shed_target = self._nearest(pos, list(SHED_TILES_SET))
            if shed_target:
                step = next_step_toward(pos, shed_target)
                if step and step != "PASS":
                    return [step]

        # ── F. DIG cỏ đang đứng ───────────────────────────────────────────
        if isinstance(tile, WeedTile):
            return ["DIG"]

        # ── G. COLLECT_FERTILIZER từ animal ───────────────────────────────
        fert_positions = self.livestock_manager.positions_with_fertilizer(state)
        if fert_positions:
            nearest_fert = self._nearest(pos, fert_positions)
            if nearest_fert == pos:
                return ["COLLECT_FERTILIZER"]
            step = next_step_toward(pos, nearest_fert)
            if step and step != "PASS":
                return [step]

        # ── H. PLANT (bất kỳ seed nào đang có, không tính ROI) ────────────
        best_seed = self._any_seed_to_plant(state)
        if best_seed:
            if tile is None and pos not in SHED_TILES_SET:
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

        # ── I. PLACE animal vào chuồng trống ──────────────────────────────
        place_action = self._try_place_animal(state, pos, tile)
        if place_action:
            return place_action

        # ── J. DIG cỏ gần nhất ────────────────────────────────────────────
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

    def _try_place_animal(self, state: GameState, pos: Tuple[int, int], tile: Any) -> Optional[List]:
        """
        Thử PLACE animal vào chuồng trống.

        Logic v1 đơn giản:
        - Kiểm tra trong farmer inventory có animal không
        - Kiểm tra đang đứng trên chuồng phù hợp chưa có animal
        - Hoặc di chuyển đến chuồng phù hợp
        """
        farmer_inv = state.private.farmer_inventory()

        # Kiểm tra inventory có animal không
        for animal, ad in ANIMALS.items():
            if farmer_inv.get(animal, 0) <= 0:
                continue
            # Tìm chuồng trống phù hợp
            for apos, atile in state.my_farm.animal_positions():
                if not atile.animal and atile.kind == ad["structure"]:
                    if apos == pos:
                        return ["PLACE", animal]
                    step = next_step_toward(pos, apos)
                    if step and step != "PASS":
                        return [step]

        # Kiểm tra shed có animal để PICKUP không
        for animal, ad in ANIMALS.items():
            if state.private.shed.get(animal, 0) <= 0:
                continue
            # Kiểm tra có chuồng trống phù hợp không
            has_empty = any(
                not atile.animal and atile.kind == ad["structure"]
                for _, atile in state.my_farm.animal_positions()
            )
            if has_empty:
                # PICKUP từ shed
                if pos in SHED_TILES_SET:
                    return ["PICKUP", animal, 1]
                shed_target = self._nearest(pos, list(SHED_TILES_SET))
                if shed_target:
                    step = next_step_toward(pos, shed_target)
                    if step and step != "PASS":
                        return [step]

        return None

    def _try_build_and_place(self, state: GameState, pos: Tuple[int, int], tile: Any) -> Optional[List]:
        """
        Xây chuồng nếu có animal trong shed và có ô trống.
        V1: đơn giản — không tính ROI, không tính vị trí tốt nhất.
        """
        # Kiểm tra có animal trong shed không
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

        # Xây nếu cần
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

    # ─── Helpers ──────────────────────────────────────────────────────────

    def _any_seed_to_plant(self, state: GameState) -> Optional[str]:
        """
        Chọn bất kỳ seed nào đang có (v1: không tính ROI, không tính viable).
        Thứ tự ưu tiên: seed rẻ nhất trước (WHEAT > CARROT > TOMATO > ...).
        """
        for crop in _SEED_PRIORITY_V1:
            if state.private.has_seed(crop):
                return crop
        return None

    def _tiles_needing_water(self, state: GameState) -> List[Tuple[int, int]]:
        result = []
        for pos, tile in state.my_farm.all_plant_positions():
            if isinstance(tile, PlantTile) and tile.needs_water():
                result.append(pos)
        return result

    def _tiles_ready_harvest(self, state: GameState) -> List[Tuple[int, int]]:
        """Thu hoạch khi đủ age (v1: không có harvest_aggressively logic)."""
        result = []
        for pos, tile in state.my_farm.all_plant_positions():
            if not isinstance(tile, PlantTile):
                continue
            cd = CROPS.get(tile.crop, {})
            age = state.day - tile.planted_day
            if tile.yield_units <= 0:
                continue
            if age < cd.get("first_yield_day", 0):
                continue
            if cd.get("ongoing"):
                result.append(pos)
            else:
                if age >= cd.get("max_yield_day", 0):
                    result.append(pos)
        return result

    def _nearest(
        self, pos: Tuple[int, int], targets: List[Tuple[int, int]]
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
            if move == "NORTH" and y > 0:  return [move]
            if move == "SOUTH" and y < 9:  return [move]
            if move == "EAST"  and x < 9:  return [move]
            if move == "WEST"  and x > 0:  return [move]
        return ["PASS"]
