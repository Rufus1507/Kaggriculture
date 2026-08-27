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

from __future__ import annotations
import logging
from typing import Any, Dict, List, Optional, Tuple

from agent.state import (
    CROPS, ANIMALS, GameState, PlantTile, WeedTile, AnimalTile,
    SHED_TILES, SHED_TILES_SET, FARMER_DEFAULT_SPAWN, BOARD_SIZE
)
from agent.crop_manager import CropManager, CROP_ROI_TABLE
from agent.money_manager import MoneyManager
from agent.price_tracker import PriceTracker
from agent.pathfinding import next_step_toward, manhattan_distance
from agent.livestock_manager import LivestockManager, ANIMAL_ROI_TABLE

logger = logging.getLogger("kaggriculture.planner")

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
                    from agent.economic_model import EconomicModel
                    em = EconomicModel()
                    ranked = em.ranked_animals_composite_v2(state, available_only=True)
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
