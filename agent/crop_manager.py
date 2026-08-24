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

from __future__ import annotations
import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from agent.state import CROPS, FarmState, GameState, PlantTile, WeedTile, SHED_TILES_SET

logger = logging.getLogger("kaggriculture.crop_manager")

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
        from agent.state import CROPS as _CROPS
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
