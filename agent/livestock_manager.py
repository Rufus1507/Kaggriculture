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

from __future__ import annotations
import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from agent.state import ANIMALS, AnimalTile, FarmState, GameState, SHED_TILES_SET

logger = logging.getLogger("kaggriculture.livestock_manager")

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
            from agent.crop_manager import CROP_ROI_TABLE as _CROP_ROI  # noqa: local import OK, no circular
            from agent.state import CROPS as _CROPS
            best_crop_ppd = 0.0
            for crop_name, crop_roi in _CROP_ROI.items():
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
