"""
agent/economic_model.py — Mô hình kinh tế hợp nhất (Crop + Livestock) cho Agent v2 (Giai đoạn 3/4).

So sánh lợi nhuận của CẢ CÂY TRỒNG VÀ ĐỘNG VẬT trên cùng một thang đo.

Công thức Composite Score (Giai đoạn 4):
  adjusted_ppd = raw_ppd / (1 + payback_weight × (days_to_first_yield / days_remaining))
  shadow_price_per_turn = best_crop_ppd / TURNS_PER_DAY  (dynamic từ best viable crop)
  turn_cost_per_day = turns_per_day_for_asset × shadow_price_per_turn
  composite_score = adjusted_ppd - turn_cost_per_day

Các tham số lấy trực tiếp từ source code kaggriculture.py:
  Crops:
    WHEAT:      seed=10,  first=2,  max_day=4,  interval=0, yield=4 (unferti), ongoing=False, base_price=25
    CARROT:     seed=20,  first=2,  max_day=3,  interval=0, yield=3 (unferti), ongoing=False, base_price=35
    TOMATO:     seed=50,  first=8,  max_day=8,  interval=1, yield=4, ongoing=True, base_price=60
    STRAWBERRY: seed=100, first=10, max_day=10, interval=2, yield=4, ongoing=True, base_price=120
    MELON:      seed=80,  first=10, max_day=12, interval=0, yield=6 (unferti), ongoing=False, base_price=250

  Livestock:
    GOOSE: cost=300, structure=COOP,    first=4, interval=1, max_held=4, product=EGG,  base_price=50
    COW:   cost=400, structure=PASTURE, first=8, interval=2, max_held=6, product=MILK, base_price=160
    SHEEP: cost=500, structure=PASTURE, first=6, interval=3, max_held=6, product=WOOL, base_price=200
"""

from __future__ import annotations
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from agent.state import CROPS, ANIMALS, PRODUCTS, GameState
from agent.crop_manager import CROP_ROI_TABLE, BASE_PRICES as CROP_BASE_PRICES
from agent.livestock_manager import ANIMAL_ROI_TABLE, BASE_PRICES as ANIMAL_BASE_PRICES

logger = logging.getLogger("kaggriculture.economic_model")

# Land expansion prices (từ source code dòng 97)
LAND_PRICES = [1000, 2000, 4000]

# Số turns/ngày farmer cần để duy trì 1 con animal (FEED + CARE + di chuyển trung bình).
# Conservative estimate: GOOSE trên COOP nhỏ hơn, COW/SHEEP trên PASTURE xa hơn.
TURNS_PER_DAY_PER_ANIMAL: Dict[str, float] = {
    "GOOSE": 2.5,   # FEED(1) + CARE(1) + move(0.5 avg)
    "COW":   3.5,   # FEED(1) + CARE(1) + move(1.5 avg, PASTURE thường xa hơn)
    "SHEEP": 3.0,   # FEED(1) + CARE(1) + move(1.0 avg)
}

# Số turns/ngày farmer cần để duy trì 1 ô crop (tưới nước)
TURNS_PER_DAY_PER_CROP: Dict[str, float] = {
    "WHEAT": 1.0, "CARROT": 1.0, "TOMATO": 1.0,
    "STRAWBERRY": 1.0, "MELON": 1.0,
}

# Tổng số turns trong 1 ngày game
TURNS_PER_DAY: int = 24

# Payback weight mặc định (backtest với 0.5, 1.0, 2.0)
DEFAULT_PAYBACK_WEIGHT: float = 1.0

# Chỉ recommend asset nếu composite_score > threshold (tránh bỏ qua hoàn toàn khi scores âm)
COMPOSITE_SCORE_MIN_THRESHOLD: float = -5.0


@dataclass
class InvestmentOption:
    """Một lựa chọn đầu tư (cây trồng hoặc động vật)."""
    asset_type: str           # "CROP" hoặc "LIVESTOCK"
    name: str                 # "TOMATO", "GOOSE", etc.
    cost: float               # Chi phí ban đầu (seed hoặc animal)
    daily_running_cost: float # Chi phí duy trì mỗi ngày (0 cho crop, ~25 cho animal)
    days_needed: int          # Số ngày từ khi đầu tư đến khi bắt đầu có doanh thu
    expected_revenue: float   # Tổng doanh thu dự kiến
    expected_profit: float    # Tổng lợi nhuận dự kiến
    profit_per_day: float     # PPD raw (chưa điều chỉnh)
    viable: bool              # Còn đủ thời gian trong game không
    # Composite scoring fields (Giai đoạn 4)
    adjusted_ppd: float = 0.0      # PPD sau chiết khấu payback horizon
    turn_cost_per_day: float = 0.0 # Chi phí cơ hội lượt farmer mỗi ngày
    composite_score: float = 0.0   # Final score = adjusted_ppd - turn_cost_per_day


class EconomicModel:
    """
    Mô hình kinh tế hợp nhất đánh giá ROI cho cả cây trồng và chăn nuôi.

    Giai đoạn 4: Sử dụng Composite Score thay vì PPD thuần:
      1. Payback Horizon Discount — phạt asset có first_yield_day dài
      2. Turn-Opportunity-Cost — phạt asset tốn nhiều lượt farmer/ngày
    """

    def __init__(self) -> None:
        pass

    # ─── Shadow Price ─────────────────────────────────────────────────────────

    def _shadow_price_per_turn(self, state: GameState) -> float:
        """
        Tính giá trị ước lượng của 1 lượt farmer nếu dùng cho việc tốt nhất.

        = best_viable_crop_ppd / TURNS_PER_DAY

        Nếu không có crop nào viable (cuối game), trả về 0.
        """
        best_crop_ppd = 0.0
        for crop in CROPS:
            roi = CROP_ROI_TABLE[crop]
            if not roi.viable_at_day(state.day, state.days_left):
                continue
            current_price = state.market.prices.get(crop, roi.base_price)
            ppd = roi.profit_per_day_at_price(current_price)
            if ppd > best_crop_ppd:
                best_crop_ppd = ppd
        return best_crop_ppd / TURNS_PER_DAY

    # ─── Composite Score Calculation ─────────────────────────────────────────

    def _adjusted_ppd(
        self,
        raw_ppd: float,
        days_to_first_yield: int,
        days_remaining: int,
        payback_weight: float,
    ) -> float:
        """
        Chiết khấu PPD theo payback horizon:
          adjusted = raw_ppd / (1 + payback_weight × (days_to_first_yield / days_remaining))
        """
        if days_remaining <= 0:
            return 0.0
        discount = 1.0 + payback_weight * (days_to_first_yield / days_remaining)
        return raw_ppd / discount

    def composite_score_for_investment(
        self,
        opt: InvestmentOption,
        state: GameState,
        payback_weight: float = DEFAULT_PAYBACK_WEIGHT,
    ) -> Tuple[float, float, float]:
        """
        Tính composite score cho một InvestmentOption.

        Returns:
            (adjusted_ppd, turn_cost_per_day, composite_score)
        """
        days_remaining = max(1, state.days_left)
        shadow_price = self._shadow_price_per_turn(state)

        # Bước 1: Payback Horizon Discount
        adj_ppd = self._adjusted_ppd(
            opt.profit_per_day, opt.days_needed, days_remaining, payback_weight
        )

        # Bước 2: Turn-Opportunity-Cost
        if opt.asset_type == "LIVESTOCK":
            turns_needed = TURNS_PER_DAY_PER_ANIMAL.get(opt.name, 3.0)
        else:
            turns_needed = TURNS_PER_DAY_PER_CROP.get(opt.name, 1.0)
        turn_cost = turns_needed * shadow_price

        score = adj_ppd - turn_cost
        return adj_ppd, turn_cost, score

    # ─── Evaluate Individual Assets ──────────────────────────────────────────

    def evaluate_crop(
        self,
        crop: str,
        state: GameState,
        payback_weight: float = DEFAULT_PAYBACK_WEIGHT,
    ) -> InvestmentOption:
        """Đánh giá 1 loại crop dựa trên giá thị trường hiện tại."""
        roi = CROP_ROI_TABLE[crop]
        current_price = state.market.prices.get(crop, roi.base_price)
        days_left = state.days_left

        if roi.ongoing:
            unferti_yield = roi.max_yield
            days_occupy = min(days_left, roi.first_yield_day + roi.max_yield)
        else:
            unferti_yield = {"WHEAT": 4, "CARROT": 3, "MELON": 6}.get(crop, roi.max_yield)
            days_occupy = roi.max_yield_day + 1

        revenue = unferti_yield * current_price
        profit = revenue - roi.seed_cost
        ppd = profit / max(1, days_occupy)
        viable = roi.viable_at_day(state.day, days_left)

        opt = InvestmentOption(
            asset_type="CROP",
            name=crop,
            cost=float(roi.seed_cost),
            daily_running_cost=0.0,
            days_needed=roi.first_yield_day,
            expected_revenue=revenue,
            expected_profit=profit,
            profit_per_day=ppd,
            viable=viable,
        )
        adj_ppd, turn_cost, score = self.composite_score_for_investment(opt, state, payback_weight)
        opt.adjusted_ppd = adj_ppd
        opt.turn_cost_per_day = turn_cost
        opt.composite_score = score
        return opt

    def evaluate_animal(
        self,
        animal: str,
        state: GameState,
        payback_weight: float = DEFAULT_PAYBACK_WEIGHT,
    ) -> InvestmentOption:
        """Đánh giá 1 loại animal dựa trên giá sản phẩm và giá Wheat hiện tại."""
        roi = ANIMAL_ROI_TABLE[animal]
        product = roi.product
        product_price = state.market.prices.get(product, roi.base_price)
        wheat_price = state.market.prices.get("WHEAT", 25)
        days_left = state.days_left

        # Số lần thu hoạch còn lại nếu mua và đặt hôm nay
        days_after_first = max(0, days_left - roi.first_yield_day)
        harvests = (days_after_first // roi.interval) + 1 if days_left >= roi.first_yield_day + 1 else 0

        revenue = harvests * product_price
        wheat_cost = days_left * wheat_price
        profit = revenue - roi.cost - wheat_cost
        ppd = profit / max(1, days_left)
        viable = days_left >= roi.first_yield_day + 2 and harvests > 0

        opt = InvestmentOption(
            asset_type="LIVESTOCK",
            name=animal,
            cost=float(roi.cost),
            daily_running_cost=float(wheat_price),
            days_needed=roi.first_yield_day,
            expected_revenue=revenue,
            expected_profit=profit,
            profit_per_day=ppd,
            viable=viable,
        )
        adj_ppd, turn_cost, score = self.composite_score_for_investment(opt, state, payback_weight)
        opt.adjusted_ppd = adj_ppd
        opt.turn_cost_per_day = turn_cost
        opt.composite_score = score
        return opt

    # ─── Ranked Investments ───────────────────────────────────────────────────

    def ranked_investments(
        self,
        state: GameState,
        viable_only: bool = True,
        payback_weight: float = DEFAULT_PAYBACK_WEIGHT,
    ) -> List[InvestmentOption]:
        """
        Xếp hạng tất cả các cơ hội đầu tư (Crops + Livestock) theo composite_score.
        """
        options: List[InvestmentOption] = []

        for crop in CROPS:
            opt = self.evaluate_crop(crop, state, payback_weight)
            if not viable_only or opt.viable:
                options.append(opt)

        for animal in ANIMALS:
            opt = self.evaluate_animal(animal, state, payback_weight)
            if not viable_only or opt.viable:
                options.append(opt)

        options.sort(key=lambda x: -x.composite_score)
        return options

    def ranked_animals_composite(
        self,
        state: GameState,
        available_only: bool = True,
        payback_weight: float = DEFAULT_PAYBACK_WEIGHT,
    ) -> List[Tuple[str, float]]:
        """
        Xếp hạng animals theo composite_score.

        Returns:
            List[(animal_name, composite_score)] sắp xếp giảm dần.
        """
        results = []
        for animal in ANIMALS:
            opt = self.evaluate_animal(animal, state, payback_weight)
            if available_only and not opt.viable:
                continue
            results.append((animal, opt.composite_score))
        results.sort(key=lambda x: -x[1])
        return results

    # ─── Opportunity Cost Analysis ────────────────────────────────────────────

    def opportunity_cost_analysis(self, state: GameState) -> Dict[str, float]:
        """
        Phân tích Opportunity Cost mở rộng cho cả 3 hướng:
        1. Đầu tư Crop (mua seed tốt nhất)
        2. Đầu tư Livestock (mua con giống tốt nhất)
        3. Tích tiền mua đất (Land Expansion)
        """
        days_left = state.days_left
        money = state.money

        # 1. Best crop value (composite score)
        crop_options = [self.evaluate_crop(c, state) for c in CROPS if self.evaluate_crop(c, state).viable]
        best_crop_val = max((c.composite_score * days_left for c in crop_options), default=0.0)

        # 2. Best livestock value (composite score)
        animal_options = [self.evaluate_animal(a, state) for a in ANIMALS if self.evaluate_animal(a, state).viable]
        best_animal_val = max((a.composite_score * days_left for a in animal_options), default=0.0)

        # 3. Save for land value
        n_extra = len(state.my_farm.unlocked_quadrants) - 1
        save_for_land_val = 0.0
        if n_extra < len(LAND_PRICES) and days_left > 12:
            land_cost = LAND_PRICES[n_extra]
            if money >= land_cost:
                avg_score = sum(c.composite_score for c in crop_options) / max(1, len(crop_options))
                save_for_land_val = 25 * avg_score * max(0, days_left - 3)

        return {
            "best_crop_value": best_crop_val,
            "best_animal_value": best_animal_val,
            "save_for_land_value": save_for_land_val,
        }
