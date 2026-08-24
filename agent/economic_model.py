"""
agent/economic_model.py — Mô hình kinh tế hợp nhất (Crop + Livestock) cho Agent v2 (Giai đoạn 3).

So sánh lợi nhuận của CẢ CÂY TRỒNG VÀ ĐỘNG VẬT trên cùng một thang đo (profit_per_day):
  profit_per_day = (expected_revenue - input_cost) / time_horizon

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
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from agent.state import CROPS, ANIMALS, PRODUCTS, GameState
from agent.crop_manager import CROP_ROI_TABLE, BASE_PRICES as CROP_BASE_PRICES
from agent.livestock_manager import ANIMAL_ROI_TABLE, BASE_PRICES as ANIMAL_BASE_PRICES

logger = logging.getLogger("kaggriculture.economic_model")

# Land expansion prices (từ source code dòng 97)
LAND_PRICES = [1000, 2000, 4000]


@dataclass
class InvestmentOption:
    """Một lựa chọn đầu tư (cây trồng hoặc động vật)."""
    asset_type: str        # "CROP" hoặc "LIVESTOCK"
    name: str              # "TOMATO", "GOOSE", etc.
    cost: float            # Chi phí ban đầu (seed hoặc animal)
    daily_running_cost: float  # Chi phí duy trì mỗi ngày (0 cho crop, ~25 cho animal)
    days_needed: int       # Số ngày từ khi đầu tư đến khi bắt đầu có doanh thu
    expected_revenue: float # Tổng doanh thu dự kiến
    expected_profit: float  # Tổng lợi nhuận dự kiến
    profit_per_day: float   # Lợi nhuận trên ngày
    viable: bool           # Còn đủ thời gian trong game không


class EconomicModel:
    """
    Mô hình kinh tế hợp nhất đánh giá ROI cho cả cây trồng và chăn nuôi.
    """

    def __init__(self) -> None:
        pass

    def evaluate_crop(self, crop: str, state: GameState) -> InvestmentOption:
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

        return InvestmentOption(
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

    def evaluate_animal(self, animal: str, state: GameState) -> InvestmentOption:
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
        # Chi phí nuôi: 1 wheat/ngày cho đến hết game
        wheat_cost = days_left * wheat_price
        profit = revenue - roi.cost - wheat_cost
        ppd = profit / max(1, days_left)
        viable = days_left >= roi.first_yield_day + 2 and harvests > 0

        return InvestmentOption(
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

    def ranked_investments(
        self, state: GameState, viable_only: bool = True
    ) -> List[InvestmentOption]:
        """
        Xếp hạng tất cả các cơ hội đầu tư (Crops + Livestock) theo profit_per_day.
        """
        options: List[InvestmentOption] = []

        for crop in CROPS:
            opt = self.evaluate_crop(crop, state)
            if not viable_only or opt.viable:
                options.append(opt)

        for animal in ANIMALS:
            opt = self.evaluate_animal(animal, state)
            if not viable_only or opt.viable:
                options.append(opt)

        options.sort(key=lambda x: -x.profit_per_day)
        return options

    def opportunity_cost_analysis(self, state: GameState) -> Dict[str, float]:
        """
        Phân tích Opportunity Cost mở rộng cho cả 3 hướng:
        1. Đầu tư Crop (mua seed tốt nhất)
        2. Đầu tư Livestock (mua con giống tốt nhất)
        3. Tích tiền mua đất (Land Expansion)
        """
        days_left = state.days_left
        money = state.money

        # 1. Best crop value
        crop_options = [self.evaluate_crop(c, state) for c in CROPS if self.evaluate_crop(c, state).viable]
        best_crop_val = max((c.profit_per_day * days_left for c in crop_options), default=0.0)

        # 2. Best livestock value
        animal_options = [self.evaluate_animal(a, state) for a in ANIMALS if self.evaluate_animal(a, state).viable]
        best_animal_val = max((a.profit_per_day * days_left for a in animal_options), default=0.0)

        # 3. Save for land value
        n_extra = len(state.my_farm.unlocked_quadrants) - 1
        save_for_land_val = 0.0
        if n_extra < len(LAND_PRICES) and days_left > 12:
            land_cost = LAND_PRICES[n_extra]
            if money >= land_cost:
                # 25 ô × trung bình profit_per_day × ngày còn lại
                avg_ppd = sum(c.profit_per_day for c in crop_options) / max(1, len(crop_options))
                save_for_land_val = 25 * avg_ppd * max(0, days_left - 3)

        return {
            "best_crop_value": best_crop_val,
            "best_animal_value": best_animal_val,
            "save_for_land_value": save_for_land_val,
        }
