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


# Chi phí xây dựng chuồng trại từ source code kaggriculture.py
STRUCTURE_COSTS: Dict[str, int] = {
    "COOP": 300,
    "PASTURE": 400,
}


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
    # Composite scoring fields v1
    adjusted_ppd: float = 0.0      # PPD sau chiết khấu payback horizon
    turn_cost_per_day: float = 0.0 # Chi phí cơ hội lượt farmer mỗi ngày
    composite_score: float = 0.0   # Final score v1 = adjusted_ppd - turn_cost_per_day
    # Composite scoring fields v2 (Giai đoạn 4 mở rộng)
    structure_cost: float = 0.0           # Chi phí xây dựng chuồng
    total_upfront_capital: float = 0.0    # Vốn ban đầu = animal + structure
    capital_opportunity_cost: float = 0.0 # Chi phí cơ hội của vốn khóa sớm
    compounding_bonus: float = 0.0        # Thưởng tốc độ vòng quay vốn (tái đầu tư Melon)
    watering_risk_penalty: float = 0.0    # Phạt rủi ro trễ tưới Melon do khoảng cách
    composite_score_v2: float = 0.0       # Final score v2 đầy đủ 3 yếu tố


class EconomicModel:
    """
    Mô hình kinh tế hợp nhất đánh giá ROI cho cả cây trồng và chăn nuôi.

    Giai đoạn 4:
      - Composite Score v1: Payback Horizon + Turn Opportunity Cost
      - Composite Score v2: Bổ sung Structure Capital + Cashflow Compounding + Watering Risk
    """

    def __init__(self) -> None:
        pass

    # ─── Shadow Price & Crop Metrics ──────────────────────────────────────────

    def _shadow_price_per_turn(self, state: GameState) -> float:
        """
        Tính giá trị ước lượng của 1 lượt farmer nếu dùng cho việc tốt nhất.
        = best_viable_crop_ppd / TURNS_PER_DAY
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

    def _best_crop_roi_metrics(self, state: GameState) -> Tuple[float, float, int]:
        """
        Trả về (best_crop_net_margin, best_crop_daily_roc, best_crop_cycle_days).
        Mặc định: Melon (lãi ~$1420 / vốn $80 = 17.75x trong 12 ngày).
        """
        melon_roi = CROP_ROI_TABLE.get("MELON")
        if melon_roi and melon_roi.viable_at_day(state.day, state.days_left):
            current_price = state.market.prices.get("MELON", melon_roi.base_price)
            rev = 6 * current_price
            profit = rev - melon_roi.seed_cost
            roc = profit / melon_roi.seed_cost  # ~17.75
            cycle = melon_roi.max_yield_day + 1 # 12 days
            return roc, roc / cycle, cycle
        return 10.0, 1.0, 10

    # ─── Composite Score v1 Calculation ───────────────────────────────────────

    def _adjusted_ppd(
        self,
        raw_ppd: float,
        days_to_first_yield: int,
        days_remaining: int,
        payback_weight: float,
    ) -> float:
        """Chiết khấu PPD theo payback horizon."""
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
        """Tính composite score v1."""
        days_remaining = max(1, state.days_left)
        shadow_price = self._shadow_price_per_turn(state)

        adj_ppd = self._adjusted_ppd(
            opt.profit_per_day, opt.days_needed, days_remaining, payback_weight
        )

        if opt.asset_type == "LIVESTOCK":
            turns_needed = TURNS_PER_DAY_PER_ANIMAL.get(opt.name, 3.0)
        else:
            turns_needed = TURNS_PER_DAY_PER_CROP.get(opt.name, 1.0)
        turn_cost = turns_needed * shadow_price

        score = adj_ppd - turn_cost
        return adj_ppd, turn_cost, score

    # ─── Composite Score v2 Calculation (3 Yếu Tố Mới) ─────────────────────────

    def evaluate_animal_v2(
        self,
        animal: str,
        state: GameState,
        payback_weight: float = DEFAULT_PAYBACK_WEIGHT,
        price_tracker: Optional[Any] = None,
    ) -> InvestmentOption:
        """
        Đánh giá animal với Composite Score v2 đầy đủ 3 yếu tố:
        1. Structure Capital Cost & Capital Opportunity Cost
        2. Cashflow Velocity & Reinvestment Compounding
        3. Crop Watering Travel Risk Penalty
        (Optional Giai đoạn 6): Price Trend Damping Penalty nếu giá sản phẩm đang giảm liên tục.
        """
        roi = ANIMAL_ROI_TABLE[animal]
        product = roi.product
        product_price = state.market.prices.get(product, roi.base_price)
        wheat_price = state.market.prices.get("WHEAT", 25)
        days_left = state.days_left
        struct_cost = STRUCTURE_COSTS.get(roi.structure, 300)
        total_upfront = float(roi.cost + struct_cost)

        # Số lần thu hoạch còn lại
        days_after_first = max(0, days_left - roi.first_yield_day)
        harvests = (days_after_first // roi.interval) + 1 if days_left >= roi.first_yield_day + 1 else 0

        revenue = harvests * product_price
        wheat_cost = days_left * wheat_price
        # Lợi nhuận thuần tính cả chi phí xây chuồng ban đầu
        profit_with_structure = revenue - total_upfront - wheat_cost
        raw_ppd = profit_with_structure / max(1, days_left)
        viable = days_left >= roi.first_yield_day + 2 and harvests > 0

        # Bước 1: Time-Value Discount
        adj_ppd = self._adjusted_ppd(raw_ppd, roi.first_yield_day, days_left, payback_weight)

        # Bước 2: Turn Opportunity Cost
        shadow_price = self._shadow_price_per_turn(state)
        turns_needed = TURNS_PER_DAY_PER_ANIMAL.get(animal, 3.0)
        turn_cost = turns_needed * shadow_price

        # Yếu tố 1: Chi phí cơ hội của vốn khóa trước ngày thu hoạch đầu tiên
        # $1 vốn khóa trong N ngày mất cơ hội mua hạt giống Melon
        roc_total, roc_daily, melon_cycle = self._best_crop_roi_metrics(state)
        capital_opp_cost = (total_upfront / 80.0) * (roc_daily * roi.first_yield_day) / max(1, days_left)

        # Yếu tố 2: Cashflow Velocity & Reinvestment Compounding Bonus
        # Dòng tiền về sớm trước Day 12 (kịp gieo trồng vụ Melon thứ 2)
        daily_yield_rate = (product_price / roi.interval) if roi.interval > 0 else 0
        early_window_days = max(0, min(12, days_left) - roi.first_yield_day)
        early_cash = early_window_days * daily_yield_rate
        # Hệ số compounding khi tái đầu tư vào Melon vụ 2
        compounding_bonus = (early_cash / 80.0 * roc_total * 80.0) / max(1, days_left * 2)

        # Yếu tố 3: Rủi ro trễ tưới Melon do quãng đường PASTURE xa
        travel_overhead_turns = max(0.0, turns_needed - 2.5)
        watering_risk_penalty = travel_overhead_turns * 0.05 * 250.0 / max(1, days_left)

        # Giai đoạn 6 Reference Heuristic: Price trend penalty
        trend_penalty = 0.0
        if price_tracker is not None and hasattr(price_tracker, "price_trend"):
            trend = price_tracker.price_trend(product, window=TURNS_PER_DAY)
            if trend < -0.05:
                trend_penalty = max(0.0, -trend * 10.0)

        # Final Composite Score v2
        score_v2 = (
            adj_ppd
            + compounding_bonus
            - turn_cost
            - capital_opp_cost
            - watering_risk_penalty
            - trend_penalty
        )

        return InvestmentOption(
            asset_type="LIVESTOCK",
            name=animal,
            cost=float(roi.cost),
            daily_running_cost=float(wheat_price),
            days_needed=roi.first_yield_day,
            expected_revenue=revenue,
            expected_profit=profit_with_structure,
            profit_per_day=raw_ppd,
            viable=viable,
            adjusted_ppd=adj_ppd,
            turn_cost_per_day=turn_cost,
            composite_score=adj_ppd - turn_cost,
            structure_cost=float(struct_cost),
            total_upfront_capital=total_upfront,
            capital_opportunity_cost=capital_opp_cost,
            compounding_bonus=compounding_bonus,
            watering_risk_penalty=watering_risk_penalty,
            composite_score_v2=score_v2,
        )

    def ranked_animals_composite_v2(
        self,
        state: GameState,
        available_only: bool = True,
        payback_weight: float = DEFAULT_PAYBACK_WEIGHT,
        price_tracker: Optional[Any] = None,
    ) -> List[Tuple[str, float]]:
        """
        Xếp hạng animals theo composite_score_v2.
        """
        results = []
        for animal in ANIMALS:
            opt = self.evaluate_animal_v2(animal, state, payback_weight, price_tracker)
            if available_only and not opt.viable:
                continue
            results.append((animal, opt.composite_score_v2))
        results.sort(key=lambda x: -x[1])
        return results

    # ─── Evaluate Individual Assets (v1) ─────────────────────────────────────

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
        opt.composite_score_v2 = score
        return opt

    def evaluate_animal(
        self,
        animal: str,
        state: GameState,
        payback_weight: float = DEFAULT_PAYBACK_WEIGHT,
    ) -> InvestmentOption:
        """Đánh giá 1 loại animal dựa trên giá sản phẩm và giá Wheat hiện tại (v1)."""
        roi = ANIMAL_ROI_TABLE[animal]
        product = roi.product
        product_price = state.market.prices.get(product, roi.base_price)
        wheat_price = state.market.prices.get("WHEAT", 25)
        days_left = state.days_left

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
