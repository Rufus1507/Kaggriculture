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

from __future__ import annotations
import logging
from collections import deque
from typing import Dict, List, Optional, Tuple

from agent.state import PRODUCTS, GameState

logger = logging.getLogger("kaggriculture.price_tracker")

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
