"""
agent/money_manager.py — Kiểm soát tài chính, ngăn cash âm.

Đảm bảo:
- Không BUY khi không đủ tiền
- Không HIRE khi sẽ làm cạn ngân sách cần thiết
- Dự trữ buffer tối thiểu
"""

from __future__ import annotations
import logging
from typing import List, Optional

from agent.state import CROPS, ANIMALS, GameState

logger = logging.getLogger("kaggriculture.money_manager")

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
