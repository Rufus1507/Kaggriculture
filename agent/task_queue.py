"""
agent/task_queue.py — Hàng đợi ưu tiên tác vụ mỗi turn.

Priority order (từ task.md, có thể điều chỉnh sau):
    WATER > HARVEST > PLANT > BUY_SEED > MOVE

Mỗi task là một tuple (priority, action_type, metadata).
"""

from __future__ import annotations
import logging
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("kaggriculture.task_queue")


class Priority(IntEnum):
    """Ưu tiên task — nhỏ hơn = thực hiện trước."""
    EMERGENCY_WATER  = 1    # Cây sắp thành cỏ nếu không tưới ngay
    PICKUP_WHEAT     = 7    # Cần lấy WHEAT từ shed trước khi FEED animal
    FEED_ANIMAL      = 8    # Cho động vật ăn — không feed 2 ngày → mất animal
    WATER            = 10   # Tưới cây bình thường
    CARE_ANIMAL      = 15   # Chăm sóc động vật (care bonus — tùy chọn nhưng có lợi)
    HARVEST          = 20   # Thu hoạch (crop và animal)
    DROP_SHED        = 25   # Bỏ hàng vào kho nếu inventory đầy
    SELL             = 28   # Bán hàng (market order)
    DIG_WEED         = 30   # Dọn cỏ dại
    COLLECT_FERT     = 35   # Thu phân từ animal (bonus, không khẩn cấp)
    PLANT            = 40   # Trồng cây
    PLACE_ANIMAL     = 45   # Thả animal vào chuồng trống
    BUY_SEED         = 50   # Mua hạt giống
    BUY_LAND         = 55   # Mua đất
    MOVE_TO_TARGET   = 60   # Di chuyển đến vị trí cần thiết
    EXPLORE          = 100  # Không có task quan trọng, đi lang thang


@dataclass
class Task:
    """
    Một tác vụ cụ thể cho agent thực hiện trong 1 turn.

    Attributes:
        priority:    Độ ưu tiên (Priority enum hoặc int).
        action_type: Loại hành động (chuỗi mô tả).
        farmer_action: Action gửi về cho farmer: ["MOVE"/"WATER"/...].
        market_orders: Danh sách market orders đi kèm.
        target_pos:  Vị trí đích (nếu cần di chuyển đến đó trước).
        meta:        Thông tin bổ sung để debug.
    """
    priority: int
    action_type: str
    farmer_action: List = field(default_factory=lambda: ["PASS"])
    market_orders: List = field(default_factory=list)
    target_pos: Optional[Tuple[int, int]] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    def __lt__(self, other: "Task") -> bool:
        return self.priority < other.priority

    def __repr__(self) -> str:
        return (
            f"Task(type={self.action_type!r}, priority={self.priority}, "
            f"action={self.farmer_action}, target={self.target_pos})"
        )


class TaskQueue:
    """
    Hàng đợi tác vụ có ưu tiên.

    Usage:
        queue = TaskQueue()
        queue.push(Task(Priority.WATER, "water", ["WATER"], target_pos=(2,3)))
        task = queue.pop()   # task ưu tiên cao nhất
    """

    def __init__(self) -> None:
        self._tasks: List[Task] = []

    def push(self, task: Task) -> None:
        """Thêm task vào queue."""
        self._tasks.append(task)

    def push_all(self, tasks: List[Task]) -> None:
        """Thêm nhiều task cùng lúc."""
        self._tasks.extend(tasks)

    def pop(self) -> Optional[Task]:
        """Lấy task ưu tiên cao nhất (priority thấp nhất)."""
        if not self._tasks:
            return None
        self._tasks.sort(key=lambda t: t.priority)
        return self._tasks.pop(0)

    def peek(self) -> Optional[Task]:
        """Xem task ưu tiên cao nhất mà không lấy ra."""
        if not self._tasks:
            return None
        return min(self._tasks, key=lambda t: t.priority)

    def clear(self) -> None:
        """Xóa toàn bộ queue."""
        self._tasks.clear()

    def __len__(self) -> int:
        return len(self._tasks)

    def __bool__(self) -> bool:
        return bool(self._tasks)

    def summary(self) -> str:
        """Tóm tắt các task trong queue để debug."""
        sorted_tasks = sorted(self._tasks, key=lambda t: t.priority)
        return " | ".join(
            f"[{t.priority}]{t.action_type}"
            for t in sorted_tasks[:5]
        )
