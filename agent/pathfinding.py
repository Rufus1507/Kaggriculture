"""
agent/pathfinding.py — BFS tìm đường ngắn nhất trên bản đồ 10×10.

- Farmer có thể đi qua LOCKED tiles (nhưng không thể thực hiện tile actions ở đó).
- Chỉ 4 hướng: NORTH, SOUTH, EAST, WEST.
- Sơ đồ: tiles[y][x], y tăng xuống (SOUTH), x tăng sang phải (EAST).
"""

from __future__ import annotations
import logging
from collections import deque
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger("kaggriculture.pathfinding")

BOARD_SIZE = 10

# Tên action → (dx, dy)  — từ source code: NORTH=(0,-1), SOUTH=(0,1), EAST=(1,0), WEST=(-1,0)
MOVES: Dict[str, Tuple[int, int]] = {
    "NORTH": (0, -1),
    "SOUTH": (0,  1),
    "EAST":  (1,  0),
    "WEST":  (-1, 0),
}


def bfs_path(
    start: Tuple[int, int],
    goal: Tuple[int, int],
    board_size: int = BOARD_SIZE,
) -> Optional[List[str]]:
    """
    Tìm đường ngắn nhất từ start đến goal bằng BFS.

    Farmer được phép đi qua mọi tile (kể cả LOCKED) — từ source:
    "Movement onto LOCKED tiles is allowed".

    Args:
        start:      (x, y) điểm xuất phát.
        goal:       (x, y) điểm đích.
        board_size: Kích thước bản đồ (mặc định 10).

    Returns:
        List[str] danh sách action di chuyển, hoặc None nếu không tìm được.
        Nếu start == goal, trả về [].
    """
    if start == goal:
        return []

    visited: set = {start}
    # Queue: (current_pos, path_so_far)
    queue: deque = deque([(start, [])])

    while queue:
        (cx, cy), path = queue.popleft()

        for action, (dx, dy) in MOVES.items():
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < board_size and 0 <= ny < board_size):
                continue
            npos = (nx, ny)
            if npos in visited:
                continue
            new_path = path + [action]
            if npos == goal:
                return new_path
            visited.add(npos)
            queue.append((npos, new_path))

    logger.debug("BFS: không tìm được đường từ %s đến %s", start, goal)
    return None


def next_step_toward(
    start: Tuple[int, int],
    goal: Tuple[int, int],
    board_size: int = BOARD_SIZE,
) -> Optional[str]:
    """
    Trả về action đầu tiên cần thực hiện để đi từ start đến goal.

    Args:
        start:      (x, y) vị trí hiện tại.
        goal:       (x, y) vị trí đích.
        board_size: Kích thước bản đồ.

    Returns:
        Tên action ("NORTH"/"SOUTH"/"EAST"/"WEST"), hoặc None nếu không tìm được,
        hoặc "PASS" nếu đã ở đích.
    """
    if start == goal:
        return "PASS"
    path = bfs_path(start, goal, board_size)
    if path:
        return path[0]
    return None


def nearest_target(
    start: Tuple[int, int],
    targets: List[Tuple[int, int]],
    board_size: int = BOARD_SIZE,
) -> Optional[Tuple[Tuple[int, int], List[str]]]:
    """
    Tìm target gần nhất (Manhattan distance) và đường đi đến đó.

    Args:
        start:   Vị trí hiện tại.
        targets: Danh sách các vị trí đích có thể.

    Returns:
        (target_pos, path) hoặc None nếu không có target.
    """
    if not targets:
        return None

    # Sắp xếp theo Manhattan distance trước để BFS ưu tiên target gần nhất
    sorted_targets = sorted(
        targets,
        key=lambda t: abs(t[0] - start[0]) + abs(t[1] - start[1])
    )

    for target in sorted_targets:
        path = bfs_path(start, target, board_size)
        if path is not None:
            return (target, path)

    return None


def manhattan_distance(a: Tuple[int, int], b: Tuple[int, int]) -> int:
    """Khoảng cách Manhattan giữa 2 điểm."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])
