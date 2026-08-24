"""
rl/selfplay/elo_tracker.py — ELO rating tracker cho các agent version.

Công thức ELO chuẩn (FIDE):
    E_A = 1 / (1 + 10^((R_B - R_A) / 400))
    R_A_new = R_A + K * (S_A - E_A)

Ở đây K=32 (standard), S_A = 1.0 (win) / 0.5 (draw) / 0.0 (loss).

Cách dùng:
    tracker = EloTracker()
    tracker.add_agent("v1", initial_elo=1000)
    tracker.add_agent("v2", initial_elo=1000)
    tracker.update("v1", "v2", result="win")  # v1 thắng v2
    print(tracker.leaderboard())
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

logger = logging.getLogger("kaggriculture.elo_tracker")

# ─── Constants ────────────────────────────────────────────────────────────────
DEFAULT_ELO: float = 1000.0
K_FACTOR: float = 32.0      # standard K-factor cho amateur/mid level

Result = Literal["win", "loss", "draw"]


# ─── Data ─────────────────────────────────────────────────────────────────────

@dataclass
class AgentRecord:
    """Hồ sơ rating của một agent version."""
    name: str
    elo: float = DEFAULT_ELO
    wins: int = 0
    losses: int = 0
    draws: int = 0
    games_played: int = 0

    @property
    def win_rate(self) -> float:
        if self.games_played == 0:
            return 0.0
        return self.wins / self.games_played

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class MatchRecord:
    """Ghi lại kết quả một trận đấu."""
    agent_a: str
    agent_b: str
    result: Result       # kết quả của agent_a
    elo_a_before: float
    elo_b_before: float
    elo_a_after: float
    elo_b_after: float

    def to_dict(self) -> Dict:
        return asdict(self)


# ─── EloTracker ────────────────────────────────────────────────────────────────

class EloTracker:
    """
    Quản lý ELO rating cho các agent version của Kaggriculture.

    Ghi lại lịch sử trận đấu và cho phép save/load ra JSON.
    """

    def __init__(self) -> None:
        self._agents: Dict[str, AgentRecord] = {}
        self._history: List[MatchRecord] = []

    # ──────────────────────────────────────────────────────────────────────────
    # Agent management
    # ──────────────────────────────────────────────────────────────────────────

    def add_agent(self, name: str, initial_elo: float = DEFAULT_ELO) -> None:
        """
        Thêm agent mới vào tracker.

        Args:
            name:        Tên agent (ví dụ "v1", "v2", "random", "starter").
            initial_elo: ELO khởi đầu. Default = 1000.
        """
        if name in self._agents:
            logger.warning("Agent %r đã tồn tại, bỏ qua add_agent.", name)
            return
        self._agents[name] = AgentRecord(name=name, elo=initial_elo)
        logger.info("Added agent %r with ELO=%.1f", name, initial_elo)

    def get_elo(self, name: str) -> Optional[float]:
        """Lấy ELO hiện tại của agent."""
        rec = self._agents.get(name)
        return rec.elo if rec else None

    def agent_exists(self, name: str) -> bool:
        return name in self._agents

    # ──────────────────────────────────────────────────────────────────────────
    # ELO update
    # ──────────────────────────────────────────────────────────────────────────

    def update(self, agent_a: str, agent_b: str, result: Result) -> Tuple[float, float]:
        """
        Cập nhật ELO sau một trận đấu.

        Args:
            agent_a: Tên agent đóng vai người chơi "A" (ta tính kết quả từ góc nhìn A).
            agent_b: Tên agent đóng vai người chơi "B".
            result:  Kết quả của agent_a: "win" / "loss" / "draw".

        Returns:
            (new_elo_a, new_elo_b)

        Raises:
            ValueError nếu agent_a hoặc agent_b chưa được add_agent().
        """
        if agent_a not in self._agents:
            raise ValueError(f"Agent {agent_a!r} chưa được đăng ký. Gọi add_agent() trước.")
        if agent_b not in self._agents:
            raise ValueError(f"Agent {agent_b!r} chưa được đăng ký. Gọi add_agent() trước.")

        rec_a = self._agents[agent_a]
        rec_b = self._agents[agent_b]

        ra, rb = rec_a.elo, rec_b.elo

        # Expected score
        ea = 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))
        eb = 1.0 - ea

        # Actual score
        if result == "win":
            sa, sb = 1.0, 0.0
        elif result == "loss":
            sa, sb = 0.0, 1.0
        else:  # draw
            sa, sb = 0.5, 0.5

        # New ratings
        new_ra = ra + K_FACTOR * (sa - ea)
        new_rb = rb + K_FACTOR * (sb - eb)

        # Update records
        rec_a.elo = new_ra
        rec_b.elo = new_rb
        rec_a.games_played += 1
        rec_b.games_played += 1
        if result == "win":
            rec_a.wins += 1
            rec_b.losses += 1
        elif result == "loss":
            rec_a.losses += 1
            rec_b.wins += 1
        else:
            rec_a.draws += 1
            rec_b.draws += 1

        # Ghi lịch sử
        match = MatchRecord(
            agent_a=agent_a, agent_b=agent_b, result=result,
            elo_a_before=ra, elo_b_before=rb,
            elo_a_after=new_ra, elo_b_after=new_rb,
        )
        self._history.append(match)

        logger.debug(
            "Match %s vs %s: %s | ELO: %s: %.1f→%.1f, %s: %.1f→%.1f",
            agent_a, agent_b, result,
            agent_a, ra, new_ra, agent_b, rb, new_rb,
        )

        return new_ra, new_rb

    def update_from_money(
        self, agent_a: str, agent_b: str, money_a: float, money_b: float
    ) -> Tuple[float, float]:
        """
        Cập nhật ELO dựa trên kết quả tiền cuối episode.

        Args:
            agent_a, agent_b: Tên 2 agent.
            money_a, money_b: Số tiền cuối episode của mỗi agent.

        Returns:
            (new_elo_a, new_elo_b)
        """
        if money_a > money_b:
            result: Result = "win"
        elif money_a < money_b:
            result = "loss"
        else:
            result = "draw"
        return self.update(agent_a, agent_b, result)

    # ──────────────────────────────────────────────────────────────────────────
    # Display
    # ──────────────────────────────────────────────────────────────────────────

    def leaderboard(self) -> str:
        """
        In bảng xếp hạng ELO.

        Returns:
            String bảng xếp hạng.
        """
        sorted_agents = sorted(
            self._agents.values(), key=lambda r: r.elo, reverse=True
        )
        lines = [
            f"{'Rank':<5} {'Agent':<12} {'ELO':>7} {'Games':>6} {'W':>5} {'L':>5} {'D':>5} {'WR%':>6}",
            "─" * 52,
        ]
        for rank, rec in enumerate(sorted_agents, start=1):
            wr = f"{rec.win_rate * 100:.1f}"
            lines.append(
                f"{rank:<5} {rec.name:<12} {rec.elo:>7.1f} {rec.games_played:>6} "
                f"{rec.wins:>5} {rec.losses:>5} {rec.draws:>5} {wr:>6}%"
            )
        return "\n".join(lines)

    def print_leaderboard(self) -> None:
        """In bảng xếp hạng ra stdout."""
        print("\n" + "=" * 52)
        print("  BẢNG XẾP HẠNG ELO — Kaggriculture Agents")
        print("=" * 52)
        print(self.leaderboard())
        print("=" * 52 + "\n")

    # ──────────────────────────────────────────────────────────────────────────
    # Persistence
    # ──────────────────────────────────────────────────────────────────────────

    def to_dict(self) -> Dict:
        return {
            "agents":  [r.to_dict() for r in self._agents.values()],
            "history": [m.to_dict() for m in self._history],
        }

    def save(self, path: Path) -> None:
        """Lưu tracker ra file JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        logger.info("EloTracker saved to %s", path)

    @classmethod
    def load(cls, path: Path) -> "EloTracker":
        """Load tracker từ file JSON."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        tracker = cls()
        for a in data.get("agents", []):
            rec = AgentRecord(**{k: v for k, v in a.items()})
            tracker._agents[rec.name] = rec
        for m in data.get("history", []):
            tracker._history.append(MatchRecord(**m))
        logger.info("EloTracker loaded from %s (%d agents)", path, len(tracker._agents))
        return tracker

    @property
    def agents(self) -> Dict[str, AgentRecord]:
        return dict(self._agents)

    @property
    def history(self) -> List[MatchRecord]:
        return list(self._history)


# ─── Quick demo ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    t = EloTracker()
    t.add_agent("v1",      initial_elo=1000)
    t.add_agent("v2",      initial_elo=1000)
    t.add_agent("random",  initial_elo=1000)
    t.add_agent("starter", initial_elo=1000)

    # Demo: v1 thắng random
    t.update("v1", "random", "win")
    t.update("v1", "starter", "win")
    t.update("v2", "random", "win")
    t.update("v2", "starter", "loss")

    t.print_leaderboard()
