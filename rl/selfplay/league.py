"""
rl/selfplay/league.py — Quản lý pool agent versions cho self-play.

League giữ danh sách tất cả agent có thể đấu với nhau, cung cấp:
  - Đăng ký agent (name → factory function hoặc built-in string).
  - Lấy agent function để chạy env.run().
  - Lấy tất cả cặp đấu (round-robin hoặc sampling).

Giai đoạn 4: pool hiện tại gồm v1, v2, random, starter — chưa có RL neural net.
RL agent sẽ được add vào sau khi có model weights.

Cách dùng:
    league = League()
    league.register("v1", agent_factory=make_v1_agent)
    league.register("random")  # built-in
    pairs = league.all_pairs()
    for a, b in pairs:
        fn_a = league.get_agent(a)
        fn_b = league.get_agent(b)
        ...
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

logger = logging.getLogger("kaggriculture.league")

# ─── Built-in agent names (kaggle_environments hỗ trợ) ─────────────────────
BUILTIN_AGENTS = {"random", "starter", "pass"}


class League:
    """
    Pool agent cho self-play.

    Mỗi agent được đăng ký với:
      - name:    Tên định danh (vd: "v1", "v2", "random").
      - factory: Callable() → agent_fn (obs, config) → action dict.
                 Nếu là built-in (random/starter), factory = None.
      - metadata: dict metadata tùy ý (elo, version, ...).
    """

    def __init__(self) -> None:
        # {name: {"factory": Callable | None, "metadata": dict}}
        self._agents: Dict[str, Dict] = {}

    # ──────────────────────────────────────────────────────────────────────────
    # Registration
    # ──────────────────────────────────────────────────────────────────────────

    def register(
        self,
        name: str,
        agent_factory: Optional[Callable[[], Any]] = None,
        metadata: Optional[Dict] = None,
        overwrite: bool = False,
    ) -> None:
        """
        Đăng ký một agent vào league.

        Args:
            name:          Tên agent. Nếu là built-in name (random/starter/pass),
                           không cần agent_factory.
            agent_factory: Callable() trả về agent function (obs, config) → action dict.
                           Mỗi episode nên gọi factory() để tạo fresh instance.
                           Để None nếu là built-in string agent.
            metadata:      Dict metadata tùy ý (version, elo, description...).
            overwrite:     Nếu True, cho phép ghi đè agent đã đăng ký.

        Raises:
            ValueError nếu name đã tồn tại và overwrite=False.
            ValueError nếu name không phải built-in và không có factory.
        """
        if name in self._agents and not overwrite:
            raise ValueError(
                f"Agent {name!r} đã được đăng ký. Dùng overwrite=True để ghi đè."
            )
        if name not in BUILTIN_AGENTS and agent_factory is None:
            raise ValueError(
                f"Agent {name!r} không phải built-in → phải cung cấp agent_factory."
            )

        self._agents[name] = {
            "factory":  agent_factory,
            "metadata": metadata or {},
            "builtin":  name in BUILTIN_AGENTS,
        }
        logger.info(
            "Registered agent %r (builtin=%s)", name, name in BUILTIN_AGENTS
        )

    def unregister(self, name: str) -> None:
        """Xóa agent khỏi league."""
        if name not in self._agents:
            logger.warning("Agent %r không tồn tại, bỏ qua unregister.", name)
            return
        del self._agents[name]
        logger.info("Unregistered agent %r", name)

    # ──────────────────────────────────────────────────────────────────────────
    # Access
    # ──────────────────────────────────────────────────────────────────────────

    def get_agent(self, name: str) -> Any:
        """
        Trả về agent để dùng trong env.run().

        - Nếu là built-in: trả về name string (kaggle dùng trực tiếp).
        - Nếu có factory: gọi factory() để tạo instance mới.

        Returns:
            str hoặc callable (obs, config) → action dict.

        Raises:
            KeyError nếu agent chưa được đăng ký.
        """
        if name not in self._agents:
            raise KeyError(f"Agent {name!r} chưa được đăng ký trong league.")

        rec = self._agents[name]
        if rec["builtin"]:
            return name  # kaggle_environments nhận string trực tiếp

        factory = rec["factory"]
        return factory()

    def get_metadata(self, name: str) -> Dict:
        """Lấy metadata của agent."""
        if name not in self._agents:
            raise KeyError(f"Agent {name!r} chưa được đăng ký.")
        return dict(self._agents[name]["metadata"])

    def update_metadata(self, name: str, **kwargs) -> None:
        """Cập nhật metadata của agent."""
        if name not in self._agents:
            raise KeyError(f"Agent {name!r} chưa được đăng ký.")
        self._agents[name]["metadata"].update(kwargs)

    @property
    def agent_names(self) -> List[str]:
        """Danh sách tên tất cả agent đã đăng ký."""
        return list(self._agents.keys())

    def __len__(self) -> int:
        return len(self._agents)

    def __contains__(self, name: str) -> bool:
        return name in self._agents

    # ──────────────────────────────────────────────────────────────────────────
    # Matchmaking
    # ──────────────────────────────────────────────────────────────────────────

    def all_pairs(self, include_self: bool = False) -> List[Tuple[str, str]]:
        """
        Tạo tất cả cặp đấu (round-robin, có thứ tự: (a, b) và (b, a) đều có).

        Args:
            include_self: Nếu True, thêm cặp (a, a).

        Returns:
            List of (agent_a, agent_b) tuples.
        """
        names = self.agent_names
        pairs = []
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                if not include_self and a == b:
                    continue
                pairs.append((a, b))
        return pairs

    def unique_pairs(self) -> List[Tuple[str, str]]:
        """
        Tạo danh sách cặp đấu duy nhất (không có (b, a) nếu đã có (a, b)).

        Returns:
            List of (agent_a, agent_b) tuples.
        """
        names = self.agent_names
        pairs = []
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                pairs.append((a, b))
        return pairs

    def sample_opponent(self, exclude: Optional[str] = None) -> Optional[str]:
        """
        Chọn ngẫu nhiên một opponent (không chọn lại chính mình).

        Args:
            exclude: Tên agent không được chọn.

        Returns:
            Tên agent được chọn, hoặc None nếu không còn ai.
        """
        import random
        candidates = [n for n in self.agent_names if n != exclude]
        if not candidates:
            return None
        return random.choice(candidates)

    # ──────────────────────────────────────────────────────────────────────────
    # Display
    # ──────────────────────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        return f"League(agents={self.agent_names})"

    def print_roster(self) -> None:
        """In danh sách agent trong league."""
        print(f"\n{'─'*50}")
        print(f"  League Roster ({len(self._agents)} agents)")
        print(f"{'─'*50}")
        for name, rec in self._agents.items():
            builtin = "built-in" if rec["builtin"] else "custom"
            meta = rec["metadata"]
            elo = meta.get("elo", "N/A")
            desc = meta.get("description", "")
            print(f"  {name:<12}  [{builtin:<8}]  ELO={elo}  {desc}")
        print(f"{'─'*50}\n")


# ─── Factory helpers cho các agent giai đoạn 4 ────────────────────────────────

def make_default_league() -> League:
    """
    Tạo league mặc định với v1, v2, random, starter.

    Returns:
        League instance đã đăng ký đầy đủ 4 agents.
    """
    league = League()

    # Built-in agents
    league.register(
        "random",
        metadata={"description": "Kaggle built-in random agent", "elo": 1000},
    )
    league.register(
        "starter",
        metadata={"description": "Kaggle built-in starter agent", "elo": 1000},
    )

    # Agent v1: PlannerV1 (rule-based thuần)
    def _make_v1():
        from agent.planner_v1 import PlannerV1
        planner = PlannerV1()
        def _agent_v1(obs, config=None):
            return planner.decide(obs)
        return _agent_v1

    league.register(
        "v1",
        agent_factory=_make_v1,
        metadata={
            "description": "Rule-based agent v1 (no economic optimization)",
            "elo": 1000,
            "version": "1.0",
        },
    )

    # Agent v2: Planner (economic optimization)
    def _make_v2():
        from agent.planner import Planner
        planner = Planner()
        def _agent_v2(obs, config=None):
            return planner.decide(obs)
        return _agent_v2

    league.register(
        "v2",
        agent_factory=_make_v2,
        metadata={
            "description": "Economic optimization agent v2",
            "elo": 1000,
            "version": "2.0",
        },
    )

    return league


if __name__ == "__main__":
    league = make_default_league()
    league.print_roster()
    print("All pairs:", league.all_pairs())
    print("Unique pairs:", league.unique_pairs())
