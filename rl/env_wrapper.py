"""
rl/env_wrapper.py — Gymnasium-compatible wrapper quanh kaggle_environments cho Kaggriculture.

Dùng gymnasium (>= 0.26), API: reset() → (obs, info), step() → (obs, reward, terminated, truncated, info).

Cách dùng:
    env = KaggricultureEnv(player_idx=0, opponent="random")
    obs, info = env.reset()
    obs, reward, terminated, truncated, info = env.step(action_id)

Verification:
    Kết quả cuối episode (reward) phải khớp với khi chạy trực tiếp env.run([agent_v1, "random"]).
    Xem tests/test_env_wrapper.py.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Thêm root vào sys.path để import rl.* và agent.*
_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import gymnasium as gym
from gymnasium import spaces

from rl.obs_encoder import encode_obs, OBS_SIZE
from rl.action_encoder import (
    decode_farmer_action,
    N_FARMER_ACTIONS,
)
from rl.action_mask import action_mask as compute_action_mask
from agent.price_tracker import PriceTracker

logger = logging.getLogger("kaggriculture.env_wrapper")

# ─── Reward shaping constants ──────────────────────────────────────────────────
# Reward cuối episode = money_final / REWARD_SCALE  (để scale về [0, ~10])
REWARD_SCALE: float = 3000.0
# Dense reward step scale: 0.0 = tắt shaping, 1.0 = bật shaping theo bảng bên dưới
STEP_REWARD_SCALE: float = 0.0  # set > 0 để bật dense reward shaping

# Bảng dense reward shaping — phần thưởng nhỏ cho từng action có ích
# Tổng max dense trong 1 episode (~720 steps) ≈ 0.05 * 30 harvests = 1.5
# so với terminal reward max ~10.0 → tỷ lệ ~15%, đủ để dẫn dắt, không lấn át
SHAPING_REWARDS: Dict[str, float] = {
    "PLANT":               +0.01,   # Bắt đầu chu kỳ cây trồng
    "WATER":               +0.01,   # Duy trì cây sống
    "HARVEST":             +0.05,   # Tạo ra sản phẩm có giá trị thật
    "DROP":                +0.02,   # Hoàn thành chu trình crop → shed
    "BUILD_COOP":          +0.02,   # Đặt nền tảng livestock GOOSE
    "BUILD_PASTURE":       +0.02,   # Đặt nền tảng livestock COW/SHEEP
    "PLACE":               +0.03,   # Đặt được animal vào chuồng
    "PICKUP":              +0.01,   # Cầm được animal (bước giữa của PLACE)
    "FEED":                +0.01,   # Duy trì animal sống
    "CARE":                +0.01,   # Tăng yield animal
    "COLLECT_FERTILIZER":  +0.01,   # Thu thêm tài nguyên
    "SELL":                +0.02,   # Hoàn thành chu trình bán hàng
    "PASS_PENALTY":        -0.005,  # Phạt nhẹ nếu PASS khi còn việc khả thi
}
# Actions không trong bảng (di chuyển NORTH/SOUTH/EAST/WEST, DIG) → reward = 0

# ─── Opponents hỗ trợ ─────────────────────────────────────────────────────────
SUPPORTED_OPPONENTS = ["random", "starter", "pass"]

# Actions "vô ích" khi có thứ tốt hơn → áp dụng PASS_PENALTY
_IDLE_ACTIONS = {"PASS"}


class KaggricultureEnv(gym.Env):
    """
    Gymnasium wrapper quanh kaggle_environments.make("kaggriculture").

    Observation space: Box(0, 1, shape=(OBS_SIZE,), float32)  — 540 dims từ obs_encoder.
    Action space:      Discrete(N_FARMER_ACTIONS)              — 20 discrete farmer actions.

    Market orders (BUY, SELL) được xử lý bởi heuristic market_policy (mặc định: None = không làm gì).
    Người dùng có thể truyền vào market_policy=<callable> để inject logic thị trường bất kỳ.

    Args:
        player_idx:    Player index của agent RL (0 hoặc 1). Default 0.
        opponent:      Opponent function, string tên built-in ("random", "starter"),
                       hoặc callable (obs, config) → action dict.
        episode_steps: Số turns mỗi episode. Default 720.
        market_policy: Optional callable(state) → List[List] để tạo market orders.
                       Nếu None: không có market orders (agent chỉ kiểm soát farmer action).
        render_mode:   "text" hoặc None.
    """

    metadata = {"render_modes": ["text"], "render_fps": 1}

    def __init__(
        self,
        player_idx: int = 0,
        opponent: Any = "random",
        episode_steps: int = 720,
        market_policy: Optional[Any] = None,
        render_mode: Optional[str] = None,
    ) -> None:
        super().__init__()

        if isinstance(opponent, str) and opponent not in SUPPORTED_OPPONENTS:
            raise ValueError(f"opponent={opponent!r} không hợp lệ. Dùng: {SUPPORTED_OPPONENTS}")
        if player_idx not in (0, 1):
            raise ValueError("player_idx phải là 0 hoặc 1")

        self.player_idx = player_idx
        self.opponent = opponent
        self.episode_steps = episode_steps
        self.market_policy = market_policy
        self.render_mode = render_mode

        # Gym spaces
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(OBS_SIZE,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(N_FARMER_ACTIONS)

        # State
        self._env = None               # kaggle_environments env
        self._obs: Optional[Any] = None  # raw obs hiện tại
        self._step_idx: int = 0
        self._prev_money: float = 3000.0
        self._episode_count: int = 0
        self._price_tracker = PriceTracker()
        self._last_farmer_action: List = ["PASS"]  # farmer action vừa thực thi
        self._prev_farm_snapshot: Dict = {}        # snapshot farm trước step (cho HARVEST detection)

        logger.debug(
            "KaggricultureEnv init: player_idx=%d, opponent=%s, episode_steps=%d",
            player_idx, opponent, episode_steps,
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict] = None,
    ) -> Tuple[np.ndarray, Dict]:
        """
        Reset environment và trả về obs đã encode.

        Returns:
            obs_vec: np.ndarray shape (OBS_SIZE,)
            info:    dict với raw obs và action_mask ban đầu.
        """
        super().reset(seed=seed)

        from kaggle_environments import make

        config: Dict[str, Any] = {"episodeSteps": self.episode_steps}
        if seed is not None:
            config["seed"] = seed

        self._env = make("kaggriculture", configuration=config, debug=False)

        # Lấy initial obs bằng cách step với PASS cho cả 2 player
        # (kaggle_environments không có reset() tách biệt, phải dùng step)
        self._env.reset()
        raw_state = self._env.state

        # Lấy obs của player ta
        self._obs = self._extract_obs(raw_state)
        self._step_idx = 0
        self._prev_money = 3000.0
        self._episode_count += 1
        self._price_tracker = PriceTracker()
        self._price_tracker.update(self._obs)
        self._last_farmer_action = ["PASS"]
        self._prev_farm_snapshot = self._farm_snapshot(self._obs)

        obs_vec = encode_obs(self._obs, self.player_idx, self._price_tracker)
        mask = compute_action_mask(self._obs, self.player_idx)

        info = {
            "raw_obs": self._obs,
            "action_mask": mask,
            "step": self._step_idx,
        }

        logger.debug("reset() ep=%d", self._episode_count)
        return obs_vec, info

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Thực thi một discrete farmer action.

        Args:
            action: Integer trong [0, N_FARMER_ACTIONS). Nếu ngoài range → PASS.

        Returns:
            obs_vec:    np.ndarray (OBS_SIZE,)
            reward:     float — sparse: 0 mỗi step, tiền cuối / REWARD_SCALE ở bước cuối.
            terminated: bool — True khi episode kết thúc.
            truncated:  bool — True khi hết episodeSteps (luôn = terminated ở đây).
            info:       dict với raw_obs, action_mask, money, step, action_taken.
        """
        if self._env is None:
            raise RuntimeError("Phải gọi reset() trước khi step().")

        # Decode action
        farmer_action = decode_farmer_action(int(action))
        farmer_action = self._resolve_farmer_action(farmer_action, self._obs)
        self._last_farmer_action = farmer_action

        # Snapshot farm TRƯỚC step để detect action success
        prev_snapshot = self._farm_snapshot(self._obs)

        # Xây market orders từ policy (nếu có)
        market_orders: List[List] = []
        if self.market_policy is not None:
            try:
                market_orders = self.market_policy(self._obs) or []
            except Exception as e:
                logger.warning("market_policy error: %s", e)

        # Action dict của player ta
        my_action_dict = {
            "farmer": farmer_action,
            "hands":  [],
            "market": market_orders,
        }

        # Step env
        state = self._env.state
        actions = self._build_action_list(state, my_action_dict)
        self._env.step(actions)
        new_state = self._env.state

        self._step_idx += 1

        # Lấy obs mới
        self._obs = self._extract_obs(new_state)
        self._price_tracker.update(self._obs)
        obs_vec = encode_obs(self._obs, self.player_idx, self._price_tracker)
        mask = compute_action_mask(self._obs, self.player_idx)

        # Check terminated
        terminated = self._is_done(new_state)
        truncated = False  # kaggle-environments tự handle via episodeSteps

        # Reward
        reward = self._compute_reward(new_state, terminated, farmer_action, prev_snapshot, mask)
        self._prev_money = self._get_money(new_state, self.player_idx)

        info = {
            "raw_obs": self._obs,
            "action_mask": mask,
            "step": self._step_idx,
            "action_taken": farmer_action,
            "money": self._prev_money,
            "terminated": terminated,
        }

        if self.render_mode == "text":
            self.render()

        return obs_vec, reward, terminated, truncated, info

    def render(self) -> None:
        """In state hiện tại dạng text. Gọi khi render_mode='text'."""
        if self._obs is None:
            print("[KaggricultureEnv] No state to render.")
            return
        self._render_text(self._obs)

    def action_masks(self) -> np.ndarray:
        """
        Trả về action mask hiện tại (dùng với sb3-contrib MaskablePPO).

        Returns:
            np.ndarray shape (N_FARMER_ACTIONS,), dtype bool.
        """
        if self._obs is None:
            return np.ones(N_FARMER_ACTIONS, dtype=bool)
        return compute_action_mask(self._obs, self.player_idx).astype(bool)

    def close(self) -> None:
        """Cleanup."""
        self._env = None
        self._obs = None

    # ──────────────────────────────────────────────────────────────────────────
    # Internal helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _extract_obs(self, state: Any) -> Any:
        """Lấy observation object của player ta từ kaggle state."""
        try:
            if isinstance(state, list) and len(state) > self.player_idx:
                return state[self.player_idx].observation
            return state[self.player_idx].observation
        except Exception:
            return {}

    def _get_opponent_action(self, state: Any) -> Dict:
        """Lấy action của opponent tại step hiện tại."""
        opp_idx = 1 - self.player_idx
        if not state or len(state) <= opp_idx:
            return {"farmer": ["PASS"], "hands": [], "market": []}

        try:
            opp_obs = state[opp_idx].observation
            if callable(self.opponent):
                res = self.opponent(opp_obs)
                return res if isinstance(res, dict) else {"farmer": ["PASS"], "hands": [], "market": []}

            if isinstance(self.opponent, str) and self._env is not None:
                if self.opponent in getattr(self._env, "agents", {}):
                    opp_fn = self._env.agents[self.opponent]
                    res = opp_fn(opp_obs)
                    return res if isinstance(res, dict) else {"farmer": ["PASS"], "hands": [], "market": []}
        except Exception as e:
            logger.warning("get_opponent_action error: %s", e)

        return {"farmer": ["PASS"], "hands": [], "market": []}

    def _build_action_list(self, state: Any, my_action: Dict) -> List[Any]:
        """
        Tạo list actions [action_player0, action_player1] cho env.step().
        """
        opp_action = self._get_opponent_action(state)
        if self.player_idx == 0:
            return [my_action, opp_action]
        else:
            return [opp_action, my_action]

    def _is_done(self, state: Any) -> bool:
        """Kiểm tra episode đã kết thúc chưa."""
        try:
            # kaggle_environments: status = "DONE" khi xong
            if isinstance(state, list):
                return all(s.status == "DONE" for s in state)
            return False
        except Exception:
            return False

    def _get_money(self, state: Any, player_idx: int) -> float:
        """Lấy số tiền hiện tại của player."""
        try:
            obs = state[player_idx].observation
            farms = getattr(obs, "farms", None) or (obs.get("farms", []) if isinstance(obs, dict) else [])
            if isinstance(farms, list) and len(farms) > player_idx:
                farm = farms[player_idx]
                if isinstance(farm, dict):
                    return float(farm.get("money", 3000.0))
                return float(getattr(farm, "money", 3000.0))
        except Exception:
            pass
        return 3000.0

    def _compute_reward(
        self,
        state: Any,
        terminated: bool,
        farmer_action: List = None,
        prev_snapshot: Dict = None,
        current_mask: Any = None,
    ) -> float:
        """
        Tính reward cho step hiện tại.

        Chiến lược:
          - Khi terminated: total_money / REWARD_SCALE (sparse terminal reward)
          - Mỗi step: 0 khi STEP_REWARD_SCALE=0 (sparse)
          - Mỗi step: dense shaping reward khi STEP_REWARD_SCALE > 0

        Dense reward = STEP_REWARD_SCALE * SHAPING_REWARDS[action_type]
        chỉ khi action thực sự có hiệu lực (detected qua farm snapshot diff).
        """
        if terminated:
            try:
                final_money = state[self.player_idx].reward or 0.0
                return float(final_money) / REWARD_SCALE
            except Exception:
                return 0.0

        if STEP_REWARD_SCALE <= 0:
            return 0.0

        # ── Dense reward shaping ─────────────────────────────────────────────
        if farmer_action is None:
            return 0.0

        action_name = farmer_action[0] if farmer_action else "PASS"

        # PASS penalty: phạt nếu PASS khi có ít nhất 5 actions hữu ích khả dụng
        if action_name == "PASS":
            n_available = int(np.sum(current_mask)) if current_mask is not None else 0
            if n_available > 5:  # có nhiều lựa chọn khả thi → PASS là lãng phí
                return STEP_REWARD_SCALE * SHAPING_REWARDS["PASS_PENALTY"]
            return 0.0

        # Lấy base reward từ bảng
        base_shaping = SHAPING_REWARDS.get(action_name, 0.0)
        if base_shaping == 0.0:
            return 0.0

        # Xác nhận action thành công qua snapshot diff
        new_snapshot = self._farm_snapshot(self._obs)
        action_succeeded = self._action_succeeded(action_name, prev_snapshot, new_snapshot)

        if action_succeeded:
            return STEP_REWARD_SCALE * base_shaping
        return 0.0

    def _farm_snapshot(self, obs: Any) -> Dict:
        """
        Tạo snapshot nhỏ gọn về trạng thái farm để detect action success.
        Các field quan trọng: n_plants, n_animals, shed contents, farmer_inv, money.
        """
        try:
            farms = getattr(obs, "farms", []) or (obs.get("farms", []) if isinstance(obs, dict) else [])
            if not isinstance(farms, list) or len(farms) <= self.player_idx:
                return {}
            f = farms[self.player_idx]
            private = getattr(obs, "private", {}) or (obs.get("private", {}) if isinstance(obs, dict) else {})
            if not isinstance(private, dict):
                private = vars(private) if hasattr(private, "__dict__") else {}
            shed = private.get("shed", {})
            invs = private.get("inventories", [{}])
            inv = invs[0] if (isinstance(invs, list) and len(invs) > 0 and isinstance(invs[0], dict)) else {}

            if isinstance(f, dict):
                tiles = f.get("tiles", [])
                money = float(f.get("money", 3000.0))
            else:
                tiles = getattr(f, "tiles", [])
                money = float(getattr(f, "money", 3000.0))

            # Count plants, animals
            n_plants = n_animals = 0
            for row in (tiles or []):
                for tile in (row or []):
                    if tile is None or tile == "LOCKED":
                        continue
                    t = tile if isinstance(tile, dict) else (vars(tile) if hasattr(tile, "__dict__") else {})
                    k = t.get("kind")
                    if k == "PLANT":
                        n_plants += 1
                    elif "animal" in t:
                        n_animals += 1

            shed_dict = dict(shed) if isinstance(shed, dict) else {}
            inv_dict  = dict(inv)  if isinstance(inv, dict)  else {}

            return {
                "money": money,
                "n_plants": n_plants,
                "n_animals": n_animals,
                "shed_total": sum(shed_dict.values()),
                "inv_total":  sum(inv_dict.values()),
                "shed": shed_dict,
                "inv": inv_dict,
            }
        except Exception:
            return {}

    def _resolve_farmer_action(self, action: List[str], obs: Any) -> List[str]:
        """
        Đảm bảo các action dạng ["PICKUP", item] hoặc ["PLACE", item]
        có đúng định dạng tham số mà kaggriculture engine yêu cầu:
          - ["PICKUP", "WHEAT"] -> ["PICKUP", "WHEAT", count]
          - ["PICKUP", animal]  -> ["PICKUP", animal, 1]
          - ["PLACE", animal]   -> ["PLACE", animal]
        """
        if not action or not isinstance(action, list):
            return ["PASS"]

        op = action[0].upper()
        if op == "PICKUP":
            item = action[1].upper() if len(action) >= 2 else "WHEAT"
            if len(action) >= 3:
                return [op, item, action[2]]
            if item == "WHEAT":
                private = getattr(obs, "private", {}) or (obs.get("private", {}) if isinstance(obs, dict) else {})
                shed = private.get("shed", {}) if isinstance(private, dict) else {}
                w_shed = shed.get("WHEAT", 1) if isinstance(shed, dict) else 1

                # Đếm số lượng animal cần ăn trên farm để lấy đúng lượng wheat
                farms = getattr(obs, "farms", []) or (obs.get("farms", []) if isinstance(obs, dict) else [])
                need_feed = 0
                if isinstance(farms, list) and len(farms) > self.player_idx:
                    farm = farms[self.player_idx]
                    tiles = farm.get("tiles", []) if isinstance(farm, dict) else getattr(farm, "tiles", [])
                    for row in (tiles or []):
                        for tile in (row or []):
                            if tile is None or tile == "LOCKED":
                                continue
                            t = tile if isinstance(tile, dict) else (vars(tile) if hasattr(tile, "__dict__") else {})
                            if t.get("animal"):
                                if not t.get("fed_today", False):
                                    need_feed += 1
                count = min(w_shed, max(1, need_feed + 1)) if need_feed > 0 else min(w_shed, 2)
                return ["PICKUP", "WHEAT", max(1, count)]
            else:
                return ["PICKUP", item, 1]
        elif op == "PLACE":
            item = action[1].upper() if len(action) >= 2 else "GOOSE"
            return ["PLACE", item]

        return action

    def _action_succeeded(self, action_name: str, prev: Dict, cur: Dict) -> bool:
        """
        Heuristic detect xem action có thực sự có hiệu lực không, dựa trên
        thay đổi của farm snapshot trước và sau step.

        Nguyên tắc: "thành công" khi farm state thay đổi theo đúng chiều dự kiến.
        Không phải chính xác 100% nhưng đủ tốt để làm signal reward shaping.
        """
        if not prev or not cur:
            return False

        if action_name == "PLANT":
            return cur.get("n_plants", 0) > prev.get("n_plants", 0)
        elif action_name == "HARVEST":
            # n_plants giảm (crop được thu) hoặc shed_total tăng
            return (cur.get("n_plants", 0) < prev.get("n_plants", 0)
                    or cur.get("shed_total", 0) > prev.get("shed_total", 0))
        elif action_name == "WATER":
            # Không dễ detect từ snapshot — dùng heuristic: money không giảm
            # Thực ra WATER không thay đổi money hay tile count ngay, nên luôn credit nhỏ
            return True  # Luôn credit WATER nếu action không bị mask
        elif action_name == "DROP":
            return cur.get("shed_total", 0) > prev.get("shed_total", 0) or cur.get("inv_total", 0) < prev.get("inv_total", 0)
        elif action_name in ("BUILD_COOP", "BUILD_PASTURE"):
            return cur.get("n_animals", 0) >= prev.get("n_animals", 0)  # chuồng mới hoặc vẫn OK
        elif action_name == "PLACE":
            return cur.get("n_animals", 0) > prev.get("n_animals", 0)
        elif action_name == "PICKUP":
            return cur.get("inv_total", 0) > prev.get("inv_total", 0)
        elif action_name in ("FEED", "CARE"):
            return True  # credit nếu không bị mask
        elif action_name == "COLLECT_FERTILIZER":
            return cur.get("inv_total", 0) > prev.get("inv_total", 0)
        elif action_name == "SELL":
            return cur.get("money", 0) > prev.get("money", 0)
        return False

    def _render_text(self, obs: Any) -> None:
        """In state hiện tại ra stdout dạng text."""
        try:
            step = getattr(obs, "step", None) or (obs.get("step", "?") if isinstance(obs, dict) else "?")
            day  = getattr(obs, "day",  None) or (obs.get("day",  "?") if isinstance(obs, dict) else "?")
            farms = getattr(obs, "farms", []) or (obs.get("farms", []) if isinstance(obs, dict) else [])
            money = "?"
            if isinstance(farms, list) and len(farms) > self.player_idx:
                f = farms[self.player_idx]
                money = f.get("money", "?") if isinstance(f, dict) else getattr(f, "money", "?")

            print(f"[KaggricultureEnv] step={step} day={day} money={money} player={self.player_idx}")

            # In grid farm đơn giản (10×10)
            if isinstance(farms, list) and len(farms) > self.player_idx:
                f = farms[self.player_idx]
                tiles = f.get("tiles", []) if isinstance(f, dict) else getattr(f, "tiles", [])
                farmer = f.get("farmer", [4, 4]) if isinstance(f, dict) else getattr(f, "farmer", [4, 4])
                print(f"  Farmer pos: {list(farmer)}")
                symbol_map = {None: ".", "LOCKED": "X"}
                for y, row in enumerate(tiles or []):
                    row_str = ""
                    for x, tile in enumerate(row or []):
                        if list(farmer) == [x, y]:
                            row_str += "F"
                        elif tile is None:
                            row_str += "."
                        elif tile == "LOCKED":
                            row_str += "X"
                        elif isinstance(tile, dict):
                            k = tile.get("kind", "?")
                            row_str += {"PLANT": "P", "WEED": "W", "COOP": "C", "PASTURE": "A"}.get(k, "?")
                        else:
                            row_str += "?"
                    print(f"  y={y}: {row_str}")
        except Exception as e:
            print(f"[render error: {e}]")


# ─── Convenience: tạo env với Agent v1 làm market_policy ──────────────────────

def make_v1_env(player_idx: int = 0, opponent: str = "random", **kwargs) -> KaggricultureEnv:
    """
    Tạo KaggricultureEnv với market_policy dùng PlannerV1's market logic.

    Dùng để test: farmer action do RL agent quyết định, market orders do v1 heuristic xử lý.
    """
    from agent.planner_v1 import PlannerV1
    _planner = PlannerV1()

    def _market_policy(obs: Any) -> List[List]:
        try:
            action = _planner.decide(obs)
            return action.get("market", [])
        except Exception:
            return []

    return KaggricultureEnv(
        player_idx=player_idx,
        opponent=opponent,
        market_policy=_market_policy,
        **kwargs,
    )
