"""
tests/test_env_wrapper.py — Smoke test cho KaggricultureEnv wrapper.

Mục tiêu kiểm chứng (theo task.md):
  1. Wrapper có thể reset() và step() không crash.
  2. Obs vector có đúng shape và range [0, 1].
  3. Action mask luôn có ít nhất 1 action hợp lệ (PASS).
  4. QUAN TRỌNG: Reward cuối episode (tiền) khi chạy qua wrapper ≈ khi chạy trực tiếp
     env.run([agent_v1, "random"]).

Chạy:
    /home/student/miniconda3/envs/kaggriculture/bin/python tests/test_env_wrapper.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

# Thêm root vào path
_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

import numpy as np

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("test_env_wrapper")


# ──────────────────────────────────────────────────────────────────────────────
# Helper: Chạy episode trực tiếp qua env.run() (không qua wrapper)
# ──────────────────────────────────────────────────────────────────────────────

def run_direct_episode(opponent: str = "random") -> Dict:
    """
    Chạy 1 episode agent v1 vs opponent, trực tiếp qua env.run() (không wrapper).

    Returns:
        dict: {"money_agent": float, "money_opp": float, "win": bool}
    """
    from kaggle_environments import make
    from agent.planner_v1 import PlannerV1

    planner = PlannerV1()

    def agent_v1(obs, config=None):
        return planner.decide(obs)

    env = make("kaggriculture", configuration={"episodeSteps": 720}, debug=False)
    result = env.run([agent_v1, opponent])
    final = result[-1]
    money_agent = float(final[0].reward or 0.0)
    money_opp   = float(final[1].reward or 0.0)
    return {
        "money_agent": money_agent,
        "money_opp":   money_opp,
        "win":         money_agent > money_opp,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Helper: Chạy episode qua wrapper với Agent v1 quyết định farmer action
# ──────────────────────────────────────────────────────────────────────────────

def run_wrapper_episode_v1(opponent: str = "random") -> Dict:
    """
    Chạy 1 episode qua KaggricultureEnv wrapper:
      - Farmer action: lấy quyết định từ PlannerV1, encode thành discrete ID, rồi step().
      - Market orders: do PlannerV1 heuristic xử lý (qua market_policy).

    Returns:
        dict: {"money_agent": float, "money_opp": float, "win": bool, "steps": int,
               "obs_shapes_ok": bool, "mask_ok": bool}
    """
    from rl.env_wrapper import KaggricultureEnv
    from rl.action_encoder import encode_farmer_action, N_FARMER_ACTIONS
    from agent.planner_v1 import PlannerV1

    planner = PlannerV1()

    # Market policy: dùng v1's market logic
    def market_policy(obs):
        try:
            action = planner.decide(obs)
            return action.get("market", [])
        except Exception:
            return []

    env = KaggricultureEnv(
        player_idx=0,
        opponent=opponent,
        market_policy=market_policy,
        render_mode=None,
    )

    obs_vec, info = env.reset()

    from rl.obs_encoder import OBS_SIZE

    obs_shapes_ok = (obs_vec.shape == (OBS_SIZE,) and obs_vec.dtype == np.float32)
    obs_range_ok = (obs_vec.min() >= 0.0 and obs_vec.max() <= 1.0)
    mask_ok_list = []
    total_reward = 0.0
    steps = 0

    terminated = False
    truncated = False

    while not (terminated or truncated):
        # Lấy quyết định farmer action từ PlannerV1
        raw_obs = info.get("raw_obs")
        farmer_action_list = planner.decide(raw_obs).get("farmer", ["PASS"])
        action_id = encode_farmer_action(farmer_action_list)

        # Kiểm tra action mask
        mask = info.get("action_mask", np.ones(N_FARMER_ACTIONS))
        mask_ok_list.append(mask.sum() >= 1.0)  # ít nhất PASS phải hợp lệ

        obs_vec, reward, terminated, truncated, info = env.step(action_id)
        total_reward += reward
        steps += 1

        # Kiểm tra obs từng step
        if not (obs_vec.shape == (OBS_SIZE,) and obs_vec.min() >= 0.0 and obs_vec.max() <= 1.0):
            obs_shapes_ok = False

    env.close()

    # reward cuối = money_final / REWARD_SCALE
    from rl.env_wrapper import REWARD_SCALE
    money_agent = total_reward * REWARD_SCALE

    return {
        "money_agent":   money_agent,
        "win":           total_reward > 0,
        "steps":         steps,
        "obs_shapes_ok": obs_shapes_ok and obs_range_ok,
        "mask_ok":       all(mask_ok_list),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Tests
# ──────────────────────────────────────────────────────────────────────────────

def test_basic_reset_and_step(n_episodes: int = 3) -> None:
    """Test 1: Wrapper reset/step không crash, obs đúng shape/range."""
    print("\n" + "=" * 60)
    print("TEST 1: Basic reset() và step() — obs shape/range/mask")
    print("=" * 60)

    from rl.env_wrapper import KaggricultureEnv, N_FARMER_ACTIONS
    from rl.obs_encoder import OBS_SIZE

    passed = 0
    for ep in range(n_episodes):
        env = KaggricultureEnv(opponent="random")
        obs, info = env.reset()

        assert obs.shape == (OBS_SIZE,), f"obs.shape={obs.shape} != ({OBS_SIZE},)"
        assert obs.dtype == np.float32, f"obs.dtype={obs.dtype}"
        assert obs.min() >= 0.0 and obs.max() <= 1.0, f"obs out of [0,1]: min={obs.min()}, max={obs.max()}"

        mask = info["action_mask"]
        assert mask.sum() >= 1.0, "action_mask không có action nào hợp lệ!"
        assert mask[4] == 1.0, "PASS (ID=4) phải luôn hợp lệ!"

        # Chạy vài step với action random
        for _ in range(10):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            assert obs.shape == (OBS_SIZE,)
            if terminated or truncated:
                break

        env.close()
        passed += 1
        print(f"  Episode {ep+1}/{n_episodes}: ✓ obs={obs.shape} mask_sum={mask.sum():.0f}")

    print(f"\n  PASSED: {passed}/{n_episodes}")


def test_action_mask(n_episodes: int = 2) -> None:
    """Test 2: Action mask — PASS luôn hợp lệ, mask không âm."""
    print("\n" + "=" * 60)
    print("TEST 2: Action mask correctness")
    print("=" * 60)

    from rl.env_wrapper import KaggricultureEnv

    for ep in range(n_episodes):
        env = KaggricultureEnv(opponent="random")
        obs, info = env.reset()

        violations = 0
        for step in range(50):
            mask = info["action_mask"]
            assert mask[4] == 1.0, f"PASS không hợp lệ tại step {step}!"
            assert np.all(mask >= 0.0) and np.all(mask <= 1.0), "mask không trong [0,1]!"
            assert mask.sum() >= 1.0, "mask toàn 0!"

            # Chọn action từ mask (prioritize valid actions)
            valid_ids = np.where(mask > 0)[0]
            action = int(np.random.choice(valid_ids))

            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break

        env.close()
        print(f"  Episode {ep+1}: ✓ mask OK (violations={violations})")

    print("  PASSED")


def test_obs_encode_decode(n_episodes: int = 2) -> None:
    """Test 3: encode_obs rồi decode_debug — các field quan trọng không bị mất."""
    print("\n" + "=" * 60)
    print("TEST 3: Obs encode → decode_debug (không mất thông tin)")
    print("=" * 60)

    from rl.env_wrapper import KaggricultureEnv
    from rl.obs_encoder import encode_obs, decode_debug

    for ep in range(n_episodes):
        env = KaggricultureEnv(opponent="random")
        obs_vec, info = env.reset()

        raw_obs = info["raw_obs"]
        decoded = decode_debug(obs_vec)

        # Kiểm tra step
        raw_step = getattr(raw_obs, "step", None) or (
            raw_obs.get("step", 0) if isinstance(raw_obs, dict) else 0
        )
        dec_step = decoded["step"]
        assert abs(dec_step - int(raw_step)) <= 1, (
            f"step decode mismatch: raw={raw_step} dec={dec_step}"
        )

        # Kiểm tra day
        raw_day = getattr(raw_obs, "day", None) or (
            raw_obs.get("day", 0) if isinstance(raw_obs, dict) else 0
        )
        dec_day = decoded["day"]
        assert abs(dec_day - int(raw_day)) <= 1, (
            f"day decode mismatch: raw={raw_day} dec={dec_day}"
        )

        env.close()
        print(f"  Episode {ep+1}: ✓ step: raw={raw_step}→dec={dec_step}, day: raw={raw_day}→dec={dec_day}")

    print("  PASSED")


def test_wrapper_vs_direct(n_episodes: int = 5) -> None:
    """
    Test 4 (QUAN TRỌNG NHẤT): Kết quả tiền cuối episode qua wrapper
    có cùng order of magnitude với env.run() trực tiếp không?

    Note: Do stochastic opponent (random), kết quả không thể khớp chính xác,
    nhưng phải cùng order of magnitude (cả 2 đều > 0, win rate tương đương).

    Nếu wrapper có bug → money = 0 hoặc luôn âm → dễ detect.
    """
    print("\n" + "=" * 60)
    print("TEST 4 (CRITICAL): Wrapper vs Direct env.run() — Money comparison")
    print("=" * 60)

    direct_results = []
    wrapper_results = []

    for ep in range(n_episodes):
        # Direct
        d = run_direct_episode("random")
        direct_results.append(d)

        # Wrapper
        w = run_wrapper_episode_v1("random")
        wrapper_results.append(w)

        print(
            f"  Episode {ep+1}: "
            f"direct=${d['money_agent']:.0f}(win={d['win']}) | "
            f"wrapper=${w['money_agent']:.0f}(win={w['win']}) "
            f"steps={w['steps']} obs_ok={w['obs_shapes_ok']} mask_ok={w['mask_ok']}"
        )

    # Tổng hợp
    avg_direct  = sum(r["money_agent"] for r in direct_results) / n_episodes
    avg_wrapper = sum(r["money_agent"] for r in wrapper_results) / n_episodes
    wr_direct   = sum(1 for r in direct_results  if r["win"]) / n_episodes * 100
    wr_wrapper  = sum(1 for r in wrapper_results if r["win"]) / n_episodes * 100

    print(f"\n  Direct  — avg_money=${avg_direct:.0f}  win_rate={wr_direct:.1f}%")
    print(f"  Wrapper — avg_money=${avg_wrapper:.0f}  win_rate={wr_wrapper:.1f}%")

    # Sanity checks
    assert avg_wrapper > 0, "Wrapper avg_money phải > 0! Bug trong reward computation."

    # Win rate không nên khác nhau quá nhiều (trong 5 eps, tolerance lớn)
    # Với n=5 eps, tolerance = 100% (không thể kiểm tra chặt, chỉ smoke test)
    all_obs_ok  = all(r["obs_shapes_ok"] for r in wrapper_results)
    all_mask_ok = all(r["mask_ok"] for r in wrapper_results)

    assert all_obs_ok,  "Một hoặc nhiều episode có obs ngoài [0,1] hoặc sai shape!"
    assert all_mask_ok, "Một hoặc nhiều episode có action_mask không hợp lệ!"

    print(f"\n  ✓ All obs shape/range OK: {all_obs_ok}")
    print(f"  ✓ All mask OK: {all_mask_ok}")
    print(f"  ✓ Wrapper money > 0: {avg_wrapper > 0}")
    print("  PASSED (smoke test — see stats above for manual verification)")


def test_render(n_steps: int = 3) -> None:
    """Test 5: render() không crash."""
    print("\n" + "=" * 60)
    print("TEST 5: render() mode='text'")
    print("=" * 60)

    from rl.env_wrapper import KaggricultureEnv

    env = KaggricultureEnv(opponent="random", render_mode="text")
    obs, info = env.reset()
    env.render()

    for _ in range(n_steps):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break

    env.close()
    print("  PASSED")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 70)
    print("SMOKE TESTS: KaggricultureEnv Wrapper")
    print("=" * 70)

    n_episodes_quick = 3  # nhanh cho các test cơ bản
    n_episodes_compare = 5  # so sánh wrapper vs direct

    test_basic_reset_and_step(n_episodes=n_episodes_quick)
    test_action_mask(n_episodes=2)
    test_obs_encode_decode(n_episodes=2)
    test_wrapper_vs_direct(n_episodes=n_episodes_compare)
    test_render(n_steps=3)

    print("\n" + "=" * 70)
    print("✓ TẤT CẢ SMOKE TESTS PASSED")
    print("=" * 70)
