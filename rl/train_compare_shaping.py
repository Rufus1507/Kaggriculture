"""
rl/train_compare_shaping.py — So sánh PPO baseline vs reward shaping
Chạy 2 lần training cùng điều kiện (14,400 steps, seed=42):
  Run A: STEP_REWARD_SCALE = 0.0 (sparse, baseline)
  Run B: STEP_REWARD_SCALE = 1.0 (dense shaping bật)

So sánh action distribution, đặc biệt WATER/HARVEST/CARE/FEED/BUILD.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import rl.env_wrapper as _ew_module   # import module để patch STEP_REWARD_SCALE

from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.monitor import Monitor

from rl.env_wrapper import KaggricultureEnv
from rl.action_encoder import FARMER_ACTIONS, decode_farmer_action
from rl.action_mask import action_mask as compute_action_mask


def mask_fn(env):
    return env.action_masks()


def make_v1_market_policy():
    from agent.planner_v1 import PlannerV1
    planner = PlannerV1()
    def _policy(obs):
        try:
            return planner.decide(obs).get("market", [])
        except Exception:
            return []
    return _policy


def run_training(step_reward_scale: float, total_timesteps: int = 14400, seed: int = 42) -> Dict:
    """Train PPO với STEP_REWARD_SCALE đã set, trả về action distribution."""
    # Patch module-level constant
    _ew_module.STEP_REWARD_SCALE = step_reward_scale

    market_policy = make_v1_market_policy()
    base_env = KaggricultureEnv(
        player_idx=0,
        opponent="random",
        episode_steps=720,
        market_policy=market_policy,
    )
    masked_env = ActionMasker(base_env, mask_fn)
    log_dir = _ROOT / "logs" / f"ppo_shaping_scale{step_reward_scale:.1f}"
    log_dir.mkdir(parents=True, exist_ok=True)
    env = Monitor(masked_env, filename=str(log_dir / "monitor.csv"))

    model = MaskablePPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=720,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        verbose=0,   # ẩn log chi tiết để gọn output
        seed=seed,
    )

    t0 = time.time()
    model.learn(total_timesteps=total_timesteps)
    elapsed = time.time() - t0

    # Eval: 20 episodes, đếm action distribution
    action_counts: Dict[int, int] = {i: 0 for i in range(len(FARMER_ACTIONS))}
    money_list: List[float] = []

    for ep in range(20):
        ep_market = make_v1_market_policy()
        eval_env = KaggricultureEnv(player_idx=0, opponent="random", episode_steps=720, market_policy=ep_market)
        eval_masked = ActionMasker(eval_env, mask_fn)
        obs, _ = eval_masked.reset(seed=1000 + ep)
        done = False
        while not done:
            masks = eval_masked.action_masks()
            action, _ = model.predict(obs, action_masks=masks, deterministic=False)
            action_counts[int(action)] += 1
            obs, _, terminated, truncated, info = eval_masked.step(int(action))
            done = terminated or truncated
        money_list.append(info.get("money", 0.0))
        eval_env.close()

    total = sum(action_counts.values())
    action_dist = {
        str(decode_farmer_action(i)): count / max(1, total)
        for i, count in action_counts.items()
    }
    return {
        "step_reward_scale": step_reward_scale,
        "total_timesteps": total_timesteps,
        "training_time_sec": elapsed,
        "avg_money": float(np.mean(money_list)),
        "action_distribution": action_dist,
    }


def print_comparison(run_a: Dict, run_b: Dict) -> None:
    print("\n" + "=" * 75)
    print(f"  ACTION DISTRIBUTION COMPARISON (14,400 steps, seed=42)")
    print(f"  {'Action':<30} | {'No Shaping (A)':>16} | {'Shaping ON (B)':>16}")
    print(f"  {'-'*30}-+-{'-'*16}-+-{'-'*16}")

    all_actions = set(run_a["action_distribution"]) | set(run_b["action_distribution"])
    for act in sorted(all_actions, key=lambda x: -run_a["action_distribution"].get(x, 0)):
        p_a = run_a["action_distribution"].get(act, 0.0) * 100
        p_b = run_b["action_distribution"].get(act, 0.0) * 100
        delta = p_b - p_a
        sign = f"({delta:+.1f}%)" if abs(delta) > 0.05 else ""
        print(f"  {act:<30} | {p_a:>14.1f}% | {p_b:>14.1f}% {sign}")

    print(f"  {'-'*30}-+-{'-'*16}-+-{'-'*16}")
    print(f"  {'Avg money (20 eps)':<30} | {'$'+str(int(run_a['avg_money'])):>15} | {'$'+str(int(run_b['avg_money'])):>15}")
    print("=" * 75)

    # Highlight livestock/farming actions
    farming_actions = ["['WATER']", "['HARVEST']", "['CARE']", "['FEED']",
                       "['BUILD_COOP']", "['BUILD_PASTURE']", "['PLANT', 'WHEAT']",
                       "['PLANT', 'CARROT']", "['PLANT', 'TOMATO']",
                       "['PLANT', 'STRAWBERRY']", "['PLANT', 'MELON']"]
    sum_a = sum(run_a["action_distribution"].get(a, 0) for a in farming_actions) * 100
    sum_b = sum(run_b["action_distribution"].get(a, 0) for a in farming_actions) * 100
    print(f"\n  FARMING ACTIONS total: No Shaping = {sum_a:.2f}% | Shaping ON = {sum_b:.2f}%")
    if sum_b > sum_a + 0.1:
        print(f"  ✅ SHAPING GIÚP ICH: farming actions tăng {sum_b - sum_a:+.2f}%")
    elif abs(sum_b - sum_a) <= 0.1:
        print(f"  ⚠️  KHÔNG CÓ CẢI THIỆN: farming actions ngang nhau")
    else:
        print(f"  ❌ SHAPING PHẢN TÁC DỤNG: farming actions giảm {sum_b - sum_a:+.2f}%")
    print()


if __name__ == "__main__":
    TOTAL_STEPS = 14400
    SEED = 42

    print(f"\n{'='*75}")
    print(f"  RUN A — No Shaping (STEP_REWARD_SCALE=0.0), {TOTAL_STEPS} steps")
    print(f"{'='*75}")
    run_a = run_training(step_reward_scale=0.0, total_timesteps=TOTAL_STEPS, seed=SEED)
    print(f"  Done in {run_a['training_time_sec']:.1f}s | Avg money: ${run_a['avg_money']:.0f}")

    print(f"\n{'='*75}")
    print(f"  RUN B — Shaping ON (STEP_REWARD_SCALE=1.0), {TOTAL_STEPS} steps")
    print(f"{'='*75}")
    run_b = run_training(step_reward_scale=1.0, total_timesteps=TOTAL_STEPS, seed=SEED)
    print(f"  Done in {run_b['training_time_sec']:.1f}s | Avg money: ${run_b['avg_money']:.0f}")

    print_comparison(run_a, run_b)

    # Save results
    out = _ROOT / "logs" / "shaping_comparison_report.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"no_shaping": run_a, "shaping_on": run_b}, f, indent=2, ensure_ascii=False)
    print(f"  Report saved: {out}")
