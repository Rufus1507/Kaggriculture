"""
rl/train_ppo_bc_scaled.py — Scale MaskablePPO fine-tuning từ BC pretrained lên 144,000 timesteps (200 episodes).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np

_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import rl.env_wrapper as _ew_module
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.monitor import Monitor

from rl.env_wrapper import KaggricultureEnv
from rl.action_encoder import (
    FARMER_ACTIONS,
    N_FARMER_ACTIONS,
    decode_farmer_action,
)
from rl.action_mask import action_mask as compute_action_mask
from rl.selfplay.checkpoint import save_checkpoint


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


def linear_lr_schedule(initial_lr: float = 3e-5, final_lr: float = 1e-5) -> Callable[[float], float]:
    """Hàm decay LR tuyến tính từ initial_lr về final_lr theo progress_remaining (1.0 -> 0.0)."""
    def _schedule(progress_remaining: float) -> float:
        return final_lr + progress_remaining * (initial_lr - final_lr)
    return _schedule


def evaluate_agent(
    model: MaskablePPO,
    n_episodes: int = 50,
    opponent: str = "random",
    deterministic: bool = False,
    base_seed: int = 40000,
) -> Dict[str, Any]:
    """Đánh giá model qua n_episodes."""
    money_list: List[float] = []
    action_counts: Dict[int, int] = {i: 0 for i in range(N_FARMER_ACTIONS)}
    violations = 0
    wins = 0

    for ep in range(n_episodes):
        market_policy = make_v1_market_policy()
        env = KaggricultureEnv(
            player_idx=0,
            opponent=opponent,
            episode_steps=720,
            market_policy=market_policy,
        )
        masked_env = ActionMasker(env, mask_fn)
        obs, info = masked_env.reset(seed=base_seed + ep * 17)
        done = False

        while not done:
            action_masks = masked_env.action_masks()
            action, _ = model.predict(obs, action_masks=action_masks, deterministic=deterministic)
            act_id = int(action)

            if not action_masks[act_id]:
                violations += 1

            action_counts[act_id] += 1
            obs, reward, terminated, truncated, info = masked_env.step(act_id)
            done = terminated or truncated

        money = info.get("money", 0.0)
        money_list.append(money)
        if money > 3000.0:
            wins += 1
        env.close()

    total_actions = sum(action_counts.values())
    action_dist = {
        str(decode_farmer_action(i)): count / max(1, total_actions)
        for i, count in action_counts.items()
    }

    return {
        "n_episodes": n_episodes,
        "opponent": opponent,
        "deterministic": deterministic,
        "avg_money": float(np.mean(money_list)),
        "median_money": float(np.median(money_list)),
        "min_money": float(np.min(money_list)),
        "max_money": float(np.max(money_list)),
        "std_money": float(np.std(money_list)),
        "win_rate_pct": (wins / n_episodes) * 100.0,
        "action_violations": violations,
        "action_distribution": action_dist,
        "all_moneys": money_list,
    }


def train_ppo_scaled(
    bc_model_path: Path = _ROOT / "checkpoints" / "ppo_bc_pretrained.zip",
    total_timesteps: int = 144000,   # 200 episodes x 720 steps
    initial_lr: float = 3e-5,
    final_lr: float = 1e-5,
    seed: int = 42,
    log_dir_name: str = "ppo_bc_scaled",
) -> Tuple[MaskablePPO, Dict]:
    _ew_module.STEP_REWARD_SCALE = 0.0  # Sparse terminal reward

    log_dir = _ROOT / "logs" / log_dir_name
    log_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = _ROOT / "checkpoints"

    print("=" * 70)
    print(f"SCALE FINE-TUNING PPO TỪ BC PRETRAINED ({total_timesteps:,} timesteps = {total_timesteps//720} episodes)")
    print(f"BC Base: {bc_model_path}")
    print(f"LR Schedule: Linear decay {initial_lr:.1e} -> {final_lr:.1e}")
    print(f"Reward: Sparse Terminal Reward only")
    print("=" * 70)

    market_policy = make_v1_market_policy()
    base_env = KaggricultureEnv(
        player_idx=0,
        opponent="random",
        episode_steps=720,
        market_policy=market_policy,
    )
    masked_env = ActionMasker(base_env, mask_fn)
    monitor_path = log_dir / "monitor.csv"
    env = Monitor(masked_env, filename=str(monitor_path))

    lr_fn = linear_lr_schedule(initial_lr, final_lr)

    # Load model từ BC pretrained weights
    print(f"Nạp trọng số BC pretrained...")
    model = MaskablePPO.load(
        str(bc_model_path),
        env=env,
        learning_rate=lr_fn,
        n_steps=720,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        verbose=1,
        seed=seed,
    )

    t0 = time.time()
    model.learn(total_timesteps=total_timesteps)
    elapsed = time.time() - t0
    print(f"\n✓ Huấn luyện 144,000 steps hoàn tất sau {elapsed:.1f}s ({elapsed/60:.1f} phút)")

    # Đọc monitor.csv để phân tích learning curve từng episode
    ep_rewards = []
    if monitor_path.exists():
        with open(monitor_path, "r") as f:
            for line in f:
                if line.startswith("#") or line.startswith("r,") or not line.strip():
                    continue
                parts = line.strip().split(",")
                if len(parts) >= 1:
                    try:
                        r = float(parts[0])
                        ep_rewards.append(r * 3000.0)  # quy đổi về tiền
                    except ValueError:
                        pass

    # Lưu training curve ra file
    curve_data = {
        "total_episodes": len(ep_rewards),
        "total_timesteps": total_timesteps,
        "elapsed_sec": elapsed,
        "episode_moneys": ep_rewards,
    }
    with open(log_dir / "training_curve.json", "w", encoding="utf-8") as f:
        json.dump(curve_data, f, indent=2)

    # In ASCII đường cong tiền theo block 10 episodes
    print("\n" + "=" * 70)
    print("ĐƯỜNG CONG TIỀN TRUNG BÌNH THEO TỪNG KHỐI 10 EPISODES (7,200 STEPS):")
    print("=" * 70)
    block_size = 10
    for b_idx in range(0, len(ep_rewards), block_size):
        block = ep_rewards[b_idx:b_idx + block_size]
        avg_m = np.mean(block) if block else 0.0
        min_m = np.min(block) if block else 0.0
        max_m = np.max(block) if block else 0.0
        steps = (b_idx + len(block)) * 720
        bar = "█" * int(min(45, avg_m / 100))
        print(f"  Eps {b_idx+1:>3}–{b_idx+len(block):<3} ({steps:>6,} steps): Avg=${avg_m:>7,.0f} (Min=${min_m:>5,.0f}, Max=${max_m:>6,.0f}) {bar}")
    print("=" * 70)

    # Save model weights
    weights_path = checkpoints_dir / "ppo_bc_scaled.zip"
    model.save(str(weights_path))
    print(f"✓ Model weights đã lưu: {weights_path}")

    # Save metadata
    ckpt_path = save_checkpoint(
        name="ppo_bc_scaled",
        elo=1150.0,
        version="0.4",
        description=f"MaskablePPO scaled fine-tune from BC policy ({total_timesteps:,} timesteps, LR schedule 3e-5 -> 1e-5)",
        extra={
            "total_timesteps": total_timesteps,
            "training_time_sec": elapsed,
            "bc_base": str(bc_model_path),
            "episodes_trained": len(ep_rewards),
            "final_10ep_avg_money": float(np.mean(ep_rewards[-10:])) if len(ep_rewards) >= 10 else 0.0,
        },
        model_weights_path=str(weights_path),
        agent_type="rl_ppo_bc_scaled",
        checkpoints_dir=checkpoints_dir,
    )
    print(f"✓ Checkpoint metadata đã lưu: {ckpt_path}")

    # 4. Đánh giá cuối cùng 50 episodes vs random và 50 episodes vs starter
    print("\n" + "=" * 70)
    print("ĐANG ĐÁNH GIÁ CUỐI CÙNG TRÊN 50 EPISODES (DETERMINISTIC=FALSE)...")
    print("=" * 70)
    eval_random_stochastic = evaluate_agent(model, n_episodes=50, opponent="random", deterministic=False, base_seed=40000)
    print(f"  vs Random  (Stochastic):  Avg=${eval_random_stochastic['avg_money']:,.0f} (Med=${eval_random_stochastic['median_money']:,.0f}, Max=${eval_random_stochastic['max_money']:,.0f}, Min=${eval_random_stochastic['min_money']:,.0f}, WR={eval_random_stochastic['win_rate_pct']:.1f}%)")

    eval_starter_stochastic = evaluate_agent(model, n_episodes=50, opponent="starter", deterministic=False, base_seed=50000)
    print(f"  vs Starter (Stochastic):  Avg=${eval_starter_stochastic['avg_money']:,.0f} (Med=${eval_starter_stochastic['median_money']:,.0f}, Max=${eval_starter_stochastic['max_money']:,.0f}, Min=${eval_starter_stochastic['min_money']:,.0f}, WR={eval_starter_stochastic['win_rate_pct']:.1f}%)")

    print("\nĐANG ĐÁNH GIÁ 50 EPISODES (DETERMINISTIC=TRUE)...")
    eval_random_det = evaluate_agent(model, n_episodes=50, opponent="random", deterministic=True, base_seed=40000)
    print(f"  vs Random  (Deterministic): Avg=${eval_random_det['avg_money']:,.0f} (Med=${eval_random_det['median_money']:,.0f}, Max=${eval_random_det['max_money']:,.0f}, Min=${eval_random_det['min_money']:,.0f}, WR={eval_random_det['win_rate_pct']:.1f}%)")

    eval_starter_det = evaluate_agent(model, n_episodes=50, opponent="starter", deterministic=True, base_seed=50000)
    print(f"  vs Starter (Deterministic): Avg=${eval_starter_det['avg_money']:,.0f} (Med=${eval_starter_det['median_money']:,.0f}, Max=${eval_starter_det['max_money']:,.0f}, Min=${eval_starter_det['min_money']:,.0f}, WR={eval_starter_det['win_rate_pct']:.1f}%)")

    eval_summary = {
        "random_stochastic": eval_random_stochastic,
        "starter_stochastic": eval_starter_stochastic,
        "random_deterministic": eval_random_det,
        "starter_deterministic": eval_starter_det,
    }
    with open(log_dir / "final_eval_50eps.json", "w", encoding="utf-8") as f:
        json.dump(eval_summary, f, indent=2)

    return model, eval_summary


if __name__ == "__main__":
    train_ppo_scaled()
