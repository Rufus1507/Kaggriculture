"""
rl/train_ppo_from_bc.py — Fine-tune MaskablePPO từ điểm khởi tạo Behavior Cloning (BC).

Quy trình:
1. Load model pretrained từ checkpoints/ppo_bc_pretrained.zip.
2. Thiết lập env với sparse terminal reward (STEP_REWARD_SCALE=0.0).
3. Fine-tune bằng PPO với 14,400 timesteps (seed=42, opponent="random").
4. Đánh giá model qua 20 episodes vs random.
5. So sánh 3 phiên bản: Pure PPO / PPO + Reward Shaping / PPO + BC Pretrain.
6. Lưu checkpoint ppo_bc_finetuned.zip.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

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


def evaluate_agent(
    model: MaskablePPO,
    n_episodes: int = 20,
    opponent: str = "random",
    deterministic: bool = False,
) -> Dict[str, Any]:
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
        obs, info = masked_env.reset(seed=30000 + ep * 17)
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
        "avg_money": float(np.mean(money_list)),
        "min_money": float(np.min(money_list)),
        "max_money": float(np.max(money_list)),
        "win_rate_pct": (wins / n_episodes) * 100.0,
        "action_violations": violations,
        "action_distribution": action_dist,
    }


def finetune_ppo(
    bc_model_path: Path = _ROOT / "checkpoints" / "ppo_bc_pretrained.zip",
    total_timesteps: int = 14400,
    learning_rate: float = 3e-5,
    seed: int = 42,
    log_dir_name: str = "ppo_from_bc",
) -> Tuple[MaskablePPO, Dict]:
    _ew_module.STEP_REWARD_SCALE = 0.0  # Sparse terminal reward

    log_dir = _ROOT / "logs" / log_dir_name
    log_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = _ROOT / "checkpoints"

    print("=" * 65)
    print(f"BẮT ĐẦU FINE-TUNE PPO TỪ BC PRETRAINED ({total_timesteps} timesteps, lr={learning_rate})")
    print(f"BC weights: {bc_model_path}")
    print(f"Sparse Terminal Reward (STEP_REWARD_SCALE=0.0)")
    print("=" * 65)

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

    # Load model từ BC pretrained weights
    print(f"Đang nạp trọng số BC pretrained vào MaskablePPO (lr={learning_rate})...")
    model = MaskablePPO.load(
        str(bc_model_path),
        env=env,
        learning_rate=learning_rate,   # Lower LR for fine-tuning to preserve BC prior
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
    print(f"✓ Fine-tuning PPO hoàn tất sau {elapsed:.1f}s")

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

    print("\n" + "=" * 65)
    print("ĐƯỜNG CONG TIỀN TRONG QUÁ TRÌNH TRAINING (TỪNG EPISODE):")
    print("=" * 65)
    for i, m in enumerate(ep_rewards):
        bar = "█" * int(min(50, m / 200))
        print(f"  Ep {i+1:>2} ({(i+1)*720:>5} steps): ${m:>7.1f} {bar}")
    print("=" * 65)

    # Save model weights
    weights_path = checkpoints_dir / "ppo_bc_finetuned.zip"
    model.save(str(weights_path))
    print(f"✓ Model weights đã lưu: {weights_path}")

    # Save metadata
    ckpt_path = save_checkpoint(
        name="ppo_bc_finetuned",
        elo=1100.0,
        version="0.3",
        description=f"MaskablePPO fine-tuned from BC pretrained policy ({total_timesteps} timesteps, lr={learning_rate})",
        extra={
            "total_timesteps": total_timesteps,
            "learning_rate": learning_rate,
            "training_time_sec": elapsed,
            "bc_base": str(bc_model_path),
            "training_episode_moneys": ep_rewards,
        },
        model_weights_path=str(weights_path),
        agent_type="rl_ppo_bc",
        checkpoints_dir=checkpoints_dir,
    )
    print(f"✓ Checkpoint metadata đã lưu: {ckpt_path}")

    # Evaluate
    print("\nĐang đánh giá PPO+BC fine-tuned vs random (20 episodes)...")
    eval_res = evaluate_agent(model, n_episodes=20, opponent="random")
    eval_res["total_timesteps"] = total_timesteps
    eval_res["learning_rate"] = learning_rate
    eval_res["training_time_sec"] = elapsed
    eval_res["training_episode_moneys"] = ep_rewards

    with open(log_dir / "eval_report.json", "w", encoding="utf-8") as f:
        json.dump(eval_res, f, indent=2, ensure_ascii=False)

    return model, eval_res



def generate_3_way_comparison() -> Dict:
    """Tạo bảng so sánh 3 cột: Pure PPO / PPO + Shaping / PPO + BC Pretrain."""
    # 1. Pure PPO (baseline)
    pure_ppo_path = _ROOT / "logs" / "ppo_baseline" / "eval_report.json"
    shaping_path = _ROOT / "logs" / "shaping_comparison_report.json"
    bc_eval_path = _ROOT / "logs" / "bc_pretrain" / "bc_train_report.json"
    ppo_bc_path = _ROOT / "logs" / "ppo_from_bc" / "eval_report.json"

    pure_ppo_data = json.load(open(pure_ppo_path)) if pure_ppo_path.exists() else {}
    shaping_data = json.load(open(shaping_path)).get("shaping_on", {}) if shaping_path.exists() else {}
    bc_data = json.load(open(bc_eval_path)).get("eval_standalone", {}) if bc_eval_path.exists() else {}
    ppo_bc_data = json.load(open(ppo_bc_path)) if ppo_bc_path.exists() else {}

    dist_pure = pure_ppo_data.get("action_distribution", {})
    dist_shaping = shaping_data.get("action_distribution", {})
    dist_bc = bc_data.get("action_distribution", {})
    dist_ppo_bc = ppo_bc_data.get("action_distribution", {})

    all_actions = sorted(list(set(dist_pure) | set(dist_shaping) | set(dist_ppo_bc)),
                         key=lambda a: -ppo_bc_data.get("action_distribution", {}).get(a, 0))

    print("\n" + "=" * 85)
    print("BẢNG SO SÁNH 3 PHƯƠNG PHÁP PPO (14,400 timesteps, Seed 42)")
    print("=" * 85)
    print(f"{'Action':<28} | {'PPO Thuần':>13} | {'PPO+Shaping':>13} | {'BC Standalone':>13} | {'PPO+BC (Mới)':>13}")
    print(f"{'-'*28}-+-{'-'*13}-+-{'-'*13}-+-{'-'*13}-+-{'-'*13}")

    for act in all_actions:
        p1 = dist_pure.get(act, 0.0) * 100
        p2 = dist_shaping.get(act, 0.0) * 100
        p3 = dist_bc.get(act, 0.0) * 100
        p4 = dist_ppo_bc.get(act, 0.0) * 100
        print(f"{act:<28} | {p1:>12.1f}% | {p2:>12.1f}% | {p3:>12.1f}% | {p4:>12.1f}%")

    print(f"{'-'*28}-+-{'-'*13}-+-{'-'*13}-+-{'-'*13}-+-{'-'*13}")
    m1 = pure_ppo_data.get("avg_ppo_money", 0.0)
    m2 = shaping_data.get("avg_money", 0.0)
    m3 = bc_data.get("avg_money", 0.0)
    m4 = ppo_bc_data.get("avg_money", 0.0)
    print(f"{'Tiền trung bình (20 eps)':<28} | {'$'+str(int(m1)):>13} | {'$'+str(int(m2)):>13} | {'$'+str(int(m3)):>13} | {'$'+str(int(m4)):>13}")
    print("=" * 85)

    comp_report = {
        "pure_ppo": {"avg_money": m1, "dist": dist_pure},
        "ppo_shaping": {"avg_money": m2, "dist": dist_shaping},
        "bc_standalone": {"avg_money": m3, "dist": dist_bc},
        "ppo_bc_finetuned": {"avg_money": m4, "dist": dist_ppo_bc},
    }

    out_file = _ROOT / "logs" / "3_way_comparison_report.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(comp_report, f, indent=2, ensure_ascii=False)

    return comp_report


if __name__ == "__main__":
    finetune_ppo()
    generate_3_way_comparison()
