"""
rl/train_ppo_baseline.py — Baseline training với MaskablePPO (Giai đoạn 5).

Mục tiêu:
    - Thử nghiệm quy mô nhỏ (14,400 - 20,000 timesteps) với opponent = "random".
    - Bọc KaggricultureEnv bằng ActionMasker của sb3-contrib.
    - Lưu log reward curve, episode length, action distribution vào logs/ppo_baseline/.
    - Đánh giá sơ bộ PPO-chưa-train-kỹ vs random qua 20 episodes.
    - Lưu checkpoint metadata + model weights vào checkpoints/.

Chạy:
    /home/student/miniconda3/envs/kaggriculture/bin/python rl/train_ppo_baseline.py
"""

from __future__ import annotations

import os
import sys
import json
import time
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

# System path setup
_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from rl.env_wrapper import KaggricultureEnv
from rl.action_encoder import FARMER_ACTIONS, decode_farmer_action
from rl.selfplay.checkpoint import save_checkpoint

logger = logging.getLogger("kaggriculture.ppo_baseline")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


# ─── Callback ghi log ─────────────────────────────────────────────────────────

class MetricsLoggingCallback(BaseCallback):
    """
    Callback ghi lại loss, episode reward, episode length trong quá trình train.
    """

    def __init__(self, log_dir: Path, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.step_logs: List[Dict[str, Any]] = []

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        fps = float(self.logger.name_to_value.get("time/fps", 0.0))
        policy_loss = self.logger.name_to_value.get("train/policy_gradient_loss", None)
        value_loss = self.logger.name_to_value.get("train/value_loss", None)
        entropy_loss = self.logger.name_to_value.get("train/entropy_loss", None)
        mean_reward = self.logger.name_to_value.get("rollout/ep_rew_mean", None)
        mean_len = self.logger.name_to_value.get("rollout/ep_len_mean", None)

        record = {
            "num_timesteps": self.num_timesteps,
            "fps": fps,
            "policy_loss": float(policy_loss) if policy_loss is not None else None,
            "value_loss": float(value_loss) if value_loss is not None else None,
            "entropy_loss": float(entropy_loss) if entropy_loss is not None else None,
            "ep_rew_mean": float(mean_reward) if mean_reward is not None else None,
            "ep_len_mean": float(mean_len) if mean_len is not None else None,
        }
        self.step_logs.append(record)

    def save_logs(self) -> None:
        log_file = self.log_dir / "training_metrics.json"
        with open(log_file, "w", encoding="utf-8") as f:
            json.dump(self.step_logs, f, indent=2)
        logger.info("Training metrics saved to %s", log_file)


# ─── Mask Helper ──────────────────────────────────────────────────────────────

def mask_fn(env: Any) -> np.ndarray:
    """Trả về boolean action mask của KaggricultureEnv (hỗ trợ wrappers)."""
    if hasattr(env, "unwrapped") and hasattr(env.unwrapped, "action_masks"):
        return env.unwrapped.action_masks()
    if hasattr(env, "action_masks"):
        return env.action_masks()
    raise AttributeError("Environment không có phương thức action_masks()")


# ─── Evaluation Function ──────────────────────────────────────────────────────

def make_v1_market_policy():
    """
    Tạo market policy heuristic từ PlannerV1:
    Bao gồm mua hạt giống, mua động vật (GOOSE/COW), mua WHEAT cho ăn, và bán hàng trong shed.
    """
    from agent.planner_v1 import PlannerV1
    planner = PlannerV1()

    def market_policy(obs):
        try:
            action = planner.decide(obs)
            return action.get("market", [])
        except Exception:
            return []

    return market_policy


# ─── Evaluation Function ──────────────────────────────────────────────────────

def evaluate_ppo_vs_random(
    model: MaskablePPO,
    n_episodes: int = 20,
    episode_steps: int = 720,
    deterministic: bool = False,
) -> Dict[str, Any]:
    """
    Đánh giá PPO agent vs random opponent qua n_episodes.

    Returns:
        Dict chứa thống kê wins, avg money, action distribution, illegal actions count.
    """
    logger.info("Đang đánh giá PPO agent vs random (%d episodes, deterministic=%s)...", n_episodes, deterministic)

    ppo_wins = 0
    random_wins = 0
    draws = 0
    ppo_money_list: List[float] = []
    opp_money_list: List[float] = []
    action_counts: Dict[int, int] = {i: 0 for i in range(len(FARMER_ACTIONS))}
    masked_action_violations = 0

    for ep in range(n_episodes):
        market_policy = make_v1_market_policy()
        env = KaggricultureEnv(
            player_idx=0,
            opponent="random",
            episode_steps=episode_steps,
            market_policy=market_policy,
        )
        masked_env = ActionMasker(env, mask_fn)
        # Sử dụng seed ngẫu nhiên cho mỗi episode để kiểm tra biến thiên thật
        seed = int(np.random.randint(1000, 999999))
        obs, info = masked_env.reset(seed=seed)

        terminated = False
        truncated = False
        ep_step = 0

        while not (terminated or truncated):
            action_masks = masked_env.action_masks()
            # Predict action dùng action mask
            action, _ = model.predict(obs, action_masks=action_masks, deterministic=deterministic)
            action_id = int(action)

            # Verification mask constraint
            if not action_masks[action_id]:
                masked_action_violations += 1

            action_counts[action_id] += 1

            obs, reward, terminated, truncated, info = masked_env.step(action_id)
            ep_step += 1

        money_ppo = info["money"]
        raw_obs = info["raw_obs"]
        money_opp = 3000.0
        try:
            farms = raw_obs.farms if hasattr(raw_obs, "farms") else raw_obs.get("farms", [])
            if len(farms) > 1:
                f1 = farms[1]
                money_opp = float(f1.money if hasattr(f1, "money") else f1.get("money", 3000.0))
        except Exception:
            pass

        ppo_money_list.append(money_ppo)
        opp_money_list.append(money_opp)

        if money_ppo > money_opp:
            ppo_wins += 1
        elif money_opp > money_ppo:
            random_wins += 1
        else:
            draws += 1

        env.close()

    total_actions = sum(action_counts.values())
    action_dist = {
        str(decode_farmer_action(act_id)): count / max(1, total_actions)
        for act_id, count in action_counts.items()
    }

    avg_ppo_money = float(np.mean(ppo_money_list))
    min_ppo_money = float(np.min(ppo_money_list))
    max_ppo_money = float(np.max(ppo_money_list))
    avg_opp_money = float(np.mean(opp_money_list))
    win_rate = ppo_wins / max(1, n_episodes) * 100.0

    logger.info(
        "PPO vs Random (%d eps): Win Rate = %.1f%% | Avg PPO Money = $%.0f (min=$%.0f, max=$%.0f) | Avg Opp = $%.0f",
        n_episodes, win_rate, avg_ppo_money, min_ppo_money, max_ppo_money, avg_opp_money,
    )

    return {
        "n_episodes": n_episodes,
        "ppo_wins": ppo_wins,
        "random_wins": random_wins,
        "draws": draws,
        "win_rate_pct": win_rate,
        "avg_ppo_money": avg_ppo_money,
        "min_ppo_money": min_ppo_money,
        "max_ppo_money": max_ppo_money,
        "avg_opp_money": avg_opp_money,
        "action_distribution": action_dist,
        "masked_action_violations": masked_action_violations,
    }


# ─── Main Training Script ─────────────────────────────────────────────────────

def main(total_timesteps: int = 14400) -> None:
    log_dir = _ROOT / "logs" / "ppo_baseline"
    log_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = _ROOT / "checkpoints"

    logger.info("=" * 60)
    logger.info("BẮT ĐẦU TRAINING PPO BASELINE (Thử nghiệm quy mô nhỏ)")
    logger.info("Timesteps: %d (~%d episodes)", total_timesteps, total_timesteps // 720)
    logger.info("Log dir: %s", log_dir)
    logger.info("=" * 60)

    # 1. Khởi tạo Env & Wrapper (dùng PlannerV1 market policy)
    market_policy = make_v1_market_policy()
    base_env = KaggricultureEnv(
        player_idx=0,
        opponent="random",
        episode_steps=720,
        market_policy=market_policy,
    )
    masked_env = ActionMasker(base_env, mask_fn)
    env = Monitor(masked_env, filename=str(log_dir / "monitor.csv"))

    # 2. Khởi tạo MaskablePPO Model
    model = MaskablePPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=720,             # 1 full episode per rollout update
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        verbose=1,
        seed=42,
    )

    # 3. Callback logging
    callback = MetricsLoggingCallback(log_dir=log_dir)

    # 4. Train
    t0 = time.time()
    model.learn(total_timesteps=total_timesteps, callback=callback)
    training_time = time.time() - t0

    logger.info("✓ Training hoàn tất sau %.2f giây (%.1f fps)", training_time, total_timesteps / training_time)

    # Save metrics log
    callback.save_logs()

    # 5. Save model weights
    weights_path = checkpoints_dir / "ppo_baseline.zip"
    model.save(str(weights_path))
    logger.info("✓ Model weights đã lưu: %s", weights_path)

    # 6. Save checkpoint metadata
    ckpt_path = save_checkpoint(
        name="ppo_baseline",
        elo=1000.0,
        version="0.1",
        description="Baseline MaskablePPO (14.4k steps vs random)",
        extra={
            "total_timesteps": total_timesteps,
            "training_time_sec": training_time,
            "opponent": "random",
        },
        model_weights_path=str(weights_path),
        agent_type="rl_ppo",
        checkpoints_dir=checkpoints_dir,
    )
    logger.info("✓ Checkpoint metadata đã lưu: %s", ckpt_path)

    # 7. Evaluate PPO vs Random
    eval_results = evaluate_ppo_vs_random(model, n_episodes=20)
    eval_results["total_timesteps"] = total_timesteps
    eval_results["training_time_sec"] = training_time

    # Save evaluation report
    report_file = log_dir / "eval_report.json"
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(eval_results, f, indent=2, ensure_ascii=False)

    logger.info("=" * 60)
    logger.info("TỔNG KẾT PPO BASELINE (14.4k timesteps)")
    logger.info("Win Rate vs Random: %.1f%%", eval_results["win_rate_pct"])
    logger.info("Avg PPO Money: $%.0f vs Avg Random Money: $%.0f", eval_results["avg_ppo_money"], eval_results["avg_opp_money"])
    logger.info("Action Violations: %d (phải = 0)", eval_results["masked_action_violations"])
    logger.info("=" * 60)


if __name__ == "__main__":
    timesteps = 14400
    if len(sys.argv) > 1:
        try:
            timesteps = int(sys.argv[1])
        except ValueError:
            pass
    main(total_timesteps=timesteps)
