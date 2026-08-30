"""
rl/train_behavior_cloning.py — Huấn luyện Behavior Cloning (BC) từ Expert Trajectories.

Quy trình:
1. Load dataset (obs, actions, masks) từ data/bc_trajectories/expert_dataset.npz.
2. Khởi tạo policy network của MaskablePPO (MlpPolicy, 558-dim obs, 20 discrete actions).
3. Train Supervised Learning (Cross-Entropy Loss) trên policy_net + action_net.
4. Đánh giá standalone BC agent qua 20 episodes vs random.
5. Lưu checkpoint weights và metadata vào checkpoints/ppo_bc_pretrained.zip.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split

_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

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
        obs, info = masked_env.reset(seed=20000 + ep * 13)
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


def train_bc(
    data_path: Path = _ROOT / "data" / "bc_trajectories" / "expert_dataset.npz",
    epochs: int = 30,
    batch_size: int = 128,
    lr: float = 1e-3,
    val_split: float = 0.15,
    seed: int = 42,
) -> Tuple[MaskablePPO, Dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    print(f"Loading expert dataset from: {data_path}")
    data = np.load(data_path)
    obs_all = torch.tensor(data["obs"], dtype=torch.float32)
    actions_all = torch.tensor(data["actions"], dtype=torch.long)
    masks_all = torch.tensor(data["masks"], dtype=torch.float32)

    n_samples = len(actions_all)
    print(f"Total samples: {n_samples}, Obs shape: {obs_all.shape[1]}")

    dataset = TensorDataset(obs_all, actions_all, masks_all)
    n_val = int(n_samples * val_split)
    n_train = n_samples - n_val
    train_set, val_set = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

    # 1. Tạo MaskablePPO dummy env để khởi tạo đúng kiến trúc Policy
    market_policy = make_v1_market_policy()
    base_env = KaggricultureEnv(
        player_idx=0,
        opponent="random",
        episode_steps=720,
        market_policy=market_policy,
    )
    masked_env = ActionMasker(base_env, mask_fn)
    log_dir = _ROOT / "logs" / "bc_pretrain"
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
        verbose=0,
        seed=seed,
    )

    policy = model.policy
    device = policy.device
    print(f"Training on device: {device}")

    optimizer = torch.optim.Adam(policy.parameters(), lr=lr, weight_decay=1e-5)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    best_weights = None
    train_history = []

    print("\n" + "=" * 65)
    print(f"BẮT ĐẦU TRAINING BEHAVIOR CLONING ({epochs} epochs, batch_size={batch_size})")
    print("=" * 65)
    print(f"  {'Epoch':>6} | {'Train Loss':>11} | {'Train Acc':>10} | {'Val Loss':>10} | {'Val Acc':>10}")
    print(f"  {'-'*6}-+-{'-'*11}-+-{'-'*10}-+-{'-'*10}-+-{'-'*10}")

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        # Training loop
        policy.train()
        train_loss_total = 0.0
        train_correct = 0
        train_count = 0

        for b_obs, b_act, b_mask in train_loader:
            b_obs = b_obs.to(device)
            b_act = b_act.to(device)

            # Forward qua policy network
            features = policy.extract_features(b_obs)
            latent_pi = policy.mlp_extractor.forward_actor(features)
            logits = policy.action_net(latent_pi)

            loss = criterion(logits, b_act)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss_total += loss.item() * len(b_act)
            preds = logits.argmax(dim=1)
            train_correct += (preds == b_act).sum().item()
            train_count += len(b_act)

        train_loss = train_loss_total / train_count
        train_acc = train_correct / train_count * 100.0

        # Validation loop
        policy.eval()
        val_loss_total = 0.0
        val_correct = 0
        val_count = 0

        with torch.no_grad():
            for b_obs, b_act, b_mask in val_loader:
                b_obs = b_obs.to(device)
                b_act = b_act.to(device)
                features = policy.extract_features(b_obs)
                latent_pi = policy.mlp_extractor.forward_actor(features)
                logits = policy.action_net(latent_pi)
                loss = criterion(logits, b_act)

                val_loss_total += loss.item() * len(b_act)
                preds = logits.argmax(dim=1)
                val_correct += (preds == b_act).sum().item()
                val_count += len(b_act)

        val_loss = val_loss_total / val_count
        val_acc = val_correct / val_count * 100.0

        train_history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        })

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_weights = {k: v.cpu().clone() for k, v in policy.state_dict().items()}

        if epoch % 5 == 0 or epoch == epochs:
            print(f"  {epoch:>6} | {train_loss:>11.4f} | {train_acc:>9.1f}% | {val_loss:>10.4f} | {val_acc:>9.1f}%")

    elapsed = time.time() - t0
    print(f"\nTraining BC hoàn tất sau {elapsed:.1f}s. Best Val Accuracy: {best_val_acc:.1f}%")

    # Load best weights
    if best_weights is not None:
        policy.load_state_dict({k: v.to(device) for k, v in best_weights.items()})

    # Save pretrained model
    checkpoints_dir = _ROOT / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    weights_path = checkpoints_dir / "ppo_bc_pretrained.zip"
    model.save(str(weights_path))
    print(f"✓ Model weights đã lưu: {weights_path}")

    # Đánh giá standalone BC agent
    print("\nĐang đánh giá Standalone BC model vs random (20 episodes)...")
    eval_bc = evaluate_agent(model, n_episodes=20, opponent="random")
    print(f"  BC Standalone Avg Money: ${eval_bc['avg_money']:.0f} (min=${eval_bc['min_money']:.0f}, max=${eval_bc['max_money']:.0f})")

    # Save checkpoint metadata
    ckpt_path = save_checkpoint(
        name="ppo_bc_pretrained",
        elo=1050.0,
        version="0.2",
        description=f"Behavior Cloning pretrained policy from Planner (Goose-only) — Val Acc {best_val_acc:.1f}%",
        extra={
            "best_val_acc": best_val_acc,
            "training_time_sec": elapsed,
            "epochs": epochs,
            "avg_money_eval": eval_bc["avg_money"],
            "dataset": str(data_path),
        },
        model_weights_path=str(weights_path),
        agent_type="rl_bc_pretrained",
        checkpoints_dir=checkpoints_dir,
    )
    print(f"✓ Checkpoint metadata đã lưu: {ckpt_path}")

    report = {
        "best_val_acc": best_val_acc,
        "training_time_sec": elapsed,
        "epochs": epochs,
        "eval_standalone": eval_bc,
        "train_history": train_history,
    }

    with open(log_dir / "bc_train_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    return model, report


if __name__ == "__main__":
    train_bc()
