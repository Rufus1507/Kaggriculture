"""
rl/collect_expert_trajectories.py — Thu thập dữ liệu expert từ Planner
phục vụ cho Behavior Cloning (Giai đoạn BC).
"""
from __future__ import annotations

import os
import sys
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from agent.planner import Planner
from rl.env_wrapper import KaggricultureEnv
from rl.action_encoder import (
    FARMER_ACTIONS,
    N_FARMER_ACTIONS,
    encode_farmer_action,
    decode_farmer_action,
)


def collect_expert_dataset(
    n_episodes_per_opponent: int = 30,
    out_dir: Path = _ROOT / "data" / "bc_trajectories",
    bootstrap_mode: str = "goose_only",  # "goose_only" để thu thập đầy đủ chuỗi chăn nuôi (PICKUP, PLACE, FEED, CARE)
) -> Dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    all_obs: List[np.ndarray] = []
    all_actions: List[int] = []
    all_masks: List[np.ndarray] = []
    all_rewards: List[float] = []

    opponents = ["random", "starter"]
    action_counts = {i: 0 for i in range(N_FARMER_ACTIONS)}
    episode_moneys = []
    raw_unmapped_actions: Dict[str, int] = {}

    t0 = time.time()
    total_eps = n_episodes_per_opponent * len(opponents)
    print(f"Bắt đầu thu thập {total_eps} episodes expert trajectories (bootstrap_mode={bootstrap_mode})...")

    ep_counter = 0
    for opp in opponents:
        for seed_idx in range(n_episodes_per_opponent):
            seed = 10000 + seed_idx * 7 + (1 if opp == "starter" else 2)
            planner = Planner(bootstrap_mode=bootstrap_mode)
            cur_plan = [None]

            def market_policy(obs):
                return cur_plan[0].get("market", []) if cur_plan[0] else []

            env = KaggricultureEnv(
                player_idx=0,
                opponent=opp,
                episode_steps=720,
                market_policy=market_policy,
            )

            obs_vec, info = env.reset(seed=seed)
            done = False
            ep_steps = 0

            while not done:
                raw_obs = info["raw_obs"]
                mask = info["action_mask"]

                cur_plan[0] = planner.decide(raw_obs)
                farmer_act = cur_plan[0].get("farmer", ["PASS"])

                act_id = encode_farmer_action(farmer_act)

                act_key = str(farmer_act)
                if act_id == 4 and act_key != "['PASS']":
                    raw_unmapped_actions[act_key] = raw_unmapped_actions.get(act_key, 0) + 1

                all_obs.append(obs_vec)
                all_actions.append(act_id)
                all_masks.append(mask)
                action_counts[act_id] += 1

                obs_vec, reward, terminated, truncated, info = env.step(act_id)
                all_rewards.append(reward)
                done = terminated or truncated
                ep_steps += 1

            final_money = info.get("money", 0.0)
            episode_moneys.append(final_money)
            ep_counter += 1
            env.close()

            if ep_counter % 10 == 0 or ep_counter == total_eps:
                print(f"  [{ep_counter:>2}/{total_eps}] Opp: {opp:<7} | Seed: {seed} | Money: ${final_money:.0f} | Steps: {ep_steps}")

    elapsed = time.time() - t0
    obs_arr = np.array(all_obs, dtype=np.float32)
    actions_arr = np.array(all_actions, dtype=np.int64)
    masks_arr = np.array(all_masks, dtype=np.float32)
    rewards_arr = np.array(all_rewards, dtype=np.float32)

    save_path = out_dir / "expert_dataset.npz"
    np.savez_compressed(
        save_path,
        obs=obs_arr,
        actions=actions_arr,
        masks=masks_arr,
        rewards=rewards_arr,
    )

    total_transitions = len(all_actions)
    dist = {
        str(decode_farmer_action(i)): count / max(1, total_transitions)
        for i, count in action_counts.items()
    }

    stats = {
        "n_episodes": total_eps,
        "bootstrap_mode": bootstrap_mode,
        "total_transitions": total_transitions,
        "collection_time_sec": elapsed,
        "avg_money": float(np.mean(episode_moneys)),
        "min_money": float(np.min(episode_moneys)),
        "max_money": float(np.max(episode_moneys)),
        "action_distribution": dist,
        "raw_unmapped_actions": raw_unmapped_actions,
        "dataset_file": str(save_path),
        "obs_shape": list(obs_arr.shape),
    }

    with open(out_dir / "expert_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print(f"THỐNG KÊ EXPERT DATASET ({total_eps} episodes, {total_transitions} transitions)")
    print("=" * 70)
    print(f"Dataset đã lưu: {save_path} ({obs_arr.nbytes / 1024 / 1024:.1f} MB)")
    print(f"Thời gian thu thập: {elapsed:.1f}s")
    print(f"Tiền trung bình của Expert: ${stats['avg_money']:.0f} (min=${stats['min_money']:.0f}, max=${stats['max_money']:.0f})")
    print("\nPhân bố hành động của Expert:")
    for i in sorted(range(N_FARMER_ACTIONS), key=lambda x: -action_counts[x]):
        act_list = decode_farmer_action(i)
        act_str = str(act_list)
        pct = dist[act_str]
        count = action_counts[i]
        if count > 0:
            print(f"  Action {i:2d} {act_str:<30} {pct*100:5.2f}% ({count:>5} lần)")

    if raw_unmapped_actions:
        print("\nCác action không nằm trong discrete list (được map về PASS):")
        for k, v in sorted(raw_unmapped_actions.items(), key=lambda x: -x[1]):
            print(f"  {k}: {v} lần")

    return stats


if __name__ == "__main__":
    collect_expert_dataset(n_episodes_per_opponent=30, bootstrap_mode="goose_only")
