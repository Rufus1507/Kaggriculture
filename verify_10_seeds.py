"""
verify_10_seeds.py — Xác nhận trên 10 seeds khác nhau cho Planner (Goose-only).
"""

from __future__ import annotations

import sys
import json
import time
from pathlib import Path

_ROOT = Path(__file__).parent
sys.path.insert(0, str(_ROOT))

from kaggle_environments import make
from agent.planner import Planner
from rl.action_encoder import encode_farmer_action
from rl.env_wrapper import KaggricultureEnv


def run_direct_ep(seed: int) -> float:
    planner = Planner(bootstrap_mode="goose_only")
    def agent_fn(obs, config):
        return planner.decide(obs)
    env = make("kaggriculture", configuration={"episodeSteps": 720, "seed": seed}, debug=False)
    res = env.run([agent_fn, "random"])
    return float(res[-1][0].reward or 0.0)


def run_wrapper_ep(seed: int) -> Tuple[float, int, int]:
    planner = Planner(bootstrap_mode="goose_only")
    cur_plan = [None]
    def market_policy(obs):
        return cur_plan[0].get("market", []) if cur_plan[0] else []

    env = KaggricultureEnv(player_idx=0, opponent="random", episode_steps=720, market_policy=market_policy)
    obs_vec, info = env.reset(seed=seed)
    term = False
    turn = 0
    final_m = 0.0
    while not term:
        cur_plan[0] = planner.decide(info["raw_obs"])
        farmer = cur_plan[0].get("farmer", ["PASS"])
        act_id = encode_farmer_action(farmer)
        obs_vec, r, term, trunc, info = env.step(act_id)
        if term:
            final_m = info["money"]
        turn += 1
        if term or trunc:
            break
    env.close()
    return final_m


def main():
    SEEDS = [10205, 42, 100, 200, 300, 400, 500, 777, 1234, 2024]
    
    print("=" * 80)
    print("XÁC NHẬN PLANNER (GOOSE-ONLY) TRÊN 10 SEEDS — DIRECT VS WRAPPER")
    print("=" * 80)
    
    results = []
    for s in SEEDS:
        t0 = time.time()
        d_money = run_direct_ep(s)
        w_money = run_wrapper_ep(s)
        diff = abs(d_money - w_money)
        elapsed = time.time() - t0
        
        # Đánh giá: tiền của wrapper đạt chuẩn baseline >= $9,000+ và không bị sụp đổ
        status = "ĐẠT (Baseline cao)" if w_money >= 9000.0 else "Cần theo dõi"
        res_dict = {
            "seed": s,
            "direct": d_money,
            "wrapper": w_money,
            "diff": diff,
            "status": status,
        }
        results.append(res_dict)
        print(f"Seed {s:<5}: Direct=${d_money:>7,.0f} | Wrapper=${w_money:>7,.0f} | Diff=${diff:>6,.0f} | {status} ({elapsed:.1f}s)")

    out_file = _ROOT / "logs" / "verify_10_seeds_report.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    import numpy as np
    w_moneys = [r["wrapper"] for r in results]
    d_moneys = [r["direct"] for r in results]
    
    print("\n" + "=" * 80)
    print("TỔNG KẾT 10 SEEDS:")
    print("=" * 80)
    print(f"Direct  Avg: ${np.mean(d_moneys):,.0f} (Min=${np.min(d_moneys):,.0f}, Max=${np.max(d_moneys):,.0f})")
    print(f"Wrapper Avg: ${np.mean(w_moneys):,.0f} (Min=${np.min(w_moneys):,.0f}, Max=${np.max(w_moneys):,.0f})")
    print("=" * 80)


if __name__ == "__main__":
    main()
