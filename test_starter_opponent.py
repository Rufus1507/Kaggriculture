"""
test_starter_opponent.py — Test Direct vs Wrapper against 'starter' opponent across 10 seeds.
"""

from __future__ import annotations

import sys
import json
from pathlib import Path
_ROOT = Path(__file__).parent
sys.path.insert(0, str(_ROOT))

from kaggle_environments import make
from agent.planner import Planner
from rl.action_encoder import encode_farmer_action
from rl.env_wrapper import KaggricultureEnv


def run_direct_ep(seed: int, opponent="starter") -> float:
    planner = Planner(bootstrap_mode="goose_only")
    def agent_fn(obs, config):
        return planner.decide(obs)
    env = make("kaggriculture", configuration={"episodeSteps": 720, "seed": seed}, debug=False)
    res = env.run([agent_fn, opponent])
    return float(res[-1][0].reward or 0.0)


def run_wrapper_ep(seed: int, opponent="starter") -> float:
    planner = Planner(bootstrap_mode="goose_only")
    cur_plan = [None]
    def market_policy(obs):
        return cur_plan[0].get("market", []) if cur_plan[0] else []

    env = KaggricultureEnv(player_idx=0, opponent=opponent, episode_steps=720, market_policy=market_policy)
    obs_vec, info = env.reset(seed=seed)
    term = False
    final_m = 0.0
    while not term:
        cur_plan[0] = planner.decide(info["raw_obs"])
        farmer = cur_plan[0].get("farmer", ["PASS"])
        act_id = encode_farmer_action(farmer)
        obs_vec, r, term, trunc, info = env.step(act_id)
        if term:
            final_m = info["money"]
        if term or trunc:
            break
    env.close()
    return final_m


def main():
    SEEDS = [10205, 42, 100, 200, 300, 400, 500, 777, 1234, 2024]
    
    print("=" * 80)
    print("TEST ĐỐI THỦ 'STARTER' (DETERMINISTIC) — DIRECT VS WRAPPER")
    print("=" * 80)
    
    results = []
    for s in SEEDS:
        d_money = run_direct_ep(s, "starter")
        w_money = run_wrapper_ep(s, "starter")
        diff = abs(d_money - w_money)
        status = "KHỚP 100%" if diff == 0 else f"Lệch ${diff:,.0f}"
        results.append({
            "seed": s, "direct": d_money, "wrapper": w_money, "diff": diff, "status": status
        })
        print(f"Seed {s:<5}: Direct=${d_money:>7,.0f} | Wrapper=${w_money:>7,.0f} | Diff=${diff:>6,.0f} | {status}")

    out_file = _ROOT / "logs" / "test_starter_report.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
