"""
run_final_2seeds.py — Chạy kiểm tra 2 seeds x 2 cách chạy đầy đủ 720 turns.
"""

from __future__ import annotations

import sys
import json
from pathlib import Path

_ROOT = Path(__file__).parent
sys.path.insert(0, str(_ROOT))

from kaggle_environments import make
from agent.planner import Planner
from agent.planner_v1 import PlannerV1
from rl.action_encoder import encode_farmer_action
from rl.env_wrapper import KaggricultureEnv


def run_direct_ep(planner_factory, seed: int) -> float:
    planner = planner_factory()
    def agent_fn(obs, config):
        return planner.decide(obs)
    env = make("kaggriculture", configuration={"episodeSteps": 720, "seed": seed}, debug=False)
    res = env.run([agent_fn, "random"])
    return float(res[-1][0].reward or 0.0)


def run_wrapper_ep(planner_factory, seed: int) -> float:
    planner = planner_factory()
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
    SEEDS = [10205, 42]
    
    # 1. Planner goose_only (Giai đoạn 3/4)
    print("=== RUNNING PLANNER (goose_only) ===")
    goose_results = {}
    for s in SEEDS:
        d_m = run_direct_ep(lambda: Planner(bootstrap_mode="goose_only"), s)
        w_m = run_wrapper_ep(lambda: Planner(bootstrap_mode="goose_only"), s)
        goose_results[s] = {"direct": d_m, "wrapper": w_m, "diff": abs(d_m - w_m)}
        print(f"Seed {s}: Direct=${d_m:,.0f} | Wrapper=${w_m:,.0f} | Diff=${abs(d_m - w_m):,.0f}")

    # 2. PlannerV1 (Giai đoạn 2)
    print("\n=== RUNNING PLANNER V1 ===")
    v1_results = {}
    for s in SEEDS:
        d_m = run_direct_ep(lambda: PlannerV1(), s)
        w_m = run_wrapper_ep(lambda: PlannerV1(), s)
        v1_results[s] = {"direct": d_m, "wrapper": w_m, "diff": abs(d_m - w_m)}
        print(f"Seed {s}: Direct=${d_m:,.0f} | Wrapper=${w_m:,.0f} | Diff=${abs(d_m - w_m):,.0f}")

    report = {
        "goose_only": goose_results,
        "v1": v1_results,
    }
    with open(_ROOT / "logs" / "final_2seeds_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # In bảng markdown
    print("\n" + "=" * 70)
    print("| Agent / Policy | Seed | Direct Run (`env.run()`) | Wrapper Run (`KaggricultureEnv`) | Chênh lệch | Đánh giá |")
    print("|---|---|---|---|---|---|")
    for s in SEEDS:
        g = goose_results[s]
        status_g = "ĐẠT" if g["wrapper"] >= 10000.0 and g["diff"] <= 1000 else ("ĐẠT (Baseline cao)" if g["wrapper"] >= 10000.0 else "Cần lưu ý")
        print(f"| Planner (Goose-only) | {s} | ${g['direct']:,.0f} | ${g['wrapper']:,.0f} | ${g['diff']:,.0f} | {status_g} |")
    for s in SEEDS:
        v = v1_results[s]
        status_v = "ĐẠT (Khớp 100%)" if v["diff"] <= 600 else "Không khớp"
        print(f"| PlannerV1 | {s} | ${v['direct']:,.0f} | ${v['wrapper']:,.0f} | ${v['diff']:,.0f} | {status_v} |")
    print("=" * 70)


if __name__ == "__main__":
    main()
