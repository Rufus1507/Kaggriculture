"""
debug_full_720.py — Compare Direct vs Wrapper on Seed 10205 and Seed 42 for all 720 turns.
"""

from __future__ import annotations
import sys
from pathlib import Path
_ROOT = Path(__file__).parent
sys.path.insert(0, str(_ROOT))

from kaggle_environments import make
from agent.planner import Planner
from rl.action_encoder import encode_farmer_action, decode_farmer_action
from rl.env_wrapper import KaggricultureEnv

def run_full(seed: int):
    # 1. Direct run
    planner_d = Planner(bootstrap_mode="goose_only")
    d_logs = []
    def agent_fn(obs, config):
        action = planner_d.decide(obs)
        farmer = action.get("farmer", ["PASS"])
        turn = getattr(obs, "step", None) or (obs.get("step") if isinstance(obs, dict) else 0)
        d_logs.append((turn, list(farmer), list(action.get("market", []))))
        return action

    env_d = make("kaggriculture", configuration={"episodeSteps": 720, "seed": seed}, debug=False)
    res_d = env_d.run([agent_fn, "random"])
    d_money = float(res_d[-1][0].reward or 0.0)

    # 2. Wrapper run
    planner_w = Planner(bootstrap_mode="goose_only")
    cur_plan = [None]
    def market_policy(obs):
        return cur_plan[0].get("market", []) if cur_plan[0] else []

    env_w = KaggricultureEnv(player_idx=0, opponent="random", episode_steps=720, market_policy=market_policy)
    obs_w, info_w = env_w.reset(seed=seed)
    w_logs = []
    term = False
    turn = 0
    w_money = 0.0

    while not term:
        raw_w = info_w["raw_obs"]
        cur_plan[0] = planner_w.decide(raw_w)
        farmer = cur_plan[0].get("farmer", ["PASS"])
        market = cur_plan[0].get("market", [])
        w_logs.append((turn, list(farmer), list(market)))
        act_id = encode_farmer_action(farmer)
        obs_w, r, term, trunc, info_w = env_w.step(act_id)
        if term:
            w_money = info_w["money"]
        turn += 1
        if term or trunc:
            break

    env_w.close()

    # Compare
    n_comp = min(len(d_logs), len(w_logs))
    mismatches = []
    for i in range(n_comp):
        if d_logs[i][1] != w_logs[i][1]:
            mismatches.append((i, d_logs[i][1], w_logs[i][1]))

    print(f"Seed {seed}: Direct=${d_money:,.0f} | Wrapper=${w_money:,.0f} | Matches={n_comp - len(mismatches)}/{n_comp} ({(n_comp - len(mismatches))/n_comp*100:.1f}%) | Mismatches={len(mismatches)}")
    if mismatches:
        print("  First 5 mismatches:")
        for m in mismatches[:5]:
            print(f"    Turn {m[0]}: Direct={m[1]} vs Wrapper={m[2]}")
    return d_money, w_money, len(mismatches)

if __name__ == "__main__":
    for s in [10205, 42]:
        run_full(s)
