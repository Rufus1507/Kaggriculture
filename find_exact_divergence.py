"""
find_exact_divergence.py — Find the FIRST turn that diverges on Seed 10205.
"""

from __future__ import annotations
import sys
from pathlib import Path
_ROOT = Path(__file__).parent
sys.path.insert(0, str(_ROOT))

from kaggle_environments import make
from agent.planner import Planner
from rl.action_encoder import encode_farmer_action
from rl.env_wrapper import KaggricultureEnv

def find_divergence(seed=10205):
    # 1. Direct run
    planner_d = Planner(bootstrap_mode="goose_only")
    d_turns = []
    def agent_fn(obs, config):
        action = planner_d.decide(obs)
        turn = getattr(obs, "step", None) or (obs.get("step") if isinstance(obs, dict) else 0)
        d_turns.append({
            "turn": turn,
            "farmer": list(action.get("farmer", ["PASS"])),
            "market": list(action.get("market", [])),
            "money": float(obs.get("farms")[0].get("money")),
            "prices": dict(obs.get("market", {}).get("prices", {})),
            "shed": dict(obs.get("private", {}).get("shed", {})),
            "inv": list(obs.get("private", {}).get("inventories", [{}])),
        })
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
    w_turns = []
    term = False
    turn = 0
    w_money = 0.0

    while not term:
        raw_w = info_w["raw_obs"]
        cur_plan[0] = planner_w.decide(raw_w)
        farmer = cur_plan[0].get("farmer", ["PASS"])
        market = cur_plan[0].get("market", [])
        w_turns.append({
            "turn": turn,
            "farmer": list(farmer),
            "market": list(market),
            "money": float(raw_w.get("farms")[0].get("money")),
            "prices": dict(raw_w.get("market", {}).get("prices", {})),
            "shed": dict(raw_w.get("private", {}).get("shed", {})),
            "inv": list(raw_w.get("private", {}).get("inventories", [{}])),
        })
        act_id = encode_farmer_action(farmer)
        obs_w, r, term, trunc, info_w = env_w.step(act_id)
        if term:
            w_money = info_w["money"]
        turn += 1
        if term or trunc:
            break

    env_w.close()

    out_file = _ROOT / "logs" / "exact_divergence.txt"
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(f"Direct Money: ${d_money:,.0f} | Wrapper Money: ${w_money:,.0f}\n\n")
        first_diff = None
        for i in range(min(len(d_turns), len(w_turns))):
            dt = d_turns[i]
            wt = w_turns[i]
            diffs = []
            if dt["farmer"] != wt["farmer"]:
                diffs.append(f"farmer: D={dt['farmer']} vs W={wt['farmer']}")
            if dt["market"] != wt["market"]:
                diffs.append(f"market: D={dt['market']} vs W={wt['market']}")
            if dt["money"] != wt["money"]:
                diffs.append(f"money: D={dt['money']} vs W={wt['money']}")
            if dt["prices"] != wt["prices"]:
                diffs.append(f"prices diff")
            if dt["shed"] != wt["shed"]:
                diffs.append(f"shed: D={dt['shed']} vs W={wt['shed']}")
            if dt["inv"] != wt["inv"]:
                diffs.append(f"inv: D={dt['inv']} vs W={wt['inv']}")
            
            if diffs and first_diff is None:
                first_diff = (i, diffs)
                f.write(f"*** FIRST DIVERGENCE AT TURN {i} ***\n")
                for d in diffs:
                    f.write(f"  {d}\n")
                f.write(f"Direct Turn {i}: {dt}\n")
                f.write(f"Wrapper Turn {i}: {wt}\n\n")
                print(f"First divergence at Turn {i}: {diffs}")
            elif first_diff is not None and i < first_diff[0] + 10:
                f.write(f"Turn {i}:\n")
                for d in diffs:
                    f.write(f"  {d}\n")

find_divergence(10205)
