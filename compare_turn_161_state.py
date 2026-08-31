"""
compare_turn_161_state.py — Compare state at Turn 155..163 in debug_full_720.py.
"""

from __future__ import annotations
import sys
import json
from pathlib import Path
_ROOT = Path(__file__).parent
sys.path.insert(0, str(_ROOT))

from kaggle_environments import make
from agent.planner import Planner
from rl.action_encoder import encode_farmer_action, decode_farmer_action
from rl.env_wrapper import KaggricultureEnv

def trace_diff(seed=10205):
    # 1. Direct run
    planner_d = Planner(bootstrap_mode="goose_only")
    d_obs_list = []
    d_act_list = []
    def agent_fn(obs, config):
        action = planner_d.decide(obs)
        farmer = action.get("farmer", ["PASS"])
        turn = getattr(obs, "step", None) or (obs.get("step") if isinstance(obs, dict) else 0)
        import copy
        # Serialize raw obs dict
        d_obs_list.append(dict(obs))
        d_act_list.append((turn, list(farmer), list(action.get("market", []))))
        return action

    env_d = make("kaggriculture", configuration={"episodeSteps": 720, "seed": seed}, debug=False)
    res_d = env_d.run([agent_fn, "random"])

    # 2. Wrapper run
    planner_w = Planner(bootstrap_mode="goose_only")
    cur_plan = [None]
    def market_policy(obs):
        return cur_plan[0].get("market", []) if cur_plan[0] else []

    env_w = KaggricultureEnv(player_idx=0, opponent="random", episode_steps=720, market_policy=market_policy)
    obs_w, info_w = env_w.reset(seed=seed)
    w_obs_list = []
    w_act_list = []
    term = False
    turn = 0

    while not term:
        raw_w = info_w["raw_obs"]
        w_obs_list.append(dict(raw_w))
        cur_plan[0] = planner_w.decide(raw_w)
        farmer = cur_plan[0].get("farmer", ["PASS"])
        market = cur_plan[0].get("market", [])
        w_act_list.append((turn, list(farmer), list(market)))
        act_id = encode_farmer_action(farmer)
        obs_w, r, term, trunc, info_w = env_w.step(act_id)
        turn += 1
        if term or trunc:
            break

    env_w.close()

    for t in range(155, 165):
        d_obs = d_obs_list[t]
        w_obs = w_obs_list[t]
        d_act = d_act_list[t]
        w_act = w_act_list[t]
        print(f"=== TURN {t} ===")
        print(f"  Direct Act : Farmer={d_act[1]} Market={d_act[2]}")
        print(f"  Wrapper Act: Farmer={w_act[1]} Market={w_act[2]}")
        print(f"  Direct Pos : {d_obs['farms'][0]['farmer']} | Money={d_obs['farms'][0]['money']} | Shed={d_obs['private']['shed']} | Inv={d_obs['private']['inventories']}")
        print(f"  Wrapper Pos: {w_obs['farms'][0]['farmer']} | Money={w_obs['farms'][0]['money']} | Shed={w_obs['private']['shed']} | Inv={w_obs['private']['inventories']}")
        
        # Check if tiles differ
        diff_tiles = []
        for y in range(10):
            for x in range(10):
                td = d_obs['farms'][0]['tiles'][y][x]
                tw = w_obs['farms'][0]['tiles'][y][x]
                if td != tw:
                    diff_tiles.append((x, y, td, tw))
        if diff_tiles:
            print(f"  Tile diffs ({len(diff_tiles)} tiles):")
            for diff in diff_tiles[:3]:
                print(f"    at ({diff[0]},{diff[1]}): Direct={diff[2]} vs Wrapper={diff[3]}")
        
        # Check market prices
        if d_obs.get("market") != w_obs.get("market"):
            print(f"  Market diff: Direct={d_obs.get('market')} vs Wrapper={d_obs.get('market')}")

trace_diff(10205)
