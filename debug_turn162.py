"""
debug_turn162.py — Compare state at Turn 160..164 in detail.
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

def run_both_and_debug(seed=10205):
    # Direct run
    p_direct = Planner(bootstrap_mode="goose_only")
    env_d = make("kaggriculture", configuration={"episodeSteps": 720, "seed": seed}, debug=False)
    
    # Wrapper run
    p_wrap = Planner(bootstrap_mode="goose_only")
    cur_plan = [None]
    def market_policy(obs):
        return cur_plan[0].get("market", []) if cur_plan[0] else []
    
    env_w = KaggricultureEnv(player_idx=0, opponent="random", episode_steps=720, market_policy=market_policy)
    obs_w, info_w = env_w.reset(seed=seed)
    
    # We will step env_d manually step by step with same seed
    env_d.reset()
    
    with open(_ROOT / "logs" / "debug_turn162.txt", "w", encoding="utf-8") as f:
        for turn in range(166):
            # Direct step
            raw_d = env_d.state[0].observation
            act_d = p_direct.decide(raw_d)
            farmer_d = act_d.get("farmer", ["PASS"])
            market_d = act_d.get("market", [])
            
            # Wrapper step
            raw_w = info_w["raw_obs"]
            cur_plan[0] = p_wrap.decide(raw_w)
            farmer_w = cur_plan[0].get("farmer", ["PASS"])
            market_w = cur_plan[0].get("market", [])
            act_id_w = encode_farmer_action(farmer_w)
            
            if turn >= 158:
                f.write(f"=== TURN {turn} ===\n")
                f.write(f"Direct  : Farmer={farmer_d} Market={market_d}\n")
                f.write(f"          Money={raw_d.get('farms')[0].get('money')} Shed={raw_d.get('private',{}).get('shed')}\n")
                f.write(f"          FarmerPos={raw_d.get('farms')[0].get('farmer')} Inv={raw_d.get('private',{}).get('inventories')}\n")
                f.write(f"Wrapper : Farmer={farmer_w} Market={market_w} ActID={act_id_w}\n")
                f.write(f"          Money={raw_w.get('farms')[0].get('money')} Shed={raw_w.get('private',{}).get('shed')}\n")
                f.write(f"          FarmerPos={raw_w.get('farms')[0].get('farmer')} Inv={raw_w.get('private',{}).get('inventories')}\n\n")
            
            # Step direct
            env_d.step([act_d, None])
            
            # Step wrapper
            obs_w, r_w, term_w, trunc_w, info_w = env_w.step(act_id_w)

run_both_and_debug(10205)
