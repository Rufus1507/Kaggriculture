"""
analysis/trace_v2_vs_starter.py — Trace chi tiết 1 episode v2 vs starter từng turn.
"""

import sys
from pathlib import Path
_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

from kaggle_environments import make
from agent.planner import Planner
from agent.state import GameState

def run_trace():
    planner = Planner()
    env = make("kaggriculture", configuration={"episodeSteps": 720}, debug=False)

    step_logs = []

    action_counts = {}
    market_counts = {}
    pass_reasons = []

    def v2_agent(obs, config=None):
        nonlocal step_logs
        state = GameState.from_obs(obs)
        action = planner.decide(obs)
        farmer_act = action.get("farmer", ["PASS"])
        market_act = action.get("market", [])

        fa_name = farmer_act[0] if farmer_act else "PASS"
        action_counts[fa_name] = action_counts.get(fa_name, 0) + 1

        for mo in market_act:
            mo_type = mo[0] if mo else ""
            market_counts[mo_type] = market_counts.get(mo_type, 0) + 1

        # Summary tile info
        n_plants = len(state.my_farm.all_plant_positions())
        n_animals = len(state.my_farm.animal_positions())
        n_weeds = len(state.my_farm.weed_positions())
        n_empty = len(state.my_farm.empty_unlocked_positions())

        log_entry = {
            "step": state.step,
            "day": state.day,
            "hour": state.hour,
            "money": state.money,
            "farmer_pos": state.farmer_pos,
            "farmer_act": farmer_act,
            "market_act": market_act,
            "seeds": dict(state.private.seeds),
            "shed": {k: v for k, v in state.private.shed.items() if v > 0},
            "inv": dict(state.private.farmer_inventory()),
            "n_plants": n_plants,
            "n_animals": n_animals,
            "n_weeds": n_weeds,
            "n_empty": n_empty,
        }
        step_logs.append(log_entry)
        return action

    result = env.run([v2_agent, "starter"])
    final = result[-1]
    reward_v2 = final[0].reward
    reward_starter = final[1].reward

    print(f"=== EPISODE FINISHED: v2=${reward_v2} vs starter=${reward_starter} ===")
    print("\nAction counts:")
    for k, v in sorted(action_counts.items(), key=lambda x: -x[1]):
        print(f"  {k:<20}: {v:>4} ({v/720*100:.1f}%)")

    print("\nMarket order counts:")
    for k, v in sorted(market_counts.items(), key=lambda x: -x[1]):
        print(f"  {k:<20}: {v:>4}")

    print("\nFirst 30 steps:")
    for l in step_logs[:30]:
        print(f"Step {l['step']:>3} Day {l['day']:>2}.{l['hour']:<2} | Pos={l['farmer_pos']} | Act={l['farmer_act']} | Mkt={l['market_act']} | Money=${l['money']:.0f} | Seeds={l['seeds']} | Shed={l['shed']} | Plants={l['n_plants']}")

    print("\nSteps 30-70:")
    for l in step_logs[30:70]:
        if l['farmer_act'] != ['PASS'] or l['market_act']:
            print(f"Step {l['step']:>3} Day {l['day']:>2}.{l['hour']:<2} | Pos={l['farmer_pos']} | Act={l['farmer_act']} | Mkt={l['market_act']} | Money=${l['money']:.0f} | Seeds={l['seeds']} | Shed={l['shed']} | Plants={l['n_plants']}")

    print("\nSample of middle/late steps (every 24th step = start of day):")
    for l in step_logs:
        if l['hour'] == 0 or l['farmer_act'][0] in ['PLANT', 'HARVEST', 'BUILD_COOP', 'BUILD_PASTURE', 'FEED', 'CARE', 'PLACE', 'COLLECT_FERTILIZER']:
            print(f"Step {l['step']:>3} Day {l['day']:>2}.{l['hour']:<2} | Pos={l['farmer_pos']} | Act={l['farmer_act']} | Mkt={l['market_act']} | Money=${l['money']:.0f} | Shed={l['shed']} | Plants={l['n_plants']} | Animals={l['n_animals']}")

if __name__ == "__main__":
    run_trace()
