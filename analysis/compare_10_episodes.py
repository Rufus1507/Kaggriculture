"""
analysis/compare_10_episodes.py — So sánh 10 episodes TRƯỚC (GOOSE-only bootstrap) vs SAU (COW/SHEEP bootstrap).
"""

import sys
from pathlib import Path
_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

from kaggle_environments import make
from agent.planner import Planner
from agent.state import GameState

def run_10_eps(use_cow: bool):
    env = make("kaggriculture", configuration={"episodeSteps": 720}, debug=False)
    
    # Monkey patch or override planner
    results = []
    
    for ep in range(10):
        seed = 1000 + ep * 37
        planner = Planner()
        
        # If testing before (GOOSE only in branch 3):
        if not use_cow:
            # Revert branch 3 in planner instance
            orig_roi_buy = planner._roi_buy_animal_orders
            def goose_only_roi_buy(state, strategy):
                if state.days_left < 10:
                    return []
                empty_coops = sum(1 for _, t in state.my_farm.animal_positions() if not t.animal and t.kind == "COOP")
                empty_pastures = sum(1 for _, t in state.my_farm.animal_positions() if not t.animal and t.kind == "PASTURE")
                goose_in_shed = state.private.shed.get("GOOSE", 0)
                cow_in_shed = state.private.shed.get("COW", 0)
                sheep_in_shed = state.private.shed.get("SHEEP", 0)
                if empty_coops > goose_in_shed:
                    if state.money - 300 > 300:
                        return [["BUY_ANIMAL", "GOOSE", 1]]
                if empty_pastures > (cow_in_shed + sheep_in_shed):
                    if state.money - 400 > 300:
                        return [["BUY_ANIMAL", "COW", 1]]
                total_animals = sum(1 for _, t in state.my_farm.animal_positions() if t.animal)
                if total_animals < 2 and (goose_in_shed + cow_in_shed + sheep_in_shed) == 0:
                    empty_land = len(state.my_farm.empty_unlocked_positions())
                    if empty_land >= 10 and state.money > 1200 and state.days_left >= 15:
                        return [["BUY_ANIMAL", "GOOSE", 1]]
                return []
            planner._roi_buy_animal_orders = goose_only_roi_buy

        def agent_fn(obs, config=None):
            return planner.decide(obs)

        res = env.run([agent_fn, "starter"])
        final_money = res[-1][0].observation.farms[0].money
        opp_money = res[-1][1].observation.farms[1].money
        won = final_money > opp_money
        results.append({
            "ep": ep + 1,
            "agent_money": final_money,
            "opp_money": opp_money,
            "won": won
        })
    return results

if __name__ == "__main__":
    print("=" * 70)
    print("CHẠY 10 EPISODES: TRƯỚC PATCH (GOOSE-ONLY BOOTSTRAP)")
    print("=" * 70)
    before = run_10_eps(use_cow=False)
    for r in before:
        print(f"  Ep {r['ep']:>2}: {'WIN' if r['won'] else 'LOSE'} | Agent = ${r['agent_money']:.1f} vs Starter = ${r['opp_money']:.1f}")
    avg_before = sum(r['agent_money'] for r in before) / len(before)
    wr_before = sum(1 for r in before if r['won']) / len(before) * 100
    print(f"=> TRUNG BÌNH TRƯỚC PATCH: Money = ${avg_before:.2f} | Win Rate = {wr_before:.1f}%")

    print("\n" + "=" * 70)
    print("CHẠY 10 EPISODES: SAU PATCH (COW/SHEEP RANKED BOOTSTRAP)")
    print("=" * 70)
    after = run_10_eps(use_cow=True)
    for r in after:
        print(f"  Ep {r['ep']:>2}: {'WIN' if r['won'] else 'LOSE'} | Agent = ${r['agent_money']:.1f} vs Starter = ${r['opp_money']:.1f}")
    avg_after = sum(r['agent_money'] for r in after) / len(after)
    wr_after = sum(1 for r in after if r['won']) / len(after) * 100
    print(f"=> TRUNG BÌNH SAU PATCH : Money = ${avg_after:.2f} | Win Rate = {wr_after:.1f}%")
