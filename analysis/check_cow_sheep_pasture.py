"""
analysis/check_cow_sheep_pasture.py
"""

import sys
from pathlib import Path
_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

from kaggle_environments import make
from agent.planner import Planner
from agent.state import GameState
from agent.livestock_manager import ANIMAL_ROI_TABLE, ANIMALS

def run_check():
    planner = Planner()
    env = make("kaggriculture", configuration={"episodeSteps": 720}, debug=False)

    cow_sheep_pasture_events = []

    def v2_agent(obs, config=None):
        nonlocal cow_sheep_pasture_events
        action = planner.decide(obs)
        state = GameState.from_obs(obs)
        farmer_act = action.get("farmer", ["PASS"])
        market_act = action.get("market", [])

        # Check for COW, SHEEP, PASTURE in acts
        str_farmer = str(farmer_act)
        str_market = str(market_act)

        has_cow_sheep_pasture = False
        for kw in ["COW", "SHEEP", "PASTURE"]:
            if kw in str_farmer or kw in str_market:
                has_cow_sheep_pasture = True
                break

        if has_cow_sheep_pasture:
            cow_sheep_pasture_events.append({
                "step": state.step,
                "day": state.day,
                "hour": state.hour,
                "farmer_act": farmer_act,
                "market_act": market_act,
                "money": state.money,
                "shed": dict(state.private.shed),
                "inv": dict(state.private.farmer_inventory()),
                "animal_tiles": [(p, t.kind, t.animal) for p, t in state.my_farm.animal_positions()]
            })
        return action

    result = env.run([v2_agent, "starter"])

    print("=" * 70)
    print("KẾT QUẢ KIỂM TRA COW / SHEEP / PASTURE TRONG EPISODE (720 STEPS)")
    print("=" * 70)
    print(f"Tổng số sự kiện COW/SHEEP/PASTURE trong farmer_act hoặc market_act: {len(cow_sheep_pasture_events)}")
    for ev in cow_sheep_pasture_events:
        print(f"Step {ev['step']:>3} (Day {ev['day']:>2}.{ev['hour']:<2}) | Farmer: {ev['farmer_act']} | Market: {ev['market_act']} | Money: ${ev['money']:.1f}")

    print("\n" + "=" * 70)
    print("THÔNG SỐ ANIMAL_ROI_TABLE CHO TẤT CẢ ĐỘNG VẬT")
    print("=" * 70)
    for name, roi in ANIMAL_ROI_TABLE.items():
        print(f"[{name}]")
        print(f"  - Cost                    : ${roi.cost}")
        print(f"  - Structure               : {roi.structure}")
        print(f"  - First Yield Day         : Day {roi.first_yield_day}")
        print(f"  - Interval                : Mỗi {roi.interval} ngày")
        print(f"  - Product                 : {roi.product}")
        print(f"  - Base Price              : ${roi.base_price}")
        print(f"  - Harvests in 30 days     : {roi.harvests_in_30_days} lần")
        print(f"  - Expected Revenue 30d    : ${roi.expected_revenue_30d:.2f}")
        print(f"  - Wheat Total Cost 30d    : ${roi.wheat_total_cost_30d:.2f} ($25/ngày x 30)")
        print(f"  - Expected Profit 30d     : ${roi.expected_profit_30d:.2f} (Rev - Cost - Wheat)")
        print(f"  - Profit Per Day (PPD)    : ${roi.profit_per_day_30d:.2f}/ngày")
        print()

if __name__ == "__main__":
    run_check()
