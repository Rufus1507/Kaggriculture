"""
analysis/extract_goose_raw_trace.py — Trích xuất raw log chính xác cho các action liên quan tới GOOSE/BUY_ANIMAL/BUILD_COOP/PLACE
"""

import json
import sys
from pathlib import Path
_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

from kaggle_environments import make
from agent.planner import Planner
from agent.state import GameState

def run_and_extract():
    planner = Planner()
    env = make("kaggriculture", configuration={"episodeSteps": 720}, debug=False)

    step_records = []

    def v2_agent(obs, config=None):
        nonlocal step_records
        state = GameState.from_obs(obs)
        action = planner.decide(obs)

        # Lưu lại thông tin step
        farmer_act = action.get("farmer", ["PASS"])
        market_act = action.get("market", [])
        
        # Check xem có liên quan tới GOOSE, BUY_ANIMAL, BUILD_COOP, BUILD_PASTURE, PLACE không
        is_relevant = False
        if any(kw in str(farmer_act) for kw in ["GOOSE", "COOP", "PASTURE", "PLACE", "BUILD"]):
            is_relevant = True
        if any(kw in str(market_act) for kw in ["GOOSE", "BUY_ANIMAL"]):
            is_relevant = True
        if "GOOSE" in state.private.shed or "GOOSE" in state.private.farmer_inventory():
            is_relevant = True
        for pos, tile in state.my_farm.animal_positions():
            if tile.animal == "GOOSE" or tile.kind == "COOP":
                is_relevant = True

        step_records.append({
            "step": state.step,
            "day": state.day,
            "hour": state.hour,
            "money": state.money,
            "farmer_pos": state.farmer_pos,
            "farmer_act": farmer_act,
            "market_act": market_act,
            "shed": dict(state.private.shed),
            "farmer_inv": dict(state.private.farmer_inventory()),
            "animal_tiles": [{"pos": list(p), "kind": t.kind, "animal": t.animal, "yield_units": t.yield_units} for p, t in state.my_farm.animal_positions()],
            "is_relevant": is_relevant
        })
        return action

    result = env.run([v2_agent, "starter"])
    
    print("=== TẤT CẢ CÁC STEP CÓ LIÊN QUAN ĐẾN GOOSE / LIVESTOCK TRONG EPISODE ===")
    relevant_steps = [r for r in step_records if r["is_relevant"]]
    for r in relevant_steps:
        print(json.dumps(r))

    print("\n=== STEP ĐẦU TIÊN CÓ GOOSE (FULL RAW STEP DICT) ===")
    first_goose_idx = next(i for i, r in enumerate(step_records) if "GOOSE" in str(r))
    print("Step", step_records[first_goose_idx]["step"], ":")
    print(json.dumps(step_records[first_goose_idx], indent=2))
    
    print("\n=== STEP TIẾP THEO SAU ĐÓ (FULL RAW STEP DICT) ===")
    print("Step", step_records[first_goose_idx+1]["step"], ":")
    print(json.dumps(step_records[first_goose_idx+1], indent=2))

if __name__ == "__main__":
    run_and_extract()
