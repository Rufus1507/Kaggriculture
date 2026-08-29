"""
Trace step 96 để xác định nguyên nhân divergence giữa:
- P1: benchmark_3 (patch _make_goose_only_roi_buy lên planner_v1 logic)
- P2: planner.py với bootstrap_mode="goose_only"

Kết quả đã biết:
- P1 (benchmark_3): Ep avg = $11,013 (deterministic, 10 eps đều y hệt)
- P2 (planner.py): Ep avg = $7,169 (deterministic, 10 eps đều y hệt)
- Divergence ở Step 96: P1 = NORTH, P2 = DIG

Tìm nguyên nhân: _try_build_and_place ở step 96 trả về gì?
"""
import sys
from pathlib import Path
_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

from kaggle_environments import make
from agent.planner import Planner
from agent.state import GameState, WeedTile
from analysis.benchmark_3_variants import _make_goose_only_roi_buy

env1 = make("kaggriculture", configuration={"episodeSteps": 720}, debug=False)
env2 = make("kaggriculture", configuration={"episodeSteps": 720}, debug=False)

p1 = Planner()
_make_goose_only_roi_buy(p1)
p2 = Planner(bootstrap_mode="goose_only")

obs1 = env1.reset()[0].observation
obs2 = env2.reset()[0].observation

for step in range(96):
    act1 = p1.decide(obs1)
    act2 = p2.decide(obs2)
    env1.step([act1, "starter"])
    env2.step([act2, "starter"])
    obs1 = env1.state[0].observation
    obs2 = env2.state[0].observation

# Now at step 96
state1 = GameState.from_obs(obs1)
state2 = GameState.from_obs(obs2)
strategy1 = p1.crop_manager.season_strategy(state1)
strategy2 = p2.crop_manager.season_strategy(state2)

pos1 = state1.farmer_pos
pos2 = state2.farmer_pos
tile1 = state1.my_farm.get_tile(pos1[0], pos1[1])
tile2 = state2.my_farm.get_tile(pos2[0], pos2[1])
farmer_inv1 = state1.private.farmer_inventory()
farmer_inv2 = state2.private.farmer_inventory()

print(f"Step 96 state comparison:")
print(f"P1 pos={pos1}, tile={type(tile1).__name__}, inv={farmer_inv1}")
print(f"P2 pos={pos2}, tile={type(tile2).__name__}, inv={farmer_inv2}")
print(f"P1 shed animals: GOOSE={state1.private.shed.get('GOOSE',0)}, COW={state1.private.shed.get('COW',0)}")
print(f"P2 shed animals: GOOSE={state2.private.shed.get('GOOSE',0)}, COW={state2.private.shed.get('COW',0)}")

# Simulate p2 _choose_farmer_action step by step
print(f"\n--- P2 farmer action internal trace ---")
print(f"Is WeedTile: {isinstance(tile2, WeedTile)}")

# I1: _try_build_and_place
result_i1 = p2._try_build_and_place(state2, pos2, tile2)
print(f"I1 _try_build_and_place: {result_i1}")

# I: _try_place_animal
result_i = p2._try_place_animal(state2, pos2, tile2)
print(f"I  _try_place_animal: {result_i}")

# Check _is_holding_placeable_animal
holding_placeable = p2._is_holding_placeable_animal(state2, farmer_inv2)
print(f"E  _is_holding_placeable_animal: {holding_placeable}")
print(f"   sum(farmer_inv2.values())={sum(farmer_inv2.values())}")
print(f"   Drop condition: sum>0 AND NOT holding_placeable = {sum(farmer_inv2.values()) > 0 and not holding_placeable}")

# F: DIG
print(f"F  isinstance(tile2, WeedTile) = {isinstance(tile2, WeedTile)}")

# What does p2 return?
full_act_p2 = p2._choose_farmer_action(state2, strategy2)
print(f"\nFull P2 action: {full_act_p2}")

# What does p1 return?
full_act_p1 = p1._choose_farmer_action(state1, strategy1)
print(f"Full P1 action: {full_act_p1}")
