import sys
from pathlib import Path
_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

from kaggle_environments import make
from agent.planner import Planner
from agent.state import GameState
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
    step_res1 = env1.step([act1, "starter"])
    step_res2 = env2.step([act2, "starter"])
    obs1 = step_res1[0].observation
    obs2 = step_res2[0].observation

state1 = GameState.from_obs(obs1)
state2 = GameState.from_obs(obs2)

print(f"Step 96:")
print(f"State1 farmer pos: {state1.my_farm.farmer_pos}")
print(f"State2 farmer pos: {state2.my_farm.farmer_pos}")
print(f"State1 shed: {state1.private.shed}")
print(f"State2 shed: {state2.private.shed}")
print(f"State1 farmer inv: {state1.private.farmer_inventory()}")
print(f"State2 farmer inv: {state2.private.farmer_inventory()}")

# Let's see what each sub-step in _choose_farmer_action returns for p1 vs p2
pos1 = state1.my_farm.farmer_pos
tile1 = state1.my_farm.tiles.get(pos1)
pos2 = state2.my_farm.farmer_pos
tile2 = state2.my_farm.tiles.get(pos2)

print("\n--- Testing p1 internal steps ---")
print("p1 _choose_farmer_action:", p1._choose_farmer_action(state1))

print("\n--- Testing p2 internal steps ---")
print("p2 _choose_farmer_action:", p2._choose_farmer_action(state2))
