"""
Tìm STEP DIVERGENCE CHÍNH XÁC giữa P1 và P2 bằng cách dùng env.step() trực tiếp.
"""
import sys
from pathlib import Path
_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

from kaggle_environments import make
from agent.planner import Planner
from analysis.benchmark_3_variants import _make_goose_only_roi_buy

env1 = make("kaggriculture", configuration={"episodeSteps": 720}, debug=False)
env2 = make("kaggriculture", configuration={"episodeSteps": 720}, debug=False)

p1 = Planner()
_make_goose_only_roi_buy(p1)
p2 = Planner(bootstrap_mode="goose_only")

obs1 = env1.reset()[0].observation
obs2 = env2.reset()[0].observation

for step in range(720):
    act1 = p1.decide(obs1)
    act2 = p2.decide(obs2)
    
    if act1["farmer"] != act2["farmer"] or act1["market"] != act2["market"]:
        m1 = obs1.farms[0].money
        m2 = obs2.farms[0].money
        print(f"DIVERGE step={step} m1=${m1:.0f} m2=${m2:.0f}")
        print(f"  P1 farmer={act1['farmer']} market={act1['market'][:2]}")
        print(f"  P2 farmer={act2['farmer']} market={act2['market'][:2]}")
        # Show farm tile at pos
        break
    
    res1 = env1.step([act1, "starter"])
    res2 = env2.step([act2, "starter"])
    if res1[0].status == "DONE" or res2[0].status == "DONE":
        break
    obs1 = res1[0].observation
    obs2 = res2[0].observation

print("Final money P1:", env1.state[0].observation.farms[0].money)
print("Final money P2:", env2.state[0].observation.farms[0].money)
