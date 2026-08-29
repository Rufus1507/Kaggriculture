import sys
from pathlib import Path
_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

from kaggle_environments import make
from agent.planner import Planner
from analysis.benchmark_3_variants import _make_goose_only_roi_buy

# Run side-by-side with identical obs
env1 = make("kaggriculture", configuration={"episodeSteps": 720}, debug=False)
env2 = make("kaggriculture", configuration={"episodeSteps": 720}, debug=False)

p1 = Planner()
_make_goose_only_roi_buy(p1)
p2 = Planner(bootstrap_mode="goose_only")

obs1 = env1.reset()[0].observation
obs2 = env2.reset()[0].observation

for step in range(262):
    act1 = p1.decide(obs1)
    act2 = p2.decide(obs2)
    
    if act1 != act2:
        print(f"Step {step}:")
        print(f"  p1.farmer_act={act1['farmer']} p1.market={act1['market']}")
        print(f"  p2.farmer_act={act2['farmer']} p2.market={act2['market']}")
        print(f"  p1 last_pos={p1._last_pos}, p2 last_pos={p2._last_pos}")
        print(f"  p1 stuck={p1._stuck_count}, p2 stuck={p2._stuck_count}")
        break
    
    # Step both environments with identical actions
    step_res1 = env1.step([act1, "starter"])
    step_res2 = env2.step([act2, "starter"])
    obs1 = step_res1[0].observation
    obs2 = step_res2[0].observation
