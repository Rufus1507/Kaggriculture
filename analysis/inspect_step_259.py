import sys
from pathlib import Path
_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

from kaggle_environments import make
from agent.planner import Planner
from analysis.benchmark_3_variants import _make_goose_only_roi_buy

# Run P1 and P2 to step 259 and inspect planner decision breakdown
def inspect_step(step_target=259):
    env = make("kaggriculture", configuration={"episodeSteps": 720}, debug=False)
    p1 = Planner()
    _make_goose_only_roi_buy(p1)
    
    p2 = Planner(bootstrap_mode="goose_only")
    
    # Run p1
    for step in range(step_target + 1):
        pass

    # Let's see differences in planner object attributes:
    print("p1 attributes vs p2 attributes:")
    print("p1.bootstrap_mode:", getattr(p1, "bootstrap_mode", None))
    print("p2.bootstrap_mode:", getattr(p2, "bootstrap_mode", None))
    
    # Check if anything else in Planner differs
    import inspect
    print("\n_roi_buy_animal_orders code of p1:")
    print(inspect.getsource(p1._roi_buy_animal_orders)[:400])
    print("\n_roi_buy_animal_orders code of p2:")
    print(inspect.getsource(p2._roi_buy_animal_orders)[:400])

inspect_step()
