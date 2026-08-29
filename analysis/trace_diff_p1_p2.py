import sys
from pathlib import Path
_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

from kaggle_environments import make
from agent.planner import Planner
from analysis.benchmark_3_variants import _make_goose_only_roi_buy

# Run 1 episode with benchmark_3
env = make("kaggriculture", configuration={"episodeSteps": 720}, debug=False)
p1 = Planner()
_make_goose_only_roi_buy(p1)
actions_p1 = []
def fn1(obs, cfg, _p=p1):
    act = _p.decide(obs)
    if act and any(k in str(act) for k in ["BUY", "BUILD", "PLACE"]):
        actions_p1.append((obs.step, act, obs.farms[0].money))
    return act
env.run([fn1, "starter"])

# Run 1 episode with planner.py
env = make("kaggriculture", configuration={"episodeSteps": 720}, debug=False)
p2 = Planner(bootstrap_mode="goose_only")
actions_p2 = []
def fn2(obs, cfg, _p=p2):
    act = _p.decide(obs)
    if act and any(k in str(act) for k in ["BUY", "BUILD", "PLACE"]):
        actions_p2.append((obs.step, act, obs.farms[0].money))
    return act
env.run([fn2, "starter"])

print(f"P1 (benchmark_3) key actions count: {len(actions_p1)}")
print(f"P2 (planner.py) key actions count: {len(actions_p2)}")

print("\n--- P1 Actions (First 15) ---")
for s, a, m in actions_p1[:15]:
    print(f"Step {s:>3} | Money ${m:>5.0f} | {a}")

print("\n--- P2 Actions (First 15) ---")
for s, a, m in actions_p2[:15]:
    print(f"Step {s:>3} | Money ${m:>5.0f} | {a}")
