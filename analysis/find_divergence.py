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
p1_acts = []
def fn1(obs, cfg, _p=p1):
    act = _p.decide(obs)
    p1_acts.append((obs.step, act, obs.farms[0].money))
    return act
env.run([fn1, "starter"])

# Run 1 episode with planner.py
env = make("kaggriculture", configuration={"episodeSteps": 720}, debug=False)
p2 = Planner(bootstrap_mode="goose_only")
p2_acts = []
def fn2(obs, cfg, _p=p2):
    act = _p.decide(obs)
    p2_acts.append((obs.step, act, obs.farms[0].money))
    return act
env.run([fn2, "starter"])

for step in range(len(p1_acts)):
    s1, a1, m1 = p1_acts[step]
    s2, a2, m2 = p2_acts[step]
    if a1 != a2 or m1 != m2:
        print(f"DIVERGENCE at Step {s1}:")
        print(f"  P1 (b3): money=${m1:.2f} action={a1}")
        print(f"  P2 (pl): money=${m2:.2f} action={a2}")
        for next_s in range(step+1, min(step+10, len(p1_acts))):
            ns1, na1, nm1 = p1_acts[next_s]
            ns2, na2, nm2 = p2_acts[next_s]
            print(f"  Step {ns1}: P1=${nm1:.0f} {na1} vs P2=${nm2:.0f} {na2}")
        break
