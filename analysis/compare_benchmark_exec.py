import sys
from pathlib import Path
_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

from kaggle_environments import make
from agent.planner import Planner
import agent.planner as planner_mod

# Let's inspect the exact episode breakdown of benchmark_3_variants vs benchmark_4_variants
from analysis.benchmark_3_variants import _make_goose_only_roi_buy

print("=== Running benchmark_3_variants Variant A logic ===")
env = make("kaggriculture", configuration={"episodeSteps": 720}, debug=False)
res_3 = []
for ep in range(10):
    p = Planner()
    _make_goose_only_roi_buy(p)
    res = env.run([lambda obs, cfg, _p=p: _p.decide(obs), "starter"])
    m = res[-1][0].observation.farms[0].money
    res_3.append(m)
    print(f"Ep {ep+1}: ${m:.2f}")
print(f"Avg benchmark_3 Variant A = ${sum(res_3)/len(res_3):.2f}")

print("\n=== Running benchmark_4_variants Variant A logic ===")
env = make("kaggriculture", configuration={"episodeSteps": 720}, debug=False)
res_4 = []
for ep in range(10):
    p = Planner(bootstrap_mode="goose_only")
    res = env.run([lambda obs, cfg, _p=p: _p.decide(obs), "starter"])
    m = res[-1][0].observation.farms[0].money
    res_4.append(m)
    print(f"Ep {ep+1}: ${m:.2f}")
print(f"Avg benchmark_4 Variant A = ${sum(res_4)/len(res_4):.2f}")
