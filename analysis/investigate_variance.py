import sys
from pathlib import Path
_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

from kaggle_environments import make
import kaggle_environments.envs.kaggriculture.kaggriculture as k_env
from agent.planner import Planner

print("Kaggriculture file:", k_env.__file__)

# Let's run 5 episodes without explicit seed vs starter:
print("\n--- Running 5 episodes with make('kaggriculture') without seed ---")
for i in range(5):
    env = make("kaggriculture", configuration={"episodeSteps": 720}, debug=False)
    p = Planner(bootstrap_mode="goose_only")
    res = env.run([lambda obs, cfg, _p=p: _p.decide(obs), "starter"])
    print(f"Run {i+1}: Agent=${res[-1][0].observation.farms[0].money:.0f} vs Starter=${res[-1][1].observation.farms[1].money:.0f}")

# Let's run 5 episodes WITH seed=1000:
print("\n--- Running 5 episodes with seed=1000 ---")
for i in range(5):
    env = make("kaggriculture", configuration={"episodeSteps": 720, "seed": 1000}, debug=False)
    p = Planner(bootstrap_mode="goose_only")
    res = env.run([lambda obs, cfg, _p=p: _p.decide(obs), "starter"])
    print(f"Run {i+1} (seed 1000): Agent=${res[-1][0].observation.farms[0].money:.0f} vs Starter=${res[-1][1].observation.farms[1].money:.0f}")

# Let's run 5 episodes with DIFFERENT seeds (seed=1000, 1001, 1002, 1003, 1004):
print("\n--- Running 5 episodes with different seeds (1000..1004) ---")
for i in range(5):
    env = make("kaggriculture", configuration={"episodeSteps": 720, "seed": 1000 + i}, debug=False)
    p = Planner(bootstrap_mode="goose_only")
    res = env.run([lambda obs, cfg, _p=p: _p.decide(obs), "starter"])
    print(f"Seed {1000+i}: Agent=${res[-1][0].observation.farms[0].money:.0f} vs Starter=${res[-1][1].observation.farms[1].money:.0f}")
