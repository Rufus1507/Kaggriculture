import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

from kaggle_environments import make
from agent.planner import Planner

def test_determinism():
    print("=== 1. TEST DETERMINISM WITH FIXED SEED ===")
    for run_idx in range(3):
        env = make("kaggriculture", configuration={"episodeSteps": 720, "seed": 42}, debug=False)
        p = Planner(bootstrap_mode="goose_only")
        res = env.run([lambda obs, cfg, _p=p: _p.decide(obs), "starter"])
        m_agent = res[-1][0].observation.farms[0].money
        m_opp = res[-1][1].observation.farms[1].money
        print(f"Run {run_idx+1} (seed=42): Agent=${m_agent:.2f}, Starter=${m_opp:.2f}")

def test_without_seed_loop():
    print("\n=== 2. TEST WITHOUT SPECIFYING SEED (KAGGLE DEFAULT) ===")
    env = make("kaggriculture", configuration={"episodeSteps": 720}, debug=False)
    for ep in range(5):
        p = Planner(bootstrap_mode="goose_only")
        res = env.run([lambda obs, cfg, _p=p: _p.decide(obs), "starter"])
        m_agent = res[-1][0].observation.farms[0].money
        m_opp = res[-1][1].observation.farms[1].money
        print(f"Ep {ep+1} (default env.run): Agent=${m_agent:.2f}, Starter=${m_opp:.2f}")

if __name__ == "__main__":
    test_determinism()
    test_without_seed_loop()
