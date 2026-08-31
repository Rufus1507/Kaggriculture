import sys
import time
from pathlib import Path
from kaggle_environments import make

submission_path = str(Path(__file__).parent / "submission.py")
print("1. Running single episode vs random...", flush=True)
env = make("kaggriculture", configuration={"episodeSteps": 720, "seed": 42})
t0 = time.time()
res = env.run([submission_path, "random"])
print(f"Done vs random in {time.time()-t0:.2f}s, Reward={res[-1][0].reward}, Status={res[-1][0].status}", flush=True)

print("2. Running single episode vs starter...", flush=True)
t0 = time.time()
res = env.run([submission_path, "starter"])
print(f"Done vs starter in {time.time()-t0:.2f}s, Reward={res[-1][0].reward}, Status={res[-1][0].status}", flush=True)
