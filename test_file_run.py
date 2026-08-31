import time
from pathlib import Path
from kaggle_environments import make

submission_path = str(Path(__file__).parent / "submission.py")
print(f"Testing env.run with file path: {submission_path}...", flush=True)
env = make("kaggriculture", configuration={"episodeSteps": 720, "seed": 42}, debug=True)
t0 = time.time()
res = env.run([submission_path, "starter"])
t1 = time.time()
m = res[-1][0].reward
opp_m = res[-1][1].reward
print(f"✓ Hoàn tất 720 turns trong {t1-t0:.2f}s: My Money = ${m:,.0f} | Starter Opp = ${opp_m:,.0f}", flush=True)
assert m == 10966.0, f"Expected 10966.0, got {m}"
print("🎉 env.run([submission_path, 'starter']) khớp chính xác tuyệt đối $10,966!", flush=True)
