import time
import numpy as np
from kaggle_environments import make
import submission

env = make("kaggriculture", configuration={"episodeSteps": 720, "seed": 42})
env.reset()

latencies = []
submission._planner = None

for step in range(720):
    obs = env.state[0].observation
    t0 = time.perf_counter()
    act = submission.agent(obs)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    latencies.append(dt_ms)
    
    opp_act = env.agents["starter"](env.state[1].observation)
    env.step([act, opp_act])
    if env.done:
        break

avg_lat = np.mean(latencies)
median_lat = np.median(latencies)
p95_lat = np.percentile(latencies, 95)
p99_lat = np.percentile(latencies, 99)
max_lat = np.max(latencies)

print("=" * 60)
print("KẾT QUẢ ĐO ĐỘ TRỄ (PER-STEP LATENCY) TRÊN 720 TURNS:")
print("=" * 60)
print(f"  • Trung bình (Mean):       {avg_lat:.3f} ms")
print(f"  • Trung vị (Median):       {median_lat:.3f} ms")
print(f"  • Phân vị 95 (P95):        {p95_lat:.3f} ms")
print(f"  • Phân vị 99 (P99):        {p99_lat:.3f} ms")
print(f"  • Lớn nhất (Max):          {max_lat:.3f} ms")
print(f"  • Giới hạn quy định:       1,000.0 ms (actTimeout: 1s)")
print(f"  • Tỷ lệ an toàn:           Agent chỉ dùng {(max_lat/1000.0)*100:.2f}% giới hạn thời gian tối đa")
print("=" * 60)
