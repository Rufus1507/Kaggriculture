"""
Benchmark chính thức: So sánh benchmark_3 Variant A vs planner.py goose_only
với N=20 episodes, mỗi episode tạo env mới (random seed từ môi trường).

Mục tiêu: xác nhận con số baseline ổn định qua nhiều lần chạy.
"""
import sys
from pathlib import Path
_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

from kaggle_environments import make
from agent.planner import Planner
from analysis.benchmark_3_variants import _make_goose_only_roi_buy
import statistics

N = 20

print("=" * 65)
print("BENCHMARK VARIANT A — FINAL VERIFICATION (N=20 episodes each)")
print("=" * 65)

# P1: benchmark_3 goose_only patch (baseline được dùng lần trước)
print(f"\n--- P1: benchmark_3 Variant A patch ({N} eps) ---")
results_p1 = []
for i in range(N):
    env = make("kaggriculture", configuration={"episodeSteps": 720}, debug=False)
    p = Planner()
    _make_goose_only_roi_buy(p)
    res = env.run([lambda obs, cfg, _p=p: _p.decide(obs), "starter"])
    m = res[-1][0].observation.farms[0].money
    results_p1.append(m)
    print(f"  Ep {i+1:>2}: ${m:.0f}")

avg_p1 = statistics.mean(results_p1)
stdev_p1 = statistics.stdev(results_p1)
wr_p1 = sum(1 for r in results_p1 if r > 3000) / len(results_p1) * 100
print(f"  => Avg=${avg_p1:.0f} | StDev=${stdev_p1:.0f} | High(>3k)={wr_p1:.0f}%")

# P2: planner.py goose_only (phiên bản production hiện tại)
print(f"\n--- P2: planner.py bootstrap_mode=goose_only ({N} eps) ---")
results_p2 = []
for i in range(N):
    env = make("kaggriculture", configuration={"episodeSteps": 720}, debug=False)
    p = Planner(bootstrap_mode="goose_only")
    res = env.run([lambda obs, cfg, _p=p: _p.decide(obs), "starter"])
    m = res[-1][0].observation.farms[0].money
    results_p2.append(m)
    print(f"  Ep {i+1:>2}: ${m:.0f}")

avg_p2 = statistics.mean(results_p2)
stdev_p2 = statistics.stdev(results_p2)
wr_p2 = sum(1 for r in results_p2 if r > 3000) / len(results_p2) * 100
print(f"  => Avg=${avg_p2:.0f} | StDev=${stdev_p2:.0f} | High(>3k)={wr_p2:.0f}%")

print("\n" + "=" * 65)
print("SUMMARY")
print("=" * 65)
print(f"  P1 (benchmark_3 patch): avg=${avg_p1:.0f} ± ${stdev_p1:.0f}")
print(f"  P2 (planner.py prod):   avg=${avg_p2:.0f} ± ${stdev_p2:.0f}")
print(f"  Difference: ${avg_p2 - avg_p1:+.0f} ({(avg_p2/avg_p1-1)*100:+.1f}%)")
