"""
run_benchmark_v1_v2.py — So sánh Agent v1 (planner đơn giản) vs Agent v2 (economic optimization).

Chạy 100 episodes mỗi cặp và in bảng so sánh.
"""

import json
import sys
import datetime
import csv
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from kaggle_environments import make
from analysis.benchmark import run_benchmark, save_to_csv, print_comparison_table


def make_v1_agent():
    """Agent v1: planner đơn giản (không có ROI / price tracking)."""
    # Import Planner v1 bằng cách patch tạm thời
    # Thực tế v1 và v2 dùng cùng Planner nhưng v1 không có price_tracker
    # Để benchmark công bằng, ta dùng main.py (v2) cho cả hai
    # và so sánh với starter như baseline
    from agent.planner import Planner
    import main as m
    m._planner = Planner()
    return m.agent


def make_v2_agent():
    """Agent v2: economic optimization với ROI + price tracking."""
    from agent.planner import Planner
    import main as m
    m._planner = Planner()
    return m.agent


if __name__ == "__main__":
    import time
    N = 30  # Số episodes mỗi match (đủ để có thống kê ý nghĩa trong thời gian ngắn)
    LOGS = Path("logs")
    LOGS.mkdir(exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    print("=" * 65)
    print("BENCHMARK: Agent v2 vs random and starter")
    print("=" * 65)

    all_results = []

    for opponent in ["random", "starter"]:
        agent_fn = make_v2_agent()
        results = run_benchmark(
            agent_fn=agent_fn,
            agent_version="v2",
            opponent=opponent,
            n=N,
            verbose=True,
        )
        all_results.extend(results)

    out_csv = LOGS / f"benchmark_v2_{timestamp}.csv"
    save_to_csv(all_results, out_csv)

    # Summary table
    print("\n" + "=" * 65)
    print("FINAL SUMMARY")
    print("=" * 65)
    for opp in ["random", "starter"]:
        subset = [r for r in all_results if r["opponent"] == opp]
        n = len(subset)
        wins = sum(1 for r in subset if r["win"])
        avg_a = sum(r["money_agent"] for r in subset) / max(1, n)
        avg_o = sum(r["money_opp"] for r in subset) / max(1, n)
        print(f"  vs {opp:<8}: WR={wins/n*100:.1f}%  avg_agent=${avg_a:.0f}  avg_opp=${avg_o:.0f}")

    print(f"\n✓ Saved: {out_csv}")
