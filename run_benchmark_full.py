"""
run_benchmark_full.py — Benchmark đầy đủ 100 episodes (Giai đoạn 3 — Task 6).

Chạy Agent v2 vs random và starter, 100 episodes mỗi cặp.
Ghi ra CSV với đầy đủ cột: win, money_agent, money_opp,
crops_harvested, wasted_actions, crashed, min_money.
"""

import csv
import datetime
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from analysis.benchmark import run_benchmark, save_to_csv

N = 100   # Đủ 100 episodes theo yêu cầu task.md

LOGS = Path("logs")
LOGS.mkdir(exist_ok=True)


def make_v2_agent():
    """Agent v2: economic optimization với ROI + price tracking."""
    from agent.planner import Planner
    import main as m
    m._planner = Planner()
    return m.agent


if __name__ == "__main__":
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    print("=" * 65)
    print(f"FULL BENCHMARK: Agent v2 — {N} episodes/opponent")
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

    # Lưu CSV
    out_csv = LOGS / f"benchmark_v2_full_{timestamp}.csv"
    save_to_csv(all_results, out_csv)

    # Summary table
    print("\n" + "=" * 65)
    print("FINAL SUMMARY (100 episodes each)")
    print("=" * 65)
    for opp in ["random", "starter"]:
        subset = [r for r in all_results if r["opponent"] == opp]
        n = len(subset)
        wins = sum(1 for r in subset if r["win"])
        ties = sum(1 for r in subset if r["tie"])
        avg_a = sum(r["money_agent"] for r in subset) / max(1, n)
        avg_o = sum(r["money_opp"] for r in subset) / max(1, n)
        avg_h = sum(r.get("crops_harvested", 0) for r in subset) / max(1, n)
        crashes = sum(1 for r in subset if r["crashed"])
        print(f"\n  vs {opp}:")
        print(f"    WR         = {wins/n*100:.1f}%  ({wins}W/{ties}T/{n-wins-ties}L)")
        print(f"    avg_agent  = ${avg_a:.0f}")
        print(f"    avg_opp    = ${avg_o:.0f}")
        print(f"    avg_crops  = {avg_h:.1f} harvested/episode")
        print(f"    crashes    = {crashes}")

    print(f"\n✓ Saved: {out_csv}")
