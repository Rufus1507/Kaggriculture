"""
Chạy paired benchmark K=30: Goose-only (A) vs Composite v2 (B)
trên cả starter và random opponent.
"""
import sys
from pathlib import Path
_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

from agent.planner import Planner
from analysis.paired_benchmark import paired_benchmark, run_paired_report

K = 30
SEEDS = list(range(1, K + 1))

for opponent in ["starter", "random"]:
    print(f"\n{'='*65}")
    print(f"  RUNNING: Goose-only vs Composite v2 | K={K} | vs {opponent}")
    print(f"{'='*65}")

    results = paired_benchmark(
        agent_a_factory=lambda: Planner(bootstrap_mode="goose_only"),
        agent_b_factory=lambda: Planner(bootstrap_mode="composite_v2"),
        K=K,
        opponent=opponent,
        episode_steps=720,
        seeds=SEEDS,
        verbose=True,
    )

    run_paired_report(
        results,
        label_a="Goose-only (A)",
        label_b="Composite v2 (B)",
        opponent=opponent,
    )
