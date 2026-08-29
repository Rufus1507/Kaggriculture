"""
analysis/paired_benchmark.py — Paired-Seed Benchmark Module

Mục đích: So sánh 2 agent variant đúng cách bằng phương pháp paired comparison,
loại bỏ hoàn toàn nhiễu môi trường (giá thị trường/weed ngẫu nhiên).

Nguyên tắc:
- Với mỗi seed, cả 2 variant gặp đúng cùng điều kiện thị trường ban đầu.
- diff_i = score_A(seed_i) - score_B(seed_i) → trung bình diff để kết luận.
- Nếu |mean_diff| > 2 * std_diff / sqrt(K) → khác biệt có ý nghĩa thống kê.

Sử dụng:
    from analysis.paired_benchmark import paired_benchmark, run_paired_report

    results = paired_benchmark(
        agent_a_factory=lambda: Planner(bootstrap_mode="goose_only"),
        agent_b_factory=lambda: Planner(bootstrap_mode="composite_v2"),
        K=30,
        opponent="starter",
        episode_steps=720,
        verbose=True,
    )
    run_paired_report(results, label_a="Goose-only", label_b="Composite v2")
"""
from __future__ import annotations

import math
import statistics
import sys
from pathlib import Path
from typing import Callable, List, Optional

_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from kaggle_environments import make


def _run_agent(env_factory: Callable, agent_factory: Callable, opponent: str, seed: int) -> float:
    """
    Chạy 1 episode với seed cố định, trả về số tiền cuối game của agent.
    """
    env = env_factory(seed)
    agent = agent_factory()

    def agent_fn(obs, config=None, _a=agent):
        return _a.decide(obs)

    res = env.run([agent_fn, opponent])
    return float(res[-1][0].observation.farms[0].money)


def paired_benchmark(
    agent_a_factory: Callable,
    agent_b_factory: Callable,
    K: int = 30,
    opponent: str = "starter",
    episode_steps: int = 720,
    seeds: Optional[List[int]] = None,
    verbose: bool = True,
) -> dict:
    """
    Chạy paired benchmark: K cặp episode cùng seed, mỗi cặp chạy cả variant A và B.

    Args:
        agent_a_factory: Callable trả về instance agent A mới (không nhận tham số).
        agent_b_factory: Callable trả về instance agent B mới.
        K: Số seed (cặp episode). Mặc định 30.
        opponent: "starter" hoặc "random".
        episode_steps: Số bước mỗi episode (mặc định 720).
        seeds: Danh sách seed tùy chọn. Nếu None, dùng range(1, K+1).
        verbose: In progress từng cặp.

    Returns:
        dict với keys:
            seeds, scores_a, scores_b, diffs,
            mean_a, mean_b, mean_diff, std_diff, se_diff,
            t_stat, significant (bool), K
    """
    if seeds is None:
        seeds = list(range(1, K + 1))
    else:
        K = len(seeds)

    def env_factory(seed: int):
        return make(
            "kaggriculture",
            configuration={"episodeSteps": episode_steps, "seed": seed},
            debug=False,
        )

    scores_a: List[float] = []
    scores_b: List[float] = []
    diffs: List[float] = []

    if verbose:
        print(f"  {'Seed':>5} | {'A ($)':>8} | {'B ($)':>8} | {'Diff':>8}")
        print(f"  {'-'*5}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}")

    for i, seed in enumerate(seeds):
        score_a = _run_agent(env_factory, agent_a_factory, opponent, seed)
        score_b = _run_agent(env_factory, agent_b_factory, opponent, seed)
        diff = score_a - score_b
        scores_a.append(score_a)
        scores_b.append(score_b)
        diffs.append(diff)
        if verbose:
            sign = "+" if diff >= 0 else ""
            print(f"  {seed:>5} | {score_a:>8.0f} | {score_b:>8.0f} | {sign}{diff:>7.0f}")

    mean_a = statistics.mean(scores_a)
    mean_b = statistics.mean(scores_b)
    mean_diff = statistics.mean(diffs)
    std_diff = statistics.stdev(diffs) if K > 1 else 0.0
    se_diff = std_diff / math.sqrt(K) if K > 1 else float("inf")
    t_stat = mean_diff / se_diff if se_diff > 0 else float("inf")
    # Ngưỡng ý nghĩa thống kê: |t| > 2.0 (xấp xỉ p < 0.05 cho K >= 20)
    significant = abs(t_stat) > 2.0

    return dict(
        seeds=seeds,
        scores_a=scores_a,
        scores_b=scores_b,
        diffs=diffs,
        mean_a=mean_a,
        mean_b=mean_b,
        mean_diff=mean_diff,
        std_diff=std_diff,
        se_diff=se_diff,
        t_stat=t_stat,
        significant=significant,
        K=K,
    )


def run_paired_report(
    results: dict,
    label_a: str = "Variant A",
    label_b: str = "Variant B",
    opponent: str = "?",
) -> None:
    """In báo cáo tổng hợp đẹp từ kết quả paired_benchmark."""
    K = results["K"]
    mean_diff = results["mean_diff"]
    std_diff = results["std_diff"]
    se_diff = results["se_diff"]
    t_stat = results["t_stat"]
    significant = results["significant"]

    wins_a = sum(1 for d in results["diffs"] if d > 0)
    wins_b = sum(1 for d in results["diffs"] if d < 0)
    ties = K - wins_a - wins_b

    print(f"\n{'='*65}")
    print(f"  PAIRED BENCHMARK REPORT (K={K}, vs {opponent})")
    print(f"{'='*65}")
    print(f"  {'Metric':<25} | {label_a:>12} | {label_b:>12}")
    print(f"  {'-'*25}-+-{'-'*12}-+-{'-'*12}")
    print(f"  {'Mean score':<25} | ${results['mean_a']:>10.0f} | ${results['mean_b']:>10.0f}")
    print(f"  {'Std score':<25} | ${statistics.stdev(results['scores_a']):>10.0f} | ${statistics.stdev(results['scores_b']):>10.0f}")
    print(f"  {'Win count':<25} | {wins_a:>12} | {wins_b:>12}  (ties={ties})")
    print(f"{'─'*65}")
    direction = label_a if mean_diff > 0 else label_b
    print(f"  mean_diff (A - B) = {mean_diff:+.0f}")
    print(f"  std_diff          = {std_diff:.0f}")
    print(f"  SE_diff           = {se_diff:.0f}")
    print(f"  t-stat            = {t_stat:.2f}")
    print(f"  Significant?      = {'YES' if significant else 'NO'} (|t| {'>' if significant else '<='} 2.0 threshold)")
    print(f"{'='*65}")
    if significant:
        print(f"  VERDICT: {direction} is SIGNIFICANTLY BETTER (p ≈ 0.05 level).")
        pct = abs(mean_diff) / max(results['mean_a'], results['mean_b']) * 100
        print(f"  Effect size: {abs(mean_diff):.0f} ({pct:.1f}% advantage).")
    else:
        print(f"  VERDICT: NO significant difference detected.")
        print(f"  The two variants perform equivalently under paired testing.")
        print(f"  (mean_diff={mean_diff:+.0f} is within statistical noise)")
    print(f"{'='*65}\n")


# ── CLI entrypoint ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    """
    Chạy paired benchmark mặc định: Goose-only vs Composite v2, K=30.
    """
    import argparse
    from agent.planner import Planner

    parser = argparse.ArgumentParser(description="Paired-Seed Benchmark")
    parser.add_argument("--K", type=int, default=30, help="Number of seed pairs")
    parser.add_argument("--opponent", default="starter", choices=["starter", "random"])
    parser.add_argument("--mode_a", default="goose_only", help="bootstrap_mode for agent A")
    parser.add_argument("--mode_b", default="composite_v2", help="bootstrap_mode for agent B")
    parser.add_argument("--steps", type=int, default=720)
    args = parser.parse_args()

    label_a = f"Variant A ({args.mode_a})"
    label_b = f"Variant B ({args.mode_b})"

    print(f"\n{'='*65}")
    print(f"  PAIRED BENCHMARK  K={args.K}  vs {args.opponent}")
    print(f"  A = {label_a}")
    print(f"  B = {label_b}")
    print(f"{'='*65}")

    results = paired_benchmark(
        agent_a_factory=lambda: Planner(bootstrap_mode=args.mode_a),
        agent_b_factory=lambda: Planner(bootstrap_mode=args.mode_b),
        K=args.K,
        opponent=args.opponent,
        episode_steps=args.steps,
        verbose=True,
    )

    run_paired_report(results, label_a=label_a, label_b=label_b, opponent=args.opponent)
