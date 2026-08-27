"""
analysis/benchmark_4_variants.py — So sánh toàn diện 4 phương án ranking livestock bootstrap.

- Variant A     : Goose-only heuristic (Production Default)
- Variant B     : Ranked theo PPD thuần (COW bootstrap)
- Variant C-old : Composite Score v1 (Payback + Turn Cost)
- Variant C-new : Composite Score v2 (Đầy đủ 3 yếu tố: Structure Capital + Compounding + Water Risk)

Chạy 10 episodes mỗi variant × 2 opponents (starter + random) = 80 episodes.
In toàn bộ số liệu chi tiết.
"""
import sys
from pathlib import Path
_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

from kaggle_environments import make
from agent.planner import Planner

def run_variant(variant_mode: str, opponent: str, n_eps: int):
    print(f"\n{'─'*65}")
    print(f"  {variant_mode.upper():<25} vs {opponent.upper():<10} ({n_eps} episodes)")
    print(f"{'─'*65}")
    env = make("kaggriculture", configuration={"episodeSteps": 720}, debug=False)
    results = []

    for ep in range(n_eps):
        planner = Planner(bootstrap_mode=variant_mode)

        def agent_fn(obs, config=None, _p=planner):
            return _p.decide(obs)

        res = env.run([agent_fn, opponent])
        final_money = res[-1][0].observation.farms[0].money
        opp_money = res[-1][1].observation.farms[1].money
        won = final_money > opp_money
        print(f"  Ep {ep+1:>2}: {'WIN ' if won else 'LOSE'} | Agent=${final_money:>7.0f} vs {opponent}=${opp_money:>5.0f}")
        results.append({
            "ep": ep + 1,
            "agent_money": final_money,
            "opp_money": opp_money,
            "won": won,
        })

    avg = sum(r["agent_money"] for r in results) / len(results)
    wr = sum(1 for r in results if r["won"]) / len(results) * 100
    print(f"  => AVG Money = ${avg:.2f} | Win Rate = {wr:.1f}%")
    return results, avg, wr


if __name__ == "__main__":
    N_EPS = 10
    print("=" * 70)
    print("BENCHMARK TOÀN DIỆN 4 PHƯƠNG ÁN (80 EPISODES)")
    print("=" * 70)
    print("1. Variant A     : Goose-only heuristic (Production Default)")
    print("2. Variant B     : PPD thuần (COW bootstrap)")
    print("3. Variant C-old : Composite Score v1")
    print("4. Variant C-new : Composite Score v2 (Đầy đủ 3 yếu tố)")
    print(f"Số lượng: {N_EPS} episodes mỗi variant × 2 opponents (starter + random)")

    variants = [
        ("Variant A (Goose-only)", "goose_only"),
        ("Variant B (PPD thuần)", "ppd"),
        ("Variant C-old (Composite v1)", "composite_v1"),
        ("Variant C-new (Composite v2)", "composite_v2"),
    ]

    summary = {}

    for label, mode in variants:
        for opponent in ["starter", "random"]:
            results, avg, wr = run_variant(mode, opponent, N_EPS)
            summary[(label, opponent)] = (avg, wr)

    print("\n" + "=" * 70)
    print("BẢNG TỔNG HỢP SO SÁNH 4 PHƯƠNG ÁN")
    print("=" * 70)
    print(f"{'Phương Án':<30} | {'vs starter (10 eps)':>20} | {'vs random (10 eps)':>20}")
    print(f"{'-'*30}-+-{'-'*20}-+-{'-'*20}")
    for label, mode in variants:
        s_avg, s_wr = summary.get((label, "starter"), (0, 0))
        r_avg, r_wr = summary.get((label, "random"), (0, 0))
        print(f"  {label:<28} | ${s_avg:>8.0f} ({s_wr:>5.1f}%)   | ${r_avg:>8.0f} ({r_wr:>5.1f}%)")
    print("=" * 70)
