"""
run_benchmark_v1_vs_v2.py — So sánh thật Agent v1 vs Agent v2.

- Agent v1: PlannerV1 (rule-based thuần, Giai đoạn 2)
  - Bất kỳ seed nào → trồng (không tính ROI)
  - Bán tất cả ngay (không tính price trend)
  - Không mua đất, không có season phase
- Agent v2: Planner (economic optimization, Giai đoạn 3)
  - Chọn cây theo profit_per_day
  - Smart sell (theo price trend)
  - Opportunity cost, season phase (early/mid/late)

Mỗi cặp: 100 episodes.
Ghi ra CSV có đầy đủ wasted_actions (đo thực từ WastedActionCountingAgent).
"""

import datetime
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from analysis.benchmark import run_benchmark, save_to_csv, print_comparison_table

N = 100
LOGS = Path("logs")
LOGS.mkdir(exist_ok=True)


# ─── Agent v1 factory ──────────────────────────────────────────────────────────

def make_v1_agent():
    """Tạo mới PlannerV1 instance (stateless giữa episodes)."""
    from agent.planner_v1 import PlannerV1
    planner = PlannerV1()

    def agent_v1(obs, config=None):
        return planner.decide(obs)

    # Đính kèm planner để reset_fn có thể truy cập
    agent_v1._planner_v1 = planner
    return agent_v1


def make_reset_v1(agent_fn):
    """Reset PlannerV1 giữa episodes."""
    def reset():
        from agent.planner_v1 import PlannerV1
        new_planner = PlannerV1()
        agent_fn._planner_v1 = new_planner
        # Monkey-patch: cập nhật planner mà agent_fn dùng
        # PlannerV1 là stateful (stuck_count, last_pos) → phải tạo mới mỗi episode
        import types
        def new_decide(obs, config=None):
            return new_planner.decide(obs)
        agent_fn.__code__ = new_decide.__code__
        agent_fn.__closure__ = new_decide.__closure__
    return reset


# ─── Agent v2 factory ──────────────────────────────────────────────────────────

def make_v2_agent():
    """Tạo mới Planner v2 instance."""
    from agent.planner import Planner
    planner = Planner()

    def agent_v2(obs, config=None):
        return planner.decide(obs)

    agent_v2._planner_v2 = planner
    return agent_v2


# ─── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import time
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    print("=" * 70)
    print("BENCHMARK: Agent v1 (rule-based thuần) vs Agent v2 (economic optimization)")
    print(f"  {N} episodes mỗi cặp")
    print("=" * 70)

    all_results = []

    # ── Agent v1 benchmarks ────────────────────────────────────────────────────
    for opponent in ["random", "starter"]:
        # Tạo mới agent + planner v1 mỗi lần benchmark
        _v1_planner = None

        def reset_v1():
            global _v1_planner
            from agent.planner_v1 import PlannerV1
            _v1_planner = PlannerV1()

        reset_v1()  # Khởi tạo lần đầu

        def agent_v1(obs, config=None):
            return _v1_planner.decide(obs)

        results_v1 = run_benchmark(
            agent_fn=agent_v1,
            agent_version="v1",
            opponent=opponent,
            n=N,
            verbose=True,
            reset_fn=reset_v1,
        )
        all_results.extend(results_v1)

    # ── Agent v2 benchmarks ────────────────────────────────────────────────────
    for opponent in ["random", "starter"]:
        _v2_planner = None

        def reset_v2():
            global _v2_planner
            from agent.planner import Planner
            _v2_planner = Planner()

        reset_v2()

        def agent_v2(obs, config=None):
            return _v2_planner.decide(obs)

        results_v2 = run_benchmark(
            agent_fn=agent_v2,
            agent_version="v2",
            opponent=opponent,
            n=N,
            verbose=True,
            reset_fn=reset_v2,
        )
        all_results.extend(results_v2)

    # ── Lưu CSV ───────────────────────────────────────────────────────────────
    out_csv = LOGS / f"benchmark_v1_vs_v2_{timestamp}.csv"
    save_to_csv(all_results, out_csv)
    print(f"\n✓ Saved: {out_csv}")

    # ── Bảng so sánh v1 vs v2 ─────────────────────────────────────────────────
    def stats(results):
        n = len(results)
        if n == 0:
            return {}
        return {
            "n":             n,
            "win_rate":      sum(r["win"] for r in results) / n * 100,
            "avg_money":     sum(r["money_agent"] for r in results) / n,
            "avg_opp":       sum(r["money_opp"] for r in results) / n,
            "avg_crops":     sum(r.get("crops_harvested", 0) for r in results) / n,
            "avg_wasted":    sum(r.get("wasted_actions", 0) for r in results) / n,
            "crashes":       sum(r["crashed"] for r in results),
        }

    print("\n" + "=" * 70)
    print("BẢNG SO SÁNH: Agent v1 (rule-based) vs Agent v2 (economic)")
    print("=" * 70)

    for opp in ["random", "starter"]:
        r_v1 = [r for r in all_results if r["agent_version"] == "v1" and r["opponent"] == opp]
        r_v2 = [r for r in all_results if r["agent_version"] == "v2" and r["opponent"] == opp]
        s1 = stats(r_v1)
        s2 = stats(r_v2)

        print(f"\n  --- vs {opp.upper()} ---")
        print(f"  {'Metric':<24} {'v1 (rule-based)':>16} {'v2 (economic)':>16} {'delta':>8}")
        print(f"  {'-'*66}")
        wr_d  = s2['win_rate']  - s1['win_rate']
        mon_d = s2['avg_money'] - s1['avg_money']
        crp_d = s2['avg_crops'] - s1['avg_crops']
        was_d = s2['avg_wasted'] - s1['avg_wasted']
        print(f"  {'Win rate':<24} {s1['win_rate']:>15.1f}% {s2['win_rate']:>15.1f}% {wr_d:>+7.1f}%")
        print(f"  {'Avg agent money':<24} ${s1['avg_money']:>15.0f} ${s2['avg_money']:>15.0f} {mon_d:>+7.0f}")
        print(f"  {'Avg opp money':<24} ${s1['avg_opp']:>15.0f} ${s2['avg_opp']:>15.0f}")
        print(f"  {'Avg crops harvested':<24} {s1['avg_crops']:>16.1f} {s2['avg_crops']:>16.1f} {crp_d:>+7.1f}")
        print(f"  {'Avg wasted actions':<24} {s1['avg_wasted']:>16.1f} {s2['avg_wasted']:>16.1f} {was_d:>+7.1f}")
        print(f"  {'Crashes':<24} {s1['crashes']:>16} {s2['crashes']:>16}")

    # ── Kết luận ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("KẾT LUẬN")
    print("=" * 70)
    for opp in ["random", "starter"]:
        r_v1 = [r for r in all_results if r["agent_version"] == "v1" and r["opponent"] == opp]
        r_v2 = [r for r in all_results if r["agent_version"] == "v2" and r["opponent"] == opp]
        s1, s2 = stats(r_v1), stats(r_v2)
        wr_gain  = s2["win_rate"]  - s1["win_rate"]
        mon_gain = (s2["avg_money"] / max(1, s1["avg_money"]) - 1) * 100
        was_red  = s1["avg_wasted"] - s2["avg_wasted"]  # positive = v2 ít wasted hơn
        print(f"\n  vs {opp}:")
        print(f"    Win rate:  v1={s1['win_rate']:.1f}% → v2={s2['win_rate']:.1f}% ({wr_gain:+.1f}%)")
        print(f"    Avg money: v1=${s1['avg_money']:.0f} → v2=${s2['avg_money']:.0f} ({mon_gain:+.1f}%)")
        print(f"    Wasted:    v1={s1['avg_wasted']:.1f} → v2={s2['avg_wasted']:.1f} ({was_red:+.1f} reduction)")
        if wr_gain > 0:
            print(f"    ✓ v2 tốt hơn v1 về win rate ({wr_gain:+.1f}%)")
        elif wr_gain < 0:
            print(f"    ✗ v2 TỆ HƠN v1 về win rate ({wr_gain:.1f}%)")
        else:
            print(f"    = v2 ngang bằng v1 về win rate")
        if mon_gain > 0:
            print(f"    ✓ v2 kiếm được nhiều tiền hơn v1 ({mon_gain:+.1f}%)")
        else:
            print(f"    ✗ v2 kiếm ít hơn v1 ({mon_gain:.1f}%)")
