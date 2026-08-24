"""
run_selfplay_league.py — Chạy vòng tròn self-play (Nhiệm vụ 4, Giai đoạn 4).

Cho v1, v2, random, starter đấu vòng tròn với nhau (mỗi cặp 20 episodes).
Cập nhật ELO sau mỗi trận và in bảng xếp hạng cuối cùng.
Lưu checkpoints metadata cho từng agent.

Chạy:
    /home/student/miniconda3/envs/kaggriculture/bin/python run_selfplay_league.py
    /home/student/miniconda3/envs/kaggriculture/bin/python run_selfplay_league.py --n 5  # nhanh hơn
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

_ROOT = Path(__file__).parent
sys.path.insert(0, str(_ROOT))

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("selfplay_league")


# ─── Run single match ─────────────────────────────────────────────────────────

def run_match(
    agent_a: Any,  # callable hoặc string
    agent_b: Any,
    episode_steps: int = 720,
) -> Tuple[float, float]:
    """
    Chạy 1 episode giữa 2 agent.

    Returns:
        (money_a, money_b): tiền cuối episode.
    """
    from kaggle_environments import make

    env = make("kaggriculture", configuration={"episodeSteps": episode_steps}, debug=False)
    try:
        result = env.run([agent_a, agent_b])
        final = result[-1]
        money_a = float(final[0].reward or 0.0)
        money_b = float(final[1].reward or 0.0)
        return money_a, money_b
    except Exception as e:
        logger.warning("Match crashed: %s", e)
        return 0.0, 0.0


# ─── Run N matches between 2 named agents ─────────────────────────────────────

def run_head_to_head(
    name_a: str,
    name_b: str,
    league,  # League instance
    elo_tracker,  # EloTracker instance
    n: int = 20,
    episode_steps: int = 720,
    verbose: bool = True,
) -> Dict:
    """
    Chạy n episode giữa agent_a và agent_b, cập nhật ELO.

    Returns:
        dict: {"wins_a": int, "wins_b": int, "draws": int, "avg_money_a": float, "avg_money_b": float}
    """
    wins_a = wins_b = draws = 0
    total_money_a = total_money_b = 0.0
    crashes = 0

    if verbose:
        print(f"  {name_a:>10} vs {name_b:<10} ({n} eps):", end=" ", flush=True)

    for ep in range(n):
        # Fresh instances mỗi episode
        fn_a = league.get_agent(name_a)
        fn_b = league.get_agent(name_b)

        money_a, money_b = run_match(fn_a, fn_b, episode_steps)

        if money_a == 0.0 and money_b == 0.0:
            crashes += 1
            continue

        total_money_a += money_a
        total_money_b += money_b

        if money_a > money_b:
            wins_a += 1
            elo_tracker.update_from_money(name_a, name_b, money_a, money_b)
        elif money_b > money_a:
            wins_b += 1
            elo_tracker.update_from_money(name_a, name_b, money_a, money_b)
        else:
            draws += 1
            elo_tracker.update_from_money(name_a, name_b, money_a, money_b)

    played = n - crashes
    avg_a = total_money_a / max(1, played)
    avg_b = total_money_b / max(1, played)

    if verbose:
        wr_a = wins_a / max(1, played) * 100
        print(
            f"W={wins_a} D={draws} L={wins_b} WR_a={wr_a:.1f}% "
            f"| avg_a=${avg_a:.0f} avg_b=${avg_b:.0f} "
            f"| ELO_a={elo_tracker.get_elo(name_a):.1f} ELO_b={elo_tracker.get_elo(name_b):.1f}"
            f"{' [crashes='+str(crashes)+']' if crashes else ''}"
        )

    return {
        "wins_a": wins_a,
        "wins_b": wins_b,
        "draws": draws,
        "avg_money_a": avg_a,
        "avg_money_b": avg_b,
        "crashes": crashes,
        "played": played,
    }


# ─── Main ─────────────────────────────────────────────────────────────────────

def main(n_per_pair: int = 20, episode_steps: int = 720, save_dir: Optional[Path] = None) -> None:
    from rl.selfplay.league import make_default_league
    from rl.selfplay.elo_tracker import EloTracker
    from rl.selfplay.checkpoint import save_all_league_checkpoints, print_checkpoints

    save_dir = Path(save_dir or _ROOT / "checkpoints")
    logs_dir = _ROOT / "logs"
    logs_dir.mkdir(exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    print("=" * 70)
    print("SELF-PLAY LEAGUE — Giai đoạn 4")
    print(f"  {n_per_pair} episodes mỗi cặp | episodeSteps={episode_steps}")
    print("=" * 70)

    # Setup
    league = make_default_league()
    league.print_roster()

    elo_tracker = EloTracker()
    for name in league.agent_names:
        elo_tracker.add_agent(name, initial_elo=1000.0)

    # Lấy tất cả cặp đấu (có thứ tự: a vs b VÀ b vs a — để giảm bias position)
    unique_pairs = league.unique_pairs()
    all_pairs_both_sides = []
    for a, b in unique_pairs:
        all_pairs_both_sides.append((a, b))
        all_pairs_both_sides.append((b, a))  # đảo vị trí

    total_pairs = len(all_pairs_both_sides)
    total_episodes = total_pairs * n_per_pair

    print(f"  Cặp đấu: {len(unique_pairs)} unique ({total_pairs} matchups kể cả đảo vị trí)")
    print(f"  Tổng episodes: {total_episodes}")
    print()

    t0 = time.time()
    match_results = []

    for idx, (name_a, name_b) in enumerate(all_pairs_both_sides):
        print(f"  [{idx+1}/{total_pairs}]", end=" ")
        res = run_head_to_head(
            name_a, name_b,
            league, elo_tracker,
            n=n_per_pair,
            episode_steps=episode_steps,
            verbose=True,
        )
        res["agent_a"] = name_a
        res["agent_b"] = name_b
        res["elo_a"] = elo_tracker.get_elo(name_a)
        res["elo_b"] = elo_tracker.get_elo(name_b)
        match_results.append(res)

    elapsed = time.time() - t0

    # Lưu ELO tracker JSON
    elo_path = logs_dir / f"elo_tracker_{timestamp}.json"
    elo_tracker.save(elo_path)
    print(f"\n✓ ELO tracker saved: {elo_path}")

    # Save checkpoints
    save_all_league_checkpoints(elo_tracker, checkpoints_dir=save_dir)
    print(f"✓ Checkpoints saved: {save_dir}/")

    # In bảng xếp hạng cuối cùng
    elo_tracker.print_leaderboard()

    # In chi tiết match results
    print("\n" + "=" * 70)
    print("CHI TIẾT MATCHUP RESULTS")
    print("=" * 70)
    print(f"{'Pair':<22} {'W_a':>4} {'D':>4} {'L_a':>4} {'WR_a':>6} {'avg_a':>8} {'avg_b':>8} {'ELO_a':>7} {'ELO_b':>7}")
    print("─" * 72)
    for r in match_results:
        pair = f"{r['agent_a']} vs {r['agent_b']}"
        wr_a = r["wins_a"] / max(1, r["played"]) * 100
        print(
            f"{pair:<22} {r['wins_a']:>4} {r['draws']:>4} {r['wins_b']:>4} "
            f"{wr_a:>5.1f}% ${r['avg_money_a']:>7.0f} ${r['avg_money_b']:>7.0f} "
            f"{r['elo_a']:>7.1f} {r['elo_b']:>7.1f}"
        )

    print(f"\n  Total time: {elapsed:.1f}s ({elapsed/total_episodes:.2f}s/ep)")

    # Lưu match results JSON
    results_path = logs_dir / f"selfplay_results_{timestamp}.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(match_results, f, indent=2, ensure_ascii=False)
    print(f"✓ Match results saved: {results_path}")

    # Print checkpoints
    print_checkpoints(checkpoints_dir=save_dir)

    print("\n" + "=" * 70)
    print("✓ SELF-PLAY LEAGUE HOÀN THÀNH")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run self-play league for Kaggriculture agents")
    parser.add_argument("--n", type=int, default=20, help="Episodes per pair (default: 20)")
    parser.add_argument("--steps", type=int, default=720, help="Episode steps (default: 720)")
    parser.add_argument("--save-dir", type=str, default=None, help="Checkpoints directory")
    args = parser.parse_args()

    main(
        n_per_pair=args.n,
        episode_steps=args.steps,
        save_dir=Path(args.save_dir) if args.save_dir else None,
    )
