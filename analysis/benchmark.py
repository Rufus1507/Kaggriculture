"""
analysis/benchmark.py — Chạy N episodes benchmark và ghi kết quả ra CSV.

Cách chạy:
    /home/student/miniconda3/envs/kaggriculture/bin/python analysis/benchmark.py \
        --n 100 --opponent random --agent main

Ghi ra logs/benchmark_<timestamp>.csv với các cột:
    episode, agent_version, opponent, win, money_agent, money_opp,
    crops_harvested, wasted_actions, crashed, min_money
"""

from __future__ import annotations
import argparse
import csv
import datetime
import json
import logging
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("benchmark")

LOGS_DIR = _ROOT / "logs"
LOGS_DIR.mkdir(exist_ok=True)


def _count_crops_harvested(result: list, player_idx: int = 0) -> int:
    """
    Đếm số cây (crops) đã thu hoạch thực tế trong episode.

    Mỗi khi một ô đất trồng cây (PLANT tile) bị gỡ bỏ do thu hoạch (một lần)
    hoặc yield_units giảm do thu hoạch (ongoing crop), ta đếm là 1 lượt thu hoạch cây.

    Args:
        result:     Kết quả từ env.run().
        player_idx: Index của agent chính (0).

    Returns:
        Số cây đã thu hoạch.
    """
    harvested_count = 0
    prev_tiles: dict = {}

    for step_data in result:
        if len(step_data) <= player_idx:
            continue
        agent_state = step_data[player_idx]
        obs = agent_state.observation
        try:
            farms = obs.farms if hasattr(obs, "farms") else (
                obs.get("farms", []) if isinstance(obs, dict) else []
            )
            if not farms or len(farms) <= player_idx:
                continue
            my_farm = farms[player_idx]
            tiles = my_farm.get("tiles", []) if isinstance(my_farm, dict) else getattr(my_farm, "tiles", [])
            if not tiles:
                continue

            curr_tiles = {}
            for y, row in enumerate(tiles):
                for x, tile in enumerate(row):
                    if tile is None:
                        continue
                    t = tile if isinstance(tile, dict) else vars(tile) if hasattr(tile, "__dict__") else {}
                    if t.get("kind") == "PLANT":
                        curr_tiles[(x, y)] = (t.get("crop"), int(t.get("yield_units", 0)))

            for pos, (crop, prev_y) in prev_tiles.items():
                if pos not in curr_tiles:
                    # One-time crop was harvested (tile became None)
                    harvested_count += 1
                elif curr_tiles[pos][1] < prev_y:
                    # Ongoing crop yield decreased due to harvest
                    harvested_count += 1

            prev_tiles = curr_tiles
        except Exception:
            pass

    return harvested_count


def run_single_episode(
    agent_fn: Callable,
    opponent: str = "random",
    episode_steps: int = 720,
    reset_fn: Optional[Callable] = None,
) -> Dict:
    """
    Chạy 1 episode và trả về kết quả đầy đủ.

    Args:
        agent_fn:        Agent function (obs, config) -> action dict.
        opponent:        Tên opponent ("random", "starter", "pass").
        episode_steps:   Số turns.
        reset_fn:        Hàm reset agent giữa episodes. Nếu None,
                         tự động reset Planner v2 singleton.

    Returns:
        dict: episode result với các field chuẩn.
    """
    from kaggle_environments import make
    from analysis.wasted_action_counter import WastedActionCountingAgent

    # Reset agent state giữa episodes
    if reset_fn is not None:
        reset_fn()
    else:
        # Default: reset Planner v2 singleton
        try:
            import main as main_module
            from agent.planner import Planner
            if hasattr(main_module, "_planner"):
                main_module._planner = Planner()
        except Exception:
            pass

    # Wrap agent để đếm wasted actions
    wrapped = WastedActionCountingAgent(agent_fn, player=0)

    env = make("kaggriculture", configuration={"episodeSteps": episode_steps}, debug=False)
    crashed = False
    min_money = float("inf")

    try:
        result = env.run([wrapped, opponent])

        # Tính min_money và crops_harvested
        for step_data in result:
            for agent_state in step_data:
                obs = agent_state.observation
                farms = obs.farms if hasattr(obs, "farms") else (obs.get("farms", []) if isinstance(obs, dict) else [])
                if isinstance(farms, list):
                    for farm in farms:
                        m = farm.get("money", 0) if isinstance(farm, dict) else getattr(farm, "money", 0)
                        if m < min_money:
                            min_money = m

        crops_harvested = _count_crops_harvested(result, player_idx=0)
        wasted_actions = wrapped.wasted_count

        final = result[-1]
        money_agent = final[0].reward or 0.0
        money_opp   = final[1].reward or 0.0

    except Exception as e:
        logger.error("Episode crashed: %s", e)
        crashed = True
        money_agent = money_opp = 0.0
        crops_harvested = 0
        wasted_actions = wrapped.wasted_count

    return {
        "win":             money_agent > money_opp,
        "tie":             money_agent == money_opp,
        "money_agent":     money_agent,
        "money_opp":       money_opp,
        "crashed":         crashed,
        "min_money":       min_money if min_money != float("inf") else 0.0,
        "crops_harvested": crops_harvested,
        "wasted_actions":  wasted_actions,
    }


def run_benchmark(
    agent_fn: Callable,
    agent_version: str,
    opponent: str,
    n: int,
    episode_steps: int = 720,
    verbose: bool = True,
    reset_fn: Optional[Callable] = None,
) -> List[Dict]:
    """
    Chạy N episodes benchmark.
    """
    results = []
    if verbose:
        print(f"\n{'='*60}")
        print(f"BENCHMARK: {agent_version} vs {opponent} — {n} episodes")
        print(f"{'='*60}")

    t0 = time.time()
    wins = ties = losses = crashes = 0

    for ep in range(n):
        r = run_single_episode(agent_fn, opponent, episode_steps, reset_fn=reset_fn)
        r["episode"]       = ep + 1
        r["agent_version"] = agent_version
        r["opponent"]      = opponent
        results.append(r)

        if r["crashed"]:  crashes += 1
        if r["win"]:      wins += 1
        elif r["tie"]:    ties += 1
        else:             losses += 1

        if verbose and (ep % 10 == 9 or ep == n - 1):
            wr = wins / (ep + 1) * 100
            print(
                f"  Ep {ep+1:>3}/{n}: W/T/L={wins}/{ties}/{losses} "
                f"WR={wr:.1f}% | "
                f"agent=${r['money_agent']:.0f} opp=${r['money_opp']:.0f} | "
                f"crops={r['crops_harvested']}"
            )

    elapsed = time.time() - t0
    avg_agent = sum(r["money_agent"] for r in results) / max(1, n)
    avg_opp   = sum(r["money_opp"]   for r in results) / max(1, n)
    win_rate  = wins / max(1, n) * 100

    if verbose:
        print(f"\n  FINAL: WR={win_rate:.1f}% | avg_agent=${avg_agent:.0f} | avg_opp=${avg_opp:.0f}")
        print(f"  Time: {elapsed:.1f}s ({elapsed/n:.2f}s/ep) | Crashes: {crashes}")

    return results


def save_to_csv(results: List[Dict], path: Path) -> None:
    """Lưu kết quả ra file CSV."""
    if not results:
        return
    fieldnames = list(results[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"✓ CSV saved: {path}")

def print_comparison_table(
    results_v1: List[Dict],
    results_v2: List[Dict],
    opponent: str,
) -> None:
    """In bảng so sánh v1 vs v2."""
    def stats(results):
        n = len(results)
        if n == 0:
            return {}
        return {
            "n":              n,
            "win_rate":       sum(r["win"] for r in results) / n * 100,
            "avg_money":      sum(r["money_agent"] for r in results) / n,
            "avg_opp_money":  sum(r["money_opp"] for r in results) / n,
            "crashes":        sum(r["crashed"] for r in results),
            "avg_harvested":  sum(r.get("crops_harvested", 0) for r in results) / n,
        }

    s1 = stats(results_v1)
    s2 = stats(results_v2)

    print(f"\n{'─'*60}")
    print(f"  COMPARISON vs {opponent}")
    print(f"{'─'*60}")
    print(f"  {'Metric':<22} {'Agent v1':>14} {'Agent v2':>14}")
    print(f"  {'─'*50}")
    print(f"  {'Win rate':<22} {s1.get('win_rate',0):>13.1f}% {s2.get('win_rate',0):>13.1f}%")
    print(f"  {'Avg agent money':<22} ${s1.get('avg_money',0):>13.0f} ${s2.get('avg_money',0):>13.0f}")
    print(f"  {'Avg opp money':<22} ${s1.get('avg_opp_money',0):>13.0f} ${s2.get('avg_opp_money',0):>13.0f}")
    print(f"  {'Avg crops harvested':<22} {s1.get('avg_harvested',0):>14.1f} {s2.get('avg_harvested',0):>14.1f}")
    print(f"  {'Crashes':<22} {s1.get('crashes',0):>14} {s2.get('crashes',0):>14}")
    print(f"{'─'*60}")
