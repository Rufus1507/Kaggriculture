"""
tests/test_wrapper_action_match.py — So sánh action-by-action giữa wrapper và direct run.

Mục tiêu (Việc 2 theo yêu cầu):
    1. Với cùng seed cố định, v1 qua wrapper phải cho cùng action sequence như direct env.run().
    2. Kiểm tra tỷ lệ % turn khớp tuyệt đối qua 5 seed khác nhau.
    3. Nếu có turn nào khác nhau → in chi tiết để debug.

Chạy:
    /home/student/miniconda3/envs/kaggriculture/bin/python tests/test_wrapper_action_match.py
"""

from __future__ import annotations

import sys
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

logging.basicConfig(level=logging.WARNING)

from kaggle_environments import make
from agent.planner import Planner
from agent.planner_v1 import PlannerV1
from rl.action_encoder import encode_farmer_action, decode_farmer_action


# ─── Direct run ──────────────────────────────────────────────────────────────

def _make_planner(planner_name: str):
    """Tạo planner theo tên: 'goose_only' (Planner bootstrap) hoặc 'v1' (PlannerV1 có chăn nuôi)."""
    if planner_name == "v1":
        return PlannerV1()
    return Planner(bootstrap_mode="goose_only")


def run_direct(seed: int, episode_steps: int = 720, planner_name: str = "goose_only") -> Tuple[List[dict], float]:
    """
    Chạy planner trực tiếp qua env.run(), log farmer action mỗi turn.
    Returns (turn_logs, final_money).
    """
    planner = _make_planner(planner_name)
    turn_logs: List[dict] = []

    def agent_fn(obs, config):
        action = planner.decide(obs)
        farmer = action.get("farmer", ["PASS"])
        turn = getattr(obs, "step", None)
        if turn is None and isinstance(obs, dict):
            turn = obs.get("step")
        turn_logs.append({
            "turn": turn,
            "farmer_action": list(farmer),
            "action_id": encode_farmer_action(farmer),
        })
        return action

    env = make(
        "kaggriculture",
        configuration={"episodeSteps": episode_steps, "seed": seed},
        debug=False,
    )
    result = env.run([agent_fn, "random"])
    final = result[-1]
    money = float(final[0].reward or 0.0)
    return turn_logs, money


# ─── Wrapper run ─────────────────────────────────────────────────────────────

def run_wrapper(seed: int, episode_steps: int = 720, planner_name: str = "goose_only") -> Tuple[List[dict], float]:
    """
    Chạy planner qua KaggricultureEnv step-by-step.
    Dùng raw obs để gọi planner.decide() tương tự direct run.
    Returns (turn_logs, final_money).
    """
    from rl.env_wrapper import KaggricultureEnv

    planner = _make_planner(planner_name)
    turn_logs: List[dict] = []
    cur_plan = [None]

    # market_policy dùng planner market orders (giống direct run)
    def market_policy(obs):
        return cur_plan[0].get("market", []) if cur_plan[0] else []

    env = KaggricultureEnv(
        player_idx=0,
        opponent="random",
        episode_steps=episode_steps,
        market_policy=market_policy,
    )

    obs_vec, info = env.reset(seed=seed)
    raw_obs = info["raw_obs"]
    terminated = False
    turn = 0
    final_money = 0.0

    while not terminated:
        # Gọi planner với raw obs → farmer action
        cur_plan[0] = planner.decide(raw_obs)
        farmer = cur_plan[0].get("farmer", ["PASS"])
        action_id = encode_farmer_action(farmer)
        decoded = decode_farmer_action(action_id)

        turn_logs.append({
            "turn": turn,
            "farmer_action": list(farmer),
            "action_id": action_id,
            "decoded_action": list(decoded),
        })

        obs_vec, reward, terminated, truncated, info = env.step(action_id)
        raw_obs = info["raw_obs"]

        if terminated:
            final_money = info["money"]

        turn += 1
        if terminated or truncated:
            break

    env.close()
    return turn_logs, final_money


# ─── Compare ──────────────────────────────────────────────────────────────────

def compare_runs(seed: int, episode_steps: int = 720, verbose: bool = True, planner_name: str = "goose_only") -> dict:
    """
    Chạy cả hai đường với cùng seed, so sánh action-by-action.
    """
    if verbose:
        print(f"\n{'='*60}")
        print(f"SEED={seed}  PLANNER={planner_name}")

    direct_logs, direct_money = run_direct(seed, episode_steps, planner_name)
    wrapper_logs, wrapper_money = run_wrapper(seed, episode_steps, planner_name)

    n_direct = len(direct_logs)
    n_wrapper = len(wrapper_logs)

    if verbose:
        print(f"  Direct turns: {n_direct}, money={direct_money:.0f}")
        print(f"  Wrapper turns: {n_wrapper}, money={wrapper_money:.0f}")

    min_turns = min(n_direct, n_wrapper)
    mismatches = []
    matches = 0

    for i in range(min_turns):
        d = direct_logs[i]
        w = wrapper_logs[i]
        if d["farmer_action"] == w["farmer_action"]:
            matches += 1
        else:
            mismatches.append({
                "turn": i,
                "direct_action": d["farmer_action"],
                "wrapper_action": w["farmer_action"],
                "direct_action_id": d["action_id"],
                "wrapper_action_id": w["action_id"],
            })

    match_rate = matches / min_turns * 100 if min_turns > 0 else 0.0
    length_mismatch = n_direct != n_wrapper

    if verbose:
        print(f"  Turns compared: {min_turns}")
        print(f"  Matches: {matches}/{min_turns} = {match_rate:.1f}%")
        if length_mismatch:
            print(f"  WARNING: LENGTH MISMATCH: direct={n_direct} wrapper={n_wrapper}")
        if mismatches:
            print(f"  FAIL: {len(mismatches)} MISMATCHES:")
            for m in mismatches[:10]:
                print(f"    Turn {m['turn']}: direct={m['direct_action']} wrapper={m['wrapper_action']}")
        else:
            print(f"  OK: Tat ca actions khop!")
        print(f"  Money: direct=${direct_money:.0f} wrapper=${wrapper_money:.0f} diff=${abs(direct_money-wrapper_money):.0f}")

    return {
        "seed": seed,
        "planner": planner_name,
        "n_direct": n_direct,
        "n_wrapper": n_wrapper,
        "min_turns": min_turns,
        "matches": matches,
        "match_rate": match_rate,
        "mismatches": mismatches,
        "length_mismatch": length_mismatch,
        "direct_money": direct_money,
        "wrapper_money": wrapper_money,
    }


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    SEEDS = [10205, 42, 123, 777, 2024]
    EPISODE_STEPS = 720

    print("=" * 60)
    print("ACTION-BY-ACTION WRAPPER vs DIRECT RUN VERIFICATION")
    print(f"Seeds: {SEEDS}")
    print(f"Episode steps: {EPISODE_STEPS}")
    print("=" * 60)

    all_results = []
    # Plan 3.4: test cả Planner(goose_only) lẫn PlannerV1 (có chăn nuôi),
    # yêu cầu 100.0% action match trên 5 seeds cho từng planner.
    for planner_name in ("goose_only", "v1"):
        for seed in SEEDS:
            r = compare_runs(seed, EPISODE_STEPS, verbose=True, planner_name=planner_name)
            all_results.append(r)

    # Summary
    print("\n" + "=" * 60)
    print("TONG KET")
    print("=" * 60)
    print(f"{'Planner':<12} {'Seed':<8} {'Turns':<8} {'Match%':<10} {'Mismatches':<12} {'LenMismatch':<14} {'Money_diff'}")
    print("-" * 78)
    total_turns = 0
    total_matches = 0
    total_mismatches = 0
    for r in all_results:
        total_turns += r["min_turns"]
        total_matches += r["matches"]
        total_mismatches += len(r["mismatches"])
        len_flag = "YES" if r["length_mismatch"] else "no"
        print(
            f"{r['planner']:<12} {r['seed']:<8} {r['min_turns']:<8} {r['match_rate']:<10.1f} "
            f"{len(r['mismatches']):<12} {len_flag:<14} "
            f"${abs(r['direct_money']-r['wrapper_money']):.0f}"
        )

    overall_rate = total_matches / total_turns * 100 if total_turns > 0 else 0
    print("-" * 78)
    print(f"{'OVERALL':<12} {'':<8} {total_turns:<8} {overall_rate:<10.1f} {total_mismatches:<12}")

    print("\n" + "=" * 60)
    if total_mismatches == 0 and not any(r["length_mismatch"] for r in all_results):
        print("PASS: Wrapper khop 100% action-by-action voi direct run tren 5 seeds x 2 planners.")
        print("PASS: Wrapper da duoc xac minh - san sang cho RL training.")
    else:
        print(f"FAIL: {total_mismatches} turn mismatches, {sum(1 for r in all_results if r['length_mismatch'])} length mismatches.")
        print("  -> Wrapper co bug, can debug truoc khi dung cho RL training.")
        for r in all_results:
            if r["mismatches"] or r["length_mismatch"]:
                print(f"\n  === PLANNER={r['planner']} SEED {r['seed']} CHI TIET MISMATCH ===")
                for m in r["mismatches"][:5]:
                    print(f"    Turn {m['turn']}: direct={m['direct_action']} vs wrapper={m['wrapper_action']}")
                if r["length_mismatch"]:
                    print(f"    LENGTH: direct={r['n_direct']} vs wrapper={r['n_wrapper']}")
    print("=" * 60)

    out_path = Path(_ROOT) / "logs" / "wrapper_action_match_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        save_results = []
        for r in all_results:
            sr = dict(r)
            sr["mismatches"] = r["mismatches"][:20]
            save_results.append(sr)
        json.dump(save_results, f, indent=2, ensure_ascii=False)
    print(f"\nKet qua luu tai: {out_path}")


if __name__ == "__main__":
    main()
