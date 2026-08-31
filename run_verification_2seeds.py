"""
run_verification_2seeds.py — Xác nhận nhanh 2 episode đầy đủ (720 turns) giữa Wrapper và Direct.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

_ROOT = Path(__file__).parent
sys.path.insert(0, str(_ROOT))

from kaggle_environments import make
from agent.planner import Planner
from rl.action_encoder import encode_farmer_action, decode_farmer_action
from rl.env_wrapper import KaggricultureEnv


def run_direct(seed: int, episode_steps: int = 720) -> Tuple[List[dict], float]:
    planner = Planner(bootstrap_mode="goose_only")
    turn_logs: List[dict] = []

    def agent_fn(obs, config):
        action = planner.decide(obs)
        farmer = action.get("farmer", ["PASS"])
        market = action.get("market", [])
        turn = getattr(obs, "step", None)
        if turn is None and isinstance(obs, dict):
            turn = obs.get("step")
        turn_logs.append({
            "turn": turn,
            "farmer_action": list(farmer),
            "market": list(market),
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


def run_wrapper(seed: int, episode_steps: int = 720) -> Tuple[List[dict], float]:
    planner = Planner(bootstrap_mode="goose_only")
    turn_logs: List[dict] = []
    cur_plan = [None]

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
        cur_plan[0] = planner.decide(raw_obs)
        farmer = cur_plan[0].get("farmer", ["PASS"])
        market = cur_plan[0].get("market", [])
        action_id = encode_farmer_action(farmer)
        decoded = decode_farmer_action(action_id)

        turn_logs.append({
            "turn": turn,
            "farmer_action": list(farmer),
            "market": list(market),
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


def test_seed(seed: int):
    print(f"\n{'='*60}", flush=True)
    print(f"BẮT ĐẦU TEST SEED {seed} (720 turns)", flush=True)
    print(f"{'='*60}", flush=True)

    t0 = time.time()
    d_logs, d_money = run_direct(seed)
    t_direct = time.time() - t0
    print(f"Direct Run  : ${d_money:,.0f} ({t_direct:.2f}s, {len(d_logs)} turns)", flush=True)

    t1 = time.time()
    w_logs, w_money = run_wrapper(seed)
    t_wrapper = time.time() - t1
    print(f"Wrapper Run : ${w_money:,.0f} ({t_wrapper:.2f}s, {len(w_logs)} turns)", flush=True)

    # So sánh từng turn
    n_compare = min(len(d_logs), len(w_logs))
    mismatches = []
    matches = 0
    for i in range(n_compare):
        d_act = d_logs[i]["farmer_action"]
        w_act = w_logs[i]["farmer_action"]
        if d_act == w_act:
            matches += 1
        else:
            mismatches.append((i, d_act, w_act))

    match_rate = matches / n_compare * 100 if n_compare > 0 else 0.0
    print(f"Action Match: {matches}/{n_compare} ({match_rate:.1f}%) | Mismatches: {len(mismatches)}", flush=True)
    if mismatches:
        print("Mismatches đầu tiên:", flush=True)
        for m in mismatches[:5]:
            print(f"  Turn {m[0]}: Direct={m[1]} vs Wrapper={m[2]}", flush=True)

    status = "ĐẠT" if (match_rate == 100.0 and w_money >= 10000.0) else "KHÔNG ĐẠT"
    print(f"Kết luận Seed {seed}: {status} (Tiền: ${w_money:,.0f}, Khớp: {match_rate:.1f}%)", flush=True)
    out_file = Path(_ROOT) / "logs" / "verification_2seeds.txt"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "a", encoding="utf-8") as f:
        f.write(f"Seed {seed}: Direct=${d_money:,.0f} | Wrapper=${w_money:,.0f} | Match={match_rate:.1f}% | {status}\n")

    return {
        "seed": seed,
        "direct_money": d_money,
        "wrapper_money": w_money,
        "match_rate": match_rate,
        "mismatches": len(mismatches),
        "status": status,
    }


if __name__ == "__main__":
    out_file = Path(_ROOT) / "logs" / "verification_2seeds.txt"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        f.write("=== KẾT QUẢ XÁC NHẬN 2 SEEDS (WRAPPER VS DIRECT) ===\n")

    results = []
    for s in [10205, 42]:
        r = test_seed(s)
        results.append(r)

    print("\n" + "=" * 60, flush=True)
    print("TỔNG HỢP KẾT QUẢ XÁC NHẬN", flush=True)
    print("=" * 60, flush=True)
    for r in results:
        print(f"Seed {r['seed']:<6}: Direct=${r['direct_money']:>7,.0f} | Wrapper=${r['wrapper_money']:>7,.0f} | Khớp={r['match_rate']:>5.1f}% | {r['status']}", flush=True)
