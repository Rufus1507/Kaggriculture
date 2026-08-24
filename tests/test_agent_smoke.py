"""
tests/test_agent_smoke.py — Smoke test: chạy agent qua nhiều episode, assert không crash.

Yêu cầu từ task.md:
    - Ít nhất 20 episodes
    - Assert không crash
    - Assert không có action bị game từ chối (cash không âm)
    - Cash không âm

Cách chạy:
    /home/student/miniconda3/envs/kaggriculture/bin/python -m pytest tests/ -v
    hoặc:
    /home/student/miniconda3/envs/kaggriculture/bin/python tests/test_agent_smoke.py
"""

import json
import logging
import sys
import time
from pathlib import Path

# Thêm root vào path
_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

from kaggle_environments import make
from main import agent as rule_agent

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger("smoke_test")

N_EPISODES = 20
EPISODE_STEPS = 720
LOGS_DIR = _ROOT / "logs"
LOGS_DIR.mkdir(exist_ok=True)


def run_episode(ep_idx: int, opponent: str = "random") -> dict:
    """
    Chạy 1 episode và trả về thống kê.

    Returns:
        dict với: win (bool), money_p0, money_p1, steps, crashed (bool),
                  min_money (float).
    """
    # Reset planner singleton giữa các episode
    from agent.planner import Planner
    import main as main_module
    main_module._planner = Planner()

    env = make("kaggriculture", configuration={"episodeSteps": EPISODE_STEPS}, debug=False)
    crashed = False
    min_money = float("inf")
    steps_run = 0

    try:
        result = env.run([rule_agent, opponent])
        steps_run = len(result)

        # Kiểm tra cash không âm qua từng step
        for step_data in result:
            for agent_state in step_data:
                obs = agent_state.observation
                farms = obs.farms if hasattr(obs, "farms") else obs.get("farms", [])
                if farms:
                    for farm in farms:
                        m = farm["money"] if isinstance(farm, dict) else farm.money
                        if m < min_money:
                            min_money = m

        final = result[-1]
        rewards = [s.reward for s in final]
        money_p0 = rewards[0] if rewards[0] is not None else 0.0
        money_p1 = rewards[1] if rewards[1] is not None else 0.0

    except Exception as e:
        logger.error("Episode %d crashed: %s", ep_idx, e)
        crashed = True
        money_p0 = money_p1 = 0.0

    return {
        "episode": ep_idx,
        "opponent": opponent,
        "win": money_p0 > money_p1,
        "tie": money_p0 == money_p1,
        "money_p0": money_p0,
        "money_p1": money_p1,
        "steps": steps_run,
        "crashed": crashed,
        "cash_negative": min_money < 0,
        "min_money": min_money,
    }


def run_smoke_test(n: int = N_EPISODES, opponent: str = "random") -> list:
    """Chạy n episodes và trả về danh sách kết quả."""
    results = []
    print(f"\n{'='*60}")
    print(f"SMOKE TEST: agent vs {opponent} — {n} episodes")
    print(f"{'='*60}")

    start = time.time()
    for i in range(n):
        r = run_episode(i, opponent)
        results.append(r)
        status = "WIN" if r["win"] else ("TIE" if r["tie"] else "LOSE")
        crash = " [CRASH]" if r["crashed"] else ""
        neg = " [NEGATIVE_CASH]" if r["cash_negative"] else ""
        print(
            f"  Ep {i+1:>2}: {status}{crash}{neg} | "
            f"agent=${r['money_p0']:.0f} vs {opponent}=${r['money_p1']:.0f} | "
            f"min_cash=${r['min_money']:.0f}"
        )

    elapsed = time.time() - start
    n_win = sum(1 for r in results if r["win"])
    n_tie = sum(1 for r in results if r["tie"])
    n_lose = sum(1 for r in results if not r["win"] and not r["tie"])
    n_crash = sum(1 for r in results if r["crashed"])
    n_neg = sum(1 for r in results if r["cash_negative"])
    avg_money = sum(r["money_p0"] for r in results) / max(1, len(results))
    avg_opp = sum(r["money_p1"] for r in results) / max(1, len(results))

    print(f"\n--- SUMMARY ({n} episodes vs {opponent}) ---")
    print(f"  Win/Tie/Lose:  {n_win}/{n_tie}/{n_lose}")
    print(f"  Win rate:      {n_win/n*100:.1f}%")
    print(f"  Avg money:     agent=${avg_money:.0f} | {opponent}=${avg_opp:.0f}")
    print(f"  Crashes:       {n_crash}")
    print(f"  Negative cash: {n_neg}")
    print(f"  Time:          {elapsed:.1f}s")

    return results


def assert_results(results: list, label: str) -> bool:
    """Assert các điều kiện smoke test."""
    n_crash = sum(1 for r in results if r["crashed"])
    n_neg   = sum(1 for r in results if r["cash_negative"])

    print(f"\n--- ASSERTIONS ({label}) ---")
    ok = True

    if n_crash == 0:
        print("  ✓ No crashes")
    else:
        print(f"  ✗ {n_crash} crashes!")
        ok = False

    if n_neg == 0:
        print("  ✓ Cash never negative")
    else:
        print(f"  ✗ Cash went negative in {n_neg} episodes!")
        ok = False

    n_win = sum(1 for r in results if r["win"])
    if n_win > 0:
        print(f"  ✓ Won {n_win}/{len(results)} episodes")
    else:
        print(f"  ⚠ Won 0 episodes (agent may need improvement)")

    return ok


def main():
    """Entry point: chạy smoke test và lưu kết quả."""
    import datetime
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    all_results = []
    all_ok = True

    # Test vs random
    results_random = run_smoke_test(N_EPISODES, "random")
    all_results.extend(results_random)
    ok_random = assert_results(results_random, "vs random")
    all_ok = all_ok and ok_random

    # Test vs starter
    results_starter = run_smoke_test(N_EPISODES, "starter")
    all_results.extend(results_starter)
    ok_starter = assert_results(results_starter, "vs starter")
    all_ok = all_ok and ok_starter

    # Lưu kết quả
    out_file = LOGS_DIR / f"smoke_test_{timestamp}.json"
    with open(out_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n✓ Results saved to {out_file}")

    # Final verdict
    print(f"\n{'='*60}")
    if all_ok:
        print("✅ SMOKE TEST PASSED")
    else:
        print("❌ SMOKE TEST FAILED — xem chi tiết ở trên")
    print(f"{'='*60}")

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())


# ─── pytest-compatible tests ──────────────────────────────────────────────────

def test_no_crash_vs_random():
    """Agent không crash khi chạy vs random."""
    from agent.planner import Planner
    import main as m
    m._planner = Planner()
    r = run_episode(0, "random")
    assert not r["crashed"], f"Agent crashed vs random! Episode result: {r}"


def test_no_negative_cash_vs_random():
    """Cash không bao giờ âm khi chạy vs random."""
    from agent.planner import Planner
    import main as m
    m._planner = Planner()
    r = run_episode(0, "random")
    assert not r["cash_negative"], f"Cash went negative! min_money={r['min_money']}"


def test_no_crash_vs_starter():
    """Agent không crash khi chạy vs starter."""
    from agent.planner import Planner
    import main as m
    m._planner = Planner()
    r = run_episode(0, "starter")
    assert not r["crashed"], f"Agent crashed vs starter! Episode result: {r}"


def test_multiple_episodes_no_crash():
    """Chạy 5 episode liên tiếp không crash."""
    from agent.planner import Planner
    import main as m
    for i in range(5):
        m._planner = Planner()
        r = run_episode(i, "random")
        assert not r["crashed"], f"Episode {i} crashed: {r}"
        assert not r["cash_negative"], f"Episode {i} negative cash: {r}"
