"""
tests/test_multi_episode_state_reset.py — Verify zero state leakage across consecutive episodes in the same Python process.
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from kaggle_environments import make
import submission
from agent.planner import Planner


def run_single_episode(agent_fn, seed: int, opp_name: str = "starter") -> float:
    env = make("kaggriculture", configuration={"episodeSteps": 720, "seed": seed})
    env.reset()
    for step in range(720):
        obs = env.state[0].observation
        act = agent_fn(obs)
        opp_act = env.agents[opp_name](env.state[1].observation)
        env.step([act, opp_act])
        if env.done:
            break
    return float(env.state[0].reward or 0)


def run_fresh_planner(seed: int, opp_name: str = "starter") -> float:
    p = Planner(bootstrap_mode="goose_only")
    def fresh_agent(obs, config=None):
        return p.decide(obs)
    return run_single_episode(fresh_agent, seed, opp_name)


def main():
    print("=" * 80, flush=True)
    print("KIỂM TRA RESET STATE: 3 EPISODES LIÊN TIẾP TRONG CÙNG 1 PROCESS PYTHON", flush=True)
    print("=" * 80, flush=True)

    seeds = [10205, 42, 100]
    
    # 1. Chạy độc lập (Baseline chân lý cho từng seed)
    print("\n--- BƯỚC 1: Lấy baseline độc lập (fresh instance riêng biệt cho mỗi seed) ---", flush=True)
    fresh_moneys = {}
    for s in seeds:
        m = run_fresh_planner(s)
        fresh_moneys[s] = m
        print(f"  • Seed {s:<6} (Chạy độc lập): Tiền = ${m:>10,.0f}", flush=True)

    # 2. Chạy 3 episode nối tiếp trong CÙNG 1 process dùng chung `submission.agent`
    print("\n--- BƯỚC 2: Chạy 3 episodes liên tiếp trong CÙNG 1 process (submission.agent) ---", flush=True)
    shared_moneys = {}
    for idx, s in enumerate(seeds, start=1):
        print(f"  [Đang chạy Episode {idx} - Seed {s} trong process dùng chung...]", flush=True)
        # Lưu ý: KHÔNG can thiệp hoặc gán submission._planner = None thủ công ở đây.
        # Hàm submission.agent(obs) phải tự phát hiện day==0/hour==0/step==0 để reset toàn bộ!
        m = run_single_episode(submission.agent, s)
        shared_moneys[s] = m
        print(f"  ✓ Episode {idx} (Seed {s}): Tiền = ${m:>10,.0f}", flush=True)

    # 3. So sánh đối chiếu
    print("\n" + "=" * 80, flush=True)
    print(f"{'Episode':<10} | {'Seed':<6} | {'Chạy Độc Lập':>15} | {'Cùng 1 Process':>15} | {'Chênh lệch':>12} | {'Trạng thái':>12}", flush=True)
    print("-" * 80, flush=True)

    all_matched = True
    for idx, s in enumerate(seeds, start=1):
        m_fresh = fresh_moneys[s]
        m_shared = shared_moneys[s]
        diff = abs(m_fresh - m_shared)
        st = "KHỚP 100%" if diff == 0 else f"LỆCH ${diff:,.0f}"
        if diff != 0:
            all_matched = False
        print(f"Eps {idx:<6} | {s:<6} | ${m_fresh:>14,.0f} | ${m_shared:>14,.0f} | ${diff:>11,.0f} | {st:>12}", flush=True)

    print("=" * 80, flush=True)
    if all_matched:
        print("🎉 XÁC NHẬN: TOÀN BỘ 3/3 EPISODES KHỚP TUYỆT ĐỐI ($0.00 CHÊNH LỆCH)!", flush=True)
        print("✓ Cơ chế reset singleton tại step==0 / day==0, hour==0 hoạt động hoàn hảo, không có bất kỳ rò rỉ state nào!", flush=True)
    else:
        print("❌ CẢNH BÁO: CÓ SỰ SAI LỆCH STATE GIỮA CÁC EPISODES!", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
