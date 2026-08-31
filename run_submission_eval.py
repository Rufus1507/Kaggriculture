import time
import numpy as np
from kaggle_environments import make
import submission
from agent.planner import Planner

seeds = [10205, 42, 100, 200, 300, 400, 500, 777, 1234, 2024]
print("=" * 75, flush=True)
print("ĐỐI CHIẾU 10 SEEDS: submission.py (Standalone) vs Planner Dev gốc", flush=True)
print("=" * 75, flush=True)
print(f"{'Seed':<6} | {'Dev Planner':>14} | {'submission.py':>14} | {'Chênh lệch':>12} | {'Trạng thái':>12}", flush=True)
print("-" * 75, flush=True)

diffs = []
dev_moneys = []
sub_moneys = []

for s in seeds:
    # 1. Dev Planner
    p_dev = Planner(bootstrap_mode="goose_only")
    env1 = make("kaggriculture", configuration={"episodeSteps": 720, "seed": s})
    env1.reset()
    for step in range(720):
        obs = env1.state[0].observation
        act = p_dev.decide(obs)
        opp_act = env1.agents["starter"](env1.state[1].observation)
        env1.step([act, opp_act])
        if env1.done:
            break
    m_dev = env1.state[0].reward

    # 2. Submission Agent
    # Reset submission singleton
    submission._planner = None
    env2 = make("kaggriculture", configuration={"episodeSteps": 720, "seed": s})
    env2.reset()
    for step in range(720):
        obs = env2.state[0].observation
        act = submission.agent(obs)
        opp_act = env2.agents["starter"](env2.state[1].observation)
        env2.step([act, opp_act])
        if env2.done:
            break
    m_sub = env2.state[0].reward

    diff = abs(m_dev - m_sub)
    diffs.append(diff)
    dev_moneys.append(m_dev)
    sub_moneys.append(m_sub)
    st = "KHỚP 100%" if diff == 0 else f"Lệch ${diff:,.0f}"
    print(f"{s:<6} | ${m_dev:>13,.0f} | ${m_sub:>13,.0f} | ${diff:>11,.0f} | {st:>12}", flush=True)

print("-" * 75, flush=True)
print(f"Trung bình: Dev=${np.mean(dev_moneys):,.0f} | Submission=${np.mean(sub_moneys):,.0f} | Max Diff=${np.max(diffs):,.0f}", flush=True)
print("=" * 75, flush=True)
assert all(d == 0 for d in diffs), "Có sai lệch!"
print("🎉 TOÀN BỘ 10/10 SEEDS KHỚP CHÍNH XÁC 100.0% ($0 CHÊNH LỆCH)!", flush=True)
