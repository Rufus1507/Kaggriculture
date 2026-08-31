"""
tests/test_submission.py — Comprehensive validation for standalone submission.py.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
import numpy as np

_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from kaggle_environments import make
from agent.planner import Planner


def test_submission_syntax_and_import():
    print("1. Kiểm tra cú pháp và import độc lập...")
    submission_path = _ROOT / "submission.py"
    assert submission_path.exists(), "submission.py không tồn tại!"
    
    # Import dynamically from submission.py
    import importlib.util
    spec = importlib.util.spec_from_file_location("submission_module", str(submission_path))
    sub_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sub_mod)
    
    assert hasattr(sub_mod, "agent"), "submission.py thiếu hàm entry point agent(obs, config)!"
    print("   ✓ Import thành công, entry point 'agent' tồn tại.")


def test_kaggle_environments_execution():
    print("\n2. Kiểm tra chạy qua kaggle_environments với đường dẫn file...")
    submission_path = str(_ROOT / "submission.py")
    env = make("kaggriculture", configuration={"episodeSteps": 720, "seed": 42}, debug=True)
    
    t0 = time.time()
    res = env.run([submission_path, "random"])
    elapsed = time.time() - t0
    
    reward_agent = res[-1][0].reward
    reward_opp = res[-1][1].reward
    status_agent = res[-1][0].status
    status_opp = res[-1][1].status
    
    assert status_agent == "DONE", f"Agent status không phải DONE: {status_agent}"
    print(f"   ✓ Chạy trọn vẹn 720 steps: Tiền Agent=${reward_agent:,.0f} vs Opp=${reward_opp:,.0f} ({elapsed:.2f}s)")


def test_latency():
    print("\n3. Đo độ trễ (per-step latency)...")
    import importlib.util
    spec = importlib.util.spec_from_file_location("sub_lat", str(_ROOT / "submission.py"))
    sub_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sub_mod)

    env = make("kaggriculture", configuration={"episodeSteps": 720, "seed": 10205})
    env.reset()
    
    latencies = []
    for step_idx in range(720):
        obs = env.state[0].observation
        t0 = time.perf_counter()
        act = sub_mod.agent(obs)
        dt = (time.perf_counter() - t0) * 1000.0  # ms
        latencies.append(dt)
        env.step([act, None])
        if env.done:
            break

    avg_lat = np.mean(latencies)
    p95_lat = np.percentile(latencies, 95)
    max_lat = np.max(latencies)
    print(f"   ✓ Per-step latency: Avg={avg_lat:.3f}ms | P95={p95_lat:.3f}ms | Max={max_lat:.3f}ms (Giới hạn: 1,000ms)")
    assert max_lat < 100.0, f"Max latency quá cao: {max_lat:.1f}ms!"


def test_benchmark_against_original_10_seeds():
    print("\n4. Đối chiếu 10 seeds: submission.py (qua file path) vs Planner dev...", flush=True)
    submission_path = str(_ROOT / "submission.py")
    seeds = [10205, 42, 100, 200, 300, 400, 500, 777, 1234, 2024]
    
    diffs = []
    print("   " + "-" * 65, flush=True)
    print(f"   {'Seed':<6} | {'Dev Planner':>12} | {'submission.py':>14} | {'Chênh lệch':>10} | {'Trạng thái':>10}", flush=True)
    print("   " + "-" * 65, flush=True)
    
    for s in seeds:
        # 1. Dev run
        p_dev = Planner(bootstrap_mode="goose_only")
        def dev_agent(obs, config=None):
            return p_dev.decide(obs)
        env1 = make("kaggriculture", configuration={"episodeSteps": 720, "seed": s})
        res1 = env1.run([dev_agent, "starter"])
        m1 = float(res1[-1][0].reward or 0)
        
        # 2. Submission file run
        env2 = make("kaggriculture", configuration={"episodeSteps": 720, "seed": s})
        res2 = env2.run([submission_path, "starter"])
        m2 = float(res2[-1][0].reward or 0)
        
        diff = abs(m1 - m2)
        diffs.append(diff)
        st = "KHỚP 100%" if diff == 0 else f"Lệch ${diff:,.0f}"
        print(f"   {s:<6} | ${m1:>11,.0f} | ${m2:>13,.0f} | ${diff:>9,.0f} | {st:>10}", flush=True)

    print("   " + "-" * 65, flush=True)
    assert all(d == 0 for d in diffs), "Có seed bị sai lệch giữa submission.py và dev planner!"
    print("   ✓ Toàn bộ 10/10 seeds khớp chính xác 100.0% ($0 chênh lệch)!", flush=True)


if __name__ == "__main__":
    test_submission_syntax_and_import()
    test_kaggle_environments_execution()
    test_latency()
    test_benchmark_against_original_10_seeds()
    print("\n" + "=" * 70, flush=True)
    print("🎉 TẤT CẢ CÁC BƯỚC KIỂM THỬ CHO SUBMISSION.PY ĐÃ THÀNH CÔNG RỰC RỠ!", flush=True)
    print("=" * 70, flush=True)
