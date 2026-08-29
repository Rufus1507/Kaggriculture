"""
Kiểm tra xem benchmark_3 Variant A patch có khác với planner.py không
về thứ tự market orders (wheat_buy_orders_for_feed).

Lưu ý: benchmark_3 chỉ patch _roi_buy_animal_orders (monkey-patch).
Planner._plan() gọi thêm: wheat_buy_orders_for_feed TRƯỚC khi gọi _roi_buy_animal_orders.
Đây có thể là lý do market[0] của P2 là SELL còn P1 không có.

NHƯNG WAIT: cả hai đều gọi _plan() từ Planner. _make_goose_only_roi_buy chỉ patch
_roi_buy_animal_orders. Còn _plan() vẫn gọi các bước khác y hệt.

Điều kỳ lạ: P1 ở step 161 KHÔNG sell nhưng smart_sell trả về [SELL WHEAT 3].
Hãy check lại: find_exact_divergence.py nói P1 farmer=SOUTH market=[]
nhưng debug_step161_sell.py tính smart_sell của P1 là [SELL WHEAT 3]

=> Có thể step 161 là lần chạy KHÁC nhau. debug_step96 chạy env1/env2 SONG SONG
   còn find_exact_divergence chạy TUẦN TỰ với 2 env riêng biệt.

Kiểm tra lại: Giá WHEAT ở step 161 của P1 là 29, P2 là 30.
=> MÔI TRƯỜNG CÓ STOCHASTICITY trong giá cả!
"""
import sys
from pathlib import Path
_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

from kaggle_environments import make
from agent.planner import Planner

# Chạy Variant A (planner.py bootstrap_mode=goose_only) 5 lần: luôn y hệt nhau
print("=== Test P2 (planner.py) x5 episodes ===")
results = []
for i in range(5):
    env = make("kaggriculture", configuration={"episodeSteps": 720}, debug=False)
    p = Planner(bootstrap_mode="goose_only")
    res = env.run([lambda obs, cfg, _p=p: _p.decide(obs), "starter"])
    m = res[-1][0].observation.farms[0].money
    results.append(m)
    print(f"  Run {i+1}: ${m:.2f}")
print(f"  Avg: ${sum(results)/len(results):.2f}")
print(f"  All same: {len(set(results)) == 1}")

# Chạy P1 (benchmark_3 patch) x5 episodes
print("\n=== Test P1 (benchmark_3 patch) x5 episodes ===")
from analysis.benchmark_3_variants import _make_goose_only_roi_buy
results_p1 = []
for i in range(5):
    env = make("kaggriculture", configuration={"episodeSteps": 720}, debug=False)
    p = Planner()
    _make_goose_only_roi_buy(p)
    res = env.run([lambda obs, cfg, _p=p: _p.decide(obs), "starter"])
    m = res[-1][0].observation.farms[0].money
    results_p1.append(m)
    print(f"  Run {i+1}: ${m:.2f}")
print(f"  Avg: ${sum(results_p1)/len(results_p1):.2f}")
print(f"  All same: {len(set(results_p1)) == 1}")

# Test market price randomness: in ra giá WHEAT ở step đầu của nhiều runs
print("\n=== WHEAT price at step 0 across 5 fresh envs ===")
for i in range(5):
    env = make("kaggriculture", configuration={"episodeSteps": 720}, debug=False)
    obs = env.reset()[0].observation
    price = obs.markets[0].prices[0]  # index 0 = WHEAT hoặc first item
    print(f"  Env {i+1}: first market price = {price}")
