"""
Điều tra chính xác divergence ở step 161: P2 quyết định bán WHEAT còn P1 không.
Tìm hiểu lý do: smart_sell logic có bị thay đổi không?
"""
import sys
from pathlib import Path
_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

from kaggle_environments import make
from agent.planner import Planner
from agent.state import GameState
from analysis.benchmark_3_variants import _make_goose_only_roi_buy

env1 = make("kaggriculture", configuration={"episodeSteps": 720}, debug=False)
env2 = make("kaggriculture", configuration={"episodeSteps": 720}, debug=False)

p1 = Planner()
_make_goose_only_roi_buy(p1)
p2 = Planner(bootstrap_mode="goose_only")

obs1 = env1.reset()[0].observation
obs2 = env2.reset()[0].observation

for step in range(161):
    act1 = p1.decide(obs1)
    act2 = p2.decide(obs2)
    res1 = env1.step([act1, "starter"])
    res2 = env2.step([act2, "starter"])
    obs1 = res1[0].observation
    obs2 = res2[0].observation

# At step 161
state1 = GameState.from_obs(obs1)
state2 = GameState.from_obs(obs2)

print(f"Step 161:")
print(f"P1 money=${state1.money:.2f}, P2 money=${state2.money:.2f}")
print(f"P1 shed: {dict((k,v) for k,v in state1.private.shed.items() if v > 0)}")
print(f"P2 shed: {dict((k,v) for k,v in state2.private.shed.items() if v > 0)}")
print(f"P1 market prices WHEAT: {state1.market.prices.get('WHEAT', 'N/A')}")
print(f"P2 market prices WHEAT: {state2.market.prices.get('WHEAT', 'N/A')}")

# Check sell decision for each
sell1 = p1._smart_sell_orders(state1)
sell2 = p2._smart_sell_orders(state2)
print(f"\nP1 smart_sell: {sell1}")
print(f"P2 smart_sell: {sell2}")

# Check price tracker should_sell_now
print(f"\nP1 should_sell_now WHEAT: {p1.price_tracker.should_sell_now('WHEAT', state1)}")
print(f"P2 should_sell_now WHEAT: {p2.price_tracker.should_sell_now('WHEAT', state2)}")

# Check price history
print(f"\nP1 price history WHEAT: {p1.price_tracker._history.get('WHEAT', [])[-10:]}")
print(f"P2 price history WHEAT: {p2.price_tracker._history.get('WHEAT', [])[-10:]}")

# Market prices from beginning
print(f"\nP1 price trend: {p1.price_tracker.get_trend('WHEAT')}")
print(f"P2 price trend: {p2.price_tracker.get_trend('WHEAT')}")
