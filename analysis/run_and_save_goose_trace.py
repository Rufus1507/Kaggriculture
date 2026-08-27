"""
analysis/run_and_save_goose_trace.py
"""

import sys
from pathlib import Path
_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

from kaggle_environments import make
from agent.planner import Planner
from agent.state import GameState

planner = Planner()
env = make('kaggriculture', configuration={'episodeSteps': 720}, debug=False)

logs = []

def v2_agent(obs, config=None):
    action = planner.decide(obs)
    state = GameState.from_obs(obs)
    farmer_act = action.get('farmer', ['PASS'])
    market_act = action.get('market', [])
    shed = dict(state.private.shed)
    inv = dict(state.private.farmer_inventory())
    animal_tiles = [(p, t.kind, t.animal) for p, t in state.my_farm.animal_positions()]
    
    # Check if relevant
    is_rel = False
    if any(kw in str(farmer_act) for kw in ['COOP', 'PASTURE', 'GOOSE', 'BUILD', 'PLACE', 'PICKUP']):
        is_rel = True
    if any(kw in str(market_act) for kw in ['GOOSE', 'BUY_ANIMAL']):
        is_rel = True
    if "GOOSE" in shed or "GOOSE" in inv:
        is_rel = True
    if len(animal_tiles) > 0:
        is_rel = True
    if state.step < 10:
        is_rel = True

    if is_rel:
        line = f"Step {state.step:3d} (Day {state.day:2d}.{state.hour:2d}) | Pos={state.farmer_pos} | Act={farmer_act} | Mkt={market_act} | Shed={shed} | Inv={inv} | AnimalTiles={animal_tiles}"
        logs.append(line)
    return action

env.run([v2_agent, 'starter'])

with open('logs/goose_trace_after_fix.log', 'w') as f:
    f.write('\n'.join(logs))

print(f"Recorded {len(logs)} lines.")
