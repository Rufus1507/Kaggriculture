import sys
from pathlib import Path
_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

from kaggle_environments import make
from agent.state import GameState
from agent.economic_model import EconomicModel

env = make("kaggriculture", configuration={"episodeSteps": 720}, debug=False)
trainer = env.train([None, "starter"])
obs = trainer.reset()

state = GameState.from_obs(obs)
em = EconomicModel()

print(f"Step: {state.step}, Day: {state.day}, Days left: {state.days_left}")
print(f"Money: ${state.money}")

shadow = em._shadow_price_per_turn(state)
print(f"\nShadow price/turn = ${shadow:.4f}")
print()

print("=== ANIMAL Composite Score v1 vs v2 tại Step 0 ===")
for animal in ['GOOSE', 'COW', 'SHEEP']:
    opt_v1 = em.evaluate_animal(animal, state)
    opt_v2 = em.evaluate_animal_v2(animal, state)
    print(f"[{animal}]")
    print(f"  v1 Score   : ${opt_v1.composite_score:+.4f} (PPD=${opt_v1.profit_per_day:.2f})")
    print(f"  v2 TotalCap: ${opt_v2.total_upfront_capital:.0f} (Cost=${opt_v2.cost:.0f} + Struct=${opt_v2.structure_cost:.0f})")
    print(f"  v2 RawPPD  : ${opt_v2.profit_per_day:+.2f} | AdjPPD=${opt_v2.adjusted_ppd:+.2f}")
    print(f"  v2 TurnCost: -${opt_v2.turn_cost_per_day:.4f}")
    print(f"  v2 CapOpp  : -${opt_v2.capital_opportunity_cost:.4f}")
    print(f"  v2 Compound: +${opt_v2.compounding_bonus:.4f}")
    print(f"  v2 WaterRisk: -${opt_v2.watering_risk_penalty:.4f}")
    print(f"  v2 SCORE   : ${opt_v2.composite_score_v2:+.4f}")
    print()

print("=== XẾP HẠNG ANIMAL THEO V2 ===")
ranked_v2 = em.ranked_animals_composite_v2(state, available_only=True)
for a, s in ranked_v2:
    print(f"  {a}: ${s:+.4f}")
