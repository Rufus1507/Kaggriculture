import sys
from pathlib import Path
_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

from kaggle_environments import make
from agent.state import GameState
from agent.economic_model import EconomicModel
from agent.livestock_manager import LivestockManager

env = make("kaggriculture", configuration={"episodeSteps": 720}, debug=False)
trainer = env.train([None, "starter"])
obs = trainer.reset()

state = GameState.from_obs(obs)
em = EconomicModel()
lm = LivestockManager()

print(f"Step: {state.step}, Day: {state.day}, Days left: {state.days_left}")
print(f"Money: ${state.money}")

shadow = em._shadow_price_per_turn(state)
print(f"\nShadow price/turn = ${shadow:.4f}")
print()

print("=== ANIMAL composite scores tại Step 0 ===")
for animal in ['GOOSE', 'COW', 'SHEEP']:
    opt = em.evaluate_animal(animal, state)
    print(f"  {animal:<8}: PPD=${opt.profit_per_day:.3f} | adj_ppd=${opt.adjusted_ppd:.3f} | turn_cost=${opt.turn_cost_per_day:.4f} | SCORE=${opt.composite_score:.4f}")

print()
ranked = lm.ranked_animals_by_roi(state, available_only=True, use_composite=True)
print("=== ranked_animals_by_roi (composite=True) ===")
for a, s in ranked:
    print(f"  {a}: ${s:.4f}")

ranked_ppd = lm.ranked_animals_by_roi(state, available_only=True, use_composite=False)
print()
print("=== ranked_animals_by_roi (composite=False / PPD) ===")
for a, s in ranked_ppd:
    print(f"  {a}: ${s:.4f}")

print()
ranked_all = em.ranked_investments(state, viable_only=True)
print("=== ranked_investments (all assets, composite score) ===")
for opt in ranked_all[:8]:
    print(f"  {opt.asset_type:<10} {opt.name:<12}: SCORE=${opt.composite_score:.4f} (PPD=${opt.profit_per_day:.3f})")
