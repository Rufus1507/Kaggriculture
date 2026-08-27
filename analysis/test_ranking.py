import sys
from pathlib import Path
_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

from kaggle_environments import make
from agent.state import GameState
from agent.livestock_manager import LivestockManager, ANIMAL_ROI_TABLE

env = make("kaggriculture", configuration={"episodeSteps": 720}, debug=False)
lm = LivestockManager()

lines = []

def agent(obs, config=None):
    state = GameState.from_obs(obs)
    if state.step == 0:
        ranked = lm.ranked_animals_by_roi(state, available_only=True)
        lines.append("Ranking tại Step 0 từ ranked_animals_by_roi:")
        for animal, ppd in ranked:
            roi = ANIMAL_ROI_TABLE[animal]
            mkt_price = state.market.prices.get(roi.product, roi.base_price)
            lines.append(f"  - {animal:5s}: PPD = ${ppd:.2f}/ngày | Product = {roi.product} (Market Price = ${mkt_price})")
    return {}

env.run([agent, "starter"])

with open("logs/ranking_step0.log", "w") as f:
    f.write("\n".join(lines))
