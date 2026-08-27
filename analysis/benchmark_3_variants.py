"""
analysis/benchmark_3_variants.py — So sánh 3 phương án ranking livestock bootstrap.

Variant A: GOOSE-only hardcode (heuristic cũ)
Variant B: ranked theo PPD thuần (COW bootstrap)
Variant C: ranked theo Composite Score (payback + turn-opportunity-cost)

Chạy 10 episodes mỗi variant × 2 opponents (starter + random).
"""
import sys
from pathlib import Path
_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

from kaggle_environments import make
from agent.planner import Planner
from agent.state import GameState
from agent.livestock_manager import ANIMAL_ROI_TABLE
from agent.economic_model import DEFAULT_PAYBACK_WEIGHT

def _make_goose_only_roi_buy(planner):
    """Variant A: nhánh 3 hardcode GOOSE (heuristic cũ)."""
    def patched(state, strategy):
        from agent.state import ANIMALS
        if state.days_left < 10:
            return []
        orders = []
        empty_coops = sum(1 for _, t in state.my_farm.animal_positions() if not t.animal and t.kind == "COOP")
        empty_pastures = sum(1 for _, t in state.my_farm.animal_positions() if not t.animal and t.kind == "PASTURE")
        goose_in_shed = state.private.shed.get("GOOSE", 0)
        cow_in_shed = state.private.shed.get("COW", 0)
        sheep_in_shed = state.private.shed.get("SHEEP", 0)
        inv = state.private.farmer_inventory()
        goose_in_inv = inv.get("GOOSE", 0)
        cow_in_inv = inv.get("COW", 0)
        sheep_in_inv = inv.get("SHEEP", 0)
        total_animals = sum(1 for _, t in state.my_farm.animal_positions() if t.animal)
        total_all = total_animals + goose_in_shed + cow_in_shed + sheep_in_shed + goose_in_inv + cow_in_inv + sheep_in_inv

        if total_all >= 2:
            return []

        if empty_coops > (goose_in_shed + goose_in_inv):
            roi = ANIMAL_ROI_TABLE["GOOSE"]
            if state.money - roi.cost > 300:
                return [["BUY_ANIMAL", "GOOSE", 1]]

        if empty_pastures > (cow_in_shed + sheep_in_shed + cow_in_inv + sheep_in_inv):
            ranked = planner.livestock_manager.ranked_animals_by_roi(state, available_only=True, use_composite=False)
            for animal, ppd in ranked:
                if ANIMALS[animal]["structure"] == "PASTURE" and ppd > 0:
                    roi = ANIMAL_ROI_TABLE[animal]
                    if state.money - roi.cost > 300:
                        return [["BUY_ANIMAL", animal, 1]]

        if total_animals < 2 and (goose_in_shed + cow_in_shed + sheep_in_shed + goose_in_inv + cow_in_inv + sheep_in_inv) == 0:
            empty_land = len(state.my_farm.empty_unlocked_positions())
            if empty_land >= 10 and state.money > 1200 and state.days_left >= 15:
                roi = ANIMAL_ROI_TABLE["GOOSE"]
                if state.money - roi.cost > 300:
                    return [["BUY_ANIMAL", "GOOSE", 1]]
        return []
    planner._roi_buy_animal_orders = patched


def _make_ppd_only_roi_buy(planner):
    """Variant B: nhánh 3 ranked theo PPD thuần."""
    def patched(state, strategy):
        from agent.state import ANIMALS
        if state.days_left < 10:
            return []
        orders = []
        empty_coops = sum(1 for _, t in state.my_farm.animal_positions() if not t.animal and t.kind == "COOP")
        empty_pastures = sum(1 for _, t in state.my_farm.animal_positions() if not t.animal and t.kind == "PASTURE")
        goose_in_shed = state.private.shed.get("GOOSE", 0)
        cow_in_shed = state.private.shed.get("COW", 0)
        sheep_in_shed = state.private.shed.get("SHEEP", 0)
        inv = state.private.farmer_inventory()
        goose_in_inv = inv.get("GOOSE", 0)
        cow_in_inv = inv.get("COW", 0)
        sheep_in_inv = inv.get("SHEEP", 0)
        total_animals = sum(1 for _, t in state.my_farm.animal_positions() if t.animal)
        total_all = total_animals + goose_in_shed + cow_in_shed + sheep_in_shed + goose_in_inv + cow_in_inv + sheep_in_inv

        if total_all >= 2:
            return []

        if empty_coops > (goose_in_shed + goose_in_inv):
            roi = ANIMAL_ROI_TABLE["GOOSE"]
            if state.money - roi.cost > 300:
                return [["BUY_ANIMAL", "GOOSE", 1]]

        if empty_pastures > (cow_in_shed + sheep_in_shed + cow_in_inv + sheep_in_inv):
            ranked = planner.livestock_manager.ranked_animals_by_roi(state, available_only=True, use_composite=False)
            for animal, ppd in ranked:
                if ANIMALS[animal]["structure"] == "PASTURE" and ppd > 0:
                    roi = ANIMAL_ROI_TABLE[animal]
                    if state.money - roi.cost > 300:
                        return [["BUY_ANIMAL", animal, 1]]

        if total_animals < 2 and (goose_in_shed + cow_in_shed + sheep_in_shed + goose_in_inv + cow_in_inv + sheep_in_inv) == 0:
            empty_land = len(state.my_farm.empty_unlocked_positions())
            if empty_land >= 10 and state.money > 1200 and state.days_left >= 15:
                ranked = planner.livestock_manager.ranked_animals_by_roi(state, available_only=True, use_composite=False)
                if ranked:
                    best_animal, best_ppd = ranked[0]
                    roi = ANIMAL_ROI_TABLE[best_animal]
                    if state.money - roi.cost > 300:
                        return [["BUY_ANIMAL", best_animal, 1]]
        return []
    planner._roi_buy_animal_orders = patched


def run_episodes(variant_name: str, opponent: str, n_eps: int, patcher=None):
    print(f"\n{'─'*60}")
    print(f"  {variant_name} vs {opponent} ({n_eps} episodes)")
    print(f"{'─'*60}")
    env = make("kaggriculture", configuration={"episodeSteps": 720}, debug=False)
    results = []
    for ep in range(n_eps):
        planner = Planner()
        if patcher:
            patcher(planner)

        def agent_fn(obs, config=None, _p=planner):
            return _p.decide(obs)

        res = env.run([agent_fn, opponent])
        final_money = res[-1][0].observation.farms[0].money
        opp_money = res[-1][1].observation.farms[1].money
        won = final_money > opp_money
        print(f"  Ep {ep+1:>2}: {'WIN ' if won else 'LOSE'} | Agent=${final_money:.0f} vs {opponent}=${opp_money:.0f}")
        results.append({"ep": ep + 1, "agent_money": final_money, "opp_money": opp_money, "won": won})

    avg = sum(r["agent_money"] for r in results) / len(results)
    wr = sum(1 for r in results if r["won"]) / len(results) * 100
    print(f"  => AVG Money = ${avg:.2f} | Win Rate = {wr:.1f}%")
    return results, avg, wr


if __name__ == "__main__":
    N_EPS = 10
    print("=" * 70)
    print("BENCHMARK 3 VARIANTS — LIVESTOCK BOOTSTRAP RANKING")
    print(f"{'='*70}")
    print(f"{'Variant A':25s}: GOOSE-only hardcode (heuristic cũ)")
    print(f"{'Variant B':25s}: ranked theo PPD thuần (COW bootstrap)")
    print(f"{'Variant C':25s}: ranked theo Composite Score (payback + turn-opp)")
    print(f"{'N episodes':25s}: {N_EPS} mỗi variant × 2 opponents (starter + random)")

    summary = {}

    for variant_name, patcher in [
        ("Variant A (GOOSE)", _make_goose_only_roi_buy),
        ("Variant B (PPD)", _make_ppd_only_roi_buy),
        ("Variant C (Composite)", None),
    ]:
        for opponent in ["starter", "random"]:
            results, avg, wr = run_episodes(variant_name, opponent, N_EPS, patcher)
            summary[(variant_name, opponent)] = (avg, wr)

    print("\n" + "=" * 70)
    print("BẢNG TỔNG HỢP KẾT QUẢ")
    print("=" * 70)
    print(f"{'Variant':<25} | {'vs starter':>18} | {'vs random':>18}")
    print(f"{'-'*25}-+-{'-'*18}-+-{'-'*18}")
    for vname in ["Variant A (GOOSE)", "Variant B (PPD)", "Variant C (Composite)"]:
        s_avg, s_wr = summary.get((vname, "starter"), (0, 0))
        r_avg, r_wr = summary.get((vname, "random"), (0, 0))
        print(f"  {vname:<23} | ${s_avg:>8.0f} ({s_wr:>5.1f}%)  | ${r_avg:>8.0f} ({r_wr:>5.1f}%)")
    print("=" * 70)
