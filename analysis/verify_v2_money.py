"""
analysis/verify_v2_money.py — Xác minh chi tiết bảng cân đối thu-chi của Agent v2 trong 1 episode.
"""

import sys
from pathlib import Path
_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

from kaggle_environments import make
from agent.planner import Planner
from agent.state import GameState

def verify_episode():
    planner = Planner()
    env = make("kaggriculture", configuration={"episodeSteps": 720}, debug=False)

    transactions = []
    prev_money = 3000.0
    starting_money = 3000.0

    total_spent_seeds = 0.0
    total_spent_animals = 0.0
    total_spent_wheat = 0.0
    total_spent_land = 0.0
    total_revenue_crops = 0.0
    total_revenue_livestock = 0.0

    crop_names = {"WHEAT", "CARROT", "TOMATO", "STRAWBERRY", "MELON"}
    animal_names = {"GOOSE", "COW", "SHEEP"}
    livestock_products = {"EGG", "MILK", "WOOL"}

    def v2_agent(obs, config=None):
        nonlocal prev_money, total_spent_seeds, total_spent_animals, total_spent_wheat, total_spent_land, total_revenue_crops, total_revenue_livestock
        state = GameState.from_obs(obs)
        cur_money = state.money

        # Track money change from previous step
        diff = cur_money - prev_money
        if abs(diff) > 0.001:
            step = state.step
            day = state.day
            hour = state.hour
            transactions.append({
                "step": step,
                "day": day,
                "hour": hour,
                "prev_money": prev_money,
                "cur_money": cur_money,
                "diff": diff,
                "note": "Income" if diff > 0 else "Expense"
            })

        prev_money = cur_money
        action = planner.decide(obs)
        return action

    result = env.run([v2_agent, "starter"])
    final_step = result[-1]
    final_reward = final_step[0].reward
    final_obs = final_step[0].observation
    final_farm = final_obs.farms[0] if hasattr(final_obs, "farms") else final_obs["farms"][0]
    final_money = float(final_farm.money if hasattr(final_farm, "money") else final_farm["money"])

    print("=" * 70)
    print("XÁC MINH CHI TIẾT TÀI CHÍNH AGENT V2")
    print("=" * 70)
    print(f"Starting Money: ${starting_money:.2f}")
    print(f"Final Money (Game Engine obs): ${final_money:.2f}")
    print(f"Final Reward (Game Engine reward): ${final_reward:.2f}")
    print("\n--- CÁC GIAO DỊCH THAY ĐỔI TIỀN TRONG EPISODE ---")

    total_income = 0.0
    total_expense = 0.0

    for t in transactions:
        sign = "+" if t["diff"] > 0 else "-"
        print(f"Step {t['step']:>3} (Day {t['day']:>2}.{t['hour']:<2}): {sign}${abs(t['diff']):>7.2f} | Money: ${t['prev_money']:>8.2f} -> ${t['cur_money']:>8.2f} ({t['note']})")
        if t["diff"] > 0:
            total_income += t["diff"]
        else:
            total_expense += abs(t["diff"])

    print("\n--- BẢNG CÂN ĐỐI THU - CHI ---")
    print(f"1. Vốn ban đầu        : ${starting_money:>10.2f}")
    print(f"2. Tổng Thu (Income)  : ${total_income:>10.2f}")
    print(f"3. Tổng Chi (Expense) : ${total_expense:>10.2f}")
    calculated_final = starting_money + total_income - total_expense
    print(f"4. Tiền tính toán     : ${calculated_final:>10.2f}")
    print(f"5. Tiền game engine   : ${final_money:>10.2f}")
    diff_check = abs(calculated_final - final_money)
    print(f"-> Chênh lệch         : ${diff_check:>10.2f} ({'KHỚP TUYỆT ĐỐI' if diff_check < 0.01 else 'CÓ LỖI'})")

    print("\n--- CHI TIẾT CÁC LẦN THU HOẠCH & BÁN HÀNG ---")
    # Phân tích từng lần bán
    # Check replay / market transactions
    for step_idx, step_data in enumerate(result):
        p0 = step_data[0]
        act = p0.action
        if act and "market" in act and act["market"]:
            # Check market orders sent
            pass

    return diff_check < 0.01

if __name__ == "__main__":
    verify_episode()
