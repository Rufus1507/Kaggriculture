"""
tests/test_action_mask.py — Comprehensive Test Suite & Unit Test Matrix for Phase 3.

Covers full 30-item validation matrix:
1.  mask shape (len == 27, shape == (27,))
2.  mask dtype (bool for canonical, float32 for adapter)
3.  action IDs (0..26 contiguous)
4.  no duplicate IDs (27 unique enum values)
5.  encoder roundtrip (all 27 actions)
6.  invalid action ID handling (strict vs default)
7.  PLACE_COW without cow -> False
8.  PLACE_COW with cow -> True on empty Pasture/Shed
9.  PLACE_COW pasture occupied -> False
10. PICKUP_WHEAT without wheat -> False
11. PICKUP_WHEAT with wheat -> True at Shed
12. FEED without animal -> False
13. FEED without wheat -> False
14. FEED valid -> True
15. CARE without animal -> False
16. CARE already completed -> False
17. CARE valid -> True
18. HARVEST invalid (yield == 0) -> False
19. HARVEST valid (yield > 0) -> True
20. BUILD_PASTURE invalid (occupied/shed) -> False
21. BUILD_PASTURE valid (empty tile) -> True
22. DROP empty inventory -> False
23. DROP valid (items + at shed + shed not full) -> True
24. COLLECT_FERTILIZER invalid -> False
25. COLLECT_FERTILIZER valid -> True
26. deterministic mask (mask1 == mask2)
27. no illegal action enabled (boundary moves masked)
28. no all-False non-terminal state (PASS always True)
29. Expert trajectory validity (0% invalid expert actions)
30. Action frequency criteria & livestock chain (FEED > 0%, CARE > 0%, PICKUP > 0%, PLACE > 0%, sum ≈ 100%).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from kaggle_environments import make
from agent.planner import Planner
from rl.action_encoder import (
    Action,
    FARMER_ACTIONS,
    N_FARMER_ACTIONS,
    encode_action,
    decode_action,
    encode_farmer_action,
    decode_farmer_action,
    is_valid_action_id,
    get_action_name,
)
from rl.action_mask import (
    BOARD_SIZE,
    SHED_TILES_SET,
    get_action_mask,
    action_mask,
    masked_action_ids,
)


class TestActionMask(unittest.TestCase):
    """Full 30-item Unit & Integration Test Matrix for Action Space & Action Mask."""

    # 1. Mask shape
    def test_01_mask_shape(self):
        env = make("kaggriculture", configuration={"episodeSteps": 720, "seed": 42}, debug=False)
        state = env.reset()
        mask = get_action_mask(state[0].observation)
        self.assertEqual(len(mask), 27)
        self.assertEqual(mask.shape, (27,))

    # 2. Mask dtype
    def test_02_mask_dtype(self):
        env = make("kaggriculture", configuration={"episodeSteps": 720, "seed": 42}, debug=False)
        state = env.reset()
        obs = state[0].observation
        mask_bool = get_action_mask(obs)
        mask_float = action_mask(obs)
        self.assertEqual(mask_bool.dtype, bool)
        self.assertEqual(mask_float.dtype, np.float32)

    # 3. Action IDs contiguous
    def test_03_action_ids(self):
        expected_ids = list(range(27))
        actual_ids = [a.value for a in Action]
        self.assertEqual(actual_ids, expected_ids)

    # 4. No duplicate IDs
    def test_04_no_duplicate_ids(self):
        values = [a.value for a in Action]
        self.assertEqual(len(values), len(set(values)))
        self.assertEqual(len(Action), 27)

    # 5. Encoder roundtrip for all 27 actions
    def test_05_encoder_roundtrip(self):
        self.assertEqual(N_FARMER_ACTIONS, 27)
        for act_id in range(N_FARMER_ACTIONS):
            canonical = FARMER_ACTIONS[act_id]
            enc = encode_action(canonical)
            self.assertEqual(enc, act_id)
            dec = decode_action(enc)
            self.assertEqual(dec, canonical)
            self.assertTrue(is_valid_action_id(act_id))

    # 6. Invalid action ID handling
    def test_06_invalid_action_id(self):
        self.assertFalse(is_valid_action_id(-1))
        self.assertFalse(is_valid_action_id(999999))
        self.assertEqual(decode_action(999999, strict=False), ["PASS"])
        with self.assertRaises(ValueError):
            decode_action(999999, strict=True)

    # 7. PLACE_COW without cow
    def test_07_place_cow_without_cow(self):
        mock_state = {
            "farms": [{"farmer": [0, 0], "tiles": [[{"kind": "PASTURE"} if (x == 0 and y == 0) else None for x in range(10)] for y in range(10)]}],
            "private": {"inventories": [{"WHEAT": 2}], "shed": {"COW": 1}},
        }
        mask = get_action_mask(mock_state)
        self.assertFalse(mask[int(Action.PLACE_COW)])

    # 8. PLACE_COW with cow on empty pasture / shed
    def test_08_place_cow_with_cow(self):
        mock_state = {
            "farms": [{"farmer": [0, 0], "tiles": [[{"kind": "PASTURE"} if (x == 0 and y == 0) else None for x in range(10)] for y in range(10)]}],
            "private": {"inventories": [{"COW": 1}], "shed": {}},
        }
        mask = get_action_mask(mock_state)
        self.assertTrue(mask[int(Action.PLACE_COW)])

    # 9. PLACE_COW pasture occupied
    def test_09_place_cow_pasture_occupied(self):
        mock_state = {
            "farms": [{"farmer": [0, 0], "tiles": [[{"kind": "PASTURE", "animal": "SHEEP"} if (x == 0 and y == 0) else None for x in range(10)] for y in range(10)]}],
            "private": {"inventories": [{"COW": 1}], "shed": {}},
        }
        mask = get_action_mask(mock_state)
        self.assertFalse(mask[int(Action.PLACE_COW)])

    # 10. PICKUP_WHEAT without wheat
    def test_10_pickup_wheat_without_wheat(self):
        mock_state = {
            "farms": [{"farmer": [4, 4], "tiles": [[None]*10 for _ in range(10)]}],
            "private": {"inventories": [{}], "shed": {"WHEAT": 0, "CARROT": 5}},
        }
        mask = get_action_mask(mock_state)
        self.assertFalse(mask[int(Action.PICKUP_WHEAT)])

    # 11. PICKUP_WHEAT with wheat at shed
    def test_11_pickup_wheat_with_wheat(self):
        mock_state = {
            "farms": [{"farmer": [4, 4], "tiles": [[None]*10 for _ in range(10)]}],
            "private": {"inventories": [{}], "shed": {"WHEAT": 10}},
        }
        mask = get_action_mask(mock_state)
        self.assertTrue(mask[int(Action.PICKUP_WHEAT)])

    # 12. FEED without animal
    def test_12_feed_without_animal(self):
        mock_state = {
            "farms": [{"farmer": [1, 1], "tiles": [[None]*10 for _ in range(10)]}],
            "private": {"inventories": [{"WHEAT": 5}]},
        }
        self.assertFalse(get_action_mask(mock_state)[int(Action.FEED)])

    # 13. FEED without wheat
    def test_13_feed_without_wheat(self):
        mock_state = {
            "farms": [{"farmer": [1, 1], "tiles": [[{"kind": "PASTURE", "animal": "COW", "fed_today": False} if (x == 1 and y == 1) else None for x in range(10)] for y in range(10)]}],
            "private": {"inventories": [{}]},
        }
        self.assertFalse(get_action_mask(mock_state)[int(Action.FEED)])

    # 14. FEED valid
    def test_14_feed_valid(self):
        mock_state = {
            "farms": [{"farmer": [1, 1], "tiles": [[{"kind": "PASTURE", "animal": "COW", "fed_today": False} if (x == 1 and y == 1) else None for x in range(10)] for y in range(10)]}],
            "private": {"inventories": [{"WHEAT": 2}]},
        }
        self.assertTrue(get_action_mask(mock_state)[int(Action.FEED)])

    # 15. CARE without animal
    def test_15_care_without_animal(self):
        mock_state = {
            "farms": [{"farmer": [1, 1], "tiles": [[None]*10 for _ in range(10)]}],
            "private": {"inventories": [{}]},
        }
        self.assertFalse(get_action_mask(mock_state)[int(Action.CARE)])

    # 16. CARE already completed
    def test_16_care_already_completed(self):
        mock_state = {
            "farms": [{"farmer": [1, 1], "tiles": [[{"kind": "COOP", "animal": "GOOSE", "cared_today": True} if (x == 1 and y == 1) else None for x in range(10)] for y in range(10)]}],
            "private": {"inventories": [{}]},
        }
        self.assertFalse(get_action_mask(mock_state)[int(Action.CARE)])

    # 17. CARE valid
    def test_17_care_valid(self):
        mock_state = {
            "farms": [{"farmer": [1, 1], "tiles": [[{"kind": "COOP", "animal": "GOOSE", "cared_today": False} if (x == 1 and y == 1) else None for x in range(10)] for y in range(10)]}],
            "private": {"inventories": [{}]},
        }
        self.assertTrue(get_action_mask(mock_state)[int(Action.CARE)])

    # 18. HARVEST invalid (yield == 0)
    def test_18_harvest_invalid(self):
        mock_state = {
            "farms": [{"farmer": [0, 1], "tiles": [[{"kind": "PLANT", "crop": "WHEAT", "yield_units": 0} if (x == 0 and y == 1) else None for x in range(10)] for y in range(10)]}],
            "private": {"inventories": [{}]},
        }
        self.assertFalse(get_action_mask(mock_state)[int(Action.HARVEST)])

    # 19. HARVEST valid (yield > 0)
    def test_19_harvest_valid(self):
        mock_state = {
            "farms": [{"farmer": [0, 1], "tiles": [[{"kind": "PLANT", "crop": "WHEAT", "yield_units": 3} if (x == 0 and y == 1) else None for x in range(10)] for y in range(10)]}],
            "private": {"inventories": [{}]},
        }
        self.assertTrue(get_action_mask(mock_state)[int(Action.HARVEST)])

    # 20. BUILD_PASTURE invalid (occupied tile or shed tile)
    def test_20_build_pasture_invalid(self):
        # Occupied by plant
        mock_occ = {
            "farms": [{"farmer": [0, 1], "tiles": [[{"kind": "PLANT"} if (x == 0 and y == 1) else None for x in range(10)] for y in range(10)]}],
            "private": {"inventories": [{}]},
        }
        self.assertFalse(get_action_mask(mock_occ)[int(Action.BUILD_PASTURE)])

        # On shed access tile
        mock_shed = {
            "farms": [{"farmer": [4, 4], "tiles": [[None]*10 for _ in range(10)]}],
            "private": {"inventories": [{}]},
        }
        self.assertFalse(get_action_mask(mock_shed)[int(Action.BUILD_PASTURE)])

    # 21. BUILD_PASTURE valid (empty tile)
    def test_21_build_pasture_valid(self):
        mock_empty = {
            "farms": [{"farmer": [0, 0], "tiles": [[None]*10 for _ in range(10)]}],
            "private": {"inventories": [{}]},
        }
        self.assertTrue(get_action_mask(mock_empty)[int(Action.BUILD_PASTURE)])

    # 22. DROP empty inventory
    def test_22_drop_empty_inventory(self):
        mock_state = {
            "farms": [{"farmer": [4, 4], "tiles": [[None]*10 for _ in range(10)]}],
            "private": {"inventories": [{}], "shed": {}},
        }
        self.assertFalse(get_action_mask(mock_state)[int(Action.DROP)])

    # 23. DROP valid
    def test_23_drop_valid(self):
        mock_state = {
            "farms": [{"farmer": [4, 4], "tiles": [[None]*10 for _ in range(10)]}],
            "private": {"inventories": [{"WHEAT": 3}], "shed": {}},
        }
        self.assertTrue(get_action_mask(mock_state)[int(Action.DROP)])

    # 24. COLLECT_FERTILIZER invalid
    def test_24_collect_fertilizer_invalid(self):
        mock_state = {
            "farms": [{"farmer": [1, 1], "tiles": [[{"kind": "COOP", "animal": "GOOSE", "fertilizer_available": False} if (x == 1 and y == 1) else None for x in range(10)] for y in range(10)]}],
            "private": {"inventories": [{}]},
        }
        self.assertFalse(get_action_mask(mock_state)[int(Action.COLLECT_FERTILIZER)])

    # 25. COLLECT_FERTILIZER valid
    def test_25_collect_fertilizer_valid(self):
        mock_state = {
            "farms": [{"farmer": [1, 1], "tiles": [[{"kind": "COOP", "animal": "GOOSE", "fertilizer_available": True} if (x == 1 and y == 1) else None for x in range(10)] for y in range(10)]}],
            "private": {"inventories": [{}]},
        }
        self.assertTrue(get_action_mask(mock_state)[int(Action.COLLECT_FERTILIZER)])

    # 26. Deterministic mask
    def test_26_deterministic_mask(self):
        env = make("kaggriculture", configuration={"episodeSteps": 720, "seed": 777}, debug=False)
        state = env.reset()
        obs = state[0].observation
        mask1 = get_action_mask(obs)
        mask2 = get_action_mask(obs)
        np.testing.assert_array_equal(mask1, mask2)

    # 27. No illegal action enabled (boundary check)
    def test_27_no_illegal_action_enabled(self):
        # Farmer at (0, 0) -> NORTH and WEST are outside the board
        mock_corner = {
            "farms": [{"farmer": [0, 0], "tiles": [[None]*10 for _ in range(10)]}],
            "private": {"inventories": [{}]},
        }
        mask = get_action_mask(mock_corner)
        self.assertFalse(mask[int(Action.NORTH)])
        self.assertFalse(mask[int(Action.WEST)])
        self.assertTrue(mask[int(Action.SOUTH)])
        self.assertTrue(mask[int(Action.EAST)])

    # 28. No all-False non-terminal state
    def test_28_no_all_false_non_terminal(self):
        env = make("kaggriculture", configuration={"episodeSteps": 720, "seed": 100}, debug=False)
        state = env.reset()
        mask = get_action_mask(state[0].observation)
        self.assertTrue(mask.any(), "Non-terminal state must have at least one legal action")
        self.assertTrue(mask[int(Action.PASS)], "PASS must always be legal")

    # 29 & 30. Expert Trajectory Validation & Action Frequency
    def test_29_and_30_expert_trajectory_and_frequency(self):
        """
        Test 29 & 30:
        - 0% expert actions masked out across episodes.
        - FEED > 0%, CARE > 0%, PICKUP > 0%, PLACE > 0%.
        - Action frequencies sum to ~100%.
        """
        SEEDS = [10002, 10009]
        total_steps = 0
        rejected_actions = []
        action_counts = {i: 0 for i in range(N_FARMER_ACTIONS)}

        for seed in SEEDS:
            planner = Planner(bootstrap_mode="goose_only")
            env = make("kaggriculture", configuration={"episodeSteps": 720, "seed": seed}, debug=False)
            state = env.reset()

            for step_idx in range(720):
                obs0 = state[0].observation
                mask = get_action_mask(obs0, player_idx=0)

                plan = planner.decide(obs0)
                farmer_act = plan.get("farmer", ["PASS"])
                market_orders = plan.get("market", [])

                act_id = encode_action(farmer_act)

                # Validation: Expert action must NEVER be masked out
                if not mask[act_id]:
                    rejected_actions.append({
                        "seed": seed,
                        "step": step_idx,
                        "action": farmer_act,
                        "act_id": act_id,
                        "act_name": get_action_name(act_id),
                        "farmer_pos": obs0.farms[0]["farmer"],
                    })

                action_counts[act_id] += 1
                total_steps += 1

                state = env.step([{"farmer": farmer_act, "hands": [], "market": market_orders}, ["PASS"]])
                if env.done:
                    break

        # Test 29: 0 rejected actions
        self.assertEqual(len(rejected_actions), 0, f"Expert actions rejected by mask: {rejected_actions[:5]}")

        # Test 30: Frequencies
        total = max(1, total_steps)
        rates = {get_action_name(i): (action_counts[i] / total) * 100 for i in range(N_FARMER_ACTIONS)}

        feed_freq = rates["FEED"]
        care_freq = rates["CARE"]
        pickup_freq = rates["PICKUP_WHEAT"] + rates["PICKUP_GOOSE"] + rates["PICKUP_COW"] + rates["PICKUP_SHEEP"]
        place_freq = rates["PLACE_GOOSE"] + rates["PLACE_COW"] + rates["PLACE_SHEEP"]

        self.assertGreater(feed_freq, 0.0, "FEED frequency must be > 0%")
        self.assertGreater(care_freq, 0.0, "CARE frequency must be > 0%")
        self.assertGreater(pickup_freq, 0.0, "PICKUP frequency must be > 0%")
        self.assertGreater(place_freq, 0.0, "PLACE frequency must be > 0%")

        # Frequency consistency: sum of all individual action percentages must equal 100.0%
        sum_rates = sum(rates.values())
        self.assertAlmostEqual(sum_rates, 100.0, places=2, msg=f"Action frequencies sum ({sum_rates}) != 100.0%")


if __name__ == "__main__":
    unittest.main(verbosity=2)
