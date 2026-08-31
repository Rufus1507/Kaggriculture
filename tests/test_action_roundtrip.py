"""
tests/test_action_roundtrip.py — Action encoding and decoding roundtrip verification.

Verifies:
Structured Action -> encode_farmer_action() -> ID -> decode_farmer_action() -> Structured Action
Preserves exact semantics across:
1. Movement: NORTH, SOUTH, EAST, WEST
2. Crop: PLANT (WHEAT, CARROT, TOMATO, STRAWBERRY, MELON), WATER, FERTILIZE, HARVEST, DIG, PASS
3. Livestock: BUILD_COOP, BUILD_PASTURE, CARE, FEED, COLLECT_FERTILIZER
4. Inventory: DROP, PICKUP (WHEAT, GOOSE, COW, SHEEP), PLACE (GOOSE, COW, SHEEP)
5. Fallback/Default handling: invalid/unknown actions map cleanly to PASS (ID=4).
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from rl.action_encoder import (
    FARMER_ACTIONS,
    N_FARMER_ACTIONS,
    decode_farmer_action,
    encode_farmer_action,
)


class TestActionRoundtrip(unittest.TestCase):
    """Test action encoder / decoder roundtrip and semantics."""

    def test_all_defined_actions_roundtrip(self):
        """Every defined action in FARMER_ACTIONS must roundtrip to its exact representation."""
        self.assertGreater(N_FARMER_ACTIONS, 0)
        self.assertEqual(len(FARMER_ACTIONS), N_FARMER_ACTIONS)

        for action_id in range(N_FARMER_ACTIONS):
            orig_action = FARMER_ACTIONS[action_id]
            # 1. Action -> ID
            encoded_id = encode_farmer_action(orig_action)
            self.assertEqual(
                encoded_id, action_id,
                f"Action {orig_action} encoded to {encoded_id} instead of {action_id}"
            )
            # 2. ID -> Action
            decoded_action = decode_farmer_action(encoded_id)
            self.assertEqual(
                decoded_action, orig_action,
                f"ID {encoded_id} decoded to {decoded_action} instead of {orig_action}"
            )

    def test_movement_actions(self):
        """Test movement directions."""
        moves = [["NORTH"], ["SOUTH"], ["EAST"], ["WEST"]]
        for m in moves:
            act_id = encode_farmer_action(m)
            decoded = decode_farmer_action(act_id)
            self.assertEqual(decoded, m)

    def test_crop_actions(self):
        """Test planting all crops, water, harvest, fertilize, dig, pass."""
        crop_cases = [
            ["PASS"],
            ["WATER"],
            ["HARVEST"],
            ["DIG"],
            ["FERTILIZE"],
            ["PLANT", "WHEAT"],
            ["PLANT", "CARROT"],
            ["PLANT", "TOMATO"],
            ["PLANT", "STRAWBERRY"],
            ["PLANT", "MELON"],
        ]
        for act in crop_cases:
            act_id = encode_farmer_action(act)
            decoded = decode_farmer_action(act_id)
            self.assertEqual(decoded, act, f"Failed roundtrip for {act}")

    def test_livestock_and_inventory_actions(self):
        """Test livestock and shed pickup/place actions."""
        livestock_cases = [
            ["BUILD_COOP"],
            ["BUILD_PASTURE"],
            ["CARE"],
            ["FEED"],
            ["COLLECT_FERTILIZER"],
            ["DROP"],
            ["PICKUP", "WHEAT"],
            ["PICKUP", "GOOSE"],
            ["PICKUP", "COW"],
            ["PICKUP", "SHEEP"],
            ["PLACE", "GOOSE"],
            ["PLACE", "COW"],
            ["PLACE", "SHEEP"],
        ]
        for act in livestock_cases:
            act_id = encode_farmer_action(act)
            decoded = decode_farmer_action(act_id)
            self.assertEqual(decoded, act, f"Failed roundtrip for {act}")

    def test_unknown_and_malformed_inputs_fallback_to_pass(self):
        """Unknown or malformed actions must gracefully default to PASS (ID=4)."""
        bad_inputs = [
            None,
            [],
            ["UNKNOWN_OP"],
            ["FLY_TO_MOON"],
            ["PLANT"],  # Missing crop name
            123,
            "NOT_A_LIST",
        ]
        pass_id = encode_farmer_action(["PASS"])
        self.assertEqual(pass_id, 4)

        for bad in bad_inputs:
            act_id = encode_farmer_action(bad)
            self.assertEqual(act_id, 4, f"Malformed input {bad} should encode to PASS (4), got {act_id}")
            decoded = decode_farmer_action(act_id)
            self.assertEqual(decoded, ["PASS"])

    def test_out_of_range_action_id_decodes_to_pass(self):
        """Out of range action IDs decode to PASS."""
        for invalid_id in [-1, 999, 10000]:
            decoded = decode_farmer_action(invalid_id)
            self.assertEqual(decoded, ["PASS"])


def main():
    suite = unittest.TestLoader().loadTestsFromTestCase(TestActionRoundtrip)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
