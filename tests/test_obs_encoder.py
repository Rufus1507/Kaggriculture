"""
tests/test_obs_encoder.py — Comprehensive test suite for Observation Schema & Encoder.

Covers:
1. Exit Criteria:
   - Valid GameState -> tensor shape (558,), dtype float32.
   - 0% NaN, 0% Inf, 0% shape mismatch.
   - Strictly bounded in [0.0, 1.0].
2. Zero Numerical Divergence:
   - Exact bit-for-bit parity check against baseline encoding logic across multi-seed trajectories.
3. Schema Verification:
   - Contiguous blocks, no gaps/overlaps, total size == 558.
   - Helper validation and slice functions.
4. Roundtrip Decoding:
   - Structural decoding and debug metadata recovery.
5. Expert Dataset Compatibility:
   - Verification against data/bc_trajectories/expert_dataset.npz.
6. Checkpoint Compatibility:
   - Verified inference compatibility with pretrained/scaled checkpoints.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from kaggle_environments import make
from rl.obs_schema import (
    BOARD_SIZE,
    EPISODE_STEPS,
    N_DAYS,
    TOTAL_OBS_SIZE,
    OBS_SIZE,
    OBS_BLOCKS,
    BLOCK_MAP,
    CROP_NAMES,
    PRODUCT_NAMES,
    get_block,
    get_blocks_by_group,
    slice_block,
    validate_obs_vector,
    decode_obs_dict,
)
from rl.obs_encoder import encode_obs, decode_debug


# ─── Reference Legacy Encoder (for zero-diff parity verification) ─────────────

def _legacy_encode_obs_ref(obs: Any, player_idx: int = 0) -> np.ndarray:
    """Independent exact reference implementation of the legacy encoding logic."""
    vec = np.zeros(558, dtype=np.float32)
    ptr = 0

    step = getattr(obs, "step", 0) if not isinstance(obs, dict) else obs.get("step", 0)
    day = getattr(obs, "day", 0) if not isinstance(obs, dict) else obs.get("day", 0)
    farms = getattr(obs, "farms", []) if not isinstance(obs, dict) else obs.get("farms", [])
    market = getattr(obs, "market", {}) if not isinstance(obs, dict) else obs.get("market", {})
    private = getattr(obs, "private", {}) if not isinstance(obs, dict) else obs.get("private", {})

    if not isinstance(farms, list):
        farms = list(farms)
    my_farm = farms[player_idx] if len(farms) > player_idx else {}
    opp_farm = farms[1 - player_idx] if len(farms) > (1 - player_idx) else {}

    # [0] step
    vec[ptr] = max(0.0, min(1.0, step / 719.0))
    ptr += 1

    # [1] day
    vec[ptr] = max(0.0, min(1.0, day / 29.0))
    ptr += 1

    # [2-3] farmer position
    farmer_pos = my_farm.get("farmer", [4, 4]) if isinstance(my_farm, dict) else [4, 4]
    vec[ptr] = max(0.0, min(1.0, farmer_pos[0] / 9.0))
    vec[ptr + 1] = max(0.0, min(1.0, farmer_pos[1] / 9.0))
    ptr += 2

    # [4] money
    money = my_farm.get("money", 3000.0) if isinstance(my_farm, dict) else 3000.0
    vec[ptr] = max(0.0, min(1.0, float(money) / 20000.0))
    ptr += 1

    # [5-9] seeds
    seeds = private.get("seeds", {}) if isinstance(private, dict) else {}
    for crop in CROP_NAMES:
        vec[ptr] = max(0.0, min(1.0, seeds.get(crop, 0) / 20.0))
        ptr += 1

    # [10-18] shed
    shed = private.get("shed", {}) if isinstance(private, dict) else {}
    for prod in PRODUCT_NAMES:
        vec[ptr] = max(0.0, min(1.0, shed.get(prod, 0) / 100.0))
        ptr += 1

    # [19-27] prices
    prices = market.get("prices", {}) if isinstance(market, dict) else {}
    base_prices = {
        "WHEAT": 25, "CARROT": 35, "TOMATO": 60, "STRAWBERRY": 120, "MELON": 250,
        "EGG": 50, "MILK": 160, "WOOL": 200, "FERTILIZER": 100,
    }
    for prod in PRODUCT_NAMES:
        price = prices.get(prod, base_prices.get(prod, 50))
        vec[ptr] = max(0.0, min(1.0, float(price) / 800.0))
        ptr += 1

    # [28-36] trends (0.5 for flat)
    for prod in PRODUCT_NAMES:
        vec[ptr] = 0.5
        ptr += 1

    # [37-45] volatilities
    for prod in PRODUCT_NAMES:
        vec[ptr] = 0.0
        ptr += 1

    # [46-545] tiles
    tiles = my_farm.get("tiles", []) if isinstance(my_farm, dict) else []
    for y in range(10):
        row = tiles[y] if y < len(tiles) else []
        for x in range(10):
            base_ptr = ptr + (y * 10 + x) * 5
            tile = row[x] if x < len(row) else None
            if tile is None:
                vec[base_ptr:base_ptr + 5] = 0.0
                continue
            t = tile if isinstance(tile, dict) else (vars(tile) if hasattr(tile, "__dict__") else {})
            if tile == "LOCKED":
                vec[base_ptr] = 1.0 / 6.0
                continue
            kind = t.get("kind")
            if kind is None and "crop" not in t:
                vec[base_ptr] = 2.0 / 6.0
                continue
            if "animal" in t:
                vec[base_ptr] = 6.0 / 6.0
                an_id = {"GOOSE": 6, "COW": 7, "SHEEP": 8}.get(t.get("animal", ""), 0)
                vec[base_ptr + 1] = an_id / 8.0
                placed_day = t.get("placed_day", day)
                age = max(0, day - placed_day)
                vec[base_ptr + 2] = max(0.0, min(1.0, age / 30.0))
                vec[base_ptr + 3] = max(0.0, min(1.0, t.get("yield_units", 0) / 6.0))
                st = (0.5 if t.get("fed_today") else 0.0) + (0.25 if t.get("cared_today") else 0.0) + (0.25 if t.get("fertilizer_available") else 0.0)
                vec[base_ptr + 4] = max(0.0, min(1.0, st))
                continue
            if kind == "COOP":
                vec[base_ptr] = 3.0 / 6.0
                continue
            if kind == "PASTURE":
                vec[base_ptr] = 4.0 / 6.0
                continue
            if kind == "PLANT":
                vec[base_ptr] = 5.0 / 6.0
                cr_id = {"WHEAT": 1, "CARROT": 2, "TOMATO": 3, "STRAWBERRY": 4, "MELON": 5}.get(t.get("crop", ""), 0)
                vec[base_ptr + 1] = cr_id / 8.0
                planted_day = t.get("planted_day", day)
                age = max(0, day - planted_day)
                vec[base_ptr + 2] = max(0.0, min(1.0, age / 30.0))
                vec[base_ptr + 3] = max(0.0, min(1.0, t.get("yield_units", 0) / 6.0))
                vec[base_ptr + 4] = 1.0 if t.get("watered_today") else 0.0
                continue

    ptr += 500

    # [546-557] opp summary + signals
    opp_money = float(opp_farm.get("money", 3000.0) if isinstance(opp_farm, dict) else 3000.0)
    vec[ptr] = max(0.0, min(1.0, opp_money / 20000.0))
    ptr += 1

    opp_tiles = opp_farm.get("tiles", []) if isinstance(opp_farm, dict) else []
    n_plants = n_weeds = n_geese = n_cows = n_sheep = n_coops = n_pastures = 0
    for row in (opp_tiles or []):
        for tile in (row or []):
            if tile is None or tile == "LOCKED":
                continue
            t2 = tile if isinstance(tile, dict) else (vars(tile) if hasattr(tile, "__dict__") else {})
            k2 = t2.get("kind")
            if k2 == "PLANT":
                n_plants += 1
            elif k2 == "COOP":
                n_coops += 1
            elif k2 == "PASTURE":
                n_pastures += 1
            elif "animal" in t2:
                an = t2.get("animal")
                if an == "GOOSE":
                    n_geese += 1
                elif an == "COW":
                    n_cows += 1
                elif an == "SHEEP":
                    n_sheep += 1
            elif k2 is None and "crop" not in t2 and tile != "LOCKED":
                n_weeds += 1

    vec[ptr] = max(0.0, min(1.0, n_plants / 100.0))
    vec[ptr + 1] = max(0.0, min(1.0, n_weeds / 100.0))
    vec[ptr + 2] = max(0.0, min(1.0, n_geese / 20.0))
    vec[ptr + 3] = max(0.0, min(1.0, n_cows / 20.0))
    vec[ptr + 4] = max(0.0, min(1.0, n_sheep / 20.0))
    vec[ptr + 5] = max(0.0, min(1.0, n_coops / 20.0))
    vec[ptr + 6] = max(0.0, min(1.0, n_pastures / 20.0))
    ptr += 7

    invs = private.get("inventories", [{}]) if isinstance(private, dict) else [{}]
    farmer_inv = invs[0] if (isinstance(invs, list) and len(invs) > 0 and isinstance(invs[0], dict)) else {}
    shed_dict = private.get("shed", {}) if isinstance(private, dict) else {}

    vec[ptr] = 1.0 if farmer_inv.get("GOOSE", 0) > 0 else 0.0
    vec[ptr + 1] = 1.0 if (farmer_inv.get("COW", 0) > 0 or farmer_inv.get("SHEEP", 0) > 0) else 0.0
    vec[ptr + 2] = max(0.0, min(1.0, float(farmer_inv.get("WHEAT", 0)) / 5.0))
    shed_animals = float(shed_dict.get("GOOSE", 0) + shed_dict.get("COW", 0) + shed_dict.get("SHEEP", 0))
    vec[ptr + 3] = max(0.0, min(1.0, shed_animals / 5.0))
    ptr += 4

    assert ptr == 558
    return vec


# ─── Test Suite ───────────────────────────────────────────────────────────────

class TestObsEncoder(unittest.TestCase):
    """Test suite for observation schema integrity, numerical parity, and stability."""

    def test_schema_blocks_integrity(self):
        """Verify schema blocks are contiguous, non-overlapping, and sum to 558."""
        current_offset = 0
        total_dims = 0

        for block in OBS_BLOCKS:
            self.assertEqual(block.start, current_offset, f"Block '{block.name}' start mismatch")
            self.assertEqual(len(block.fields), block.size, f"Block '{block.name}' fields count != size")
            self.assertEqual(block.end, block.start + block.size)
            current_offset += block.size
            total_dims += block.size

        self.assertEqual(total_dims, TOTAL_OBS_SIZE)
        self.assertEqual(total_dims, 558)
        self.assertEqual(len(BLOCK_MAP), len(OBS_BLOCKS))

    def test_group_mapping(self):
        """Verify canonical 8-group retrieval."""
        groups = ["Time", "Labor", "Economy", "Farm", "Market", "Land", "Livestock", "Opponent"]
        for g in groups:
            blocks = get_blocks_by_group(g)
            self.assertGreater(len(blocks), 0, f"No blocks found for group '{g}'")

    def test_obs_contract_across_multiple_seeds(self):
        """Exit criteria test: shape == (558,), dtype float32, no NaN/Inf, [0.0, 1.0] range."""
        SEEDS = [42, 100, 777, 1234, 2024]
        for seed in SEEDS:
            env = make("kaggriculture", configuration={"episodeSteps": 720, "seed": seed}, debug=False)
            state = env.reset()
            obs_raw = state[0].observation

            vec = encode_obs(obs_raw, player_idx=0)

            # Contract tests
            self.assertEqual(vec.shape, (558,))
            self.assertEqual(vec.dtype, np.float32)
            self.assertFalse(np.isnan(vec).any(), f"NaN found in seed {seed}")
            self.assertFalse(np.isinf(vec).any(), f"Inf found in seed {seed}")
            self.assertGreaterEqual(float(np.min(vec)), 0.0)
            self.assertLessEqual(float(np.max(vec)), 1.0)

            # Validator test
            is_valid, issues = validate_obs_vector(vec)
            self.assertTrue(is_valid, f"Validation failed for seed {seed}: {issues}")

    def test_zero_numerical_divergence_vs_reference(self):
        """Verify 0.0 absolute difference between refactored encoder and reference across seeds."""
        SEEDS = [42, 100, 200, 300, 500, 777, 10205]
        for seed in SEEDS:
            env = make("kaggriculture", configuration={"episodeSteps": 720, "seed": seed}, debug=False)
            state = env.reset()

            for step_idx in range(20):
                obs0 = state[0].observation
                new_vec = encode_obs(obs0, player_idx=0)
                ref_vec = _legacy_encode_obs_ref(obs0, player_idx=0)

                max_diff = float(np.max(np.abs(new_vec - ref_vec)))
                self.assertEqual(
                    max_diff, 0.0,
                    f"Numerical divergence detected at seed {seed}, step {step_idx}: max_diff={max_diff}"
                )

                # Step environment
                state = env.step([["PASS"], ["PASS"]])
                if env.done:
                    break

    def test_roundtrip_decoding(self):
        """Verify structured decode_obs_dict and decode_debug recover accurate metadata."""
        env = make("kaggriculture", configuration={"episodeSteps": 720, "seed": 42}, debug=False)
        state = env.reset()
        obs0 = state[0].observation

        vec = encode_obs(obs0, player_idx=0)
        decoded = decode_obs_dict(vec)

        self.assertEqual(decoded["step"], 0)
        self.assertEqual(decoded["day"], 0)
        self.assertEqual(decoded["farmer_x"], 4)
        self.assertEqual(decoded["farmer_y"], 4)
        self.assertEqual(decoded["money"], 3000.0)
        self.assertIn("seeds", decoded)
        self.assertIn("prices", decoded)
        self.assertIn("shed", decoded)

        # decode_debug backward compatibility
        dbg = decode_debug(vec)
        self.assertEqual(dbg["step"], 0)
        self.assertEqual(dbg["money"], 3000.0)
        self.assertIn("non_empty_tiles", dbg)

    def test_slice_block_utility(self):
        """Verify slice_block correctly extracts sub-vectors."""
        vec = np.arange(558, dtype=np.float32)
        time_part = slice_block(vec, "time")
        self.assertEqual(len(time_part), 2)
        self.assertEqual(time_part[0], 0.0)
        self.assertEqual(time_part[1], 1.0)

        econ_part = slice_block(vec, "economy_money")
        self.assertEqual(len(econ_part), 1)
        self.assertEqual(econ_part[0], 4.0)

    def test_expert_dataset_compatibility(self):
        """Check compatibility with expert dataset if present."""
        dataset_path = _ROOT / "data" / "bc_trajectories" / "expert_dataset.npz"
        if dataset_path.exists():
            data = np.load(dataset_path)
            self.assertIn("obs", data)
            obs_array = data["obs"]
            self.assertEqual(obs_array.shape[1], 558, f"Dataset obs feature dim != 558: {obs_array.shape}")
            self.assertEqual(obs_array.dtype, np.float32)
            self.assertFalse(np.isnan(obs_array[:100]).any())
            self.assertFalse(np.isinf(obs_array[:100]).any())

    def test_checkpoint_compatibility(self):
        """Verify saved checkpoints can load and run inference with the refactored schema."""
        scaled_ckpt = _ROOT / "checkpoints" / "ppo_bc_scaled.zip"
        pretrained_ckpt = _ROOT / "checkpoints" / "ppo_bc_pretrained.zip"

        try:
            from sb3_contrib import MaskablePPO
        except ImportError:
            self.skipTest("sb3_contrib not installed, skipping checkpoint test.")

        for ckpt in [scaled_ckpt, pretrained_ckpt]:
            if ckpt.exists():
                model = MaskablePPO.load(ckpt, device="cpu")
                self.assertEqual(
                    model.observation_space.shape, (558,),
                    f"Model observation space {model.observation_space.shape} != (558,)"
                )
                # Test inference
                dummy_obs = np.zeros(558, dtype=np.float32)
                action, _ = model.predict(dummy_obs, deterministic=True)
                self.assertIsNotNone(action)


if __name__ == "__main__":
    unittest.main(verbosity=2)
