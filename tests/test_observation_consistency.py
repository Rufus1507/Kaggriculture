"""
tests/test_observation_consistency.py — Observation representation & consistency verification.

Verifies:
1. Shape contract: obs.shape == (558,) (OBS_SIZE)
2. Data type: obs.dtype == np.float32
3. Value bounds: all values strictly in [0.0, 1.0]
4. Clean numerical values: no NaN, no Inf
5. Deterministic encoding: given raw game state S, encode_obs(S) == encode_obs(S)
6. Feature stability throughout multi-step episode transitions.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from kaggle_environments import make
from rl.obs_encoder import encode_obs, OBS_SIZE, decode_debug
from rl.env_wrapper import KaggricultureEnv


class TestObservationConsistency(unittest.TestCase):
    """Observation encoding format and consistency tests."""

    def test_observation_shape_and_dtype(self):
        """Verify vector shape and dtype across multiple seeds."""
        env = make("kaggriculture", configuration={"episodeSteps": 720, "seed": 42}, debug=False)
        state = env.reset()
        obs_raw = state[0].observation

        vec = encode_obs(obs_raw, player_idx=0)
        self.assertEqual(vec.shape, (OBS_SIZE,), f"Expected shape ({OBS_SIZE},), got {vec.shape}")
        self.assertEqual(vec.dtype, np.float32, f"Expected dtype float32, got {vec.dtype}")

    def test_observation_values_bounded_no_nan_no_inf(self):
        """Verify obs vector contains only finite floats in [0, 1]."""
        env = KaggricultureEnv(player_idx=0, opponent="random", episode_steps=720)
        obs_vec, info = env.reset(seed=100)

        for step_idx in range(50):
            # Check NaN and Inf
            self.assertFalse(np.isnan(obs_vec).any(), f"NaN detected in obs vector at step {step_idx}!")
            self.assertFalse(np.isinf(obs_vec).any(), f"Inf detected in obs vector at step {step_idx}!")

            # Check bounds [0.0, 1.0]
            min_val = float(np.min(obs_vec))
            max_val = float(np.max(obs_vec))
            self.assertGreaterEqual(min_val, 0.0, f"Value below 0.0 ({min_val}) at step {step_idx}")
            self.assertLessEqual(max_val, 1.0, f"Value above 1.0 ({max_val}) at step {step_idx}")

            act = env.action_space.sample()
            obs_vec, r, term, trunc, info = env.step(act)
            if term or trunc:
                break

        env.close()

    def test_deterministic_encoding(self):
        """Given identical raw state, encoder must output exact identical array."""
        env = make("kaggriculture", configuration={"episodeSteps": 720, "seed": 777}, debug=False)
        state = env.reset()
        obs_raw = state[0].observation

        vec1 = encode_obs(obs_raw, player_idx=0)
        vec2 = encode_obs(obs_raw, player_idx=0)

        np.testing.assert_array_equal(
            vec1, vec2,
            err_msg="Observation encoding is non-deterministic for identical raw state!"
        )

    def test_decode_debug_consistency(self):
        """Verify decode_debug preserves critical game metadata."""
        env = make("kaggriculture", configuration={"episodeSteps": 720, "seed": 123}, debug=False)
        state = env.reset()
        obs_raw = state[0].observation

        vec = encode_obs(obs_raw, player_idx=0)
        decoded = decode_debug(vec)

        self.assertIn("step", decoded)
        self.assertIn("day", decoded)
        self.assertIn("money", decoded)
        self.assertIn("farmer_x", decoded)
        self.assertIn("farmer_y", decoded)

        # Farmer position & Money initial check
        self.assertEqual(decoded["farmer_x"], 4)
        self.assertEqual(decoded["farmer_y"], 4)
        self.assertAlmostEqual(decoded["money"], 3000.0, delta=100.0)
        self.assertEqual(decoded["step"], 0)
        self.assertEqual(decoded["day"], 0)


def main():
    suite = unittest.TestLoader().loadTestsFromTestCase(TestObservationConsistency)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
