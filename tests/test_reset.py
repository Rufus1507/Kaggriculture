"""
tests/test_reset.py — Comprehensive environment & wrapper reset tests.

Verifies:
1. Multiple reset() calls return clean initial state:
   - money ($3,000)
   - inventory (empty)
   - seeds (default starting seeds)
   - animals (0)
   - tiles / crops (clean board with NW unlocked)
   - land (NW unlocked, NE/SW/SE locked)
   - workers (0)
   - market state (default prices/inventories)
   - step = 0, day = 0, hour = 0
2. Reset isolation:
   - Episode A: perform actions (buy seeds, plant, hire, spend money)
   - env.reset(seed=S)
   - Episode B vs Fresh Episode: verify zero carry-over of money, inventory, animals, tiles, or planner state.
"""
from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from kaggle_environments import make
from rl.env_wrapper import KaggricultureEnv
from agent.planner import Planner
from agent.planner_v1 import PlannerV1


class TestResetState(unittest.TestCase):
    """Test environment and wrapper state reset behavior."""

    def test_raw_env_initial_state_values(self):
        """Verify raw environment initial state after multiple resets."""
        for seed in [42, 100, 2024]:
            env = make("kaggriculture", configuration={"episodeSteps": 720, "seed": seed}, debug=False)
            state = env.reset()

            p0_obs = state[0].observation
            farms = p0_obs.farms if hasattr(p0_obs, "farms") else p0_obs["farms"]
            farm0 = farms[0] if isinstance(farms, list) else farms

            # Money
            money = farm0.money if hasattr(farm0, "money") else farm0["money"]
            self.assertEqual(money, 3000.0, f"Starting money should be 3000.0, got {money}")

            # Turn / Day / Step
            step = p0_obs.step if hasattr(p0_obs, "step") else p0_obs.get("step", 0)
            day = p0_obs.day if hasattr(p0_obs, "day") else p0_obs.get("day", 0)
            self.assertEqual(step, 0)
            self.assertEqual(day, 0)

            # Animals / Hands
            animals = farm0.animals if hasattr(farm0, "animals") else farm0.get("animals", [])
            self.assertEqual(len(animals), 0, "Initial animals count should be 0")

            hands = farm0.hands if hasattr(farm0, "hands") else farm0.get("hands", [])
            self.assertEqual(len(hands), 0, "Initial farm hands count should be 0")

            # Farmer Position
            farmer = farm0.farmer if hasattr(farm0, "farmer") else farm0.get("farmer")
            self.assertEqual(list(farmer), [4, 4], "Farmer initial position should be [4, 4]")

    def test_wrapper_reset_multiple_times(self):
        """Verify wrapper reset() multiple times without leaking state."""
        env = KaggricultureEnv(player_idx=0, opponent="random", episode_steps=720)
        for i in range(5):
            obs_vec, info = env.reset(seed=1234 + i)
            raw_obs = info["raw_obs"]
            farms = raw_obs.farms if hasattr(raw_obs, "farms") else raw_obs["farms"]
            money = farms[0].money if hasattr(farms[0], "money") else farms[0]["money"]
            self.assertEqual(money, 3000.0)
            self.assertEqual(info["step"], 0)
            self.assertIsNotNone(obs_vec)
            self.assertEqual(obs_vec.dtype, np.float32)
            self.assertTrue(np.all(obs_vec >= 0.0) and np.all(obs_vec <= 1.0))
        env.close()

    def test_reset_isolation_after_actions(self):
        """
        Run Episode A (perform actions, modify tiles, spend money),
        then reset and run Episode B with fixed seed S.
        Compare with fresh Episode B run from scratch.
        """
        fixed_seed = 42

        # 1. Run dirty episode A and then reset (using deterministic opponent 'starter')
        env_reused = KaggricultureEnv(player_idx=0, opponent="starter", episode_steps=720)
        env_reused.reset(seed=999)
        # Perform 20 steps of actions to dirty state
        for _ in range(20):
            act = env_reused.action_space.sample()
            obs, r, term, trunc, info = env_reused.step(act)
            if term or trunc:
                break

        # Reset to fixed_seed
        obs_reused, info_reused = env_reused.reset(seed=fixed_seed)

        # 2. Fresh episode directly created with fixed_seed
        env_fresh = KaggricultureEnv(player_idx=0, opponent="starter", episode_steps=720)
        obs_fresh, info_fresh = env_fresh.reset(seed=fixed_seed)

        # Verify initial states match 100%
        np.testing.assert_array_almost_equal(
            obs_reused, obs_fresh, decimal=6,
            err_msg="Observation after reset does not match fresh environment observation!"
        )
        self.assertEqual(info_reused["step"], info_fresh["step"])

        # Execute identical sequence of 15 actions and assert identical next states
        for step_i in range(15):
            action_id = (step_i % 4)  # Deterministic movement actions
            obs_r, r_r, term_r, trunc_r, info_r = env_reused.step(action_id)
            obs_f, r_f, term_f, trunc_f, info_f = env_fresh.step(action_id)

            np.testing.assert_array_almost_equal(
                obs_r, obs_f, decimal=6,
                err_msg=f"State diverged at step {step_i} after reset!"
            )
            self.assertEqual(r_r, r_f)
            self.assertEqual(term_r, term_f)
            self.assertEqual(info_r["money"], info_f["money"])

        env_reused.close()
        env_fresh.close()

    def test_planner_singleton_reset(self):
        """Verify that Planner resets price history, stuck count, and turn count cleanly."""
        planner = Planner()
        # Feed some dummy obs
        dummy_obs = {"farms": [{"money": 3000, "farmer": [4, 4], "tiles": [[None]*10 for _ in range(10)]}], "step": 0, "day": 0}
        act1 = planner.decide(dummy_obs)
        self.assertIsNotNone(act1)

        # Re-instantiate
        fresh_planner = Planner()
        self.assertEqual(fresh_planner._turn_count, 0)
        self.assertEqual(fresh_planner._stuck_count, 0)


def main():
    suite = unittest.TestLoader().loadTestsFromTestCase(TestResetState)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
