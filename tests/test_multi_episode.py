"""
tests/test_multi_episode.py — Multi-episode consecutive execution test.

Verifies:
1. Episode 1 -> reset -> Episode 2 -> reset -> Episode 3 in the same process.
2. Initial observation and step outputs of Episode N match a freshly created environment.
3. Zero state leakage across consecutive episodes for agent, wrapper, and environment.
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
from rl.env_wrapper import KaggricultureEnv
from agent.planner import Planner
import submission


class TestMultiEpisode(unittest.TestCase):
    """Verify clean multi-episode resets and zero state leakage."""

    def test_wrapper_consecutive_episodes(self):
        """Run 3 full episodes on the same wrapper instance and verify clean states."""
        seeds = [10205, 42, 100]
        env = KaggricultureEnv(player_idx=0, opponent="random", episode_steps=720)

        # 1. Run 3 episodes consecutively
        reused_initial_obs = []
        reused_final_moneys = []

        for s in seeds:
            obs, info = env.reset(seed=s)
            reused_initial_obs.append(obs.copy())

            # Step through 50 steps
            for _ in range(50):
                act = env.action_space.sample()
                obs, r, term, trunc, info = env.step(act)
                if term or trunc:
                    break

        env.close()

        # 2. Run fresh instances for each seed
        for idx, s in enumerate(seeds):
            fresh_env = KaggricultureEnv(player_idx=0, opponent="random", episode_steps=720)
            fresh_obs, fresh_info = fresh_env.reset(seed=s)
            fresh_env.close()

            np.testing.assert_array_almost_equal(
                reused_initial_obs[idx], fresh_obs, decimal=6,
                err_msg=f"Consecutive episode {idx+1} (seed {s}) initial obs diverged from fresh env!"
            )

    def test_submission_multi_episode_consistency(self):
        """
        Verify that submission.agent automatically resets internal planner
        at turn 0 across consecutive full 720-step episodes.
        """
        seeds = [10205, 42, 100]

        # 1. Independent fresh runs
        fresh_moneys = []
        for s in seeds:
            p = Planner(bootstrap_mode="goose_only")
            def fresh_agent(obs, config=None, _p=p):
                return _p.decide(obs)
            
            env = make("kaggriculture", configuration={"episodeSteps": 720, "seed": s}, debug=False)
            res = env.run([fresh_agent, "starter"])
            fresh_moneys.append(float(res[-1][0].reward or 0.0))

        # 2. Consecutive shared runs with submission.agent
        shared_moneys = []
        for s in seeds:
            env = make("kaggriculture", configuration={"episodeSteps": 720, "seed": s}, debug=False)
            res = env.run([submission.agent, "starter"])
            shared_moneys.append(float(res[-1][0].reward or 0.0))

        for idx, s in enumerate(seeds):
            diff = abs(fresh_moneys[idx] - shared_moneys[idx])
            self.assertEqual(
                diff, 0.0,
                f"Episode {idx+1} (seed {s}) money diverged by ${diff} between fresh and consecutive runs!"
            )


def main():
    suite = unittest.TestLoader().loadTestsFromTestCase(TestMultiEpisode)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
