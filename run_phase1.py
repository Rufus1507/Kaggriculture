"""
run_phase1.py — Script chạy Giai đoạn 1: xác nhận môi trường và thu thập obs.

Cách chạy:
    /home/student/miniconda3/envs/kaggriculture/bin/python run_phase1.py
"""

import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("phase1")

PYTHON = "/home/student/miniconda3/envs/kaggriculture/bin/python"


def main():
    from kaggle_environments import make
    from analysis.obs_logger import obs_logging_agent, analyze_obs_structure
    from main import agent as pass_agent_fn

    logs_dir = Path("logs")
    logs_dir.mkdir(exist_ok=True)

    # ─── Bước 1: Xác nhận env ────────────────────────────────────────
    logger.info("Bước 1: Tạo env kaggriculture")
    env = make("kaggriculture", configuration={"episodeSteps": 720}, debug=True)
    logger.info("Env config: %s", dict(env.configuration))

    # ─── Bước 2a: random vs random ───────────────────────────────────
    logger.info("Bước 2a: env.run(['random', 'random'])")
    env = make("kaggriculture", configuration={"episodeSteps": 720}, debug=False)
    result = env.run(["random", "random"])
    final = result[-1]
    rewards_rr = [s.reward for s in final]
    logger.info("random vs random → Player0=%.0f, Player1=%.0f", rewards_rr[0], rewards_rr[1])

    with open(logs_dir / "replay_random_vs_random.json", "w") as f:
        json.dump(
            [{"step": i, "rewards": [s.reward for s in step]} for i, step in enumerate(result)],
            f, indent=2
        )

    # ─── Bước 2b: starter vs random ──────────────────────────────────
    logger.info("Bước 2b: env.run(['starter', 'random'])")
    env = make("kaggriculture", configuration={"episodeSteps": 720}, debug=False)
    result = env.run(["starter", "random"])
    final = result[-1]
    rewards_sr = [s.reward for s in final]
    logger.info("starter vs random → Player0(starter)=%.0f, Player1(random)=%.0f",
                rewards_sr[0], rewards_sr[1])

    with open(logs_dir / "replay_starter_vs_random.json", "w") as f:
        json.dump(
            [{"step": i, "rewards": [s.reward for s in step]} for i, step in enumerate(result)],
            f, indent=2
        )

    # ─── Bước 3: main.py (pass agent) vs random ──────────────────────
    logger.info("Bước 3: Kiểm tra main.py (pass agent) vs random")
    env = make("kaggriculture", configuration={"episodeSteps": 24}, debug=False)
    result = env.run([pass_agent_fn, "random"])
    final = result[-1]
    rewards_pr = [s.reward for s in final]
    logger.info("pass vs random (24 turns) → Player0(pass)=%.0f, Player1(random)=%.0f",
                rewards_pr[0], rewards_pr[1])
    logger.info("→ main.py (pass agent) chạy không crash ✓")

    # ─── Bước 4: obs_logging_agent ───────────────────────────────────
    logger.info("Bước 4: Thu thập obs với obs_logging_agent (10 turns)")
    env = make("kaggriculture", configuration={"episodeSteps": 10}, debug=False)
    env.run([obs_logging_agent, "random"])
    logger.info("→ obs đã được ghi vào logs/obs_log_*.jsonl")
    analyze_obs_structure()

    logger.info("Giai đoạn 1 hoàn thành. Xem logs/ để phân tích thêm.")


if __name__ == "__main__":
    main()
