"""
main.py — Kaggriculture agent entry point (Giai đoạn 2+3: Rule-based Agent v2).

Cách dùng:
    - Submit lên Kaggle: file này là entry point
    - Test local: env.run([agent, "random"])

Action format (xác nhận từ source code kaggriculture.py):
    {
        "farmer":  [<op>, ...args],    # hành động farmer chính
        "hands":   [[<op>, ...], ...], # hành động farm hands
        "market":  [[<order>, ...], ...] # tối đa 10 lệnh market/turn
    }
"""

import logging
import sys
from pathlib import Path

_ROOT = Path(__file__).parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

from agent.planner import Planner

# Singleton planner — giữ state (price_tracker, v.v.) giữa các turn
_planner = Planner()


def agent(obs, config=None):
    """
    Economic optimization rule-based agent (v2).

    Args:
        obs:    Observation từ kaggle-environments.
        config: Configuration (không dùng).

    Returns:
        dict: action hợp lệ.
    """
    return _planner.decide(obs)
