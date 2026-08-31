"""
build_submission.py — Bundle entire Planner(bootstrap_mode="goose_only") into a single standalone submission.py.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

_ROOT = Path(__file__).parent


def clean_code(code: str) -> str:
    # Strip multiline 'from agent... import (...)'
    code = re.sub(r'from agent\.[a-zA-Z0-9_]+\s+import\s*\([^)]*\)\n?', '', code, flags=re.DOTALL)
    # Strip single line 'from agent... import ...'
    code = re.sub(r'from agent\.[a-zA-Z0-9_]+\s+import[^\n]*\n', '', code)
    # Strip standard future/typing/logging imports
    code = re.sub(r'from __future__[^\n]*\n', '', code)
    code = re.sub(r'import logging[^\n]*\n', '', code)
    code = re.sub(r'import math[^\n]*\n', '', code)
    code = re.sub(r'from collections[^\n]*\n', '', code)
    code = re.sub(r'from dataclasses[^\n]*\n', '', code)
    code = re.sub(r'from enum[^\n]*\n', '', code)
    code = re.sub(r'from typing[^\n]*\n', '', code)
    code = re.sub(r'logger\s*=\s*[^\n]*\n', '', code)
    return code


def make_submission():
    out_file = _ROOT / "submission.py"

    header = '''"""
Kaggriculture Competition Submission
Agent: Planner (Economic Optimization & Livestock Management - Goose Only)
Self-contained submission file for Kaggle Environments.
"""
from __future__ import annotations

import logging
import math
import random
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("kaggriculture.agent")
logger.setLevel(logging.WARNING)

'''

    state_code = clean_code((_ROOT / "agent" / "state.py").read_text(encoding="utf-8"))
    
    pf_code = clean_code((_ROOT / "agent" / "pathfinding.py").read_text(encoding="utf-8"))
    pf_code = re.sub(r'BOARD_SIZE = 10\n', '', pf_code)  # Already defined in state.py
    
    pt_code = clean_code((_ROOT / "agent" / "price_tracker.py").read_text(encoding="utf-8"))
    cm_code = clean_code((_ROOT / "agent" / "crop_manager.py").read_text(encoding="utf-8"))
    lm_code = clean_code((_ROOT / "agent" / "livestock_manager.py").read_text(encoding="utf-8"))
    mm_code = clean_code((_ROOT / "agent" / "money_manager.py").read_text(encoding="utf-8"))
    pl_code = clean_code((_ROOT / "agent" / "planner.py").read_text(encoding="utf-8"))

    # Entry point
    entry_point = '''
# ─── Entry Point for Kaggle Environments ───────────────────────────────────────

_planner: Optional[Planner] = None


def agent(obs: Any, config: Any = None) -> Dict[str, Any]:
    """
    Entry point for Kaggle Environments competition runner.

    Args:
        obs:    Observation dictionary/object provided by kaggle-environments.
        config: Configuration dictionary/object (optional).

    Returns:
        dict: {"farmer": [...], "hands": [...], "market": [...]}
    """
    global _planner
    # Reset planner on new episode
    day = obs.get("day", 0) if isinstance(obs, dict) else getattr(obs, "day", 0)
    hour = obs.get("hour", 0) if isinstance(obs, dict) else getattr(obs, "hour", 0)
    step = obs.get("step", 0) if isinstance(obs, dict) else getattr(obs, "step", 0)
    if _planner is None or step == 0 or (day == 0 and hour == 0):
        _planner = Planner(bootstrap_mode="goose_only")

    return _planner.decide(obs)
'''

    full_content = (
        header
        + "\n# " + "=" * 76 + "\n# 1. STATE & DATA STRUCTURES\n# " + "=" * 76 + "\n"
        + state_code
        + "\n# " + "=" * 76 + "\n# 2. PATHFINDING & BFS\n# " + "=" * 76 + "\n"
        + pf_code
        + "\n# " + "=" * 76 + "\n# 3. DYNAMIC PRICE TRACKER\n# " + "=" * 76 + "\n"
        + pt_code
        + "\n# " + "=" * 76 + "\n# 4. CROP MANAGER & ROI TABLE\n# " + "=" * 76 + "\n"
        + cm_code
        + "\n# " + "=" * 76 + "\n# 5. LIVESTOCK MANAGER & ANIMAL ROI TABLE\n# " + "=" * 76 + "\n"
        + lm_code
        + "\n# " + "=" * 76 + "\n# 6. MONEY MANAGER\n# " + "=" * 76 + "\n"
        + mm_code
        + "\n# " + "=" * 76 + "\n# 7. ECONOMIC OPTIMIZATION PLANNER\n# " + "=" * 76 + "\n"
        + pl_code
        + "\n# " + "=" * 76 + "\n# 8. KAGGLE COMPETITION ENTRY POINT\n# " + "=" * 76 + "\n"
        + entry_point
    )

    out_file.write_text(full_content, encoding="utf-8")
    print(f"✓ Đã tạo {out_file} ({len(full_content):,} bytes, {len(full_content.splitlines())} lines)")


if __name__ == "__main__":
    make_submission()
