"""
trace_divergence.py — Trace turn-by-turn divergence between Direct and Wrapper on Seed 10205.
"""

from __future__ import annotations

import sys
from pathlib import Path
_ROOT = Path(__file__).parent
sys.path.insert(0, str(_ROOT))

from tests.test_wrapper_action_match import run_direct, run_wrapper

d_logs, d_money = run_direct(10205, 720, "goose_only")
w_logs, w_money = run_wrapper(10205, 720, "goose_only")

with open(_ROOT / "logs" / "trace_seed10205.txt", "w", encoding="utf-8") as f:
    f.write(f"Direct Money: ${d_money:,.0f}\n")
    f.write(f"Wrapper Money: ${w_money:,.0f}\n\n")

    mismatch_count = 0
    for i in range(min(len(d_logs), len(w_logs))):
        d = d_logs[i]
        w = w_logs[i]
        d_act = d["farmer_action"]
        w_act = w["farmer_action"]
        if d_act != w_act:
            mismatch_count += 1
            f.write(f"--- MISMATCH #{mismatch_count} at Turn {i} ---\n")
            f.write(f"  Direct : act={d_act} (id={d['action_id']})\n")
            f.write(f"  Wrapper: act={w_act} (id={w['action_id']}) decoded={w.get('decoded_action')}\n")
            if mismatch_count <= 20:
                print(f"Turn {i:3d}: Direct={d_act} vs Wrapper={w_act}")
        elif mismatch_count == 0 and i >= 20 and i <= 35:
            f.write(f"Turn {i:3d}: MATCH {d_act}\n")

print(f"Total mismatches: {mismatch_count}")
