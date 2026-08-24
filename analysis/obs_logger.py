"""
obs_logger.py — Agent wrapper ghi log toàn bộ observation ra file mỗi turn.

Cách dùng: truyền `obs_logging_agent` làm agent khi gọi env.run().

Kết quả: logs/obs_log_<timestamp>.jsonl — mỗi dòng là 1 JSON turn.
"""

import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

# Cho phép import từ thư mục gốc project
_PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

logger = logging.getLogger("kaggriculture.obs_logger")

# Đường dẫn output log
_LOG_DIR = _PROJECT_ROOT / "logs"
_LOG_DIR.mkdir(exist_ok=True)

_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
_LOG_FILE = _LOG_DIR / f"obs_log_{_TIMESTAMP}.jsonl"

_turn_count = 0


def _safe_convert(obj):
    """Chuyển đổi object sang JSON-serializable, kể cả các kiểu đặc biệt."""
    if obj is None:
        return None
    if isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, (list, tuple)):
        return [_safe_convert(v) for v in obj]
    if isinstance(obj, dict):
        return {str(k): _safe_convert(v) for k, v in obj.items()}
    # Nếu là object với __dict__ (như Namespace trong kaggle-environments)
    if hasattr(obj, "__dict__"):
        return _safe_convert(vars(obj))
    if hasattr(obj, "get"):
        # dict-like
        try:
            return _safe_convert(dict(obj))
        except Exception:
            pass
    return str(obj)


def obs_logging_agent(obs, config=None):
    """
    Agent wrapper: ghi log obs mỗi turn, rồi trả về PASS.

    Args:
        obs: observation từ kaggle-environments (dict hoặc Namespace).
        config: configuration (không dùng).

    Returns:
        dict: action PASS hợp lệ.
    """
    global _turn_count
    _turn_count += 1

    try:
        obs_dict = _safe_convert(obs)
        # Xóa "private" (của player khác) để tránh confusion, nhưng giữ lại của mình
        record = {
            "turn": _turn_count,
            "obs": obs_dict,
        }
        with open(_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as e:
        logger.error("Lỗi ghi log turn %d: %s", _turn_count, e)

    return {"farmer": ["PASS"], "hands": [], "market": []}


def analyze_obs_structure():
    """
    Đọc file log đã ghi và in ra cấu trúc obs đầy đủ (field + kiểu + ví dụ).
    Gọi sau khi chạy xong episode.
    """
    if not _LOG_FILE.exists():
        print("Chưa có file log. Hãy chạy episode trước.")
        return

    with open(_LOG_FILE, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    if not records:
        print("File log rỗng.")
        return

    first = records[0]["obs"]
    last = records[-1]["obs"]
    total_turns = len(records)

    print(f"\n{'='*60}")
    print(f"OBS STRUCTURE ANALYSIS — {total_turns} turns logged")
    print(f"Log file: {_LOG_FILE}")
    print(f"{'='*60}\n")

    def print_structure(obj, indent=0, path="obs"):
        prefix = "  " * indent
        if isinstance(obj, dict):
            for k, v in obj.items():
                full_path = f"{path}.{k}"
                if isinstance(v, (dict, list)) and v:
                    print(f"{prefix}{k}: ({type(v).__name__})")
                    print_structure(v, indent + 1, full_path)
                else:
                    val_preview = str(v)[:80] + ("..." if len(str(v)) > 80 else "")
                    print(f"{prefix}{k}: {type(v).__name__} = {val_preview}")
        elif isinstance(obj, list):
            if obj:
                print(f"{prefix}[0]: ({type(obj[0]).__name__})")
                print_structure(obj[0], indent + 1, f"{path}[0]")
                if len(obj) > 1:
                    print(f"{prefix}... ({len(obj)} items)")
            else:
                print(f"{prefix}(empty list)")

    print_structure(first)
    print(f"\n{'='*60}")
    print("PRIVATE fields (player's own shed/seeds/inventory):")
    print_structure(first.get("private", {}), path="obs.private")
    print(f"\n{'='*60}")
    print(f"Final turn (turn {total_turns}) money:")
    farms = last.get("farms", [])
    for i, farm in enumerate(farms):
        print(f"  Player {i}: ${farm.get('money', '?'):.0f}" if isinstance(farm.get('money'), (int, float)) else f"  Player {i}: {farm.get('money', '?')}")
