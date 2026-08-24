"""
rl/selfplay/checkpoint.py — Save/load agent version metadata.

Ở giai đoạn 4, "checkpoint" KHÔNG lưu neural network weights (chưa có model nào).
Thay vào đó, lưu metadata của agent version:
  - Tên agent, version string, git hash (nếu có)
  - ELO hiện tại
  - Timestamp tạo
  - Mô tả / ghi chú

Dữ liệu được lưu ra JSON file trong thư mục checkpoints/.
Khi có RL model thật, hàm save/load sẽ được mở rộng thêm phần weights.

Cách dùng:
    save_checkpoint("v1", elo=1050, description="Rule-based baseline")
    meta = load_checkpoint("v1")
    print(meta)

    # Liệt kê tất cả checkpoint
    list_checkpoints(checkpoints_dir="checkpoints")
"""

from __future__ import annotations

import json
import logging
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("kaggriculture.checkpoint")

# ─── Thư mục lưu checkpoints (có thể override) ────────────────────────────────
DEFAULT_CHECKPOINTS_DIR = Path(__file__).parent.parent.parent / "checkpoints"


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _get_git_hash() -> Optional[str]:
    """Lấy git commit hash hiện tại (7 ký tự). Trả về None nếu không có git."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=3,
            cwd=Path(__file__).parent.parent.parent,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return None


def _now_iso() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


# ─── Core functions ────────────────────────────────────────────────────────────

def save_checkpoint(
    name: str,
    elo: float = 1000.0,
    version: Optional[str] = None,
    description: str = "",
    extra: Optional[Dict[str, Any]] = None,
    checkpoints_dir: Optional[Path] = None,
    model_weights_path: Optional[str] = None,
    agent_type: str = "rule_based",
) -> Path:
    """
    Lưu metadata checkpoint của một agent version.

    Args:
        name:             Tên agent (vd: "v1", "v2", "random", "ppo_baseline").
        elo:              ELO hiện tại.
        version:          Version string tùy ý (vd: "1.0", "2.3.1").
        description:      Mô tả ngắn.
        extra:            Dict metadata tùy ý bổ sung.
        checkpoints_dir:  Thư mục lưu file. Default: checkpoints/ trong repo root.
        model_weights_path: Path đến file weights (nếu có, vd: zip cho PPO).
        agent_type:       "rule_based" hoặc "rl_ppo" / "rl_mcts".

    Returns:
        Path tới file checkpoint đã lưu.
    """
    checkpoints_dir = Path(checkpoints_dir or DEFAULT_CHECKPOINTS_DIR)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    git_hash = _get_git_hash()

    metadata: Dict[str, Any] = {
        "name":               name,
        "elo":                elo,
        "version":            version or "unknown",
        "git_hash":           git_hash,
        "description":        description,
        "created_at":         _now_iso(),
        "extra":              extra or {},
        "model_weights_path": model_weights_path,
        "agent_type":         agent_type,
    }

    path = checkpoints_dir / f"{name}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    logger.info("Checkpoint saved: %s (ELO=%.1f, git=%s)", path, elo, git_hash)
    return path


def load_checkpoint(
    name: str,
    checkpoints_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Load metadata checkpoint của một agent.

    Args:
        name:            Tên agent.
        checkpoints_dir: Thư mục chứa file. Default: checkpoints/.

    Returns:
        Dict metadata.

    Raises:
        FileNotFoundError nếu checkpoint không tồn tại.
    """
    checkpoints_dir = Path(checkpoints_dir or DEFAULT_CHECKPOINTS_DIR)
    path = checkpoints_dir / f"{name}.json"

    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint {name!r} không tồn tại tại {path}. "
            "Gọi save_checkpoint() trước."
        )

    with open(path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    logger.info("Checkpoint loaded: %s (ELO=%.1f)", path, meta.get("elo", "?"))
    return meta


def update_checkpoint_elo(
    name: str,
    new_elo: float,
    checkpoints_dir: Optional[Path] = None,
) -> None:
    """
    Cập nhật ELO trong checkpoint đã tồn tại.

    Args:
        name:    Tên agent.
        new_elo: ELO mới.
    """
    checkpoints_dir = Path(checkpoints_dir or DEFAULT_CHECKPOINTS_DIR)
    path = checkpoints_dir / f"{name}.json"

    if not path.exists():
        logger.warning("Checkpoint %r chưa tồn tại, tạo mới với ELO=%.1f", name, new_elo)
        save_checkpoint(name, elo=new_elo, checkpoints_dir=checkpoints_dir)
        return

    with open(path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    old_elo = meta.get("elo", 1000.0)
    meta["elo"] = new_elo
    meta["updated_at"] = _now_iso()

    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    logger.info("Checkpoint %r ELO updated: %.1f → %.1f", name, old_elo, new_elo)


def list_checkpoints(
    checkpoints_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """
    Liệt kê tất cả checkpoint đã lưu, sắp xếp theo ELO giảm dần.

    Returns:
        List of metadata dicts.
    """
    checkpoints_dir = Path(checkpoints_dir or DEFAULT_CHECKPOINTS_DIR)
    if not checkpoints_dir.exists():
        return []

    checkpoints = []
    for path in sorted(checkpoints_dir.glob("*.json")):
        try:
            with open(path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            checkpoints.append(meta)
        except Exception as e:
            logger.warning("Không đọc được checkpoint %s: %s", path, e)

    checkpoints.sort(key=lambda m: m.get("elo", 0), reverse=True)
    return checkpoints


def print_checkpoints(checkpoints_dir: Optional[Path] = None) -> None:
    """In bảng tổng hợp tất cả checkpoint."""
    ckpts = list_checkpoints(checkpoints_dir)
    print(f"\n{'─'*70}")
    print(f"  Checkpoints ({len(ckpts)} agents)")
    print(f"{'─'*70}")
    print(f"  {'Name':<12} {'ELO':>7} {'Version':<10} {'Git':>8} {'Type':<12} Description")
    print(f"  {'─'*68}")
    for m in ckpts:
        git_hash = m.get('git_hash') or '?'
        print(
            f"  {m.get('name','?'):<12} {m.get('elo',0):>7.1f} "
            f"{str(m.get('version','?')):<10} {git_hash:>8} "
            f"{m.get('agent_type','?'):<12} {m.get('description','')}"
        )
    print(f"{'─'*70}\n")


def save_all_league_checkpoints(
    elo_tracker,  # EloTracker instance
    checkpoints_dir: Optional[Path] = None,
) -> None:
    """
    Lưu checkpoint cho tất cả agent trong EloTracker.

    Args:
        elo_tracker: EloTracker instance.
        checkpoints_dir: Thư mục lưu.
    """
    from rl.selfplay.elo_tracker import EloTracker
    for name, record in elo_tracker.agents.items():
        save_checkpoint(
            name=name,
            elo=record.elo,
            description=f"Auto-saved after {record.games_played} games",
            extra={
                "wins":   record.wins,
                "losses": record.losses,
                "draws":  record.draws,
                "games_played": record.games_played,
            },
            checkpoints_dir=checkpoints_dir,
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        save_checkpoint("v1", elo=1050.5, version="1.0", description="Rule-based baseline", checkpoints_dir=p)
        save_checkpoint("v2", elo=980.2,  version="2.0", description="Economic opt", checkpoints_dir=p)
        save_checkpoint("random",  elo=900.0, description="Built-in random",  checkpoints_dir=p)
        save_checkpoint("starter", elo=950.0, description="Built-in starter", checkpoints_dir=p)

        print("Load v1:", load_checkpoint("v1", checkpoints_dir=p))
        update_checkpoint_elo("v1", 1075.0, checkpoints_dir=p)
        print_checkpoints(checkpoints_dir=p)
