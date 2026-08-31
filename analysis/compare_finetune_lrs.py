"""
analysis/compare_finetune_lrs.py — Thử nghiệm PPO Fine-tune với learning rate 3e-5
và so sánh chi tiết đường cong tiền theo thời gian training giữa các cấu hình.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from rl.train_ppo_from_bc import finetune_ppo

def run_lr_comparison():
    print("=" * 70)
    print("CHẠY THỬ NGHIỆM PPO FINE-TUNE VỚI LR = 3e-5 (14,400 timesteps)")
    print("=" * 70)

    model, eval_res = finetune_ppo(
        total_timesteps=14400,
        learning_rate=3e-5,
        seed=42,
        log_dir_name="ppo_from_bc_lr3e-5",
    )

    print("\n" + "=" * 70)
    print(f"KẾT QUẢ EVALUATE VỚI LR=3e-5:")
    print(f"  Avg Money: ${eval_res['avg_money']:.1f}")
    print(f"  Min Money: ${eval_res['min_money']:.1f}")
    print(f"  Max Money: ${eval_res['max_money']:.1f}")
    print(f"  Win Rate:  {eval_res['win_rate_pct']:.1f}%")
    print("=" * 70)

if __name__ == "__main__":
    run_lr_comparison()
