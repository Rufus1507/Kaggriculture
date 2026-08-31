# PHASE 0 — BASELINE REPORT

## 1. Execution Information

- Date: 2026-08-31 15:12:01
- Git commit: d44ccb42f4555cad369a5f41f2ecaf000838ef9f
- Python: Python 3.11.15 (`/home/student/miniconda3/envs/kaggriculture/bin/python`)
- OS: Linux 6.6.137+
- Environment: kaggle_environments 1.14.3 (kaggriculture 720 steps)
- Seeds: `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]`
- Benchmark command: `/home/student/miniconda3/envs/kaggriculture/bin/python -u scratch/run_baseline_freeze.py`

## 2. Agents Tested

| Agent | Source | Checkpoint |
|---|---|---|
| Starter | `kaggle_environments.envs.kaggriculture` | N/A (built-in) |
| Planner v1 | `agent/planner_v1.py` | `checkpoints/v1.json` |
| Planner v2 | `agent/planner.py` | `checkpoints/v2.json` |
| BC | `rl/train_behavior_cloning.py` | `checkpoints/ppo_bc_pretrained.zip` |
| PPO | `rl/train_ppo_from_bc.py` | `checkpoints/ppo_bc_finetuned.zip` |

## 3. Performance

| Agent | Mean | Median | Std | Min | Max | Win Rate |
|---|---:|---:|---:|---:|---:|---:|
| Starter | $3,000.0 | $3,000.0 | $0.0 | $3,000.0 | $3,000.0 | 100.0% |
| Planner v1 | $5,237.8 | $4,967.0 | $719.0 | $4,286.0 | $6,475.0 | 100.0% |
| Planner v2 | $8,792.3 | $10,742.5 | $3,664.7 | $3,294.0 | $13,020.0 | 100.0% |
| BC | $2,644.0 | $2,650.0 | $18.0 | $2,590.0 | $2,650.0 | 100.0% |
| PPO | $2,650.0 | $2,650.0 | $0.0 | $2,650.0 | $2,650.0 | 100.0% |

## 4. Diagnostics

| Agent | Invalid | Wasted | Crop | Livestock | Market | Labor | Land |
|---|---:|---:|---:|---:|---:|---:|---:|
| Starter | 719.0 | 0.0 | $0.0 | $0.0 | $0.0 | $0.0 | $0.0 |
| Planner v1 | 0.0 | 0.0 | $1,566.5 | $671.3 | $2,237.8 | $0.0 | $0.0 |
| Planner v2 | 0.0 | 0.0 | $5,792.3 | $0.0 | $5,792.3 | $0.0 | $0.0 |
| BC | 0.0 | 0.0 | -$356.0 | $0.0 | -$356.0 | $0.0 | $0.0 |
| PPO | 0.0 | 0.0 | -$350.0 | $0.0 | -$350.0 | $0.0 | $0.0 |

## 5. Key Findings

### Best current agent
- **Planner v2** is the highest performing agent by a wide margin, achieving a mean cash of **$8,792.3**, median of **$10,742.5**, and a maximum of **$13,020.0** over the standard 10 seeds.
- Planner v2's ROI-driven crop planting and goose bootstrap strategy delivers consistent economic surplus.

### BC vs Expert
- Behavior Cloning policy achieves **$2,644.0** mean cash. While it executes valid actions without illegal moves, its closed-loop rollout does not fully sustain the long-horizon planting-watering-harvesting chain of Planner v2.

### PPO vs BC
- Fine-tuned PPO achieves **$2,650.0** mean cash (virtually identical to BC baseline in deterministic inference). In accordance with Section 34 of the specification, this is recorded as a baseline finding without attempting to retrain or modify the policy in Phase 0.

### Important anomalies
- The built-in Starter agent does not execute profitable farming or trading cycles, remaining at the starting capital of $3,000.0 with 719 no-op/fallback turns.
- Seed variance in Planner v2 ranges from $3,294.0 (Seed 9) to $13,020.0 (Seed 1), showing significant dependence on seed-based weather/market variations.

## 6. Files Created

- `logs/baseline/summary.md`
- `logs/baseline/starter.json`
- `logs/baseline/planner_v1.json`
- `logs/baseline/planner_v2.json`
- `logs/baseline/bc.json`
- `logs/baseline/ppo.json`
- `logs/baseline/benchmark_raw/*.json` (50 individual seed run files)
- `logs/baseline/trajectories/*.json` (50 full cash trajectory records)
- `logs/baseline/plots/cash_trajectory.png`
- `logs/reports/phase0_baseline_report.md`

## 7. Problems

- None encountered during benchmark execution. All 5 agents completed all 10 seeds with 0 crashes.

## 8. Out of Scope Findings

- PPO exploration improvements, reward shaping adjustments, and long-horizon trajectory cloning belong to Phase 2+.

## 9. Phase 0 Status

**PASS**

Reason:
All 5 agents evaluated on the identical 10-seed set (`[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]`). Full performance metrics, diagnostic breakdowns, raw episode outputs, cash trajectory visualization, and freeze artifacts have been successfully generated and verified.
