# Resources — Kaggriculture Agent Project

## Nguồn tài nguyên chính thức

### Repo GitHub đã clone về local

- **Đường dẫn local**: `/home/student/Workspace/Kaggriculture/reference/kaggle-environments/`
- **Commit hash**: `28b6d8a` — "Make underused resources situational (#1399)"
- **URL gốc**: https://github.com/Kaggle/kaggle-environments
- **Clone ngày**: 2026-08-19

### Package cài qua pip

- **Tên**: `kaggle-environments`
- **Version**: `1.32.7`
- **Python environment**: conda env `kaggriculture` (Python 3.11)
- **Đường dẫn**: `/home/student/miniconda3/envs/kaggriculture/lib/python3.11/site-packages/`
- **Note**: Repo GitHub (commit 28b6d8a) và pip package (1.32.7) đều là version mới nhất tại thời điểm clone.
  Pyproject.toml trong repo ghi `version = "1.32.7"` — khớp với pip.

---

## File quan trọng đã đọc trong `envs/kaggriculture/`

| File | Kích thước | Mô tả |
|------|-----------|-------|
| `kaggriculture.py` | 1087 dòng / 40356 bytes | Logic game chính: `_initialize`, `interpreter`, `_apply_unit_action`, `_process_market`, `_end_of_day`, các built-in agents (`pass_agent`, `random_agent`, `starter_agent`) |
| `kaggriculture.json` | 6002 bytes | Config schema: `episodeSteps`, `boardSize`, `startingMoney`, `turnsPerDay`, `shedCapacity`, `weedSpawnChance`, v.v. |
| `README.md` | 26824 bytes | Luật đầy đủ: crops, animals, market pricing, action list, harvest yields |
| `AGENTS.md` | 13708 bytes | Hướng dẫn agent: obs format, action format, ví dụ code |
| `visualizer/` | (thư mục) | Frontend visualizer, không dùng cho agent logic |

---

## Các hằng số và tham số quan trọng (từ source code thực tế)

### CROPS (từ `kaggriculture.py` dòng 11-17)
| Tên | seed_cost | first_yield_day | max_yield_day | max_yield | ongoing |
|-----|----------|----------------|--------------|-----------|---------|
| WHEAT | 10 | 2 | 4 | 6 | False |
| CARROT | 20 | 2 | 3 | 4 | False |
| TOMATO | 50 | 8 | 8 (interval=1) | 4 | True |
| STRAWBERRY | 100 | 10 | 10 (interval=2) | 4 | True |
| MELON | 80 | 10 | 12 | 6 | False |

### ANIMALS (từ `kaggriculture.py` dòng 19-23)
| Tên | cost | structure | first_yield_day | interval | max_held | product |
|-----|------|----------|----------------|---------|---------|---------|
| GOOSE | 300 | COOP | 4 | 1 | 4 | EGG |
| COW | 400 | PASTURE | 8 | 2 | 6 | MILK |
| SHEEP | 500 | PASTURE | 6 | 3 | 6 | WOOL |

### Tham số mặc định
- `startingMoney`: 3000
- `boardSize`: 10×10 (4 quadrants 5×5, NW unlocked)
- `turnsPerDay`: 24
- `episodeSteps`: 720 (30 ngày)
- `shedCapacity`: 100
- `weedSpawnChance`: 0.005
- `maxMarketOrdersPerTurn`: 10
- `LAND_PRICES`: [1000, 2000, 4000] (NE, SW, SE)
