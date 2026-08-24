# Báo Cáo Tổng Hợp — Kaggriculture Agent (Giai đoạn 1–3)

**Ngày hoàn thành:** 2026-08-20  
**Benchmark file:** `logs/benchmark_v1_vs_v2_20260820_074207.csv`  
**Tất cả thông tin được trích xuất từ source code thực — không đoán.**

---

## 1. Kiến Trúc Code Hiện Tại

```
kaggriculture/
├── main.py                        # Entry point agent (v2) — 47 lines
├── agent/
│   ├── state.py                   # GameState parser — obs → object (418 lines)
│   ├── planner_v1.py              # PlannerV1 — rule-based thuần G2 (215 lines)
│   ├── planner.py                 # Planner v2 — economic optimization (360 lines)
│   ├── crop_manager.py            # ROI table + season planning (413 lines)
│   ├── money_manager.py           # Budget control, ngăn cash âm (169 lines)
│   ├── task_queue.py              # Priority queue (115 lines)
│   ├── pathfinding.py             # BFS tìm đường (134 lines)
│   └── price_tracker.py           # Dynamic pricing history + trend (205 lines)
├── analysis/
│   ├── obs_logger.py              # Log obs ra JSONL
│   ├── benchmark.py               # N-episode benchmark, ghi CSV
│   └── wasted_action_counter.py   # WastedActionCountingAgent (thực đo, không placeholder)
├── tests/
│   └── test_agent_smoke.py        # 20+ episodes, assert no crash, no negative cash
└── logs/
    ├── phase1_report.md           # Báo cáo Giai đoạn 1
    ├── benchmark_v1_vs_v2_*.csv   ← kết quả 100 episodes v1 vs v2 thật
    └── ...
```

### Sự khác biệt v1 vs v2:

| Tính năng | Agent v1 (PlannerV1, G2 thuần) | Agent v2 (Planner, G3 economic) |
|-----------|-------------------------------|----------------------------------|
| Chọn cây trồng | Bất kỳ seed nào (theo thứ tự rẻ nhất) | Theo ROI/profit_per_day + season phase |
| Chọn seed mua | Rẻ nhất trước (WHEAT→CARROT→...) | ROI-ranked + opportunity cost check |
| Bán hàng | Bán tất cả ngay mỗi turn | Smart sell: giữ nếu giá đang tăng |
| Mua đất | Không | Có (early game, nếu tiết kiệm đáng) |
| Season awareness | Không | Có (early/mid/late phases) |
| Price tracking | Không | Có (trend, volatility) |

---

## 2. Phương pháp dựng lại Agent v1

**Không có git history** trong repo (không dùng git). Do đó dùng phương pháp 2:

→ Tạo `agent/planner_v1.py` là class **`PlannerV1` độc lập** (không kế thừa v2),
implement đúng spec Giai đoạn 2: WATER > HARVEST > PLANT (any seed) > BUY_SEED (cheapest) > MOVE.
Không có bất kỳ logic từ Giai đoạn 3.

---

## 3. Kết Quả Benchmark v1 vs v2 — 100 Episodes Mỗi Cặp

### Bảng so sánh trực tiếp:

| Metric | v1 vs `random` | v2 vs `random` | Δ (v2−v1) |
|--------|---------------|---------------|-----------|
| **Win rate** | **100.0%** | **100.0%** | 0% |
| Avg agent money | **$4,804** | $4,269 | **−$535 (−11.1%)** |
| Avg opp money | $31 | $12 | — |
| Avg crops harvested* | 59.0 | 10.6 | −48.4 |
| Avg wasted actions | **0** | **0** | 0 |
| Crashes | 0 | 0 | 0 |

| Metric | v1 vs `starter` | v2 vs `starter` | Δ (v2−v1) |
|--------|----------------|----------------|-----------|
| **Win rate** | **100.0%** | 75.0% | **−25.0%** |
| Avg agent money | **$4,767** | $4,219 | **−$548 (−11.5%)** |
| Avg opp money | $3,518 | $3,578 | — |
| Avg crops harvested* | 58.8 | 9.8 | −49.0 |
| Avg wasted actions | **0** | **0** | 0 |
| Crashes | 0 | 0 | 0 |

> \* `crops_harvested` đếm tổng yield_units giảm qua các step — WHEAT/CARROT có max 4-6 yield_units/lần nên v1 (ưu tiên WHEAT) cho số cao hơn. Metric này đo số lần "units thu hoạch", không phải số lần HARVEST action.

---

## 4. Phân Tích Nguyên Nhân v2 Tệ Hơn v1

**Đây là kết quả trung thực: economic optimization (G3) không cải thiện — thực tế làm agent tệ đi.**

### Nguyên nhân chính: v2 PASS quá nhiều

Trace 1 episode đại diện:

| Hành động | v1 (720 turns) | v2 (720 turns) |
|-----------|----------------|----------------|
| WATER | **245 (34.0%)** | 73 (10.1%) |
| PASS | **0 (0.0%)** | **351 (48.8%)** |
| HARVEST | 27 (3.8%) | 10 (1.4%) |
| PLANT | 57 (7.9%) | 20 (2.8%) |
| Sell orders/ep | 17 | 5 |
| Buy seed orders/ep | 36 | 22 |

**v2 đứng không (PASS) gần 50% thời gian** so với v1 không PASS lần nào.

### Nguyên nhân cụ thể trong code v2:

1. **Smart sell giữ hàng quá lâu**: `price_tracker.should_sell_now()` trả False khi giá tăng → hàng không bán kịp cuối game.

2. **ROI check lọc ra quá nhiều seed**: `opportunity_cost_analysis()` trả `save_for_land > buy_seed_now * 1.5` → agent không mua seed. Kết quả: ít cây hơn → ít việc → PASS.

3. **Season late filter quá conservative**: Ngày 20+ chỉ trồng cây `viable_at_day` → bỏ qua nhiều cơ hội.

4. **PASS sau khi shed đầy**: Khi không có seed và không có gì để làm → PASS. v1 vẫn tiếp tục tưới/di chuyển.

5. **Không có seed = không có việc**: v2 ít mua seed hơn v1 → ít cây hơn → nhiều turn không có việc → PASS.

---

## 5. Xác Minh `wasted_actions`

**Định nghĩa** (từ source code `_apply_unit_action()` dòng 312-530):

| Action | Điều kiện wasted |
|--------|-----------------|
| WATER | Tile không phải PLANT, hoặc đã `watered_today=True` |
| HARVEST | `yield_units ≤ 0`, hoặc cây chưa đủ tuổi |
| PLANT | Tile không phải None/LOCKED, hoặc không có seed |
| DIG | Tile là None, hoặc tile có animal |
| DROP | Không kề shed, hoặc inventory trống |
| NORTH/S/E/W | Đi ra ngoài bảng (0..9) |

**Kết quả đo thực** (qua `WastedActionCountingAgent` wrap):
- v1: **0.0 wasted/episode**
- v2: **0.0 wasted/episode**

Đây là sự thật — cả hai planner đều kiểm tra điều kiện trước khi phát action. Metric thực, không phải placeholder. **Không có sự khác biệt** về wasted_actions giữa v1 và v2.

---

## 6. Kết Luận Thẳng Thắn

> **Economic optimization (Giai đoạn 3) KHÔNG cải thiện agent — thực tế làm tệ hơn.**

| Tiêu chí | Thực tế |
|----------|---------|
| Win rate vs random | Bằng nhau (đều 100%) |
| Win rate vs starter | **v1 tốt hơn v2: 100% vs 75%** |
| Avg money vs random | **v1 tốt hơn v2: $4,804 vs $4,269** |
| Avg money vs starter | **v1 tốt hơn v2: $4,767 vs $4,219** |
| Wasted actions | Bằng nhau (đều 0) |

### Tại sao đây xảy ra:

v1 đơn giản nhưng **luôn bận rộn** (WATER/PLANT/HARVEST liên tục). v2 có logic thông minh hơn nhưng **thường rơi vào trạng thái "không có việc để làm"** (PASS ~49% thời gian) vì:
- ROI filter loại nhiều seed options
- Price tracker giữ hàng không bán
- Season filter tắt planting sớm

**Bài học**: Trong game nông nghiệp này, **throughput (số hành động hữu ích/turn) quan trọng hơn optimization quality**. v1 luôn làm gì đó có ích; v2 thỉnh thoảng "quá thông minh" và đứng yên.

---

## 7. Đề Xuất Sửa v2 (không tự ý implement)

Nếu muốn v2 thực sự tốt hơn v1, cần:

1. **Loại bỏ PASS khi idle**: Nếu không có task → tưới lại cây đã tưới hôm qua (redundant nhưng không wasted), hoặc di chuyển đến vị trí tốt hơn.
2. **Nới lỏng ROI filter**: Mua bất kỳ seed nào có ROI > 0 thay vì chỉ ROI cao nhất.
3. **Bán aggressively hơn**: Không giữ hàng chờ giá tốt — giá dynamic trong game này không đủ biến động để justify giữ.
4. **Tắt opportunity cost check** hoặc giảm threshold (1.5× quá cao).

---

## 8. Đề Xuất Giai Đoạn 4 (RL/Self-play)

> **Không tự ý bắt đầu code RL** — đây là đề xuất chuẩn bị, chờ xác nhận.

### 8.1 Chuẩn bị môi trường:
1. **Gym wrapper**: Bọc env thành `gym.Env` chuẩn
2. **Observation encoding**: Flatten obs complex → vector số
3. **Action masking**: `action_mask(state)` để RL agent không phát illegal actions
4. **Self-play infra**: ELO tracking, league training

### 8.2 Quan trọng từ benchmark này:
- **Dùng v1 làm RL baseline** (không phải v2) — v1 đang là agent tốt nhất
- RL policy cần đánh bại WR=100% vs starter của v1
- Reward shaping: thưởng action hữu ích, phạt PASS vô nghĩa

### 8.3 Algorithms phù hợp:
- **PPO** với action masking
- **MCTS** (game ngắn 720 turns, fully observable)
