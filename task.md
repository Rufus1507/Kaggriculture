Đúng. Với report hiện tại, bạn **không cần viết lại Phase 3 từ đầu**. Prompt dưới đây nên yêu cầu Antigravity **audit implementation hiện tại → sửa các gap → chạy lại toàn bộ verification → chỉ kết luận PASS khi có bằng chứng**.

Bạn có thể copy nguyên khối này vào Antigravity:

# ANTIGRAVITY TASK — FINALIZE PHASE 3

## Action Space Expansion & Action Mask — Final Verification & Hardening

Bạn đang tiếp quản một repository Kagriculture đã có implementation Phase 3.

**KHÔNG được triển khai lại Phase 3 từ đầu.**

Nhiệm vụ của bạn là:

> **Audit implementation hiện tại, tìm tất cả gap còn lại so với Phase 3 Specification, sửa các gap cần thiết, chạy regression + trajectory verification, và chỉ kết luận PHASE 3 = PASS khi toàn bộ Exit Criteria được chứng minh bằng test/log thực tế.**

---

# 0. Phase 3 Specification chính thức

Phase 3 có mục tiêu:

> Sửa triệt để lỗi thiếu `PICKUP/PLACE` khiến RL không chơi được chuỗi Livestock.

Các file chính:

```text
rl/action_encoder.py
rl/action_mask.py
tests/test_action_mask.py
```

Action Mask:

```python
get_action_mask(state) -> np.ndarray(bool)
```

Phải state-dependent và chỉ bật các action hợp lệ.

Exit Criteria bắt buộc:

```text
FEED   > 0%
CARE   > 0%
PICKUP > 0%
PLACE  > 0%
```

trên Expert Trajectory.

---

# 1. Implementation hiện tại

Implementation hiện tại báo cáo:

```text
N_FARMER_ACTIONS = 27

Action IDs:
0  NORTH
1  SOUTH
2  EAST
3  WEST
4  PASS
5  WATER
6  HARVEST
7  DIG
8  DROP
9  PLANT_WHEAT
10 PLANT_CARROT
11 PLANT_TOMATO
12 PLANT_STRAWBERRY
13 PLANT_MELON
14 FERTILIZE
15 BUILD_COOP
16 BUILD_PASTURE
17 CARE
18 FEED
19 COLLECT_FERTILIZER
20 PICKUP_WHEAT
21 PICKUP_GOOSE
22 PICKUP_COW
23 PICKUP_SHEEP
24 PLACE_GOOSE
25 PLACE_COW
26 PLACE_SHEEP
```

Hiện có:

```text
12/12 Phase 3 tests PASS
27/27 encoder roundtrip PASS
43,140 Expert transitions
0 invalid expert actions
FEED   = 1.41%
CARE   = 1.21%
PICKUP = 1.55%
PLACE  = 0.74%
```

Tuy nhiên implementation report vẫn còn một số điểm cần được audit và harden.

---

# 2. NGUYÊN TẮC TUYỆT ĐỐI

Trong toàn bộ task này:

### KHÔNG được

* Không train BC.
* Không train PPO.
* Không thay đổi reward.
* Không thay đổi environment game rules.
* Không sửa Economic Model.
* Không sửa Market Model.
* Không sửa Opponent Model.
* Không thêm heuristic chỉ để làm FEED/CARE/PICKUP/PLACE xuất hiện.
* Không hard-code action để giả tạo PASS.
* Không xóa test cũ.
* Không disable test.
* Không catch exception chỉ để test chuyển xanh.
* Không đổi expected result để phù hợp implementation sai.
* Không tự ý đổi Action ID nếu không chứng minh cần thiết.
* Không tạo Action mới chỉ vì specification ban đầu có tên khác nếu engine không hỗ trợ action đó.

### Được phép

* Sửa `rl/action_encoder.py`.
* Sửa `rl/action_mask.py`.
* Sửa `tests/test_action_mask.py`.
* Sửa integration code tối thiểu nếu cần để Action Space/Mask hoạt động đúng.
* Thêm test.
* Thêm script verification nếu cần.
* Thêm log/report.
* Sửa documentation.

---

# 3. BƯỚC 1 — AUDIT REPOSITORY

Trước khi sửa bất kỳ code nào, inspect:

```text
rl/action_encoder.py
rl/action_mask.py
tests/test_action_mask.py
```

và tìm tất cả nơi sử dụng:

```text
Action
N_FARMER_ACTIONS
action_id
encode_action
decode_action
get_action_mask
action_mask
PICKUP
PLACE
FEED
CARE
HARVEST
COLLECT_MILK
COLLECT_FERTILIZER
```

Đồng thời inspect:

```text
Environment.step()
Planner
Rule Expert
Action decoder
Action execution path
Inventory representation
Pasture representation
Coop representation
Animal state
Crop state
Market/trade state
```

Mục tiêu là xác định **canonical Kagriculture Engine action contract**.

Không được đoán semantics từ tên action.

---

# 4. BƯỚC 2 — XÁC NHẬN 27 ACTION SPACE

Kiểm tra:

```python
N_FARMER_ACTIONS == 27
```

và:

```python
Action IDs == 0..26
```

Kiểm tra:

```python
len(Action) == 27
len(set(action.value for action in Action)) == 27
```

Nếu implementation hiện tại đã đúng thì **không thay đổi**.

---

# 5. BƯỚC 3 — GIẢI QUYẾT SPECIFICATION MISMATCH

Specification ban đầu mô tả:

```text
Move
Plant
Livestock
Inventory
Trade
```

nhưng canonical implementation hiện tại là:

```text
Movement
Control
Agriculture
Infrastructure
Livestock
Shed/Inventory
```

Không được đổi Action ID chỉ để khớp văn bản cũ.

Hãy xác minh canonical engine action contract.

Nếu 27-action mapping hiện tại là đúng với engine:

**giữ nguyên.**

Sau đó cập nhật documentation:

```text
The original Phase 3 specification described logical action
groups. The final implementation follows the canonical
Kagriculture engine action contract and therefore retains
PASS at ID 4 and the exact engine-defined action ordering.
```

---

# 6. BƯỚC 4 — KIỂM TRA COLLECT_MILK

Specification ban đầu đề cập:

```text
COLLECT_MILK
```

Implementation hiện tại không có Action riêng:

```text
COLLECT_MILK
```

nhưng có:

```text
HARVEST
```

Phải inspect engine để xác định:

```text
Có action COLLECT_MILK riêng?
```

hay:

```text
HARVEST là action canonical dùng để collect animal products.
```

Nếu engine dùng:

```text
HARVEST
```

cho milk:

**không thêm COLLECT_MILK.**

Phải ghi rõ trong documentation:

```text
COLLECT_MILK is represented by the canonical HARVEST action
in the current Kagriculture engine and is therefore not a
separate discrete action.
```

Nếu engine thực sự có action riêng mà implementation đang thiếu:

**sửa Action Space + Encoder + Mask + Tests.**

Không được đoán.

---

# 7. BƯỚC 5 — CANONICAL ACTION MASK API

Đảm bảo:

```python
get_action_mask(state)
```

là API canonical.

Output:

```python
np.ndarray
dtype == bool
shape == (N_FARMER_ACTIONS,)
```

Bắt buộc:

```python
mask.dtype == np.bool_
mask.shape == (27,)
```

Nếu repository có:

```python
action_mask(obs)
```

và đây là backward-compatible adapter trả về:

```text
float32
```

thì giữ lại để tránh regression.

Nhưng documentation phải nói rõ:

```text
get_action_mask()
    canonical
    bool

action_mask()
    legacy compatibility adapter
    float32
```

Không để 2 API có semantics khác nhau.

---

# 8. BƯỚC 6 — KIỂM TRA ACTION ENCODER

Bắt buộc kiểm tra:

```python
for action in Action:
    assert decode_action(encode_action(action)) == action
```

hoặc semantic equivalent.

Kiểm tra toàn bộ:

```text
0..26
```

Không được có:

```text
duplicate ID
missing ID
unknown ID
silent fallback
```

Kiểm tra unknown ID:

```python
decode_action(999999)
```

phải raise exception rõ ràng hoặc xử lý theo canonical project contract.

Không được silently chuyển thành PASS.

---

# 9. BƯỚC 7 — KIỂM TRA PARAMETER PRESERVATION

Nếu action engine có parameter:

```text
target
item
quantity
location
...
```

thì phải test:

```text
Action
→ Encoder
→ ID
→ Decoder
→ Action
```

không làm mất semantic information.

Nếu 27 action hiện tại hoàn toàn parameterless:

ghi rõ:

```text
The current discrete action contract is parameterless.
```

---

# 10. BƯỚC 8 — ACTION MASK LEGALITY

Mask chỉ biểu diễn:

```text
LEGAL / ILLEGAL
```

Không biểu diễn:

```text
GOOD / BAD STRATEGY
```

Ví dụ:

```text
Giá wheat thấp
```

không được tự động làm:

```text
SELL = False
```

nếu engine vẫn cho phép SELL.

Economic decision sẽ thuộc Phase 5/6.

---

# 11. BƯỚC 9 — LIVESTOCK MASK AUDIT

Kiểm tra chính xác các action:

```text
BUILD_PASTURE
PLACE_COW
FEED
CARE
COLLECT_FERTILIZER
HARVEST
PICKUP_WHEAT
PICKUP_GOOSE
PICKUP_COW
PICKUP_SHEEP
PLACE_GOOSE
PLACE_COW
PLACE_SHEEP
```

---

## 11.1 PLACE_COW

Phải test tối thiểu:

### Case A

```text
cow inventory = 0
```

Expected:

```python
mask[PLACE_COW] == False
```

### Case B

```text
cow inventory > 0
pasture exists
pasture has capacity
```

Expected:

```python
mask[PLACE_COW] == True
```

### Case C

```text
cow inventory > 0
pasture exists
pasture full
```

Expected:

```python
mask[PLACE_COW] == False
```

### Case D

```text
cow inventory > 0
no valid destination
```

Expected:

```python
mask[PLACE_COW] == False
```

Nếu engine cho phép PLACE vào shed thay vì pasture, phải xác minh semantics từ engine trước.

---

# 12. BƯỚC 10 — PICKUP AUDIT

Kiểm tra:

```text
PICKUP_WHEAT
PICKUP_GOOSE
PICKUP_COW
PICKUP_SHEEP
```

Mỗi action phải có:

```text
negative case
positive case
```

Ví dụ:

```text
No wheat in shed → False
Wheat available + correct location → True
```

Nếu engine có inventory capacity:

```text
Inventory full → False
```

Nếu engine không có capacity constraint:

ghi rõ trong documentation.

---

# 13. BƯỚC 11 — FEED AUDIT

Test:

```text
No animal → False
No feed resource → False
Animal already fed → False
Animal + feed available + legal state → True
```

Không được chỉ kiểm tra:

```text
animal exists
```

nếu engine có các điều kiện khác.

---

# 14. BƯỚC 12 — CARE AUDIT

Test:

```text
No animal → False
Animal already cared → False
Animal needs care → True
```

Nếu engine có resource/worker requirement:

test luôn.

---

# 15. BƯỚC 13 — HARVEST AUDIT

Không được tự định nghĩa "mature" nếu engine đã có canonical state.

Inspect engine.

Test ít nhất:

```text
Not harvestable → False
Harvestable → True
```

Nếu canonical legality được engine xác định bởi:

```text
yield > 0
```

thì giữ logic đó và ghi rõ:

```text
HARVEST is legal when the engine reports a harvestable
crop/product state (yield > 0).
```

---

# 16. BƯỚC 14 — BUILD_PASTURE AUDIT

Test:

```text
Insufficient money → False
Invalid tile → False
Already occupied → False
Valid empty tile + requirements met → True
```

Chỉ áp dụng điều kiện thực sự tồn tại trong engine.

---

# 17. BƯỚC 15 — DROP AUDIT

Test:

```text
Inventory empty → False
Inventory has item + legal shed state → True
```

Nếu DROP không yêu cầu shed trong engine thì không được tự thêm constraint.

---

# 18. BƯỚC 16 — MASK DETERMINISM

Bắt buộc thêm test:

```python
mask1 = get_action_mask(state)
mask2 = get_action_mask(state)

assert np.array_equal(mask1, mask2)
```

Cùng state:

```text
→ cùng mask
```

Không được có random.

---

# 19. BƯỚC 17 — MASK SAFETY

Với mọi valid non-terminal state:

```python
assert mask.any()
```

Nếu:

```python
mask.any() == False
```

thì:

1. xác định state có phải terminal không;
2. nếu terminal → xử lý theo terminal contract;
3. nếu non-terminal → FAIL.

Không được bật PASS chỉ để tránh all-False mask nếu engine không cho phép.

---

# 20. BƯỚC 18 — POLICY INTEGRATION SAFETY

Nếu policy tạo logits:

```text
logits
```

mask phải được áp dụng trước sampling.

Expected logic:

```python
masked_logits = logits.copy()
masked_logits[~mask] = -np.inf
```

Sau đó mới:

```text
softmax
sampling
```

Không được:

```text
sample
→ check mask
```

Phải:

```text
mask
→ restrict logits
→ sample
```

---

# 21. BƯỚC 19 — INVALID ACTION GUARANTEE

Trong integration test:

```text
Policy
→ Action ID
```

phải đảm bảo:

```python
mask[action_id] is True
```

Nếu policy chọn action masked:

```text
FAIL
```

Không silently convert sang PASS.

---

# 22. BƯỚC 20 — UNIT TEST MATRIX

Mở rộng:

```text
tests/test_action_mask.py
```

thành test matrix đầy đủ.

Tối thiểu:

```text
1. mask shape
2. mask dtype
3. action IDs
4. no duplicate IDs
5. encoder roundtrip
6. invalid action ID
7. PLACE_COW without cow
8. PLACE_COW with cow
9. PLACE_COW pasture full
10. PICKUP_WHEAT without wheat
11. PICKUP_WHEAT with wheat
12. FEED without animal
13. FEED without wheat
14. FEED valid
15. CARE without animal
16. CARE already completed
17. CARE valid
18. HARVEST invalid
19. HARVEST valid
20. BUILD_PASTURE invalid
21. BUILD_PASTURE valid
22. DROP empty inventory
23. DROP valid
24. COLLECT_FERTILIZER invalid
25. COLLECT_FERTILIZER valid
26. deterministic mask
27. no illegal action enabled
28. no-all-False non-terminal state
29. Expert trajectory validity
30. Action frequency
```

Không nhất thiết phải đúng 30 test function; có thể parameterize.

---

# 23. BƯỚC 21 — FULL REGRESSION

Chạy toàn bộ test suite:

```bash
pytest -q
```

Không chỉ:

```bash
pytest tests/test_action_mask.py
```

Report phải ghi:

```text
Phase 3 tests:
XX passed
0 failed

Full repository regression:
XXX passed
0 failed
0 errors
```

Nếu có warning:

```text
WARNING
```

phải inspect.

Phase 3 specification yêu cầu không có warning/exception liên quan đến implementation.

Không được suppress warning để đạt PASS.

---

# 24. BƯỚC 22 — EXPERT TRAJECTORY

Chạy Expert Agent với nhiều seed.

Mục tiêu tối thiểu:

```text
60 full episodes
```

hoặc sử dụng trajectory benchmark hiện có nếu đã chuẩn hóa.

Log:

```text
episode
turn
state
action_id
action_name
mask_valid
```

Mỗi transition phải satisfy:

```python
mask[action_id] == True
```

Tính:

```text
total transitions
invalid actions
invalid action rate
```

Expected:

```text
invalid actions = 0
```

---

# 25. BƯỚC 23 — ACTION FREQUENCY

Tính tự động từ raw trajectory.

Không nhập tay.

Bắt buộc thống kê riêng:

```text
FEED
CARE
PICKUP_WHEAT
PICKUP_GOOSE
PICKUP_COW
PICKUP_SHEEP
PLACE_GOOSE
PLACE_COW
PLACE_SHEEP
```

và aggregate:

```text
PICKUP
PLACE
```

Exit Criteria:

```text
FEED > 0%
CARE > 0%
PICKUP > 0%
PLACE > 0%
```

---

# 26. BƯỚC 24 — FREQUENCY CONSISTENCY

Tất cả percentages phải dùng cùng denominator:

```python
rate = count / total_transitions * 100
```

Tạo category exhaustive.

Tổng frequency phải xấp xỉ:

```text
100%
```

Ví dụ:

```python
assert abs(sum(all_action_rates) - 100.0) < 0.1
```

Nếu không đạt:

**không được PASS.**

Tìm action/category bị thiếu.

Không sửa bằng cách thay đổi denominator.

---

# 27. BƯỚC 25 — LIVESTOCK END-TO-END TRAJECTORY

Phải chứng minh được chain:

```text
BUILD_PASTURE
    ↓
PICKUP_COW
    ↓
PLACE_COW
    ↓
PICKUP_WHEAT
    ↓
FEED
    ↓
CARE
    ↓
HARVEST / COLLECT_MILK
```

Nếu engine/Planner yêu cầu action trung gian:

giữ action trung gian.

Không ép trajectory bằng cách bypass Environment.

Mục tiêu là chứng minh Action Space + Mask **không block livestock lifecycle**.

---

# 28. BƯỚC 26 — CROP REGRESSION

Không được chỉ test Livestock.

Phải đảm bảo:

```text
PLANT
WATER
FERTILIZE
HARVEST
DROP
```

không bị phá bởi Action Space mới.

Test ít nhất:

```text
crop chưa harvestable → HARVEST False
crop harvestable → HARVEST True
```

---

# 29. BƯỚC 27 — DOCUMENTATION

Cập nhật:

```text
docs/phase3_action_audit.md
```

Nếu file không tồn tại:

tạo file.

Phải ghi:

## Canonical Action Space

|  ID | Action      | Engine Format | Category  |
| --: | ----------- | ------------- | --------- |
|   0 | NORTH       | ...           | Movement  |
| ... | ...         | ...           | ...       |
|  26 | PLACE_SHEEP | ...           | Livestock |

## Mask Rules

Mô tả legality rule của từng action quan trọng.

## Compatibility

Giải thích:

```text
get_action_mask → bool
action_mask → legacy float32 adapter
```

## COLLECT_MILK

Giải thích rõ:

```text
COLLECT_MILK separate action
```

hoặc:

```text
COLLECT_MILK represented by HARVEST
```

theo engine thực tế.

---

# 30. BƯỚC 28 — PHASE 3 SUMMARY JSON

Tạo/cập nhật:

```text
logs/phase3/summary.json
```

Schema tối thiểu:

```json
{
  "phase": 3,
  "status": "PASS",
  "action_space": {
    "num_actions": 27,
    "ids_contiguous": true,
    "duplicate_ids": 0
  },
  "encoder": {
    "roundtrip_pass": true
  },
  "mask": {
    "shape": [27],
    "dtype": "bool",
    "deterministic": true,
    "nonterminal_all_false_states": 0
  },
  "tests": {
    "phase3_passed": 0,
    "phase3_failed": 0,
    "full_regression_passed": 0,
    "full_regression_failed": 0
  },
  "expert_trajectory": {
    "episodes": 0,
    "transitions": 0,
    "invalid_actions": 0,
    "invalid_action_rate": 0.0
  },
  "frequency": {
    "FEED": 0.0,
    "CARE": 0.0,
    "PICKUP": 0.0,
    "PLACE": 0.0
  },
  "exit_criteria": {
    "feed_gt_zero": true,
    "care_gt_zero": true,
    "pickup_gt_zero": true,
    "place_gt_zero": true,
    "all_tests_pass": true,
    "full_regression_pass": true,
    "expert_invalid_actions_zero": true
  }
}
```

Các giá trị phải được generate từ kết quả thực tế.

**Không được hard-code PASS.**

---

# 31. BƯỚC 29 — FINAL PASS GATE

Chỉ được ghi:

```text
PHASE 3 = PASS
```

nếu TẤT CẢ đều đúng:

```text
[PASS] 27 canonical actions verified
[PASS] IDs unique and contiguous
[PASS] Encoder roundtrip 100%
[PASS] Canonical mask returns bool[27]
[PASS] Deterministic mask
[PASS] No illegal action enabled
[PASS] No all-False valid non-terminal state
[PASS] PLACE_COW legality verified
[PASS] PICKUP legality verified
[PASS] FEED legality verified
[PASS] CARE legality verified
[PASS] HARVEST legality verified
[PASS] Full livestock chain verified
[PASS] Expert invalid actions = 0
[PASS] FEED > 0%
[PASS] CARE > 0%
[PASS] PICKUP > 0%
[PASS] PLACE > 0%
[PASS] Frequency sums to ~100%
[PASS] Phase 3 tests all pass
[PASS] Full regression passes
[PASS] No unresolved Phase 3 warning/error
```

Chỉ cần một mục:

```text
FAIL
```

thì:

```text
PHASE 3 = NOT READY
```

và báo chính xác blocker.

---

# 32. FINAL REPORT FORMAT

Khi hoàn thành, trả về report theo format:

```text
# PHASE 3 FINAL VERIFICATION

## Status
PASS / NOT READY

## Code Changes
- file
- change
- reason

## Action Space
27 / 27 verified

## Encoder
27 / 27 roundtrip

## Mask
shape:
dtype:
deterministic:
illegal actions:
all-false states:

## Tests
Phase 3:
Full regression:

## Expert Trajectory
episodes:
transitions:
invalid:
invalid rate:

## Action Distribution
FEED:
CARE:
PICKUP:
PLACE:

## Livestock Chain
BUILD_PASTURE:
PICKUP_COW:
PLACE_COW:
PICKUP_WHEAT:
FEED:
CARE:
HARVEST/COLLECT_MILK:

## Remaining Risks
...

## Final Decision
PHASE 3 = PASS
```

Nếu chưa đạt:

```text
PHASE 3 = NOT READY
```

và phải ghi:

```text
BLOCKER:
ROOT CAUSE:
FILES:
REQUIRED FIX:
```

---

# 33. QUY TẮC CUỐI CÙNG

**Không được báo PASS chỉ vì code tồn tại.**

Phase 3 chỉ thực sự hoàn thành khi chứng minh được:

```text
                    ┌─────────────────┐
                    │   Game State    │
                    └────────┬────────┘
                             ↓
                    ┌─────────────────┐
                    │  Action Mask    │
                    └────────┬────────┘
                             ↓
                  Legal Action Space
                             ↓
                    ┌─────────────────┐
                    │ Expert / Policy │
                    └────────┬────────┘
                             ↓
                    ┌─────────────────┐
                    │ Action Encoder  │
                    └────────┬────────┘
                             ↓
                       Action ID
                             ↓
                    ┌─────────────────┐
                    │ Kagriculture    │
                    │ Engine          │
                    └────────┬────────┘
                             ↓
                         Next State
```

Và đặc biệt phải chứng minh được:

```text
BUILD_PASTURE
      ↓
PLACE_COW
      ↓
PICKUP_WHEAT
      ↓
FEED
      ↓
CARE
      ↓
HARVEST / COLLECT_MILK
```

không còn bị Action Space hoặc Action Mask chặn sai.

**Sau khi Phase 3 PASS, KHÔNG train ngay trong task này.**

Chỉ báo cáo rằng repository đã đủ điều kiện để chuyển sang:

```text
PHASE 4 — Modular Rule-Based Expert Architecture
```
