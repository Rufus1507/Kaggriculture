# Prompt cho Antigravity — Retrofit Chăn Nuôi (Livestock) vào Giai đoạn 1–5 đã có

## Bối cảnh
Phát hiện: toàn bộ pipeline đã xây (Giai đoạn 1-5) **bỏ sót hoàn toàn phần chăn nuôi** (Goose/Egg, Cow/Milk, Sheep/Wool), dù hạ tầng đã âm thầm chừa chỗ sẵn (`AnimalTile` trong `state.py`, action `BUILD_COOP/BUILD_PASTURE/CARE/FEED/COLLECT_FERTILIZER` trong action space RL). Đây có thể chính là một phần lý do PPO baseline vừa rồi cho kết quả phẳng — các action chăn nuôi này chưa từng được logic nào (v1, v2, hay market_policy) sử dụng.

**Không restart từ Giai đoạn 1.** Hạ tầng chung (wrapper, BFS pathfinding, ELO self-play, checkpoint schema, PPO pipeline) không phụ thuộc crop hay livestock — giữ nguyên. Chỉ bổ sung phần logic chăn nuôi vào đúng những chỗ còn thiếu trong code hiện có.

**Quy tắc quan trọng:** Mọi số liệu về chăn nuôi (giá con giống, sản lượng sữa/trứng/lông, lượng Wheat cần cho ăn mỗi ngày...) phải lấy trực tiếp từ `reference/kaggle-environments/` đã clone (source code thật), **không dùng số liệu từ tài liệu tôi vừa gửi** vì tài liệu đó tổng hợp từ ChatGPT, có thể sai hoặc lỗi thời — bài học từ lần trước với bảng giá cây trồng.

---

## Retrofit vào Giai đoạn 1 (Hiểu game) — bổ sung

1. Đọc lại kỹ phần livestock trong source code đã clone: animal lifecycle (mua động vật, xây `coop`/`pasture`, cho ăn `Wheat` hằng ngày, chăm sóc `CARE`, thu sản phẩm), và cơ chế `fertilizer` nếu animal tạo ra fertilizer làm input cho crop.
2. Cập nhật `logs/phase1_report.md`: thêm mục trả lời cụ thể — loại động vật nào tồn tại, chi phí mua, chu kỳ cho ăn/chăm sóc, sản phẩm và tần suất thu hoạch, điều kiện animal chết/bệnh nếu có (tương tự "watered 2 ngày liên tiếp → weed" ở crop).

## Retrofit vào Giai đoạn 2 (Rule-based Agent v1) — bổ sung quan trọng nhất

1. Tạo `agent/livestock_manager.py` (module mới, tương tự `crop_manager.py`): theo dõi từng animal tile — đã cho ăn hôm nay chưa (`fed_today`), đã chăm sóc chưa (`cared_today`), sản phẩm đã sẵn sàng thu chưa.
2. Cập nhật `agent/task_queue.py`: thêm các task chăn nuôi vào priority queue, đặt thứ tự ưu tiên hợp lý cùng với crop tasks (ví dụ: FEED/CARE animal có thể cần ưu tiên ngang WATER vì cũng là "duy trì sự sống" hằng ngày — nhưng xác nhận độ ưu tiên thật dựa trên luật game, không đoán).
3. Cập nhật `agent/planner_v1.py` (PlannerV1): thêm bước feed/care/collect vào chu trình quyết định mỗi turn, tương tự cách nó xử lý water/harvest cho crop hiện tại — **giữ nguyên triết lý "rule-based đơn giản, luôn bận rộn"** đã chứng minh hiệu quả ở v1 (baseline ELO 1435).
4. Chạy lại `tests/test_agent_smoke.py` — xác nhận agent vẫn không crash khi có thêm logic chăn nuôi, animal không bị "quên cho ăn" dẫn đến chết/mất (nếu game có cơ chế đó).
5. Benchmark nhanh: PlannerV1 (đã có livestock) vs `random` và vs `starter`, 30-50 episodes, so sánh với baseline cũ (không có livestock) — kỳ vọng agent kiếm được nhiều tiền hơn nếu chăn nuôi thực sự có lợi.

## Retrofit vào Giai đoạn 3 (Economic Optimization v2)

1. Mở rộng `agent/crop_manager.py` (hoặc tách thêm file `agent/economic_model.py` nếu hợp lý hơn): tính `profit_per_day` cho **cả crop và livestock** trên cùng một thang đo, để so sánh trực tiếp — ví dụ Cow (chi phí Wheat/ngày, doanh thu Milk) vs Tomato, theo đúng công thức `expected_revenue - input_cost) / time`.
2. Thêm logic chọn lựa: với vốn/đất/lao động hiện có, agent nên đầu tư crop, livestock, hay giữ tiền — tái dùng khung `opportunity_cost_analysis()` đã có, mở rộng cho cả 2 loại tài sản.
3. **Lưu ý quan trọng từ bài học trước**: v2 hiện tại đang có vấn đề PASS quá nhiều vì bộ lọc ROI quá chặt. Khi thêm livestock vào bộ lọc này, cẩn thận không làm agent càng dễ "không có gì đủ tốt để làm" — nếu không chắc, ưu tiên logic đơn giản/rộng rãi hơn là quá tối ưu.
4. Chạy lại benchmark v1 vs v2 (100 episodes, như đã làm trước) — bây giờ cả hai đều có livestock — xem so sánh có đổi khác không so với kết quả cũ (v1 thắng v2).

## Retrofit vào Giai đoạn 4 (RL Infrastructure) — xác minh, không xây lại

1. Actions `BUILD_COOP/BUILD_PASTURE/CARE/FEED/COLLECT_FERTILIZER` đã có sẵn trong action space (ID 15-19) — kiểm tra lại điều kiện `action_mask` cho các action này trong `rl/action_mask.py` có đúng thực tế game không (đọc lại từ source, đừng tin lại điều kiện cũ nếu chưa từng test kỹ).
2. Kiểm tra `rl/obs_encoder.py`: 100 tiles × 5 dims hiện tại có đủ để encode đầy đủ trạng thái animal tile không (loại động vật, đã cho ăn/chăm sóc chưa, sản phẩm sẵn sàng chưa)? Nếu encoding hiện tại chỉ đủ cho crop mà thiếu field cho animal, đây có thể là lý do PPO không bao giờ học dùng các action chăn nuôi — sửa lại encoding nếu cần, ghi rõ thay đổi.
3. Chạy lại smoke test `test_env_wrapper.py` sau khi sửa.

## Retrofit vào Giai đoạn 5 (PPO baseline)

1. Việc này phụ thuộc kết quả điều tra `market_policy=None` (đã yêu cầu ở prompt trước) — nếu heuristic market_policy tạm thời đã được plug, đảm bảo nó cũng bao gồm việc mua động vật/xây coop-pasture, không chỉ mua seed.
2. Sau khi cả obs encoding và market_policy đã hỗ trợ livestock, chạy lại baseline PPO 14,400 timesteps, so sánh action distribution — kỳ vọng FEED/CARE/COLLECT không còn ở mức 0%.
3. **Thêm một xác minh nhỏ khi eval:** lần chạy PPO trước cho kết quả `min=max` tuyệt đối trên 20 episode test (ví dụ $2,650 mọi episode) — kiểm tra rõ script eval có dùng seed khác nhau cho mỗi episode không, và policy có đang chạy ở chế độ `deterministic=True` hay không. Nếu seed cố định/policy deterministic khiến 20 "episode" thực chất là lặp lại 1 lần chạy, sửa script eval để dùng seed ngẫu nhiên mỗi episode, đảm bảo con số min/max/avg phản ánh đúng biến thiên thật.

---

## Kết quả cần nộp lại
Báo cáo theo từng giai đoạn đã retrofit, đặc biệt:
- Livestock mechanics thật (từ source code) khác gì so với tài liệu tôi gửi (nếu có khác biệt, nêu rõ).
- Benchmark PlannerV1-with-livestock vs baseline cũ.
- Benchmark v1 vs v2 sau khi cả hai có livestock — kết luận có đổi so với trước không.
- Xác nhận obs encoding đã đủ cho animal state hay chưa, và đã sửa gì nếu thiếu.

**Dừng lại sau khi hoàn thành retrofit Giai đoạn 1-4, báo cáo trước khi chạy lại PPO ở Giai đoạn 5** — vì việc chạy PPO còn phụ thuộc kết quả điều tra market_policy đang chờ riêng.