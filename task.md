# Prompt tiếp theo — An toàn Git, xác nhận cô lập trend_penalty, và kế hoạch retrain PPO

## Việc 1 — Kiểm tra và commit an toàn (làm ngay, ưu tiên cao nhất)

1. Chạy `git status --short` — liệt kê chính xác file nào đang có thay đổi chưa commit.
2. Nếu `rl/obs_encoder.py`, `agent/economic_model.py`, `agent/price_tracker.py` nằm trong danh sách chưa commit — **commit ngay lập tức** với message rõ ràng mô tả đúng nội dung (ví dụ: `feat(rl): add price trend/volatility + opponent animal encoding to obs_encoder (OBS_SIZE 540->558)`, `feat(economic_model): add optional trend_penalty reference heuristic for Phase 6`).
3. Xác nhận lại bằng `git log --oneline -5` sau khi commit, và `git status --short` phải trống (clean working tree).
4. Từ giờ về sau, nhắc bản thân (Gemini/CodeWhale) **commit sau mỗi nhóm thay đổi hoàn chỉnh**, không để dồn nhiều phiên làm việc vào 1 commit hoặc để uncommitted kéo dài — dự án này có lịch sử làm việc dài và phức tạp, mất code giữa chừng sẽ rất tốn công làm lại.

## Việc 2 — Xác nhận `trend_penalty` không vô tình lọt vào production

1. Kiểm tra `agent/planner.py` (production, đang dùng Goose-only default): nó có gọi đến `composite_score_v2` hay bất kỳ hàm nào chứa `trend_penalty` không? Trích dẫn cụ thể có/không.
2. Nếu **có** gọi tới (dù gián tiếp) — đây là vấn đề, vì quyết định trước đó là giữ Goose-only làm production default cho đến khi có bằng chứng thống kê đủ mạnh (paired benchmark K=30) chứng minh phương án khác tốt hơn. Cần tách `trend_penalty`/`composite_score_v2` ra khỏi luồng production ngay, chỉ giữ làm hàm độc lập để nghiên cứu.
3. Nếu **không** gọi tới — xác nhận rõ ràng bằng 1 câu, không cần sửa gì.

## Việc 3 — Kế hoạch retrain PPO baseline với obs 558 dims

Vì checkpoint `ppo_baseline.zip` (Aug 24) không còn tương thích với OBS_SIZE=558, cần chạy lại baseline (không phải full training, chỉ verify pipeline như các lần trước):

1. Xóa hoặc đổi tên checkpoint cũ (giữ lại làm backup, ví dụ `ppo_baseline_540dim_backup.zip`) để tránh nhầm lẫn.
2. Chạy lại `rl/train_ppo_baseline.py` với quy mô nhỏ tương tự trước (14,400 timesteps), xác nhận:
   - Pipeline chạy được với obs 558 dims, không lỗi shape.
   - Action mask vẫn hoạt động đúng.
   - Action distribution: có thấy FEED/CARE/BUILD (chăn nuôi) xuất hiện nhiều hơn 0% chưa, hay vẫn cần thêm timesteps? (đây là vấn đề tồn đọng từ trước, chưa giải quyết)
3. Báo cáo kết quả, **không tự ý scale lên training dài hạn** — dừng lại chờ xác nhận tiếp theo, đúng nếp làm việc đã thiết lập từ đầu dự án.

## Kết quả cần nộp lại
- Xác nhận working tree đã sạch (đã commit hết).
- Xác nhận `trend_penalty` có bị production dùng nhầm không, và đã tách nếu cần.
- Kết quả chạy thử PPO baseline với obs mới (558 dims), đặc biệt chú ý action distribution cho phần chăn nuôi.