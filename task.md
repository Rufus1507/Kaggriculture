# Prompt cho Antigravity — Thiết lập chuẩn Benchmark & Kiểm định lại quyết định Goose-only vs Composite v2

## Ghi nhận phát hiện quan trọng
Bạn đã phát hiện đúng: môi trường Kaggriculture không deterministic giữa các lần `make()` mới (giá thị trường/weed seed ngẫu nhiên), và nhiều benchmark trước đây trong dự án có thể đã vô tình tái sử dụng cùng 1 env object, khiến "N episodes" trông giống hệt nhau nhưng thực chất chỉ là 1 điều kiện thị trường lặp lại. Với độ lệch chuẩn thực tế ~$3,000, nhiều so sánh trước đây có chênh lệch nhỏ hơn hoặc xấp xỉ mức nhiễu này (đặc biệt là Goose-only vs Composite v2: $8,841 vs $12,276) — **chưa chắc là khác biệt thật, cần kiểm định lại đúng cách.**

## Bước 1 — Thiết lập chuẩn Paired-Seed Benchmark (áp dụng cho mọi so sánh từ giờ trở đi)

Thay vì lấy trung bình độc lập từng phương án trên N episode ngẫu nhiên riêng biệt (tốn nhiều episode mới đạt độ tin cậy vì nhiễu thị trường lớn), dùng thiết kế **so sánh cặp cùng seed (paired comparison)**:

1. Chọn trước một tập hợp K seed cố định (ví dụ K=30-50 seed số nguyên bất kỳ).
2. Với MỖI seed, tạo env mới bằng đúng seed đó, chạy TỪNG phương án cần so sánh (ví dụ Goose-only và Composite v2) trên cùng seed này — đảm bảo cả 2 phương án đối mặt với cùng điều kiện thị trường/weed khởi tạo y hệt nhau.
3. Tính hiệu số `diff_i = score_variant1(seed_i) - score_variant2(seed_i)` cho từng seed, rồi lấy trung bình và độ lệch chuẩn của các hiệu số này (paired t-test đơn giản) — cách này loại bỏ hoàn toàn nhiễu thị trường ra khỏi phép so sánh, mạnh hơn nhiều so với so sánh trung bình độc lập.
4. Báo cáo: `mean_diff`, `std_diff`, và ước lượng ý nghĩa thống kê đơn giản (ví dụ: `mean_diff` có lớn hơn `2 * std_diff/sqrt(K)` hay không — nếu có, khác biệt đủ tin cậy để kết luận).

**Viết hàm benchmark chuẩn này thành 1 module dùng chung** (`analysis/paired_benchmark.py`) để mọi so sánh biến thể agent từ giờ trở đi đều dùng lại, tránh lặp lại lỗi tái sử dụng env cũ.

## Bước 2 — Kiểm định lại quyết định Goose-only vs Composite v2 bằng phương pháp mới

1. Chạy paired benchmark (K=30 seed) giữa Variant A (goose-only) và Variant C-new (Composite v2 đầy đủ), cả vs `random` (starter không cần vì đã biết deterministic riêng, nhưng vẫn nên kiểm tra cả 2 để chắc chắn).
2. Nếu `mean_diff` vẫn nghiêng rõ rệt về Variant A và vượt ngưỡng ý nghĩa thống kê — xác nhận quyết định giữ Variant A làm production default là đúng, đóng lại vấn đề này.
3. Nếu `mean_diff` không đủ ý nghĩa thống kê (nằm trong khoảng nhiễu) — nghĩa là 2 phương án **thực chất ngang nhau về hiệu năng trung bình**, và quyết định chọn Variant A trước đây dựa trên mẫu quá nhỏ. Trong trường hợp này, có thể cân nhắc dùng Composite v2 vì nó **tổng quát hoá tốt hơn về lý thuyết** (ít nhất sẽ có ý nghĩa hơn khi mở rộng sang các tình huống mới), nhưng nêu rõ đây là lựa chọn dựa trên lý thuyết chứ không phải bằng chứng thực nghiệm áp đảo — để tôi quyết định cuối cùng.

## Lưu ý phạm vi
**Không cần chạy lại toàn bộ các benchmark trước đó trong dự án** — chỉ áp dụng phương pháp mới cho quyết định Goose-only vs Composite v2 đang treo. Các so sánh có chênh lệch rất lớn từng thực hiện trước đây (ví dụ v1 vs v2 trước/sau khi sửa bug deadlock: chênh lệch hàng nghìn đô, vượt xa mức nhiễu $3,000) không cần làm lại vì hiệu ứng đủ lớn để tin cậy dù phương pháp cũ chưa chuẩn.

## Kết quả cần nộp lại
- Module `analysis/paired_benchmark.py` để dùng cho các so sánh sau này.
- Kết quả paired benchmark K=30 seed giữa Variant A và Composite v2, kèm kết luận rõ ràng có ý nghĩa thống kê hay không.
- Quyết định cuối cùng (hoặc đề xuất) cho production default dựa trên bằng chứng đã kiểm định đúng cách.