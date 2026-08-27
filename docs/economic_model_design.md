# Báo Cáo Thiết Kế Mô Hình Kinh Tế Composite Scoring (Giai Đoạn 4 — Hoàn Thiện)

## 1. Bối Cảnh & Mục Tiêu
Sau khi phát hiện công thức PPD tĩnh và Composite Score v1 làm giảm hiệu năng so với heuristic bootstrap GOOSE ($12,276 vs $7,526), nhóm nghiên cứu đã xác định 3 yếu tố kinh tế cốt lõi bị bỏ sót:
1. **Structure Capital Cost & Capital Opportunity Cost** (Chi phí xây chuồng & Chi phí cơ hội của vốn).
2. **Cashflow Velocity & Reinvestment Compounding** (Tốc độ vòng quay vốn & Hiệu ứng lãi kép tái đầu tư Melon).
3. **Crop Watering Sensitivity & Travel Overhead** (Rủi ro trễ tưới nước cho cây trồng giá trị cao).

---

## 2. Công Thức Composite Score v2

$$\text{Score}_{\text{v2}} = \text{adjusted\_ppd} + \text{compounding\_bonus} - \text{turn\_opportunity\_cost} - \text{capital\_opportunity\_cost} - \text{watering\_risk\_penalty}$$

### Chi tiết các thành phần:
1. **Adjusted PPD (Time-Value Discount)**:
   $$\text{adjusted\_ppd} = \frac{\text{raw\_ppd}}{1 + \text{payback\_weight} \times \left(\frac{\text{days\_to\_first\_yield}}{\text{days\_remaining}}\right)}$$
   Trong đó `raw_ppd` tính trên toàn bộ vốn đầu tư: $\text{raw\_ppd} = (\text{revenue} - \text{animal\_cost} - \text{structure\_cost} - \text{wheat\_cost}) / \text{days\_remaining}$.
2. **Capital Opportunity Cost**:
   $$\text{capital\_opp\_cost} = \left(\frac{\text{total\_upfront\_capital}}{80}\right) \times (\text{daily\_melon\_roc} \times \text{first\_yield\_day}) / \text{days\_remaining}$$
3. **Cashflow Velocity & Reinvestment Compounding**:
   $$\text{early\_cash} = \text{early\_window\_days} \times \text{daily\_yield\_rate}$$
   $$\text{compounding\_bonus} = \left(\frac{\text{early\_cash}}{80} \times \text{total\_melon\_roc} \times 80\right) / (2 \times \text{days\_remaining})$$
4. **Turn Opportunity Cost**:
   $$\text{turn\_cost} = \text{turns\_per\_animal} \times \left(\frac{\text{best\_crop\_ppd}}{24}\right)$$
5. **Crop Watering Sensitivity**:
   $$\text{watering\_penalty} = \max(0, \text{turns\_per\_animal} - 2.5) \times 0.05 \times 250 / \text{days\_remaining}$$

---

## 3. Bảng Điểm Tính Toán Tại Step 0 (Day 0)

```text
Shadow price/turn = $4.5513 (từ Melon PPD $109.23 / 24 turns)

[GOOSE]
  Total Capital: $600 (Cost $300 + Structure $300)
  Turn Cost    : -$11.38/ngày
  Capital Opp  : -$1.37/ngày
  Compounding  : +$118.33/ngày (đẻ trứng từ Day 4, dòng tiền tái đầu tư Melon sớm)
  Water Risk   : -$0.00/ngày (COOP gần ruộng trung tâm)
  SCORE v2     : +$105.59 (HẠNG 1)

[SHEEP]
  Total Capital: $900 (Cost $500 + Structure $400)
  Turn Cost    : -$13.65/ngày
  Capital Opp  : -$3.07/ngày
  Compounding  : +$118.33/ngày
  Water Risk   : -$0.21/ngày
  SCORE v2     : +$105.57 (HẠNG 2)

[COW]
  Total Capital: $800 (Cost $400 + Structure $400)
  Turn Cost    : -$15.93/ngày
  Capital Opp  : -$3.64/ngày
  Compounding  : +$94.67/ngày (Day 8 mới có sữa, trễ chu kỳ Melon vụ 2)
  Water Risk   : -$0.42/ngày (PASTURE xa, tốn 3.5 turns)
  SCORE v2     : +$84.42 (HẠNG 3)
```

---

## 4. Kết Quả Benchmark Toàn Diện 4 Phương Án (80 Episodes)

Đã chạy kiểm thử [analysis/benchmark_4_variants.py](file:///home/student/Workspace/Kaggriculture/analysis/benchmark_4_variants.py) trên 10 episodes mỗi phương án đối đầu độc lập với cả `starter` và `random`:

| Phương Án | Mô Tả | vs Starter (10 eps) | vs Random (10 eps) |
|---|---|---|---|
| **Variant A (Goose-only)** | Heuristic GOOSE-only (Production Default) | **$12,276.00** (100%) | **$10,565.90** (100%) |
| **Variant B (PPD thuần)** | PPD tĩnh (chọn COW bootstrap) | $6,752.00 (100%) | $7,033.60 (100%) |
| **Variant C-old (Composite v1)** | Payback + Turn Cost | $7,526.00 (100%) | $7,465.50 (100%) |
| **Variant C-new (Composite v2)** | Đầy đủ 3 yếu tố kinh tế mở rộng | **$8,841.00** (100%) | **$9,018.30** (100%) |

---

## 5. Phân Tích Kỹ Thuật & Kết Luận

1. **Composite Score v2 tiến bộ vượt bậc so với các công thức ranking trước**:
   - Tăng **+$2,089 (+31%)** vs starter và **+$1,985 (+28%)** vs random so với PPD thuần.
   - Chứng minh về mặt lý thuyết rằng **chi phí vốn ban đầu**, **tốc độ hoàn vốn đệm** và **rủi ro di chuyển** là các tham số bắt buộc phải có khi mô hình hóa kinh tế trong môi trường thời gian hữu hạn.
2. **Tại sao Variant C-new vẫn thua Variant A ($8,841 vs $12,276)?**:
   - Variant C-new chọn đúng GOOSE ở Step 0, nhưng vào giữa game (Day 12–15), khi tích lũy > $1200 tiền mặt, công thức mở rộng lại kích hoạt mua thêm con thú thứ 2 (COW/SHEEP).
   - Việc mua con thú thứ 2 vào giữa game gây phân tán vốn và lượt tưới nước của farmer ngay tại thời điểm Melon vụ 2 đang cần chăm sóc tối đa.
   - Trong khi đó, Variant A duy trì kỷ luật: chỉ nuôi 1 GOOSE duy nhất để đệm cashflow, 100% nguồn lực còn lại dồn toàn lực vào Melon.
3. **Khuyến Nghị**:
   - **Production Agent**: Giữ **Variant A (Goose-only)** làm logic mặc định trong [agent/planner.py](file:///home/student/Workspace/Kaggriculture/agent/planner.py) để đạt điểm tối đa $12,276 / $10,566.
   - **Giai đoạn 5 (PPO / RL)**:
     - Sử dụng bộ tham số của Composite Score v2 làm feature đầu vào cho policy network.
     - RL sẽ tự học ngưỡng dừng mua (stop buying threshold) linh hoạt theo trạng thái thực tế của farm thay vì dựa vào heuristic cố định.
