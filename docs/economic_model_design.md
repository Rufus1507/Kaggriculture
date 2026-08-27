# Báo Cáo Thiết Kế Mô Hình Kinh Tế Composite Scoring (Giai Đoạn 4)

## 1. Mục Tiêu & Bối Cảnh
Tại Giai đoạn 3, sau khi sửa bug deadlock di chuyển, Agent v2 đạt $12,119 khi dùng heuristic bootstrap GOOSE.
Tuy nhiên, khi thay bằng ranking động cơ sở PPD (`profit_per_day` thuần), agent chọn COW vì PPD tĩnh cao nhất ($25.67/ngày vs $10.00/ngày của GOOSE), dẫn đến kết quả sụt giảm xuống $8,607 (−29%).

Mục tiêu Giai đoạn 4: Thay vì hardcode heuristic, xây dựng công thức **Composite Score** đúng về lý thuyết kinh tế kết hợp:
1. **Time-Value Discount (Payback Horizon)**
2. **Turn-Opportunity-Cost (Chi phí cơ hội lượt hành động của farmer)**
3. **Quản lý giới hạn tải (Load Cap & Inventory Safety)**

---

## 2. Công Thức Đã Triển Khai

### 2.1. Chiết khấu theo Payback Horizon
$$\text{adjusted\_ppd} = \frac{\text{raw\_ppd}}{1 + \text{payback\_weight} \times \left(\frac{\text{days\_to\_first\_yield}}{\text{days\_remaining}}\right)}$$
- `days_to_first_yield`: số ngày từ lúc đặt đến khi có sản phẩm đầu tiên (GOOSE: 4, SHEEP: 6, COW: 8).
- `days_remaining`: số ngày còn lại trong episode.
- `payback_weight`: $1.0$ (mặc định).

### 2.2. Trừ Chi phí Cơ hội Lượt Farmer (Turn-Opportunity-Cost)
$$\text{shadow\_price\_per\_turn} = \frac{\max_{\text{viable crop}}(\text{PPD}_{\text{crop}})}{\text{TURNS\_PER\_DAY}}$$
$$\text{turn\_cost\_per\_day} = \text{turns\_per\_day\_for\_asset} \times \text{shadow\_price\_per\_turn}$$
$$\text{composite\_score} = \text{adjusted\_ppd} - \text{turn\_cost\_per\_day}$$

**Thông số thực tế:**
- `TURNS_PER_DAY` = 24
- `TURNS_PER_DAY_PER_ANIMAL`: `GOOSE: 2.5`, `SHEEP: 3.0`, `COW: 3.5`
- `TURNS_PER_DAY_PER_CROP`: `1.0` cho mọi loại crop
- Tại Step 0: `best_crop` là MELON (PPD $109.23/ngày) $\rightarrow$ `shadow_price` = $\$109.23 / 24 \approx \$4.55/\text{turn}$.

---

## 3. Bảng Kết Quả Benchmark 3 Phương Án

Đã chạy benchmark 10 episodes mỗi phương án đối đầu với cả 2 đối thủ (`starter` và `random`):

| Phương án | Cơ chế Bootstrap | vs Starter (Avg Money / Win Rate) | vs Random (Avg Money / Win Rate) |
|---|---|---|---|
| **Variant A** | Heuristic GOOSE-only | **$12,051.00** (100.0%) | $7,726.80 (100.0%) |
| **Variant B** | PPD thuần (chọn COW) | $7,642.00 (100.0%) | **$9,420.30** (100.0%) |
| **Variant C** | Composite Score (Payback + Turn Cost) | $8,717.00 (100.0%) | $6,469.20 (100.0%) |

---

## 4. Phân Tích Nguyên Nhân Variant C Vẫn Thua Variant A ($8,717 vs $12,051)

Mặc dù Variant C đã tiến bộ hơn Variant B ($8,717 vs $7,642, nhờ kiểm soát inventory và chặn vòng lặp mua nhiều con), Variant C vẫn thấp hơn Variant A vì những lý do kinh tế cốt lõi sau:

### 4.1. Tại sao Composite Score tại Step 0 vẫn chọn COW thay vì GOOSE?
Tại Step 0:
- **COW**: raw PPD = $25.67, adj PPD = $20.26, Turn cost = $15.93 $\rightarrow$ **Score = +$4.33**
- **GOOSE**: raw PPD = $10.00, adj PPD = $8.82, Turn cost = $11.38 $\rightarrow$ **Score = −$2.55**

Do PPD tĩnh của COW quá lớn ($25.67 vs $10.00), mức phạt với `payback_weight=1.0` chưa đủ để kéo COW xuống dưới GOOSE.

### 4.2. Ba yếu tố thực tế bị bỏ sót trong mô hình kinh tế tĩnh:
1. **Thiếu Chi Phí Xây Chuồng (Structure Capital Cost)**:
   - COW tốn $400 mua con + $400 xây PASTURE = **$800 vốn khởi điểm**.
   - GOOSE tốn $300 mua con + $300 xây COOP = **$600 vốn khởi điểm**.
   - Tiết kiệm được $200 vốn ban đầu cho phép mua thêm **2.5 hạt Melon**, mang lại thêm **+$3,750 doanh thu** từ trồng trọt.
2. **Tốc độ Vòng Quay Vốn (Cashflow Velocity & Reinvestment Compounding)**:
   - GOOSE đẻ trứng từ **Day 4** với tần suất **1 ngày/lần** ($50/ngày liên tục). Dòng tiền $200 từ Day 4–7 được tái đầu tư ngay vào đợt Melon vụ 2.
   - COW đến tận **Day 8** mới cho sữa lần đầu (mỗi 2 ngày/lần). Suốt 8 ngày đầu, COW tạo ra 0 đồng doanh thu nhưng tiêu tốn $25 Wheat mỗi ngày.
3. **Độ Nhạy Của Crop đối với Lượt Tưới Nước**:
   - MELON cần được tưới nước đều đặn để đạt max yield 6 quả ($1,500/cây). Khi nuôi bò, quãng đường di chuyển đến Pasture xa hơn COOP khiến farmer bỏ lỡ một số lượt tưới trong ngày.

---

## 5. Đề Xuất Cho Giai Đoạn 5 (PPO / RL Training)
- Kết quả này là cơ sở vững chắc để thiết kế reward shaping và observation space cho `market_policy` của PPO trong Giai đoạn 5:
  - Cần đưa **Capital Efficiency (Lợi nhuận / Vốn bỏ ra ban đầu)** và **Payback Day** vào state vector để mạng neural học được giá trị của dòng tiền sớm (Early Liquidity).
