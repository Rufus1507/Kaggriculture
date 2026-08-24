# Báo cáo Giai đoạn 1 — Kaggriculture Agent

**Nguồn**: Tất cả thông tin bên dưới được trích xuất trực tiếp từ:
- Source code: `reference/kaggle-environments/kaggle_environments/envs/kaggriculture/kaggriculture.py` (commit `28b6d8a`)
- Kết quả chạy thực tế `env.run(...)` và log obs từ `analysis/obs_logger.py`
- **Không có thông tin nào được đoán.**

---

## 1. Agent nhìn thấy gì (obs)?

Mỗi turn, agent nhận object `obs` với các field sau (xác nhận từ log thực tế):

```
obs.remainingOverageTime  : int    — thời gian dự phòng còn lại (giây)
obs.step                  : int    — turn hiện tại (0-indexed, 0..719)
obs.player                : int    — player index (0 hoặc 1)
obs.day                   : int    — ngày hiện tại (0-indexed, 0..29)
obs.hour                  : int    — turn trong ngày (0-indexed, 0..23)

obs.farms                 : list[dict] — thông tin PUBLIC cả 2 player
  farms[i].money          : float  — tiền hiện tại
  farms[i].tiles          : list[list] — bản đồ 10×10
    tiles[y][x]           : None (ô trống), "LOCKED", hoặc dict:
      PLANT: {kind, crop, planted_day, watered_today, consecutive_unwatered,
              yield_units, max_lifespan_step, fertilized_until_day}
      WEED:  {kind:"WEED"}
      COOP/PASTURE: {kind, (animal, placed_day, yield_units, fed_today,
                     consecutive_unfed, cared_today, fertilizer_available,
                     pending_care_bonus)}
  farms[i].farmer         : [x, y]  — vị trí farmer chính
  farms[i].hands          : [[x,y], ...] — vị trí farm hands
  farms[i].unlocked_quadrants: list[str] — quadrant đã mở khóa
  farms[i].hires_today    : int    — số lần HIRE trong ngày

obs.private               : dict   — thông tin PRIVATE của player này:
  private.shed            : dict   — kho chứa {WHEAT,CARROT,...,GOOSE,COW,SHEEP: int}
  private.seeds           : dict   — hạt giống {WHEAT,CARROT,TOMATO,STRAWBERRY,MELON: int}
  private.inventories     : list[dict] — túi đồ [farmer, *hands]

obs.market                : dict
  market.inventory        : {item: int}  — tồn kho thị trường
  market.prices           : {item: int}  — giá hiện tại (dynamic)

obs.town                  : dict
  town.unlocked_shops     : list[str] — cửa hàng đã mở khóa
```

> **Quan trọng**: `obs.farms` là PUBLIC — thấy toàn bộ farm đối thủ (vị trí, tiles, money). Chỉ `obs.private` là riêng tư.

---

## 2. Agent được phép làm gì (action space)?

Action trả về là dict với 3 key (từ `interpreter()` dòng 914-916):

```python
{
    "farmer": [<op>, ...args],       # hành động farmer chính
    "hands":  [[<op>, ...], ...],    # hành động từng farm hand
    "market": [[<order>, ...], ...]  # tối đa 10 lệnh/turn
}
```

### Farmer/Hand actions (từ `_apply_unit_action()` dòng 312-530):

| Action | Format | Điều kiện |
|--------|--------|-----------|
| Di chuyển | `["NORTH"]`, `["SOUTH"]`, `["EAST"]`, `["WEST"]` | Out-of-bounds = no-op |
| Đứng yên | `["PASS"]` | Luôn hợp lệ |
| Trồng cây | `["PLANT", "<CROP>"]` | Tile=None, có seed trong private.seeds |
| Tưới nước | `["WATER"]` | Đứng trên PLANT, chưa tưới hôm nay |
| Thu hoạch | `["HARVEST"]` | PLANT/animal tile có yield_units > 0 |
| Bón phân | `["FERTILIZE"]` | Cần FERTILIZER trong inventory, đứng trên PLANT |
| Cuốc đất | `["DIG"]` | Xóa PLANT/WEED/coop rỗng (không xóa coop có animal) |
| Xây chuồng gà | `["BUILD_COOP"]` | Tile = None |
| Xây chuồng trâu | `["BUILD_PASTURE"]` | Tile = None |
| Thả động vật | `["PLACE", "<ANIMAL>", n]` | Animal trong inventory, đứng trên structure phù hợp |
| Cho ăn | `["FEED"]` | Đứng trên animal tile, cần WHEAT trong inventory |
| Thu phân | `["COLLECT_FERTILIZER"]` | Animal tile có fertilizer_available=True |
| Chăm sóc | `["CARE"]` | Đứng trên animal tile, một lần/ngày |
| Nhặt từ kho | `["PICKUP", "<ITEM>", n]` | Phải kề shed |
| Bỏ vào kho | `["DROP"]` | Phải kề shed — dump toàn bộ inventory |
| Đặt xuống | `["PLACE", "<ITEM>", n]` | Kề shed: bỏ vào shed; trên structure: thả animal |

> **Vị trí shed** (boardSize=10): tiles `(4,4), (5,4), (4,5), (5,5)`. Invalid actions = **silent no-ops**.

### Market orders (từ `_parse_order()` dòng 631-649):

| Lệnh | Format |
|------|--------|
| Mua hạt giống | `["BUY_SEED", "<CROP>", n]` |
| Mua động vật | `["BUY_ANIMAL", "<ANIMAL>", n]` |
| Mua sản phẩm | `["BUY_PRODUCT", "WHEAT"\|"FERTILIZER", n]` |
| Bán | `["SELL", "<bất kỳ PRODUCT>", n]` |
| Thuê farmhand | `["HIRE"]` |
| Mua đất | `["BUY_LAND"]` |

> Tối đa **10 lệnh/turn**. Lệnh thừa bị bỏ qua im lặng.

---

## 3. Mỗi turn diễn ra như thế nào?

Thứ tự xử lý trong `interpreter()` (dòng 894-963):

1. **Farmer actions** (dòng 913-939): `_apply_unit_action()` cho farmer + hands, **tuần tự** player 0 → player 1. PLANT validation: nếu tổng lệnh PLANT cùng loại > số seed có → tất cả bị PASS.
2. **Market** (dòng 941): `_process_market()` — lockstep: lấy lệnh thứ i của cả 2 player, quote giá đồng thời, commit đồng thời; lặp đến hết lệnh.
3. **Town consumption** (dòng 942): `_town_consume()` — hút inventory thị trường.
4. **Plant decay** (dòng 943-944): `_decay_plants()` — cây quá tuổi giảm yield_units mỗi 2 turns.
5. **End of day** (dòng 945-946, mỗi 24 turns): refresh plants/animals, spawn weeds, drop inventory → shed, reset farmer/hands.

---

## 4. Game kết thúc khi nào?

Sau **720 turns** (step 0..719), kết thúc ở step 718 (cụ thể dòng 960):

```python
if step >= cfg.episodeSteps - 2:  # 720 - 2 = 718
    s.status = "DONE"
    s.reward = float(farms[player]["money"])
```

- Không có điều kiện kết thúc sớm.
- Ties (cùng money) được phép.

---

## 5. Reward/final money được tính như thế nào?

**Reward = `farm["money"]` cuối game** (dòng 963).

- Bắt đầu: `$3000`.
- Tăng khi `SELL` → `farm["money"] += market_price(item, inventory)`.
- Giảm khi `BUY_SEED`, `BUY_ANIMAL`, `BUY_PRODUCT`, `HIRE`, `BUY_LAND`.
- **Giá bán dynamic**: hàm phi tuyến theo tồn kho (I₀=10000); bán nhiều → giá giảm.
- **Không tính**: cây chưa thu, hàng trong kho chưa bán.

**Kết quả thực tế**:

| Match | Player 0 | Player 1 | Winner |
|-------|----------|----------|--------|
| random vs random | $0 | $50 | Player 1 |
| starter vs random | **$3,639** | $0 | **Player 0 (starter)** |

---

## 6. Cơ chế Chăn nuôi (Livestock Mechanics) — Xác nhận từ source code

Trích xuất trực tiếp từ `kaggriculture.py` (dòng 19-23, 805-835, 470-530):

### 6.1. Bảng thông số Động vật

| Động vật | Giá mua (`BUY_ANIMAL`) | Cấu trúc (`BUILD_`) | Ngày đầu cho sản phẩm (`first_yield_day`) | Chu kỳ (`interval`) | Max chứa (`max_held`) | Sản phẩm (`product`) | Giá Base (`MARKET_PARAMS`) |
|----------|------------------------|---------------------|-------------------------------------------|---------------------|-----------------------|----------------------|---------------------------|
| **GOOSE** | $300 | COOP | 4 ngày | 1 ngày | 4 | EGG | $50 |
| **COW** | $400 | PASTURE | 8 ngày | 2 ngày | 6 | MILK | $160 |
| **SHEEP** | $500 | PASTURE | 6 ngày | 3 ngày | 6 | WOOL | $200 |

### 6.2. Vòng đời & Quy trình vận hành

1. **Mua & Thả giống**:
   - Mua qua market: `["BUY_ANIMAL", "<ANIMAL>", n]` → động vật được chuyển vào `private.shed`.
   - Xây chuồng: `["BUILD_COOP"]` hoặc `["BUILD_PASTURE"]` trên ô trống (`None`).
   - Lấy động vật: Đứng kề shed, `["PICKUP", "<ANIMAL>", 1]` vào túi.
   - Thả động vật: Đứng trên ô chuồng tương ứng chưa có con vật, `["PLACE", "<ANIMAL>"]`.
2. **Cho ăn (`FEED`)**:
   - Mỗi ngày động vật cần **1 WHEAT** trong inventory để thực hiện action `FEED`.
   - Khi được cho ăn: `fed_today = True`.
   - **Cơ chế mất động vật**: Cuối ngày nếu không được cho ăn (`fed_today == False`), `consecutive_unfed += 1`. Nếu `consecutive_unfed >= 2` (2 ngày liên tiếp bỏ đói) → **động vật bỏ trốn mất**, ô đất chỉ còn lại chuồng rỗng (`COOP`/`PASTURE`).
3. **Chăm sóc (`CARE`) & Care Bonus**:
   - Thực hiện action `CARE` trên ô động vật (1 lần/ngày, không tốn tài nguyên).
   - Nếu trong ngày vừa `cared_today` vừa `fed_today` → tích lũy `pending_care_bonus += 1`.
   - Vào ngày sản xuất (`days_since_first % interval == 0`), nếu ngày đó có cho ăn (`fed_today`), động vật sẽ thu hoạch được: `base (1) + pending_care_bonus`. Sau đó `pending_care_bonus` reset về 0.
4. **Thu hoạch sản phẩm (`HARVEST`)**:
   - Khi `yield_units > 0` và `age >= first_yield_day`, action `HARVEST` sẽ thu toàn bộ sản phẩm vào túi (`farmer_inventory`). Động vật vẫn tiếp tục sống và sản xuất.
5. **Thu phân bón (`COLLECT_FERTILIZER`) & Tác dụng**:
   - Cuối mỗi ngày, mỗi con vật còn sống sẽ tạo ra phân (`fertilizer_available = True`).
   - Action `COLLECT_FERTILIZER` thu được 1 `FERTILIZER` vào inventory.
   - Phân bón dùng cho cây (`FERTILIZE` trên `PLANT`): kích hoạt `fertilized_until_day = day + 2` (kéo dài 3 ngày), giúp tăng gấp đôi yield bonus khi tưới nước (+2 thay vì +1).

---

## Files đã tạo trong Giai đoạn 1

| File | Mô tả |
|------|-------|
| [main.py](file:///home/student/Workspace/Kaggriculture/main.py) | Pass agent tối giản hợp lệ |
| [analysis/obs_logger.py](file:///home/student/Workspace/Kaggriculture/analysis/obs_logger.py) | Agent wrapper ghi log obs mỗi turn |
| [logs/resources.md](file:///home/student/Workspace/Kaggriculture/logs/resources.md) | Thông tin repo, version, file đã đọc |
| [logs/replay_random_vs_random.json](file:///home/student/Workspace/Kaggriculture/logs/replay_random_vs_random.json) | Kết quả random vs random |
| [logs/replay_starter_vs_random.json](file:///home/student/Workspace/Kaggriculture/logs/replay_starter_vs_random.json) | Kết quả starter vs random |
| `logs/obs_log_*.jsonl` | Log obs thực tế từ 9 turns |

> [!IMPORTANT]
> **Retrofit Giai đoạn 1 hoàn thành.** Đã cập nhật đầy đủ cơ chế chăn nuôi thật từ source code.

