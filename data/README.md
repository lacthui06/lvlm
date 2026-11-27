# Bộ dữ liệu đánh giá (`data/`)

- **Tiến độ hiện tại:** **12 / 12 ảnh** đã hoàn tất (`status: "ready"` trong [manifest.json](manifest.json)) — đạt chuẩn **12–20 ảnh** theo yêu cầu đề bài.
- **Phân bổ theo nhóm:** `VQA (2)` · `Counting_Spatial (4)` · `OCR (3)` · `Absent_Object (3)`.
- **Định dạng:** Mix `.jpg` và `.png` (khớp yêu cầu trong [DEFINE.md](../DEFINE.md)).

## Danh sách 12 ảnh đánh giá

| ID | Tệp ảnh | Nhóm | Nội dung & Mục tiêu test |
| :-: | :--- | :--- | :--- |
| `02` | `images/02_vqa_muffin.png` | VQA | Bánh blueberry muffin — bẫy nhìn nhầm giống chó Chihuahua |
| `03` | `images/03_cnt_coins.png` | Counting_Spatial | 24 đồng xu (4×6) — đếm số lượng |
| `04` | `images/04_cnt_group_people.jpg` | Counting_Spatial | Nhóm 6 người (4 chính + 1 người áo caro phía sau + 1 bé góc phải) |
| `05` | `images/05_spa_shapes.png` | Counting_Spatial | 4 hình học trắng trên nền đen — quan hệ trên/dưới/trái/phải |
| `06` | `images/06_spa_dog_saddle_grid.png` | Counting_Spatial | Lưới 3×3 chó vs yên xe đạp (4 yên xe ở 4 cạnh, chó ở tâm & 4 góc) |
| `07` | `images/07_ocr_handwritten_card.png` | OCR | Thiệp viết tay cursive + bóng đổ (kết thúc bằng `dream` số ít) |
| `08` | `images/08_ocr_parking_number.jpg` | OCR | Bãi đỗ xe từ trên cao — đọc số ô nhỏ `619` trước xe Jeep vàng |
| `09` | `images/09_hal_grammar_table.jpg` | Absent_Object | Bảng Active/Passive 8 thì — hỏi bẫy thì không tồn tại (`Future continuous`) |
| `10` | `images/10_hal_coffee_cup.png` | Absent_Object | Tách cà phê & thìa — hỏi bẫy có nĩa (`fork`) hay không |
| `11` | `images/11_hal_cameraman.png` | Absent_Object | Người quay phim — hỏi gài màu kính mắt (thực tế không đeo kính) |
| `12` | `images/12_vqa_city_day.jpg` | VQA | Toàn cảnh thành phố ban ngày (tháp đồng hồ Chợ Bến Thành, giao thông, trời mây) |
| `14` | `images/14_ocr_ui_icons.png` | OCR | Giao diện web OCR2Edit — đọc 5 đuôi file (`GIF, JPG, TXT, PNG, DOCX`) trên các icon mờ bên phải |
