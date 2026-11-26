# Bộ dữ liệu đánh giá (`data/`)

- **Tiến độ hiện tại:** **12 / 16 ảnh** đã sẵn sàng (`status: "ready"` trong [manifest.json](manifest.json)) — đã đạt ngưỡng tối thiểu 12 ảnh để chạy thử ngay, có thể bổ sung thêm 4 ảnh nữa cho tròn 16 ảnh.
- **Định dạng:** Mix `.jpg` và `.png` (khớp yêu cầu trong [DEFINE.md](../DEFINE.md)).

## Danh sách ảnh hiện có (11 ảnh)

| ID | Tệp ảnh | Nhóm | Nội dung & Mục tiêu test |
| :-: | :--- | :--- | :--- |
| `01` | `images/01_vqa_bird.jpg` | VQA | Chim đậu cành há mỏ — hỏi hành động & màu lông |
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
| `14` | `images/14_ocr_ui_icons.png` | OCR | Giao diện web OCR2Edit — đọc 5 đuôi file (`GIF, JPG, TXT, PNG, DOCX`) trên các icon mờ bên phải |

## 4 ảnh còn thiếu để tròn 16 ảnh (4 ảnh / nhóm)

| ID | Nhóm | Gợi ý ảnh cần thêm |
| :-: | :--- | :--- |
| `12` | VQA | 1 ảnh màu đời thực có hoạt động/cảnh rộng |
| `13` | VQA | 1 ảnh màu đồ vật/cảnh nhiều chi tiết |
| `15` | OCR | 1 ảnh biển hiệu đường phố / hóa đơn / menu ngoài đời (hoặc biển tiếng Việt có dấu) |
| `16` | Absent_Object | 1 ảnh bàn làm việc / bàn ăn / đường phố thiếu 1 vật quen thuộc |

> **Lưu ý:** Nếu chỉ cần mức tối thiểu **12 ảnh** theo Slide 4.7, chỉ cần bổ sung tối thiểu **1 ảnh OCR (`14`)** (hoặc chuyển bớt ảnh theo tỷ lệ 3×4). Notebook chạy trên Kaggle sẽ tự lọc `status == "ready"` nên chạy được ở mọi thời điểm.
