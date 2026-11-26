# Tìm hiểu Mô hình Ngôn ngữ Lớn Thị giác (VLMs / LVLMs)

Tài liệu này trình bày chi tiết nội dung **Phần 3: Biểu diễn ảnh** và giải đáp câu hỏi chuẩn bị: **"Visual instruction tuning khác feature alignment như thế nào?"**.

---

## Phần 3: Biểu diễn ảnh (Image Representation)

Để một mô hình ngôn ngữ lớn (LLM) vốn chỉ hiểu dữ liệu rời rạc dạng chuỗi token văn bản có thể "nhìn" và suy luận trên hình ảnh, dữ liệu ảnh thô (ma trận điểm ảnh liên tục) cần trải qua quá trình chuyển đổi nhiều bước để biến thành các **visual tokens** nằm cùng không gian nhúng (embedding space) với **text tokens**.

### 1. Quá trình biến đổi: Từ Image Patches đến Visual Features và Visual Tokens

Quá trình biểu diễn ảnh trong các kiến trúc LVLM phổ biến (như LLaVA sử dụng Vision Transformer - ViT) gồm **4 bước chính**:

#### Bước 1: Tiền xử lý và chia mảnh ảnh (Image Preprocessing & Patching)
* Ảnh đầu vào ban đầu có kích thước bất kỳ được đưa về kích thước chuẩn cố định (ví dụ: $H \times W \times C = 336 \times 336 \times 3$, với $3$ là số kênh màu RGB).
* Ảnh được chia thành lưới các ô vuông nhỏ không chồng lấn gọi là **image patches**, mỗi patch có kích thước $P \times P$ (ví dụ: $14 \times 14$ pixel).
* Tổng số patch thu được là:
  $$N = \frac{H \times W}{P^2} = \frac{336 \times 336}{14 \times 14} = 24 \times 24 = 576 \text{ patches}$$

#### Bước 2: Trải phẳng và chiếu tuyến tính thành Patch Embeddings
* Mỗi patch kích thước $14 \times 14 \times 3$ được trải phẳng (flatten) thành một vector 1 chiều có độ dài $14 \times 14 \times 3 = 588$.
* Qua một lớp chiếu tuyến tính (Linear Projection / Conv2D), mỗi vector $588$ chiều được ánh xạ sang chiều ẩn của Vision Encoder (ví dụ: $D_{vis} = 1024$).
* Cộng thêm **Positional Embeddings** (mã hóa vị trí không gian 2D) để mô hình biết patch nào nằm ở góc trên, ở giữa hay bên dưới bức ảnh, đồng thời thêm 1 token đặc biệt `[CLS]` ở đầu chuỗi (tổng cộng $576 + 1 = 577$ vectors).

#### Bước 3: Trích xuất đặc trưng thị giác (Visual Features) qua Vision Encoder
* Chuỗi $577$ patch embeddings đi qua các tầng Transformer Encoder của bộ mã hóa thị giác (ví dụ: `CLIP ViT-L/14`).
* Nhờ cơ chế **Self-Attention**, mỗi patch trao đổi thông tin ngữ cảnh với toàn bộ các patch còn lại trong ảnh (ví dụ: nhận biết mối liên hệ giữa "bánh xe" và "khung xe").
* Đầu ra của Vision Encoder (thường lấy ở tầng áp chót để giữ lại nhiều chi tiết cục bộ và bỏ token `[CLS]`) là ma trận **Visual Features** gồm $576$ vector đặc trưng giàu ngữ nghĩa thị giác, mỗi vector có chiều $D_{vis} = 1024$.

#### Bước 4: Ánh xạ sang Visual Tokens qua Multimodal Connector (Projector)
* Các visual features ($D_{vis} = 1024$) vẫn đang nằm trong "không gian ngôn ngữ của ảnh" (CLIP space), chưa tương thích trực tiếp với không gian từ vựng của LLM (ví dụ: Vicuna/LLaMA có chiều ẩn $D_{llm} = 4096$).
* Bộ kết nối **Multimodal Connector** (thường là một mạng MLP 2 lớp với hàm kích hoạt GELU) thực hiện phép chiếu từng vector đặc trưng từ $D_{vis} = 1024$ sang $D_{llm} = 4096$.
* Kết quả thu được chuỗi **576 Visual Tokens** có cùng số chiều và phân phối không gian nhúng với **Text Tokens**, sẵn sàng để ghép nối (concatenate) và đưa vào LLM.

---

### 2. Minh họa kích thước biểu diễn qua từng bước

Bảng dưới đây minh họa sự thay đổi kích thước tensor qua từng giai đoạn với cấu hình tiêu chuẩn của **LLaVA-1.5** (`CLIP ViT-L/14-336px` kết hợp với `LLM 7B`):

| Giai đoạn xử lý | Thành phần thực hiện | Kích thước Tensor (Shape) | Ý nghĩa từng chiều |
| :--- | :--- | :--- | :--- |
| **1. Ảnh gốc đầu vào** | Tiền xử lý ảnh (Resize / Pad) | `(336, 336, 3)` | Chiều cao $\times$ Chiều rộng $\times$ 3 kênh màu RGB |
| **2. Chia mảnh (Image Patches)** | Patch Partition ($P = 14$) | `(576, 588)` | $576$ patches; mỗi patch $14 \times 14 \times 3 = 588$ giá trị |
| **3. Patch Embeddings** | Linear Projection + Pos Embed | `(577, 1024)` | $576$ patches + $1$ token `[CLS]`; chiều ẩn ViT $D_{vis} = 1024$ |
| **4. Visual Features** | Vision Encoder (CLIP ViT-L/14) | `(576, 1024)` | $576$ vector đặc trưng ngữ cảnh (đã loại bỏ `[CLS]`) |
| **5. Visual Tokens** | Multimodal Connector (MLP) | `(576, 4096)` | $576$ visual tokens trong không gian ẩn của LLM ($D_{llm} = 4096$) |
| **6. Chuỗi đầu vào LLM** | Ghép nối (Concatenate) với Text | `(576 + L, 4096)` | $576$ visual tokens ghép cùng $L$ text tokens của câu hỏi |

**Sơ đồ luồng biến đổi kích thước:**
```text
Ảnh RGB (336×336×3)
   │  [Chia lưới 24×24 patches, mỗi patch 14×14×3]
   ▼
Image Patches (576 × 588)
   │  [Patch Embedding + Positional Encoding]
   ▼
Patch Embeddings (577 × 1024)
   │  [CLIP ViT-L/14 Encoder (24 layers) & bỏ token CLS]
   ▼
Visual Features (576 × 1024)
   │  [Multimodal Connector / MLP Projector: 1024 → 4096]
   ▼
Visual Tokens (576 × 4096)  ──┐
                              ├──► Ghép nối (Concat) ──► Đầu vào LLM ((576 + L) × 4096)
Text Tokens   (L × 4096)    ──┘
```

---

### 3. Phân biệt Visual Tokens và Text Tokens

Mặc dù khi đi vào bên trong các tầng Transformer của LLM, cả hai loại đều được xử lý dưới dạng các vector nhúng có cùng số chiều $D_{llm}$ (ví dụ: $4096$), chúng có bản chất rất khác nhau:

| Tiêu chí so sánh | Visual Tokens | Text Tokens |
| :--- | :--- | :--- |
| **Nguồn gốc dữ liệu** | Được sinh ra từ dữ liệu hình ảnh liên tục (pixel) thông qua Vision Encoder và Projector. | Được sinh ra từ văn bản rời rạc thông qua bộ tách từ (Tokenizer: BPE, SentencePiece). |
| **Ánh xạ từ điển** | **Không** tương ứng với bất kỳ ID nào trong bảng từ vựng (Vocabulary) của LLM; là các vector đặc trưng liên tục. | Mỗi token ánh xạ **1-1** với một ID số nguyên cố định trong bảng từ vựng của LLM (ví dụ: 32,000 từ/tiểu từ). |
| **Mật độ & Cấu trúc thông tin** | Mang thông tin **không gian 2D** dày đặc (màu sắc, hình dạng, kết cấu, vị trí tương đối giữa các vật thể). | Mang thông tin **ngữ nghĩa tuần tự 1D** (từ vựng, cú pháp, logic lập luận). |
| **Số lượng token** | Thường cố định hoặc theo lưới lớn (ví dụ: $576$ tokens cho một ảnh $336 \times 336$), chiếm phần lớn cửa sổ ngữ cảnh. | Thay đổi linh hoạt tùy thuộc vào độ dài của câu hỏi (prompt) và câu trả lời sinh ra. |
| **Vai trò trong quá trình sinh (Generation)** | Chỉ đóng vai trò là **ngữ cảnh đầu vào (input conditioning)** để mô hình tham chiếu; LLM truyền thống không tự sinh ra visual token mới từng bước. | Vừa làm ngữ cảnh đầu vào, vừa là **đơn vị đầu ra (output)** được LLM dự đoán tự hồi quy (auto-regressive) từng token một. |




---

## Câu hỏi chuẩn bị: Visual Instruction Tuning khác Feature Alignment như thế nào?

Trong quy trình huấn luyện hai giai đoạn (Two-stage Training) kinh điển của LVLM (như LLaVA), **Feature Alignment** (Giai đoạn 1) và **Visual Instruction Tuning** (Giai đoạn 2) đảm nhiệm hai vai trò hoàn toàn tách biệt nhưng bổ trợ cho nhau:

### 1. Bản chất và mục tiêu từng giai đoạn

* **Giai đoạn 1 — Feature Alignment (Căn chỉnh đặc trưng):**
  * **Mục tiêu:** Xây dựng "cầu nối ngôn ngữ" giữa Vision Encoder và LLM. Tại thời điểm ban đầu, Projector mới được khởi tạo ngẫu nhiên nên LLM không hiểu các vector từ Vision Encoder gửi sang nghĩa là gì. Giai đoạn này dạy cho Projector cách dịch đặc trưng thị giác thành các visual tokens mà LLM có thể đọc hiểu.
  * **Cách thức:** Mô hình được cho xem ảnh và học cách sinh ra mô tả ngắn gọn (image captioning) tương ứng với bức ảnh đó.
  * **Thành phần cập nhật:** **Đóng băng (Freeze)** cả Vision Encoder và LLM; **chỉ huấn luyện (Train)** bộ kết nối **Multimodal Connector (Projector)**. Việc đóng băng giúp bảo toàn tri thức thị giác của Vision Encoder và năng lực ngôn ngữ của LLM, tránh làm hỏng trọng số khi Projector còn chưa ổn định.

* **Giai đoạn 2 — Visual Instruction Tuning (Tinh chỉnh theo chỉ dẫn thị giác):**
  * **Mục tiêu:** Dạy mô hình biết cách **làm theo mệnh lệnh phức tạp** của con người liên quan đến hình ảnh (hỏi đáp chi tiết, đếm số lượng, suy luận logic, đọc chữ OCR, giải thích tình huống, hội thoại nhiều lượt) thay vì chỉ mô tả ảnh một cách thụ động.
  * **Cách thức:** Huấn luyện mô hình trên các cặp hội thoại/chỉ dẫn đa dạng (Ảnh + Câu hỏi/Yêu cầu cụ thể $\rightarrow$ Câu trả lời chi tiết).
  * **Thành phần cập nhật:** Tiếp tục giữ **đóng băng Vision Encoder**, đồng thời **cập nhật đồng thời cả Multimodal Connector và LLM** (toàn bộ trọng số LLM hoặc dùng LoRA). Việc mở khóa LLM là bắt buộc để mô hình học được phong cách trả lời theo chỉ dẫn và khả năng kết hợp thông tin thị giác vào quá trình suy luận ngôn ngữ.

---

### 2. Bảng so sánh trực diện

| Tiêu chí | Feature Alignment (Giai đoạn 1) | Visual Instruction Tuning (Giai đoạn 2) |
| :--- | :--- | :--- |
| **Mục tiêu cốt lõi** | Đồng bộ không gian biểu diễn: giúp LLM "hiểu" được đầu ra của Vision Encoder. | Nâng cao năng lực tác vụ: dạy mô hình tuân theo chỉ dẫn và suy luận đa phương thức phức tạp. |
| **Dữ liệu huấn luyện** | Các cặp **Ảnh – Mô tả ngắn (Image–Caption pairs)** đơn giản (ví dụ: ~558K mẫu lọc từ CC3M). | Dữ liệu **Hội thoại & Chỉ dẫn thị giác (Visual Instruction-following data)** giàu ngữ nghĩa (ví dụ: ~665K mẫu gồm VQA, OCR, hội thoại nhiều lượt, suy luận phức tạp). |
| **Trạng thái Vision Encoder** | **Đóng băng (Frozen)** | **Đóng băng (Frozen)** |
| **Trạng thái Projector (Connector)** | **Cập nhật (Trainable)** | **Cập nhật (Trainable)** |
| **Trạng thái LLM** | **Đóng băng (Frozen)** | **Cập nhật (Trainable - Full hoặc LoRA)** |
| **Chi phí tính toán & Thời gian** | Nhanh, nhẹ (vì số lượng tham số cập nhật ở Projector rất nhỏ, chỉ vài triệu tham số). | Chậm, tốn nhiều tài nguyên GPU hơn đáng kể (do cập nhật hàng tỷ tham số của LLM và chuỗi ngữ cảnh dài). |
| **Hành vi mô hình sau giai đoạn** | Mô hình nhận diện được vật thể và mô tả cơ bản về ảnh, nhưng trả lời cục ngủn, kém tự nhiên và khó làm theo yêu cầu phức tạp. | Mô hình giao tiếp tự nhiên, trả lời đúng trọng tâm câu hỏi, biết suy luận và thực hiện đa dạng tác vụ trên ảnh. |
