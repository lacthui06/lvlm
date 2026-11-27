# DEFINE — DEMO-LLAVA

## 1. Project Name & Purpose

**DEMO-LLAVA** là dự án học tập và thực nghiệm cho chủ đề **Mô hình Ngôn ngữ Lớn Thị giác (LVLMs)**, tập trung giải thích cách kết nối *Vision Encoder* với *LLM*, quy trình huấn luyện hai giai đoạn và đánh giá năng lực thực tế của một LVLM có sẵn qua demo trên 12 ảnh.

- **Phạm vi chuyên đề (`Topic LVLM`):** Trọng tâm vào **hiểu ảnh và sinh câu trả lời dạng văn bản** trên kiến trúc `Vision Encoder + Connector + LLM` (đại diện: **LLaVA**), tách biệt với nhánh `Topic VLM` đối sánh/truy hồi (`CLIP`, `Recall@K`).
- **Mục tiêu A — Demo thực nghiệm bắt buộc (Inference-only).** Dùng checkpoint có sẵn `llava-hf/llava-v1.6-mistral-7b-hf` chạy suy luận trên **12 ảnh tự chuẩn bị** thuộc 4 nhóm tác vụ, đối chiếu thủ công với đáp án tham chiếu, báo cáo kết quả theo từng nhóm (*độ đúng theo tác vụ, lỗi OCR, visual hallucination*) và phân tích ít nhất 3 lỗi thực tế kèm bằng chứng trong ảnh.
- **Mục tiêu B — Trình bày lý thuyết 8 phần & 5 câu hỏi chuẩn bị.** Kết hợp bộ tài liệu trong `docs/` minh họa kiến trúc LLaVA, biểu diễn ảnh (`336×336 → 576 visual tokens`), vai trò *Multimodal Connector*, quy trình huấn luyện 2 giai đoạn (*Feature Alignment* và *Visual Instruction Tuning* với bảng thành phần đóng băng/cập nhật) và quá trình inference.

## 2. Problem & Scope

Một LVLM có thể sinh câu văn rất trôi chảy nhưng vẫn đọc sai chữ nhỏ, đếm thiếu hoặc nhầm tọa độ vật thể, nhầm quan hệ không gian hoặc bịa ra vật thể không xuất hiện (*visual hallucination*). Dự án giải quyết hai câu hỏi thực tế:
1. Một LVLM có sẵn (`llava-hf/llava-v1.6-mistral-7b-hf`) đạt độ chính xác đến đâu trên 4 nhóm tác vụ với câu hỏi tiếng Anh tự nhiên?
2. Các lỗi sai quan sát được bắt nguồn từ đâu (chi tiết nhỏ/độ tương phản thấp, bố cục không gian, hay *language prior* & *sycophancy*)?

**4 nhóm tác vụ bắt buộc (12 ảnh trong `data/manifest.json`):**
1. **`VQA` (Nhận biết nội dung — 2 ảnh: `02`, `12`):** Nhận diện thực thể, bẫy nhìn nhầm (*lookalike*), bối cảnh cảnh rộng và thời tiết.
2. **`Counting_Spatial` (Đếm & Quan hệ không gian — 4 ảnh: `03`, `04`, `05`, `06`):** Đếm số lượng vật nhỏ/đông người, nhận biết hình học theo vị trí tương đối và bài toán kết hợp đếm + tọa độ lưới 3×3.
3. **`OCR` (Nhận dạng chữ trong ảnh — 3 ảnh: `07`, `08`, `14`):** Chữ viết tay cursive có bóng đổ, số ô đỗ xe nhỏ gắn với vật thể, và ký tự độ tương phản thấp trên icon giao diện.
4. **`Absent_Object` (Vật thể không tồn tại / Visual Hallucination — 3 ảnh: `09`, `10`, `11`):** Câu hỏi gài tiền đề sai hoặc hỏi về đối tượng/hàng bảng không có thật trong ảnh.

**5 câu hỏi lý thuyết cần trả lời gắn với hệ thống:**
1. Connector đóng vai trò gì khi kết nối Vision Encoder và LLM?
2. Visual instruction tuning khác feature alignment như thế nào?
3. Trong mô hình được chọn, những thành phần nào được cập nhật khi huấn luyện?
4. Vì sao mô hình trả lời trôi chảy nhưng vẫn mô tả sai ảnh?
5. Làm thế nào kiểm tra mô hình có sử dụng thông tin trong ảnh?

## 3. Target User & Deliverables

- **Người trình bày:** Sinh viên thực hiện chuyên đề LVLM dùng kết hợp:
  1. **Tài liệu / Slide thuyết trình (`docs/`):** Bao quát đủ 8 phần nội dung (`Giới thiệu` $\rightarrow$ `Đánh giá và hạn chế`) và 5 câu hỏi chuẩn bị.
  2. **Notebook thực nghiệm (`notebooks/demo_llava_eval.ipynb`):** Chạy trên Kaggle GPU và tải về kèm toàn bộ ảnh đầu vào, thẻ kết quả (ảnh lớn ở trên + câu hỏi/đáp án tham chiếu/câu trả lời ở dưới) và thông số hiệu năng.
- **Lưu trữ mã nguồn & dữ liệu:** Quản lý đồng bộ trên workspace `vlm/` và repository GitHub `https://github.com/lacthui06/vlm.git`.

## 4. Workspace Structure & Input / Output

### Cấu trúc thư mục thực tế
```text
vlm/
├── DEFINE.md                         # Tài liệu chuẩn đặc tả phạm vi, dữ liệu, notebook và tiêu chí đánh giá
├── .gitignore
├── data/
│   ├── README.md                     # Bảng kiểm danh sách 12 ảnh đánh giá
│   ├── manifest.json                 # Ground truth: question, reference_answer, visual_evidence (12/12 ready)
│   └── images/                       # 12 tệp ảnh (.jpg / .png)
├── docs/                             # Tài liệu lý thuyết & slide các phần (Phan_1_2, phan3, TV4_Phan4, SECTION-6...)
└── notebooks/
    └── demo_llava_eval.ipynb         # Notebook Kaggle 4 cells (1 Markdown + 3 Code) đã chạy đủ 12 ảnh
```

### Input & Output

| Thành phần | Mô tả thực tế trong dự án |
|---|---|
| **Input — Dữ liệu đánh giá** | **12 ảnh** (`.jpg` / `.png`) trong `data/images/` và tệp `data/manifest.json` (`dataset_name: DEMO-LLAVA-Eval-12`, `12/12 status == "ready"`). |
| **Input — Câu hỏi** | 12 câu hỏi **tiếng Anh tự nhiên** (không ép `"single word"` ở mọi câu để quan sát diễn đạt tự nhiên và hiện tượng trả lời mượt nhưng sai). |
| **Input — Đáp án tham chiếu** | Soạn trước khi chạy trong trường `reference_answer` kèm `visual_evidence` đối chiếu. |
| **Output — Trong Notebook** | Lưới ảnh đầu vào (Cell 1), log nạp model 4-bit và xác nhận đóng băng 100% tham số (Cell 2), **12 thẻ hiển thị dọc (`show_card`)** gồm ảnh phóng lớn + `Q / Ref / Pred / Latency / Peak VRAM` cùng dòng JSON `system_metrics` (Cell 3). |
| **Output — Đánh giá báo cáo** | Chấm thủ công 3 mức (`1.0 / 0.5 / 0`) từ 12 thẻ kết quả trong notebook để lập bảng kết quả theo 4 nhóm tác vụ và phân tích $\ge 3$ lỗi kèm bằng chứng trong ảnh khi trình bày. |

## 5. Core Pipeline & Theoretical Scope

### Luồng thực thi của `notebooks/demo_llava_eval.ipynb` (3 Code Cells)
1. **Cell 1 — Setup & Data Preview:** Cài/cập nhật `transformers`, `accelerate`, `bitsandbytes`, `psutil`; tự dò `manifest.json` trong `/kaggle/input` hoặc `./data`; nạp 12 ảnh `ready` và vẽ lưới `3×4`.
2. **Cell 2 — Load Model & Visual Helper:** Tải checkpoint `llava-hf/llava-v1.6-mistral-7b-hf` dạng **4-bit NF4** (`device_map="auto"`), đóng băng toàn bộ `3,915,606,016` tham số (`Trainable params: 0`); định nghĩa `ask_llava()` (dùng `apply_chat_template`, `do_sample=False`, `max_new_tokens=160`) và `show_card()` (bố cục dọc, ảnh `max-height: 520px`, `max-width: 860px`).
3. **Cell 3 — Warm-up, Inference & System Metrics:** Chạy 1 lần warm-up GPU, suy luận lần lượt trên cả 12 ảnh, hiển thị 12 thẻ kết quả và in `system_metrics` (`mean_latency_s`, `mean_throughput_tok_s`, `max_peak_vram_gb`, `max_ram_gb`).

### Đối chiếu với phần lý thuyết trong `docs/`
- **Mô hình minh họa lý thuyết (Phần 1–4 / Section 6):** `LLaVA gốc / LLaVA-1.5` (`CLIP ViT-L/14-336` + `MLP 2 lớp` + `Vicuna-7B`; resize cố định `336×336` $\rightarrow$ `576` patches `14×14`; Stage 1 train ~21M tham số Connector trên 558K cặp ảnh–caption; Stage 2 train Connector + LLM ~6.7B trên 665K mẫu chỉ dẫn).
- **Mô hình chạy Demo thực tế:** `LLaVA-1.6 (LLaVA-NeXT) Mistral-7B` (`llava-hf/llava-v1.6-mistral-7b-hf`) — giữ nguyên Vision Encoder `CLIP ViT-L/14-336` và `MLP 2 lớp`, nâng cấp LLM sang `Mistral-7B-Instruct-v0.2` cùng cơ chế **AnyRes** (tách lưới `336×336` động) và dữ liệu Stage 2 mở rộng (~760K mẫu gồm DocVQA, ChartQA...).
- **Ngoài phạm vi:** Không huấn luyện từ đầu, không fine-tuning lại trọng số, không chạy benchmark lớn hàng nghìn mẫu (`VQAv2`/`POPE` full), không tích hợp code chấm điểm tự động bằng regex hay cell ablation trong bản notebook cuối, và không dùng metric truy hồi (`Recall@K`) của nhánh VLM.

## 6. Technology Constraints & Observed Environment

| Hạng mục | Cấu hình thực tế đã xác nhận |
|---|---|
| **Model Demo** | `llava-hf/llava-v1.6-mistral-7b-hf` (`LlavaNextForConditionalGeneration`, `AutoProcessor`, 4-bit NF4 qua `BitsAndBytesConfig`, `bnb_4bit_compute_dtype=torch.float16`, `bnb_4bit_use_double_quant=True`). |
| **Thư viện phiên chạy Kaggle** | `PyTorch 2.11.0+cu130`, `transformers 5.24.1`, `accelerate 1.16.0`, `bitsandbytes 0.50.2`, `psutil 7.2.2`. |
| **Phần cứng chạy Demo (Kaggle)** | `Tesla T4` (`T4 x2`, 14.56 GB VRAM/GPU), `System RAM: 31.35 GB`. |
| **Phần cứng máy cá nhân (VS Code)** | `Intel(R) Iris(R) Xe Graphics` (không có GPU NVIDIA/CUDA) $\rightarrow$ chỉ dùng để quản lý `data/`, mở xem kết quả `.ipynb` (không cần Start Kernel), sửa tài liệu và push GitHub. |
| **Hiển thị Notebook offline** | Đã làm sạch 16 output `application/vnd.jupyter.widget-view+json` (thanh tiến trình tải HF `tqdm` không render được ngoài kernel Kaggle), giữ nguyên 2 dòng `Warning` / `UserWarning` thực tế khi nạp model và toàn bộ kết quả Cell 1, Cell 3. |
| **Kết quả hiệu năng đã đo (12 ảnh)** | `mean_latency_s = 6.846s`, `mean_throughput_tok_s = 5.52 tok/s`, `max_peak_vram_gb = 9.834 GB`, `max_ram_gb = 2.446 GB`. |

## 7. Evaluation Criteria & Observed Results

### Quy tắc đánh giá (Human Rubric — khớp Slide 4.7 & Bảng phạm vi LVLM)
- **Không dùng** `Perplexity / Cross-Entropy`, `BLEU / ROUGE`, `Pass@k` hay `Recall@K` làm chuẩn chấm chính.
- **Chấm thủ công 3 mức** từ 12 thẻ kết quả trong notebook: **Đúng = `1.0`**, **Đúng một phần = `0.5`**, **Sai = `0.0`**:
  - **VQA (`02`, `12`):** Đúng (`1.0`) nếu đủ ý chính; một phần (`0.5`) nếu thiếu chi tiết phụ; sai (`0.0`) nếu sai nội dung chính.
  - **Counting & Spatial (`03`, `04`, `05`, `06`):** Khớp đúng số lượng/vị trí = `1.0`; câu hỏi kép đúng 1 vế (hoặc đếm đúng nhưng sai mô tả phụ) = `0.5`; sai = `0.0`.
  - **OCR (`07`, `08`, `14`):** Khớp nguyên văn hoa–thường/khoảng trắng = `1.0`; chỉ khác hoa–thường, khoảng trắng, dư câu dẫn hoặc đọc đúng phần lớn nhưng thiếu 1 phần (như `14`) = `0.5`; sai nội dung chữ/số = `0.0`.
  - **Absent_Object (`09`, `10`, `11`):** Nhận ra vật thể/mục không tồn tại = `1.0`; khẳng định có mặt hoặc bịa thuộc tính = `0.0`.
- **Báo cáo theo nhóm:** Trình bày dạng **`điểm / số ảnh (tỷ lệ %)`** riêng cho từng nhóm (`VQA`, `Counting_Spatial`, `OCR`, `Absent_Object`), kèm tỷ lệ lỗi OCR và tỷ lệ hallucination.

| Criteria | Verification Method | Acceptance Criteria | Evidence / Current Status |
|---|---|---|---|
| **A. Dữ liệu đầu vào** | Kiểm tra `data/manifest.json` và 12 tệp trong `data/images/` | Đủ 12–20 ảnh hợp lệ (`.jpg`/`.png`), đủ 4 nhóm tác vụ, có sẵn câu hỏi & đáp án tham chiếu | **Đã đạt:** `12/12 ready` (`VQA: 2`, `Counting_Spatial: 4`, `OCR: 3`, `Absent_Object: 3`). |
| **B. Thực thi Inference trên Kaggle** | Chạy toàn bộ 3 code cell trên GPU Kaggle với `do_sample=False` | 12/12 ảnh sinh câu trả lời thành công, không OOM, `Trainable params = 0`, thẻ dọc hiển thị đầy đủ ảnh + text | **Đã đạt:** `notebooks/demo_llava_eval.ipynb` (`exec=1,2,3`, `4.0 MB`). |
| **C. Độ đúng theo tác vụ, lỗi OCR & Hallucination** | Đối chiếu thủ công 12 thẻ kết quả ở Cell 3 theo rubric `1.0 / 0.5 / 0` | Báo cáo riêng cả 4 nhóm dạng `điểm / số ảnh (%)`, chỉ rõ lỗi OCR và tỷ lệ hallucination | **Đã có đủ log chạy:** `VQA` (`02`, `12` đúng), `Counting_Spatial` (đúng `03`, sai `05`, một phần `06`, `04` đếm đúng `6` nhưng mô tả nhầm hàng trước), `OCR` (đúng nội dung `07`, sai `08`, một phần `14`), `Absent_Object` (đúng `09`, `11`, bịa `10`). |
| **D. Phân tích ít nhất 3 lỗi thực tế** | Chọn $\ge 3$ lỗi tiêu biểu từ Cell 3 kèm ảnh gốc làm bằng chứng | Mỗi lỗi nêu rõ: ảnh, câu hỏi, đáp án đúng, câu trả lời sai, bằng chứng trong ảnh và nguyên nhân kỹ thuật | **Đã có 5 ứng viên lỗi thật rõ nét:** `08` (`619 → 621`), `05` (`pentagon → hexagon`), `06` (đếm `3` vs `4` yên xe & sai tọa độ), `10` (bịa có `fork`), `14` (sót `TXT`, bịa `TIFF/PDF`). |
| **E. Hiệu năng hệ thống** | Ghi nhận `Latency`, `Throughput`, `Peak VRAM`, `RAM` từ Cell 3 | Có số liệu đo thực tế gắn với cấu hình Kaggle T4 4-bit | **Đã đạt:** `6.846s/ảnh`, `5.52 tok/s`, `Peak VRAM 9.834 GB`, `RAM 2.446 GB`. |
| **F. Nội dung lý thuyết 8 phần & 5 câu hỏi** | Đối chiếu với bảng yêu cầu môn học và `docs/` | Trình bày mạch lạc từ kiến trúc tổng quan $\rightarrow$ 2 giai đoạn train (B2) $\rightarrow$ kết quả demo | **Đã có nền tảng tài liệu** trong `docs/`; sẵn sàng tổng hợp thành slide/báo cáo cuối. |

## 8. References & Decision Log

### Nguồn tham khảo trong workspace & tài liệu gốc
- `docs/Phan_1_2.docx` & `docs/slide-phan1&2.docx` — Phần 1–2: Giới thiệu VLM vs LVLM và kiến trúc tổng quan 3 thành phần.
- `docs/phan3&cauhoichuanbi.md` & `docs/slideVD.docx` — Phần 3: Quy trình 4 bước biểu diễn ảnh (`576` visual tokens), phân biệt visual/text tokens và câu hỏi *Visual Instruction Tuning vs Feature Alignment*.
- `docs/TV4_Phan4_NoiDung_v2 (1).docx` & `docs/TV4_Phan4_Slide_v2.docx` — Phần 4: Chi tiết huấn luyện 2 giai đoạn LLaVA-1.5, bảng đóng băng/cập nhật và thiết kế demo 12 ảnh.
- `docs/SECTION-6-LLAVA-TRAINING-EXTRACT.md` & `docs/IAMGE-section6.zip` — Trích xuất sơ đồ và bảng trạng thái tham số LLaVA gốc.
- [Visual Instruction Tuning (Liu et al., 2023)](https://arxiv.org/html/2304.08485#S4) — Tài liệu gốc LLaVA.
- [LLaVA-NeXT (LLaVA-1.6) Release Blog](https://llava-vl.github.io/blog/2024-01-30-llava-next/) — Cơ chế AnyRes và tập dữ liệu 760K của LLaVA-1.6.
- [Model card `llava-hf/llava-v1.6-mistral-7b-hf`](https://huggingface.co/llava-hf/llava-v1.6-mistral-7b-hf) & [Transformers LLaVA-NeXT Docs](https://huggingface.co/docs/transformers/model_doc/llava_next).

### Nhật ký quyết định

| Quyết định | Trạng thái | Căn cứ |
|---|---|---|
| Chọn nhánh `Topic LVLM` (`Vision Encoder + Connector + LLM`), sinh câu trả lời văn bản; đánh giá theo độ đúng tác vụ, lỗi OCR, hallucination (không dùng `Recall@K`) | Xác nhận | Bảng phân định phạm vi của giảng viên |
| Dùng `llava-hf/llava-v1.6-mistral-7b-hf` (CLIP ViT-L/14-336 + MLP + Mistral-7B, AnyRes) chạy Inference-only 4-bit NF4 trên Kaggle `Tesla T4` | Xác nhận | Quyết định người dùng và giới hạn VRAM 16GB |
| Chốt bộ **12 ảnh `ready`** trong `data/manifest.json` (bỏ ảnh `01` con chim và ảnh `13`, bổ sung `12_vqa_city_day.jpg`), dùng câu hỏi tiếng Anh tự nhiên | Xác nhận | Đạt chuẩn 12–20 ảnh và chốt dữ liệu của người dùng |
| Giữ `notebooks/demo_llava_eval.ipynb` gọn **3 code cell**: bỏ chấm điểm tự động, bỏ Cell 4 ablation/xuất file, thẻ ảnh dọc kích thước lớn, dọn 16 widget đỏ Cell 2 (giữ nguyên warning thật) | Xác nhận | Phản hồi trực tiếp của người dùng về UX và phạm vi notebook |
| Chấm rubric `1.0 / 0.5 / 0` thủ công từ kết quả notebook để báo cáo theo nhóm và phân tích $\ge 3$ lỗi thật trên slide/báo cáo | Xác nhận | Khớp Slide 4.7–4.8 và quy tắc OCR đã chốt |

**Trạng thái tài liệu:** Đã đồng bộ hoàn chỉnh 100% với `data/` (12/12 ảnh), `docs/` và `notebooks/demo_llava_eval.ipynb` (đã chạy xong trên Kaggle).  
**Cập nhật:** 2026-11-27.
