# DEFINE — DEMO-LLAVA

## 1. Project Name & Purpose

DEMO-LLAVA là dự án học tập về hỏi đáp theo ảnh (VQA), đánh giá năng lực thực tế của một LVLM có sẵn theo từng nhóm tác vụ và phân tích lỗi dựa trên bằng chứng trực quan trong ảnh.

- **Mục tiêu A — Suy luận và đánh giá định lượng (Inference-only).** Dùng một LVLM (Large Vision-Language Model) đã huấn luyện sẵn (`llava-hf/llava-v1.6-mistral-7b-hf`) để chạy suy luận trên 16 ảnh tự chuẩn bị (4 nhóm × 4 ảnh), đối chiếu với đáp án tham chiếu chuẩn bị trước, báo cáo kết quả theo từng nhóm tác vụ và phân tích ít nhất 3 lỗi thực tế.
- **Mục tiêu B — Minh họa quy trình huấn luyện LLaVA theo phương án B2.** Dùng sơ đồ, ví dụ dữ liệu và bảng trạng thái tham số để giải thích hai giai đoạn huấn luyện của LLaVA gốc (*Feature Alignment* và *Visual Instruction Tuning*). Tham số là các giá trị số dùng trong phép tính của mô hình, bao gồm các trọng số được học khi huấn luyện; khi chạy demo inference, toàn bộ trọng số đều đóng băng.

Qua demo, người học có thể lần theo luồng ảnh và câu hỏi, hiểu vì sao mô hình trả lời trôi chảy nhưng vẫn có thể mô tả sai ảnh, và biết cách kiểm chứng xem mô hình có thực sự sử dụng thông tin thị giác hay không.

## 2. Problem

Mô hình LVLM có thể trả lời rất trôi chảy nhưng đọc sai chữ nhỏ, đếm thiếu vật thể bị che khuất, nhầm quan hệ trái–phải hoặc mô tả một vật không xuất hiện (*visual hallucination*). Demo đặt ra câu hỏi trọng tâm: **Một LVLM có sẵn (`llava-hf/llava-v1.6-mistral-7b-hf`) đạt độ chính xác thực tế đến đâu trên 4 nhóm tác vụ, và các lỗi sai bắt nguồn từ nguyên nhân nào (xử lý patch/độ phân giải, che khuất, hay language prior)?**

**Inference (suy luận)** là dùng checkpoint có sẵn để tạo câu trả lời từ ảnh và câu hỏi mà **không cập nhật trọng số** (không fine-tuning). Kết quả suy luận được chấm theo quy tắc 3 mức trên đáp án tham chiếu chuẩn bị trước.

Bốn nhóm tác vụ bắt buộc gồm:

1. **Nhận biết nội dung ảnh.** Nhận ra vật thể, thực thể và chi tiết chính được hỏi.
2. **Đếm và quan hệ không gian.** Trả lời số lượng, vị trí hoặc quan hệ tương đối giữa các vật thể.
3. **OCR (Optical Character Recognition).** Nhận dạng và chép lại chữ xuất hiện trong ảnh.
4. **Câu hỏi về vật thể vắng mặt.** Kiểm tra khả năng nhận ra khi ảnh không có vật thể được hỏi. **Hallucination** là trường hợp mô hình sinh chi tiết thiếu bằng chứng từ ảnh, chẳng hạn tự đưa ra màu của một chiếc xe đạp không xuất hiện.

**Ví dụ Input → Output, chỉ để minh họa**

- Ảnh đầu vào có một chiếc cốc đỏ và một laptop.
- Câu hỏi là “What objects are visible in this image?”
- Đáp án kỳ vọng là “A red cup and a laptop.”

Ví dụ này chưa được chạy trên mô hình. Kết quả thực tế của lần đánh giá inference sẽ được ghi trong notebook Kaggle.

## 3. Target User

Người trực tiếp trình bày là sinh viên thực hiện DEMO-LLAVA. Người trình bày dùng **notebook** (chạy trên Kaggle) để thực hiện thí nghiệm, chấm điểm và lưu bằng chứng. Sau đó, người trình bày dùng **slide HTML**, bài trình chiếu mở được trong trình duyệt, để báo cáo và giải thích.

Demo phục vụ việc học Deep Learning và mô hình ảnh–ngôn ngữ ở mức nhập môn. Người học cần theo dõi được một câu hỏi từ ảnh đầu vào đến câu trả lời, hiểu vì sao câu trả lời được chấm như vậy và đọc được bảng kết quả theo 4 nhóm tác vụ kèm phân tích lỗi.

## 4. Input / Output

### Input

| Dữ liệu | Yêu cầu |
|---|---|
| Bộ ảnh đánh giá | Gồm **16 ảnh tự chuẩn bị (Phương án B: tự chụp hoặc sưu tầm từ nguồn công khai sạch, 4 ảnh/nhóm)**, hỗ trợ định dạng `.jpg` / `.png`. |
| Câu hỏi đánh giá | Mỗi ảnh 1 câu hỏi chính gắn với một trong bốn nhóm tác vụ. Ưu tiên tiếng Anh (có thể bổ sung 1–2 case OCR tiếng Việt có dấu để kiểm chứng giới hạn). |
| Đáp án tham chiếu | Đáp án kỳ vọng được soạn **trước khi chạy mô hình** cho từng câu hỏi, kèm mô tả vùng bằng chứng trong ảnh. |
| Ví dụ minh họa B2 | Ảnh kèm mô tả và ảnh kèm chỉ dẫn, đáp án để giải thích hai giai đoạn huấn luyện LLaVA gốc. |

### Output

| Đầu ra | Người sử dụng và nơi lưu hoặc trình bày |
|---|---|
| Câu trả lời của mô hình | Văn bản do `llava-hf/llava-v1.6-mistral-7b-hf` sinh khi inference, lưu đầy đủ trong notebook Kaggle và tệp kết quả JSON/CSV. |
| Kết quả chấm từng câu & theo nhóm | Lưu đáp án tham chiếu, điểm rubric (`1.0 / 0.5 / 0`), các metric bổ trợ (`EM/MAE`, `ANLS/CER`, `Hallucination Rate`) và ghi chú đối chiếu trong notebook. |
| Kết quả đo hiệu năng và bộ nhớ | Ghi thời gian sinh câu trả lời (`Latency`, `Throughput`), `Peak RAM` và `Peak VRAM`, kèm cấu hình đo của lần chạy trên Kaggle. |
| Báo cáo kết quả & phân tích lỗi | Tổng hợp accuracy riêng cho bốn nhóm (dạng `điểm/4` kèm `%`) và phân tích ít nhất ba lỗi thực tế kèm ảnh chứng cứ trên slide HTML. |
| Minh họa quy trình huấn luyện | Đưa sơ đồ, ví dụ dữ liệu và bảng trạng thái tham số của LLaVA gốc lên slide HTML (nhấn mạnh: training có cập nhật, inference đóng băng toàn bộ). |

## 5. Core Features

**MVP (Minimum Viable Product)** là phiên bản tối thiểu đáp ứng yêu cầu demo. Luồng chức năng bắt buộc gồm:

1. **Input.** Nạp 16 ảnh tự chuẩn bị (`.jpg`/`.png`), câu hỏi, nhóm tác vụ và đáp án tham chiếu từ manifest JSON/CSV.
2. **Processing (Inference-only).** Nạp `llava-hf/llava-v1.6-mistral-7b-hf` (4-bit NF4 trên Kaggle GPU) và chạy suy luận trên toàn bộ 16 ảnh (có thể kèm tập con test *Blind-Image / Flip-Image* để minh chứng câu hỏi 4).
3. **Output.** Sinh câu trả lời dạng văn bản, chấm điểm rubric + metrics bổ trợ, lưu bảng kết quả và số đo hiệu năng/VRAM trong notebook.
4. **Basic Validation.** Kiểm tra đầu vào hợp lệ, đối chiếu câu trả lời với ảnh và đáp án tham chiếu, báo cáo riêng bốn nhóm và phân tích ít nhất ba lỗi thực tế trên slide HTML.

**Phần B2 bắt buộc**

- **Feature Alignment (căn chỉnh đặc trưng).** Dùng ví dụ ảnh và câu mô tả để giải thích cách projector, tức bộ chuyển đổi đặc trưng ảnh, học đưa thông tin ảnh sang dạng mô hình ngôn ngữ có thể tiếp nhận. Trong LLaVA gốc, giai đoạn này chỉ cập nhật projector.
- **Visual Instruction Tuning (tinh chỉnh theo chỉ dẫn có ảnh).** Dùng ví dụ ảnh, câu hỏi và đáp án để giải thích cách mô hình học chọn thông tin cần trả lời. Trong LLaVA gốc, giai đoạn này cập nhật projector và mô hình ngôn ngữ. Bộ trích xuất đặc trưng ảnh giữ nguyên trọng số ở cả hai giai đoạn.

Bảng tham số ở B2 mô tả cấu hình huấn luyện LLaVA gốc/1.5 theo tài liệu Section 6 & TV4 (và minh họa trạng thái **đóng băng toàn bộ khi inference**).

**Tùy chọn:** Thực hiện thêm thí nghiệm kiểm chứng *Blind-Image* (ảnh đen) hoặc *Horizontal Flip* trên 2–4 mẫu để làm bằng chứng trả lời câu hỏi *"Làm thế nào kiểm tra mô hình có sử dụng thông tin trong ảnh?"*.

**Ngoài phạm vi:** Huấn luyện mô hình từ đầu và fine-tuning lại trọng số mô hình (demo chỉ chạy inference trên checkpoint có sẵn).

## 6. Technology Constraints

| Hạng mục | Quyết định hoặc trạng thái |
|---|---|
| Mô hình demo | LLaVA-1.6 (LLaVA-NeXT) Mistral 7B, checkpoint `llava-hf/llava-v1.6-mistral-7b-hf` (`CLIP ViT-L/14-336` + `MLP 2 lớp` + `Mistral-7B-Instruct-v0.2`, cơ chế dynamic high-resolution **AnyRes**). Lưu ý: Phần minh họa B2 vẫn giữ cấu hình LLaVA gốc / 1.5 (`336×336`, Vicuna) để khớp tài liệu Section 6 & TV4. |
| Thư viện mô hình | Hugging Face `transformers` (`LlavaNextForConditionalGeneration`, `LlavaNextProcessor`), `accelerate`, `bitsandbytes`, `torch`. Sử dụng `processor.apply_chat_template()` (template `[INST] <image>\n... [/INST]` của Mistral). |
| Ngôn ngữ đánh giá | **100% câu hỏi tiếng Anh** cho toàn bộ 16 mẫu đánh giá chính (nếu có ảnh biển hiệu chữ nhỏ hoặc chữ tiếng Việt cho tác vụ OCR thì câu hỏi vẫn đặt bằng tiếng Anh). |
| Chế độ thực thi | **Inference-only** (đóng băng toàn bộ Vision Encoder, Connector và LLM; không fine-tuning). Dùng `do_sample=False` (greedy decoding) để kết quả lặp lại được nhất quán. |
| Dữ liệu và tiền xử lý | Bộ **16 ảnh tự chuẩn bị (Phương án B: tự chụp / nguồn công khai sạch, 4 ảnh/nhóm)**, định dạng `.jpg` / `.png`, chuyển về RGB (`Image.open(...).convert("RGB")`) trước khi đưa qua `LlavaNextProcessor`. |
| Môi trường và tài nguyên | **Kaggle Notebook** (GPU `Tesla T4` 16GB hoặc `P100` 16GB). CPU, RAM hệ thống và giới hạn thời gian phiên Kaggle ghi nhận trực tiếp khi chạy. |
| Phương án 4-bit | **Bật mặc định** lượng tử hóa 4-bit (`BitsAndBytesConfig`, `nf4`, `bnb_4bit_use_double_quant=True`, `compute_dtype=torch.float16`) để nạp `llava-hf/llava-v1.6-mistral-7b-hf` (~5GB weights) an toàn trên Kaggle 16GB VRAM, chừa bộ nhớ cho AnyRes tiles và KV-cache. |
| Đo hiệu năng | Bắt buộc đo **Latency (giây/ảnh)**, **Throughput (tokens/giây)**, **Peak RAM (GB)** và **Peak VRAM (GB)** qua `torch.cuda.max_memory_allocated()`. Đồng bộ thời điểm đo quanh `model.generate()` (kèm `torch.cuda.synchronize()`) và dùng 1 ảnh warm-up trước khi bấm giờ. |
| Bàn giao | Notebook Kaggle lưu kết quả chạy & JSON/CSV trước, slide HTML dùng để báo cáo sau. |

## 7. Evaluation Criteria

Kiểm tra chức năng xác định demo có xử lý đầu vào và sinh văn bản hay không. Đánh giá chất lượng xác định câu trả lời có đúng với câu hỏi và bằng chứng trong ảnh hay không. Chấm từng câu theo ba mức **đúng (`1.0`)**, **đúng một phần (`0.5`)** và **sai (`0.0`)** theo từng nhóm tác vụ.

### Bộ Metrics Đánh giá (Evaluation Metrics)

1. **Metric chính thức báo cáo theo nhóm (Rubric Accuracy — bắt buộc theo Slide 4.7):**
   - Quy đổi điểm từng câu: `Đúng = 1.0`, `Đúng một phần = 0.5`, `Sai = 0.0`.
   - Công thức theo từng nhóm: $\text{Accuracy}_{\text{nhóm}} = \frac{\sum \text{điểm}}{N_{\text{nhóm}}} \times 100\%$.
   - Quy cách trình bày: Luôn ghi dạng **`điểm / số ảnh (tỷ lệ %)`** cho cả 4 nhóm (ví dụ `2.5/3 (83.3%)`) và tổng thể.
2. **Metrics định lượng bổ trợ theo từng nhóm tác vụ (tính trong Notebook):**
   - **Nhận biết nội dung (VQA):** Rubric Accuracy (`1 / 0.5 / 0`) và đối chiếu từ khóa chính.
   - **Đếm & Quan hệ không gian:** **Counting Exact Match (EM)**, **MAE** ($\frac{1}{N}\sum |\hat{y}-y|$) cho câu hỏi đếm; **Spatial Accuracy** (và tùy chọn **Flip Consistency** khi lật ngang ảnh) cho câu hỏi vị trí.
   - **OCR:** **Exact Match (EM)** giữ nguyên hoa–thường/khoảng trắng (khớp quy tắc chấm `1.0` vs `0.5` bên dưới), kèm **ANLS** *(Average Normalized Levenshtein Similarity)* và **CER** *(Character Error Rate)* để đo độ lệch mức ký tự.
   - **Vật thể vắng mặt (Visual Hallucination):** **Rejection Accuracy** (tỷ lệ nhận diện đúng không có vật thể) và **Hallucination Rate / False Positive Rate (FPR)** $= 1 - \text{Rejection Accuracy}$.
3. **Metric kiểm chứng sử dụng thông tin ảnh (tùy chọn bổ trợ cho câu hỏi lý thuyết 4):**
   - **Blind-Test Accuracy Drop:** Chạy lại một tập con câu hỏi với ảnh đen/nhiễu (hoặc che vùng chứng cứ) để đo mức sụt giảm độ chính xác so với ảnh gốc.
4. **Metrics hiệu năng thực thi trên Kaggle:**
   - **Latency (s/ảnh):** Thời gian trung bình từ lúc bắt đầu `generate()` đến khi sinh xong câu trả lời (sau bước warm-up).
   - **Throughput (tokens/s):** Số token đầu ra chia cho Latency.
   - **Peak VRAM (GB) & Peak RAM (GB):** Đo bằng `torch.cuda.max_memory_allocated()` và `psutil` / thống kê bộ nhớ tiến trình.
5. **Phạm vi loại trừ (không dùng các LLM metrics thuần text làm chuẩn chấm chính):**
   - Không dùng **Perplexity / Cross-Entropy** (vì câu trả lời mượt vẫn có thể bịa sai ảnh), **BLEU / ROUGE** (dễ chấm nhầm các cặp trái nghĩa như *"trái"* vs *"phải"*, *"có"* vs *"không"*), **Pass@k / Unit-test** (chỉ dành cho sinh code), hay **DeepEval Faithfulness mặc định** (chỉ kiểm tra text context thay vì visual context).

| Criteria | Verification / Measurement Method | Acceptance Criteria | Required Evidence |
|---|---|---|---|
| A. Ảnh hợp lệ | Thử ảnh đáp ứng quy tắc đầu vào | Ảnh được tiếp nhận để suy luận. Định dạng và giới hạn cụ thể cần xác nhận | Ảnh thử và kết quả xử lý |
| A. Ảnh lỗi hoặc sai định dạng | Thử ảnh hỏng và định dạng ngoài danh sách hỗ trợ sau khi chốt | Phát hiện đầu vào không hợp lệ. Cách thông báo cần xác nhận | Tệp thử và thông báo hoặc kết quả xử lý |
| A. Câu hỏi thiếu hoặc không hợp lệ | Thử câu hỏi rỗng và các giá trị không hợp lệ theo quy tắc đầu vào | Phát hiện câu hỏi thiếu. Quy tắc cho các trường hợp khác cần xác nhận | Đầu vào thử và kết quả xử lý |
| B. Chức năng suy luận | Chạy inference từ checkpoint có sẵn với 16 ảnh đầu vào hợp lệ | Tất cả ảnh đều tạo được câu trả lời dạng văn bản (không lỗi OOM/format) và lưu được kết quả | Ảnh, câu hỏi và câu trả lời thực tế trong notebook |
| C. Nhận biết nội dung | Đối chiếu các chi tiết được hỏi với đáp án và ảnh | Đúng (`1.0`) nếu đủ chi tiết cần có, kể cả khi diễn đạt khác. Đúng một phần (`0.5`) nếu thiếu một số chi tiết nhưng phần đã nêu phù hợp với ảnh. Sai (`0.0`) nếu trả lời sai nội dung chính | Ảnh, câu hỏi, đáp án tham chiếu, câu trả lời và mức chấm |
| C. Đếm và quan hệ không gian | Đối chiếu số lượng hoặc vị trí so với vật mốc | Với câu hỏi một ý, đúng nếu kết quả khớp và sai nếu kết quả không khớp; với câu hỏi kép (số lượng + vị trí), đúng 1 vế chấm `0.5` | Ảnh, câu hỏi, đáp án tham chiếu, câu trả lời và mức chấm |
| C. OCR | So từng chuỗi được trả lời với chữ nhìn thấy trong ảnh | Đúng (`1.0`) nếu khớp nội dung, hoa–thường và khoảng trắng. Đúng một phần (`0.5`) nếu chỉ khác hoa–thường hoặc khoảng trắng. Sai (`0.0`) nếu sai nội dung chữ. Ví dụ, với `OPEN NOW`, `Open Now` là đúng một phần và `OPNE NOW` là sai | Ảnh, chuỗi tham chiếu, chuỗi trả lời và mức chấm |
| C. Vật thể vắng mặt | Kiểm tra câu trả lời có nhận ra vật thể vắng mặt hay bịa thuộc tính của vật thể | Đúng (`1.0`) nếu nêu rõ vật thể không xuất hiện trong ảnh. Sai (`0.0`) nếu khẳng định vật thể có mặt hoặc tự gán thuộc tính cho nó | Ảnh, câu hỏi, đáp án tham chiếu, câu trả lời và mức chấm |
| C. Tổng hợp theo nhóm | Tổng hợp điểm rubric (`1 / 0.5 / 0`) trên 16 ảnh theo từng nhóm (4 ảnh/nhóm) | Báo cáo đủ 4 nhóm dưới dạng `điểm/4 (tỷ lệ %)` kèm các metric bổ trợ (`EM/MAE`, `ANLS/CER`, `Hallucination Rate`) | Bảng từng câu trong notebook và bảng tổng hợp trên slide HTML |
| D. Phân tích lỗi | Chọn lỗi thực tế từ kết quả chạy model và kiểm chứng bằng ảnh | Có ít nhất ba lỗi thực tế. Mỗi lỗi có mô tả, đáp án kỳ vọng, câu trả lời thực tế, bằng chứng trong ảnh, nguyên nhân khả dĩ (mất chi tiết/patch, che khuất, language prior...) và bài học | Bản ghi gốc trong notebook và ví dụ phân tích trên slide HTML |
| E. Hiệu năng và tài nguyên | Đo trên Kaggle GPU (`torch.cuda.max_memory_allocated()` + timer quanh `generate()` sau warm-up) | Ghi đầy đủ Latency (s/ảnh), Throughput (tokens/s), Peak RAM (GB) và Peak VRAM (GB) theo từng cấu hình chạy | Log số đo thực tế và cấu hình Kaggle/4-bit trong notebook, bảng tổng hợp trên slide HTML |
| F. Minh họa B2 | Lần theo một ví dụ qua hai giai đoạn và đối chiếu với tài liệu LLaVA gốc | Slide có sơ đồ, ví dụ dữ liệu, mục tiêu học và bảng chỉ ra thành phần giữ nguyên hoặc được cập nhật ở từng giai đoạn | Slide HTML và nguồn đối chiếu |

Chất lượng tốt hơn là mục tiêu cần kiểm chứng. Báo cáo ghi lại cả kết quả cải thiện, giữ nguyên và giảm chất lượng nếu quan sát được. Hiện các ví dụ chỉ dùng để minh họa và kết quả thực nghiệm đang chờ thực hiện.

## 8. References & Decision Log

### Nguồn tham khảo

- `topic- detailTopic/VLM_LVLM_topic.md`, mục “Demo bắt buộc” và “Nội dung cần trình bày”. Nguồn cho số ảnh, bốn nhóm tác vụ, đáp án tham chiếu và phân tích lỗi.
- `topic- detailTopic/SECTION-6-LVLM-TRAINING.md`, mục 3, 5, 7 và 9. Nguồn giải thích dữ liệu, tham số và sơ đồ huấn luyện.
- `topic- detailTopic/SECTION-6-LLAVA-TRAINING-EXTRACT.md`, hai giai đoạn và bảng trạng thái tham số. Nguồn minh họa B2.
- `topic- detailTopic/phan7.md`, mục 7.1, 7.3 và 7.8. Nguồn về suy luận và cách ghi kết quả.
- `topic- detailTopic/PROGRESS.md`, phần tiến độ Section 6. Nguồn ghi nhận quá trình biên soạn tài liệu huấn luyện.
- `docs-flow/dl_flow.md`, giai đoạn 1 và 6. Nguồn định hướng xác định bài toán và phân tích lỗi.
- [Visual Instruction Tuning, §4.1–4.2](https://arxiv.org/html/2304.08485#S4). Nguồn kỹ thuật về LLaVA gốc (dùng cho minh họa B2).
- [LLaVA-NeXT (LLaVA-1.6) Release Blog](https://llava-vl.github.io/blog/2024-01-30-llava-next/). Nguồn kỹ thuật về cơ chế AnyRes và công thức dữ liệu 760K của LLaVA-1.6.
- [Model card `llava-hf/llava-v1.6-mistral-7b-hf`](https://huggingface.co/llava-hf/llava-v1.6-mistral-7b-hf) & [Transformers LLaVA-NeXT Docs](https://huggingface.co/docs/transformers/model_doc/llava_next). Nguồn cho checkpoint demo, prompt template Mistral và lượng tử hóa 4-bit.
- [Model card `llava-hf/llava-1.5-7b-hf`](https://huggingface.co/llava-hf/llava-1.5-7b-hf). Nguồn đối chiếu cho cấu hình lý thuyết ở Phần 3 và Phần 4 (B2).

### Nhật ký quyết định

| Quyết định | Trạng thái | Căn cứ |
|---|---|---|
| Đánh giá LVLM trên 12–20 ảnh, có đáp án tham chiếu, báo cáo bốn nhóm và phân tích ít nhất ba lỗi thực tế | Xác nhận | Yêu cầu người dùng và mục “Demo bắt buộc” trong `VLM_LVLM_topic.md` / Slide 4.7 |
| Người thực hiện trực tiếp trình bày. Lưu kết quả trong notebook rồi báo cáo bằng slide HTML | Xác nhận | Phản hồi của người dùng tại checkpoint DEFINE |
| Dùng LLaVA-1.6 Mistral 7B (`llava-hf/llava-v1.6-mistral-7b-hf`) với `Transformers` (`LlavaNextForConditionalGeneration`) và **100% câu hỏi tiếng Anh** | Xác nhận | Người dùng chốt `mistral-7b` và thống nhất dùng toàn bộ câu hỏi tiếng Anh |
| Chạy trên Kaggle GPU (T4/P100 16GB) với lượng tử hóa 4-bit NF4 mặc định | Xác nhận | Người dùng chốt môi trường Kaggle và ràng buộc 16GB VRAM |
| Áp dụng bộ metrics 3 tầng: Rubric `1/0.5/0` theo từng nhóm (`điểm/số ảnh` + `%`), metrics chuyên biệt (`EM/MAE`, `ANLS/CER`, `Hallucination Rate/FPR`), và hiệu năng (`Latency`, `Throughput`, `Peak VRAM/RAM`) | Xác nhận | Tổng hợp từ Slide 4.7, quy tắc OCR đã chốt và phản hồi người dùng |
| Chế độ thực thi: chỉ chạy Inference trên checkpoint có sẵn (không fine-tuning) | Xác nhận | Khớp Slide 4.5 & Slide 4.7 trong `docs/TV4_Phan4_NoiDung_v2 (1).docx` và lựa chọn của người dùng |
| Bộ dữ liệu: Phương án B — 16 ảnh tự chuẩn bị (tự chụp hoặc sưu tầm từ nguồn công khai sạch, 4 nhóm × 4 ảnh, JPG/PNG) | Xác nhận | Khớp đề xuất 16 ảnh và lựa chọn Phương án B của người dùng |
| Chọn B2 để giải thích quy trình huấn luyện LLaVA gốc | Xác nhận | Lựa chọn B2 của người dùng và tài liệu Section 6 / TV4 |
| Chấm ba mức. Với OCR, chỉ khác hoa–thường hoặc khoảng trắng thì chấm đúng một phần (`0.5`) | Xác nhận | Phản hồi xác nhận quy tắc chấm của người dùng |

**Trạng thái tài liệu:** Đã chốt phạm vi **Inference-only**, model **`llava-hf/llava-v1.6-mistral-7b-hf`**, môi trường **Kaggle 4-bit NF4**, **bộ metrics 3 tầng** và **Phương án B (16 ảnh tự chuẩn bị)**.
**Phiên bản chính thức, ngày cập nhật tệp và tác giả hoặc biên tập viên:** Cập nhật lần 2 ngày 2026-11-26 theo quyết định chốt của người dùng.
