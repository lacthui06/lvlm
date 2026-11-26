# 6. Quy trình huấn luyện

LLaVA gốc dùng hai giai đoạn để học cách đưa thông tin ảnh vào mô hình ngôn ngữ và trả lời theo chỉ dẫn. Cấu hình bên dưới minh họa cách huấn luyện của **LLaVA gốc**.

## Sơ đồ quy trình huấn luyện từ đầu đến cuối

```mermaid
flowchart TD
    subgraph S1["Giai đoạn 1 · Feature Alignment"]
        D1["Batch ảnh, yêu cầu mô tả và caption chuẩn"]
        F1["Ảnh qua CLIP và projector, Vicuna dự đoán token caption"]
        L1["Tính loss theo caption chuẩn"]
        U1["Backpropagation, chỉ cập nhật projector"]
        D1 --> F1 --> L1 --> U1
        U1 -->|"Còn batch huấn luyện"| D1
    end
    U1 -->|"Kết thúc giai đoạn 1"| P["Lưu checkpoint projector"]
    P --> N["Nạp projector đã học"]
    N --> D2
    subgraph S2["Giai đoạn 2 · Visual Instruction Tuning"]
        D2["Batch ảnh, chỉ dẫn và đáp án chuẩn"]
        F2["Ảnh qua CLIP và projector, Vicuna dự đoán token đáp án theo chỉ dẫn"]
        L2["Tính loss theo đáp án chuẩn"]
        U2["Backpropagation, cập nhật projector và Vicuna"]
        D2 --> F2 --> L2 --> U2
        U2 -->|"Còn batch huấn luyện"| D2
    end
    U2 -->|"Kết thúc giai đoạn 2"| M["Checkpoint LLaVA"]
    M --> I["Suy luận với ảnh và câu hỏi để sinh câu trả lời"]
```

Trong mỗi giai đoạn, mô hình lặp lại việc lấy batch, dự đoán, tính loss và cập nhật tham số. Giai đoạn 2 tiếp tục từ projector đã học ở giai đoạn 1. CLIP vẫn tính đặc trưng từ pixel của từng ảnh và giữ nguyên trọng số trong cả hai giai đoạn.

## Giai đoạn 1 — Feature Alignment

Vision encoder CLIP ViT-L/14 trích đặc trưng ảnh. Projector ánh xạ các đặc trưng đó sang không gian embedding mà Vicuna có thể tiếp nhận. Với ảnh và yêu cầu mô tả ngắn, Vicuna dự đoán từng token của caption. Sai số dự đoán cung cấp tín hiệu để cập nhật **projector**. Trọng số của vision encoder và Vicuna được giữ cố định.

Dù đóng băng, Vicuna vẫn thực hiện forward. Trong backward, gradient theo embedding đầu vào đi qua phép tính của Vicuna về projector. Nhờ vậy, projector học được cách truyền thông tin ảnh mà không cần thay đổi trọng số Vicuna.

## Giai đoạn 2 — Visual Instruction Tuning

Mô hình tiếp tục từ projector đã học ở giai đoạn 1. Mỗi mẫu gồm ảnh, chỉ dẫn của người dùng và câu trả lời chuẩn. Mô hình dự đoán token tiếp theo dựa trên ảnh, chỉ dẫn và các token đáp án đứng trước. Tín hiệu huấn luyện giúp mô hình chọn thông tin phù hợp với câu hỏi, chẳng hạn hành động, số lượng hoặc vị trí. Ở giai đoạn này, **projector và Vicuna được cập nhật**. Vision encoder vẫn đóng băng.

## Minh họa dữ liệu

Hai mẫu tự tạo dưới đây dùng cùng một ảnh chó chạy trên cỏ.

| Giai đoạn | Đầu vào | Mục tiêu chuẩn | Tín hiệu học |
| --- | --- | --- | --- |
| Feature Alignment | Ảnh + “Describe the image briefly.” | “A dog is running on the grass.” | Dự đoán caption để học cách đưa thông tin thị giác vào Vicuna |
| Visual Instruction Tuning | Ảnh + “What is the dog doing?” | “It is running.” | Chọn hành động trong ảnh và trả lời đúng yêu cầu |

## Visual Instruction Tuning khác Feature Alignment như thế nào?

| Tiêu chí | Feature Alignment | Visual Instruction Tuning |
| --- | --- | --- |
| Mục tiêu | Học cách đưa đặc trưng ảnh vào không gian mà Vicuna có thể sử dụng | Học chọn thông tin trong ảnh và trả lời theo chỉ dẫn |
| Dữ liệu | Ảnh, yêu cầu mô tả ngắn và caption chuẩn | Ảnh, chỉ dẫn và đáp án chuẩn |
| Tín hiệu học | Dự đoán token caption, dùng caption làm nhãn | Dự đoán token đáp án, dùng câu trả lời tương ứng với chỉ dẫn làm nhãn |
| Tham số cập nhật trong LLaVA gốc | Chỉ projector | Projector và Vicuna |
| Kết quả | Projector đã học cách chuyển đặc trưng ảnh cho Vicuna | Checkpoint LLaVA đã học trả lời theo ảnh và chỉ dẫn |

Ví dụ cùng một ảnh chó chạy trên cỏ, giai đoạn 1 học từ mô tả toàn cảnh “Một con chó đang chạy trên cỏ.” Giai đoạn 2 dùng câu hỏi “Con chó đang làm gì?” để học cách trả lời đúng phần được hỏi: “Nó đang chạy.”

## Bảng trạng thái tham số của LLaVA gốc

| Thành phần | Feature Alignment | Visual Instruction Tuning |
| --- | --- | --- |
| Vision encoder · CLIP ViT-L/14 | Đóng băng | Đóng băng |
| Projector · ảnh → LLM | Cập nhật | Tiếp tục cập nhật |
| LLM · Vicuna | Đóng băng | Cập nhật |

Nguồn trích xuất: [SECTION-6-LVLM-TRAINING.md](https://chatgpt.com/library?file_id=libfile_7866893b110c81919043eedd07f1f4aa&account_id=personal), mục 3, 5 và 7. Nguồn cấu hình: [Visual Instruction Tuning, §4.2](https://arxiv.org/html/2304.08485#S4.SS2).
