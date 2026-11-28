# ResNet-18 global với GeM pooling cho FER2013

Mô hình nhận một ảnh khuôn mặt và dự đoán một trong bảy biểu cảm. Cấu hình hiện tại là **`resnet18_224_global_gem`**, dùng ResNet-18 pretrained trên ImageNet rồi fine-tune toàn bộ bằng nhãn FER2013. Lượt chạy đặt `use_bands=False` và `pooling='gem'`. Tên thư mục và lớp `FaceBandResNet18` xuất phát từ thí nghiệm hai dải ngang trước đây. [Notebook huấn luyện](fer2013-resnet18-horizontal-bands-kaggle.ipynb)

## Luồng xử lý một ảnh

Ảnh xám FER2013 gốc có kích thước 48 × 48. Pipeline resize lên 224 × 224, lặp ảnh xám thành ba kênh rồi chuẩn hóa theo mean và std của ImageNet. Bảng dưới dùng thứ tự `kênh × cao × rộng` và lược bỏ chiều batch.

| Thành phần | Phép tính | Đầu ra |
|---|---|---|
| Đầu vào | Ảnh đã chuẩn hóa | 3 × 224 × 224 |
| Stem | Conv 7×7, stride 2 → BatchNorm → ReLU | 64 × 112 × 112 |
| Max pooling | MaxPool 3×3, stride 2 | 64 × 56 × 56 |
| Stage 1 · `layer1` | 2 BasicBlock | 64 × 56 × 56 |
| Stage 2 · `layer2` | 2 BasicBlock, giảm kích thước ở block đầu | 128 × 28 × 28 |
| Stage 3 · `layer3` | 2 BasicBlock, giảm kích thước ở block đầu | 256 × 14 × 14 |
| Stage 4 · `layer4` | 2 BasicBlock, giảm kích thước ở block đầu | 512 × 7 × 7 |
| GeM pooling | Gộp 49 vị trí trong từng kênh | 512 |
| Head phân loại | LayerNorm(512) → Dropout(0,2) → Linear(512, 7) | 7 logits |

Mỗi BasicBlock có hai convolution 3×3. Đường tắt đưa đầu vào đến phép cộng ngay trước ReLU cuối block. Khi block đổi kích thước hoặc số kênh, đường tắt dùng convolution 1×1 và BatchNorm để hai nhánh khớp nhau.

Thứ tự bảy logits là `angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise`. Khi dự đoán, `argmax` chọn nhãn có logit lớn nhất.

## GeM học gì ở Stage 4?

Sau ReLU của Stage 4, mỗi kênh có một bản đồ gồm 49 giá trị không âm. Với kênh $c$, generalized mean pooling tính

$$
g_c = \left(\frac{1}{49}\sum_{i=1}^{49}\max(x_{c,i},10^{-6})^p\right)^{1/p}.
$$

Mô hình học **một số mũ dùng chung cho cả 512 kênh**. Trong mã, `gem_log_p` khởi tạo bằng 0 và $p=\exp(\text{gem\_log\_p})$, nên $p$ luôn dương và bắt đầu ở 1. Tại giá trị này, GeM lấy trung bình các giá trị đã chặn dưới. Khi $p>1$, một kích hoạt mạnh tại vài vị trí có ảnh hưởng lớn hơn lên vector toàn mặt. Ví dụ, một kênh phản ứng mạnh quanh miệng có thể giữ lại nhiều tín hiệu hơn sau pooling. Notebook tính GeM bằng FP32 và `logsumexp` để ổn định số học.

GeM thêm **một tham số học được**, đưa tổng số tham số từ **11.181.127** với average pooling lên **11.181.128**.

## Huấn luyện và đối chứng

| Thiết lập | Giá trị của lượt GeM |
|---|---|
| Khởi tạo, dữ liệu | Backbone khởi tạo từ ImageNet rồi fine-tune bằng nhãn FER2013 |
| Optimizer | AdamW, backbone LR cơ sở `2e-4`, head LR cơ sở `8e-4`, hệ số giảm LR theo tầng `0.8` |
| Hàm mất mát | Cross-entropy với label smoothing `0.05`. Khi trộn ảnh, loss có trọng số theo hai nhãn thật |
| Augmentation | Lật ngang, affine, chỉnh sáng và tương phản, random erasing. Ở cấp batch có 25% xác suất MixUp và 25% CutMix |
| Lịch học | Batch 64, seed 42, tối đa 35 epoch, warmup 3 epoch rồi cosine decay |
| Chọn checkpoint | Đánh giá trung bình trượt hàm mũ của trọng số (EMA) mỗi epoch. Ưu tiên validation Macro F1, sau đó Accuracy nếu hòa. Dừng sớm sau 10 epoch liên tiếp không cải thiện |

**Mốc đối chứng** là ResNet-18 global 224 dùng average pooling ở lần chạy 3. Checkpoint epoch 20 đạt **69,58% Accuracy** và **65,67% Macro F1** trên 2.738 ảnh validation, với một lượt dự đoán mỗi ảnh. Đây là điểm của baseline. Kết quả GeM được đo riêng trên cùng split và seed.

## Chạy và đọc kết quả

Trên Kaggle, gắn dataset `msambare/fer2013`, bật GPU và Internet để tải trọng số ImageNet lần đầu, rồi chọn **Run All**. Notebook in thư mục kết quả ở dòng `Output`.

- **`pooling_comparison.csv`** ghi Accuracy, Macro F1 và F1 từng lớp. Cột `delta_pp` là điểm của lượt mới trừ baseline, tính theo điểm phần trăm. Notebook kiểm tra split, seed và cấu hình trước khi ghép điểm.
- **`history.csv`** ghi loss, chỉ số validation và số mũ `gem_p` của EMA theo epoch. **`summary.json`** ghi `gem_p` của checkpoint được chọn, số tham số và thời gian suy luận.
- **`best_checkpoint.pth`** lưu trọng số EMA, cấu hình pooling, thứ tự nhãn và tiền xử lý. Hàm `load_checkpoint(path, device)` trong notebook dựng lại kiến trúc và chuyển mô hình sang chế độ đánh giá.
