# ResNet-18 tối ưu cho nhận diện cảm xúc khuôn mặt (FER2013)

Mô hình nhận một ảnh khuôn mặt và dự đoán một trong bảy biểu cảm: `angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise`.

Cấu hình hiện tại (**v4 — Hướng A**) là **`resnet18_224_gated_avg_gem_s1d1_resca_msd5`** (chạy đa seed `TRAIN_SEEDS = (42, 43, 44)` kèm tự động **Ensemble 3 seeds**), kế thừa nền tảng sạch và có calibration tốt nhất từ **Run v2** (`ECE = 0,0286`, `TTA Acc = 70,56%`) với bốn thành phần kiến trúc cốt lõi:
1. **Stage 4 độ phân giải `14 × 14` không dilation (`stride=1, dilation=1`)**: giữ bản đồ đặc trưng mịn `512 × 14 × 14` (`196` vị trí) đồng thời bỏ `dilation=2` để tránh *gridding artifact* trên các nếp nhăn mảnh (như sống mũi ở `disgust`).
2. **Residual Zero-Init Coordinate Attention (`ca3`, `ca4`)**: chú ý không gian mềm theo hai trục ngang – dọc cho vùng mắt, lông mày và miệng, khởi tạo $\gamma = 0$.
3. **Gated Dual-LN Pooling (`gated_avg_gem`)**: kết hợp `AvgPool` ($p=1$) và `GeM` ($p_0 = 3{,}0$) qua hai `LayerNorm(512)` riêng rồi pha trộn theo từng kênh, giữ gọn vector `512` chiều.
4. **Multi-Sample Dropout (`5 × 0.3`) + `Linear(512, 7)` + 3-Seed Ensemble**: chống overfit muộn, giữ calibration sạch (`shuffle=True` không replacement) và triệt tiêu nhiễu phương sai trên lớp hiếm bằng trung bình 3 seeds.

Tên lớp `FaceBandResNet18` được giữ lại để tương thích ngược với các checkpoint cũ (mặc định đặt `use_bands=False`). Xem [Notebook huấn luyện Kaggle](fer2013-resnet18-kaggle.ipynb).

---

## 1. Sơ đồ kiến trúc tổng thể

```mermaid
flowchart TD
    A["Ảnh xám FER2013 48×48<br/>Resize 224×224 · Grayscale 3 kênh · ImageNet Norm<br/>(3 × 224 × 224)"]
    B["Stem: Conv 7×7 s2 → BN → ReLU → MaxPool 3×3 s2<br/>(64 × 56 × 56)"]
    C["Stage 1 (layer1) → Stage 2 (layer2) → Stage 3 (layer3)<br/>(256 × 14 × 14)"]
    D["Residual Coordinate Attention (ca3, gamma=0)<br/>(256 × 14 × 14)"]
    E["High-Res Stage 4 (layer4: stride=1, dilation=1)<br/>(512 × 14 × 14)"]
    F["Residual Coordinate Attention (ca4, gamma=0)<br/>(512 × 14 × 14)"]
    G1["AvgPool (FP32) → LayerNorm(512)"]
    G2["GeM Pool (FP32, p₀=3.0) → LayerNorm(512)"]
    H["Per-channel Gate: (1 − g) ⊙ Avg + g ⊙ GeM<br/>(512)"]
    I["Multi-Sample Dropout (5 × p=0.3 lúc train; Identity lúc eval)"]
    J["Linear(512, 7) → 7 logits<br/>(Ensemble 3 seeds + 2-view Flip TTA khi đánh giá)"]

    A --> B --> C --> D --> E --> F
    F --> G1 --> H
    F --> G2 --> H
    H --> I --> J
```

---

## 2. Luồng xử lý và bảng số lượng tham số

Ảnh xám FER2013 gốc (`48 × 48`) được augment ngay trên kích thước gốc rồi resize bilinear lên `224 × 224`, lặp thành 3 kênh và chuẩn hóa theo mean `(0.485, 0.456, 0.406)` và std `(0.229, 0.224, 0.225)` của ImageNet. Bảng dưới lược bỏ chiều batch và dùng thứ tự `kênh × cao × rộng`:

| Thành phần | Cấu hình chính | Kích thước đầu ra | Số tham số |
|---|---|---|---:|
| Đầu vào | Ảnh xám 3 kênh đã chuẩn hóa | `3 × 224 × 224` | — |
| `stem` | `Conv 7×7 (s=2)` → `BN` → `ReLU` → `MaxPool 3×3 (s=2)` | `64 × 56 × 56` | 9.536 |
| `layer1` (Stage 1) | 2 BasicBlock (`s=1`) | `64 × 56 × 56` | 147.968 |
| `layer2` (Stage 2) | 2 BasicBlock (`s=2` ở block đầu) | `128 × 28 × 28` | 525.568 |
| `layer3` (Stage 3) | 2 BasicBlock (`s=2` ở block đầu) | `256 × 14 × 14` | 2.099.712 |
| `ca3` | Residual Coordinate Attention (`reduction=32`, `mid=8`) | `256 × 14 × 14` | 6.928 |
| `layer4` (Stage 4) | 2 BasicBlock (`s=1`, `dilation=1`, `padding=1`) | `512 × 14 × 14` | 8.393.728 |
| `ca4` | Residual Coordinate Attention (`reduction=32`, `mid=16`) | `512 × 14 × 14` | 26.144 |
| `gated_avg_gem` | `avg_norm` + `gem_norm` + `gem_log_p` (1) + `pool_gate` (512) | `512` | 2.561 |
| `dropout` | Multi-Sample Dropout (5 nhánh, `p=0.3` lúc train) | `512` | 0 |
| `classifier` | `Linear(512, 7)` (giữ tùy chọn `'cosine'` trong code) | `7 logits` | 3.591 |
| **Tổng cộng** | **Toàn bộ mạng `FaceBandResNet18` (v4)** | **`7 logits`** | **11.215.736** |

Toàn bộ các khối cải tiến chỉ bổ sung **34.609 tham số** (`+0,31%`) so với ResNet-18 AvgPool gốc (`11.181.127` tham số).

---

## 3. Chi tiết các thành phần kiến trúc

### 3.1. Stage 4 độ phân giải `14 × 14` (`stride=1, dilation=1`)
* Đặt `stride = (1, 1)` trên `layer4[0].conv1` và `layer4[0].downsample[0]` để giữ nguyên bản đồ `512 × 14 × 14` (`196` vị trí thay vì `49`).
* Sau khi v1–v3 dùng `dilation=2` đạt kỷ lục trên 6 lớp lớn (`68,45%` F1) nhưng làm giảm độ nhạy với nếp nhăn mảnh phân biệt `disgust` và `angry`, bản **v4** đặt `stage4_dilation = 1` để loại bỏ *gridding artifact* của conv giãn cách trong khi vẫn giữ lưới `14 × 14`.

### 3.2. Residual Zero-Init Coordinate Attention (`ca3`, `ca4`)
Thay cho nhánh cắt hai dải ngang cứng ở thí nghiệm ban đầu, `CoordinateAttention` tổng hợp trung bình riêng theo trục dọc `H × 1` và trục ngang `1 × W`, nén qua `Conv 1×1 → BN → SiLU` rồi sinh cặp bản đồ trọng số $A_h, A_w \in (0, 1)$:

$$
\operatorname{CA}(X) = X \odot \bigl(1 + \gamma \odot (A_h \odot A_w)\bigr)
$$

Vector $\gamma \in \mathbb{R}^{C}$ khởi tạo bằng **0** (tham số 1D, tự động tắt `weight_decay`), bảo toàn 100% phân phối tín hiệu pretrained ở step 0 đồng thời có gradient khác 0 ngay từ bước cập nhật đầu tiên.

### 3.3. Gated Dual-LN Pooling (`gated_avg_gem`)
Tính song song hai nhánh trong `FP32` và chuẩn hóa độc lập bằng hai `LayerNorm(512)` riêng:
* **Nhánh trung bình toàn mặt:** $a = \operatorname{LN}_{\text{avg}}\bigl(\operatorname{AvgPool}(X)\bigr)$ (giữ sắc thái cơ mặt nhẹ cho `sad`, `neutral`).
* **Nhánh cực trị cục bộ (GeM):** tính ổn định qua `logsumexp` với $p = \exp(\operatorname{clamp}(\text{gem\_log\_p}, -1, 2)) \in [0{,}37;\, 7{,}39]$, khởi tạo $p_0 = 3{,}0$:

$$
g_c = \left(\frac{1}{196}\sum_{i=1}^{196}\max(x_{c,i}, 10^{-6})^p\right)^{1/p}, \qquad m = \operatorname{LN}_{\text{gem}}(g)
$$

Sau đó pha trộn theo từng kênh qua cổng học được $\sigma(\text{pool\_gate}) \in (0, 1)^{512}$:

$$
f = \bigl(1 - \sigma(\text{pool\_gate})\bigr) \odot a + \sigma(\text{pool\_gate}) \odot m \in \mathbb{R}^{512}
$$

### 3.4. Multi-Sample Dropout và Ensemble 3 Seeds
* **Multi-Sample Dropout (`ms_dropout_samples=5`, `p=0.3`):** Chạy 5 mặt nạ dropout độc lập qua cùng một lớp `Linear(512, 7)` lúc train rồi trung bình logits; khi `eval()` chỉ chạy đúng 1 lượt (0 tham số thêm, 0 độ trễ thêm).
* **3-Seed Aggregation & Ensemble:** Chạy `TRAIN_SEEDS = (42, 43, 44)` với `shuffle=True` chuẩn, tổng hợp `mean ± std` cho toàn bộ chỉ số (`multi_seed_summary.csv`) và trung bình cộng logits của cả 3 seeds (single-view & 2-view Flip TTA) ở cả validation lẫn `RUN_FINAL_TEST`.

---

## 4. Pipeline dữ liệu, huấn luyện và suy luận

| Thành phần | Thiết lập mặc định (v4 — Hướng A) |
|---|---|
| **Lọc trùng & Chia tập** | Loại exact-duplicate theo pixel `MD5` (bỏ luôn ảnh trùng nhưng mâu thuẫn nhãn); tách `10%` validation bằng `StratifiedGroupKFold` theo `dHash` 64-bit (`24.696` train / `2.738` val) kèm `SPLIT_FINGERPRINT` |
| **Lấy mẫu (Sampler)** | `shuffle=True` chuẩn không replacement (`sampler_power=0.0`) để mỗi epoch quét 100% ảnh train và giữ calibration `ECE` tối ưu |
| **Augmentation** | Trên ảnh gốc `48×48`: `RandomHorizontalFlip(0.5)`, `RandomAffine(±12°, ±8%, 0.9–1.1)`, `ColorJitter(0.25)`; sau chuẩn hóa: `RandomErasing(p=0.25, value='random')`. Cấp batch (`p=0.5`): `50%` MixUp ($\alpha=0{,}4$) + `50%` CutMix ($\alpha=1{,}0$) |
| **Optimizer & Lịch học** | `AdamW`, `backbone_lr=2e-4`, `head_lr=8e-4`, `llrd=0.8`, `weight_decay=0.03` (tự động `0.0` cho mọi tham số $\le 1$D). Batch `64`, `35` epoch, warmup `3` epoch rồi cosine decay (`min_lr_ratio=0.02`), AMP `FP16`, `clip_grad_norm_(1.0)` |
| **Loss & EMA** | `CrossEntropyLoss(label_smoothing=0.05)`, `ModelEMA(decay=0.998)`, dừng sớm sau `10` epoch không cải thiện Macro F1 |
| **Đánh giá & Test** | Lưu riêng `best_accuracy.pt`, `best_macro_f1.pt`, `val_logits.pt`, `val_tta_logits.pt` mỗi seed; tự động xuất **Mean ± Std** và **Ensemble 3 seeds** (hỗ trợ danh sách nhiều checkpoint trong `FINAL_CHECKPOINT` khi bật `RUN_FINAL_TEST = True`) |

---

## 5. Tiến trình kết quả thực nghiệm

Tất cả các lượt chạy dưới đây dùng chung `split_fingerprint = b29031b0e5...` (`2.738` ảnh validation) và `seed = 42` (v4 mở rộng sang `42, 43, 44`):

| Phiên bản | Cấu hình chính | Val Acc (Single) | Val Macro F1 (Single) | Val Acc / F1 (2-view TTA) | Val NLL / ECE | Notebook kết quả |
|---|---|---:|---:|---:|---:|---|
| Pilot 128 | `128×128`, 2 dải ngang (Stage 3) | `68,37%` | `63,87%` | — | `0,935` / `0,055` | [128-bands-pilot](results/fer2013-resnet18-128-bands-pilot-2026-11-28.ipynb) |
| Run 1 | `128×128`, Global AvgPool | `68,66%` | `63,88%` | — | `0,900` / `0,036` | [128-global-vs-bands](results/fer2013-resnet18-128-global-vs-bands-2026-11-28.ipynb) |
| Run 2 | `128×128`, Global AvgPool (bỏ CutMix) | `68,04%` | `63,68%` | — | `0,955` / `0,085` | [128-no-cutmix](results/fer2013-resnet18-128-no-cutmix-2026-11-28.ipynb) |
| Run 3 | `224×224`, Global AvgPool (`s2`) | `69,58%` | `65,67%` | — | `0,891` / `0,045` | [224-global-avg](results/fer2013-resnet18-224-global-avg-2026-11-28.ipynb) |
| Run 4 | `224×224`, Global AvgPool (`lr=1e-4`) | `68,12%` | `63,62%` | — | `0,910` / `0,046` | [224-lr1e4](results/fer2013-resnet18-224-lr1e4-2026-11-28.ipynb) |
| Run 5 (Baseline) | `224×224`, Global GeM (`s2`, $p\approx 2{,}14$) | `69,58%` (Ep 21: `69,91%`) | **`66,40%`** | — | `0,956` / `0,056` | [224-global-gem](results/fer2013-resnet18-224-global-gem-2026-11-28.ipynb) |
| Run v1 | `s1d2` + `CA` + `avg_gem` (`1024`) + LA train `0.45` | `69,94%` | `65,48%` | `70,45%` / **`66,52%`** | `0,905` / `0,043` | [v1-avg-gem-ca-la0p45](results/fer2013-resnet18-224-v1-avg-gem-ca-la0p45-2026-11-28.ipynb) |
| Run v2 | `s1d2` + `ResCA` + `gated_avg_gem` + `MSD 5` | `70,16%` (Ep 25) / `69,98%` (Ep 20) | `65,20%` (6 lớp lớn: `68,17%`) | **`70,56%`** / `65,41%` | `0,894` / **`0,029`** (đáy `0,870`) | [v2-gated-avg-gem-resca-msd5](results/fer2013-resnet18-224-v2-gated-avg-gem-resca-msd5-2026-11-29.ipynb) |
| Run v3 | v2 + `CosineClassifier` + `Power Sampler 0.20` | **`70,23%`** (Ep 16) / `69,98%` (Ep 27) | `65,16%` (6 lớp lớn: **`68,45%`**) | **`70,56%`** / `65,65%` (+LA) | **`0,882`** (TTA **`0,864`**) / `0,049` | [v3-gated-avg-gem-cos-sp0p2](results/fer2013-resnet18-224-v3-gated-avg-gem-cos-sp0p2-2026-11-29.ipynb) |
| **Run v4 (Hướng A)** | **Nền v2 sạch + `s1d1` (không dilation) + 3-Seed Ensemble** | *Chờ chạy* | *Chờ chạy* | *Chờ chạy* | *Chờ chạy* | [fer2013-resnet18-kaggle.ipynb](fer2013-resnet18-kaggle.ipynb) |

---

## 6. Cách chạy và đọc kết quả trên Kaggle

1. Mở [fer2013-resnet18-kaggle.ipynb](fer2013-resnet18-kaggle.ipynb) trên Kaggle, gắn dataset `msambare/fer2013`, bật **GPU (Tesla T4)** và **Internet**.
2. Bấm **Run All** (mặc định `TRAIN_SEEDS = (42, 43, 44)` chạy ~75–85 phút; đặt `TRAIN_SEEDS = (42,)` nếu muốn đối chứng nhanh 1 seed trước). Thư mục kết quả nằm tại `/kaggle/working/resnet18/resnet18_v4_<timestamp>/`.
3. Để đánh giá tập `test/` (`7.178` ảnh, `111` ảnh `disgust`), đặt `RUN_FINAL_TEST = True` và gán 1 checkpoint hoặc danh sách 3 checkpoint (được in sẵn cuối cell 18) vào `FINAL_CHECKPOINT`.

Các tệp sinh ra:
* **`best_accuracy.pt`, `best_macro_f1.pt`, `val_logits.pt`, `val_tta_logits.pt`**: lưu trọng số EMA và logits validation cho từng seed.
* **`multi_seed_per_run.csv` & `multi_seed_summary.csv`**: tổng hợp chỉ số từng seed và thống kê **Mean ± Std**.
* **`ensemble_best_<metric>/` & `ensemble_comparison.csv`**: báo cáo đầy đủ của **Ensemble 3 seeds** (single-view & 2-view Flip TTA) kèm so sánh `delta_pp` với Lần 5.
