# FER2013 — SymDDAMFN + EAC (v3)

[Notebook chạy độc lập trên Kaggle](fer2013-sym-ddamfn-eac-kaggle.ipynb) triển khai kiến trúc **`SymDDAMFN + EAC` (v3)** (`3.696.309` tham số cho `effb0`, `1.725.697` tham số cho `mfn`) — khôi phục nền huấn luyện thắng kỷ lục Single-View **`70,64%` Val Acc / `66,45%` Macro F1** của **Run v1** kết hợp 3 nâng cấp từ phân tích v1 & v2:

1. **Bilateral Symmetry Decomposition (`BSD`):** Lật ngang bản đồ đặc trưng ở tầng giữa và tầng sâu rồi tách tường minh thành phần **Đối xứng** $F_{\text{sym}} = \frac{1}{2}(F + \operatorname{Flip}_W(F))$ (bù đắp khi che khuất/nghiêng mặt) và biên độ **Bất đối xứng** $F_{\text{asym}} = \frac{1}{2}\sqrt{(F - \operatorname{Flip}_W(F))^2 + \epsilon}$ (bắt biểu cảm lệch như `disgust`), hợp nhất residual khởi tạo $\gamma_{\text{sym}} = \gamma_{\text{asym}} = 0$.
2. **Bounded Coordinate Attention `DDAN` + Zero-Mean Decorrelation (Nâng cấp v3):** Loại bỏ hoàn toàn phép nhân `softmax(H×W) * (H×W)` vốn đẩy `Head 2` sát mép đáy ảnh ở v1/v2; quay về đúng **Coordinate Attention bị chặn mượt $(0, 1)$ chuẩn DDAMFN** ($M_k = A_h \odot A_w$) + hợp nhất residual $0{,}5\,F + 0{,}5\,F_{\text{att}}$ + phạt tương quan Pearson trên bản đồ trừ trung bình $\operatorname{ReLU}(\rho_{ij}^2 - 0{,}05)$ (`att_loss_weight = 0.02`), bảo toàn 100% đẳng thức Exact CAM.
3. **Nền huấn luyện sạch v1 (Tắt hoàn toàn `CutMix`) + 3-Seed Ensemble:** Tắt `CutMix` (`cutmix_share = 0.0`) do v2 chứng minh xung đột với tính đối xứng `BSD` và `EAC`; khôi phục `LR 3e-4 / 1.2e-3`, `LS 0.05`, `MixUp 0.30`, `EAC 0.15`, chỉ nâng nhẹ `weight_decay = 0.03`. Mặc định bật **`TRAIN_SEEDS = (42, 43, 44)`** cho **Ensemble 3 seeds chỉ `3 × 3,70M = 11,09M` tham số — vẫn nhỏ hơn 1 mạng ResNet-18 đơn lẻ `11,22M`!** (đặt `(42,)` khi cần chạy nhanh 1 seed cho bảng Ablation).
4. **Đồng bộ chuẩn đánh giá sạch của dự án:** Lọc trùng pixel `MD5` + chia `StratifiedGroupKFold` theo `dHash` 64-bit (`SPLIT_FINGERPRINT = b29031b0e5...`), lưu `val_logits_single.pt` / `val_logits_tta.pt`, xuất `multi_seed_summary.csv`, chạy **Temperature Scaling** & **Post-hoc Logit Adjustment** trên cả `single` lẫn `tta`, và xuất hình minh họa **`bsd_symmetry_maps.png`** & **`ddan_eac_attention_maps.png`**.

---

## 1. Sơ đồ kiến trúc tổng thể

```mermaid
flowchart TD
    A["Ảnh xám FER2013 48×48<br/>Augment trên 48×48 → Resize 160×160 (EffB0) hoặc 112×112 (MFN)"]
    B["Backbone giai đoạn sớm<br/>EffB0 features[:6] (112 ch) hoặc MFN conv1..conv_4 (128 ch)"]
    C["BSD-Mid (tùy chọn use_bsd)<br/>F_sym = (F + Flip)/2 · F_asym = |F − Flip|/2 (Zero-Init Residual)"]
    D["Backbone giai đoạn sâu<br/>EffB0 stage 6–7 stride=1 (320 ch, 10×10) hoặc MFN conv_45..6 (512 ch, 7×7)"]
    E["BSD-Deep (tùy chọn use_bsd)<br/>Zero-Init Residual Symmetry + Asymmetry Fusion"]
    F["Dual-Direction Attention Network (DDAN)<br/>M = 2 đầu CoordAttHead + Attention Diversity Loss"]
    G1["GAP → Multi-Sample Dropout (5×0.3 lúc train) → Linear(C, 7)"]
    G2["Exact CAM = Conv1×1(F_att, W_cls) → (B × 7 × H × W)"]
    H["EAC Loss lúc train: MSE(CAM(Erase(X)), Flip(CAM(Erase(Flip(X)))))"]

    A --> B --> C --> D --> E --> F
    F --> G1
    F --> G2 --> H
```

---

## 2. Hai họ Preset & Bảng Ablation 4 dòng

Notebook hỗ trợ **2 họ backbone gọn**, mỗi họ có đủ **4 preset đối chứng** để dựng trực tiếp bảng Ablation trong báo cáo:

| Preset | Backbone | Ảnh | Pretrained | `BSD` | `EAC` | Số tham số | Lưới `CAM` |
|---|---|---:|---|---|---|---:|---|
| `effb0_ddamfn_base` | `EfficientNet-B0` (HiRes `s6=1`) | `160×160` | ImageNet (`torchvision`) | Tắt | Tắt | `3.629.701` | `10×10` |
| `effb0_ddamfn_bsd` | `EfficientNet-B0` (HiRes `s6=1`) | `160×160` | ImageNet (`torchvision`) | Bật | Tắt | `3.696.309` | `10×10` |
| `effb0_ddamfn_eac` | `EfficientNet-B0` (HiRes `s6=1`) | `160×160` | ImageNet (`torchvision`) | Tắt | Bật | `3.629.701` | `10×10` |
| **`effb0_sym_ddamfn_eac` (mặc định)** | `EfficientNet-B0` (HiRes `s6=1`) | `160×160` | ImageNet (`torchvision`) | **Bật** | **Bật** | **`3.696.309`** | `10×10` |
| `mfn_ddamfn_base` | `MixedFeatureNet` (DDAMFN gốc) | `112×112` | From-scratch / `MFN_msceleb` | Tắt | Tắt | `1.574.017` | `7×7` |
| `mfn_ddamfn_bsd` | `MixedFeatureNet` (DDAMFN gốc) | `112×112` | From-scratch / `MFN_msceleb` | Bật | Tắt | `1.725.697` | `7×7` |
| `mfn_ddamfn_eac` | `MixedFeatureNet` (DDAMFN gốc) | `112×112` | From-scratch / `MFN_msceleb` | Tắt | Bật | `1.574.017` | `7×7` |
| **`mfn_sym_ddamfn_eac`** | `MixedFeatureNet` (DDAMFN gốc) | `112×112` | From-scratch / `MFN_msceleb` | **Bật** | **Bật** | **`1.725.697`** | `7×7` |

- `effb0_sym_ddamfn_eac` (`~3,70M` tham số) **nhỏ hơn ResNet-18 (`11,22M`) hơn 3×**, **nhỏ hơn CCT_ResNet (`23,82M`) 6,4×**, **nhỏ hơn ConvNeXt-Tiny (`~28M`) 7,6×**, và tải trọng số ImageNet tự động 1-click trên Kaggle.
- `mfn_sym_ddamfn_eac` (`~1,73M` tham số) là kiến trúc **MixedFeatureNet (`MDConv 3×3/5×5/7×7/9×9`)** chuẩn DDAMFN, chạy siêu nhẹ ở `112×112` (hỗ trợ chạy thuần from-scratch 90 epoch hoặc nạp thêm trọng số Face-Pretrained `MFN_msceleb.pth` qua `CFG['backbone_weights_path']`).

---

## 3. Cách chạy trên Kaggle

1. Import [fer2013-sym-ddamfn-eac-kaggle.ipynb](fer2013-sym-ddamfn-eac-kaggle.ipynb) vào Kaggle, gắn dataset `msambare/fer2013`.
2. Bật **GPU (T4 / P100)** và **Internet** (để `torchvision` tải pretrained `EfficientNet-B0` cho họ `effb0`; họ `mfn` from-scratch có thể chạy hoàn toàn offline).
3. Ở cell 3, chọn `EXPERIMENT` mong muốn (mặc định `effb0_sym_ddamfn_eac`), giữ `RUN_FINAL_TEST = False` khi chạy đối chứng trên Validation.
4. Bấm **Run All**. Trong quá trình huấn luyện, notebook tự động hiện thanh tiến trình `tqdm` live theo từng batch (`loss`, `eac`, `acc`) và in tóm tắt sau mỗi epoch (`Val Acc`, `Macro F1`, `NLL`, `ECE`, `LR`, thời gian, `★ Saved best`). Kết quả được lưu tại `/kaggle/working/fer2013_<preset>_<timestamp>/`:
   - `best_checkpoint.pth`, `history.csv`, `training.json`, `split_manifest.csv`
   - `val_single_*`, `val_tta_*`, `val_posthoc_logit_adj.csv`, `latency_benchmark.json`
   - **`bsd_symmetry_maps.png`** & **`ddan_eac_attention_maps.png`**: hình minh họa trực quan sẵn sàng đưa vào báo cáo/slide.
5. Sau khi chốt cấu hình thắng và `POSTHOC_TAU` tối ưu từ `val_posthoc_logit_adj.csv`, đổi `RUN_FINAL_TEST = True` đúng 1 lần để đánh giá trên `test/`.
6. **Chạy theo hệ quy chiếu chuẩn các bài báo FER2013 (`Training 28.709 / Val PublicTest 3.589 / Test PrivateTest 3.589` + `10-Crop TTA`) trên chính dataset `msambare/fer2013`:**
   - Ở cell 3, đổi `OFFICIAL_FER2013_SPLIT = True` (khuyên dùng `EXPERIMENT = 'effb0_ddamfn_eac'` — cấu hình thắng Ablation không BSD, `3,63M` tham số/model).
   - Ở cell cuối, đặt `RUN_FINAL_TEST = True` (`TEST_USE_TEN_CROP` tự động bật `True` khi `OFFICIAL_FER2013_SPLIT = True`).
   - Notebook tự động tách `PublicTest_*.jpg` làm Validation và `PrivateTest_*.jpg` làm Final Test, xuất song song cả **`privatetest_ens3_breakdown.csv`** (Single-View) lẫn **`privatetest_ens3_10crop_breakdown.csv`** (10-Crop TTA, gồm đủ `all`, `no_exact_duplicates`, `no_near_duplicates` cho từng seed và ensemble).

---

## 4. Kết quả thực nghiệm trên FER2013

Tất cả lượt chạy dùng chung `split_fingerprint = b29031b0e5...` (`24.696` train / `2.738` val sạch lọc trùng `MD5`/`dHash`, `seed = 42`):

| Phiên bản | Preset & Cấu hình | Tham số | Val Acc (Single) | Val Macro F1 (Single) | Val Acc / F1 (2-view TTA) | Val NLL / ECE | Tốc độ (T4) | Notebook kết quả |
|---|---|---:|---:|---:|---:|---:|---|---|
| **Run v1** | `effb0_sym_ddamfn_eac` (`160×160`, `BSD` + `DDAN` + `EAC 0.15`, Ep 15) | `3.696.377` | **`70,64%`** | **`66,45%`** *(6 lớp lớn: `68,64%`)* | `70,31%` / `65,69%` *(+LA `τ=0.3`: `70,45%` / `66,07%`)* | `0,899 / 0,069` *(T-scaled: `0,893 / 0,058`)* | `0,87 ms/ảnh` (b64) | [effb0-160-v1](results/fer2013-sym-ddamfn-eac-effb0-160-v1-2026-11-30.ipynb) |
| **Run v2** | `effb0_sym_ddamfn_eac` v2 (Sync `CutMix` + `EAC 0.25` + `LS 0.08` + `LR 2e-4`, Ep 29 — *over-regularized & xung đột `CutMix × BSD/EAC`*) | `3.696.377` | `69,69%` | `65,32%` *(angry `66,67%`)* | `69,91%` / `65,30%` *(+LA `τ=0.4`: `69,76%` / `66,10%`)* | `0,920 / 0,055` *(Ep 40 ECE: `0,049`)* | `0,89 ms/ảnh` (b64) | [effb0-160-v2](results/fer2013-sym-ddamfn-eac-effb0-160-v2-2026-12-01.ipynb) |
| **Run v3 (1 seed)** | `effb0_sym_ddamfn_eac` v3 (Bounded `DDAN` + Nền v1 tắt `CutMix`, `WD 0.03`, Ep 17 — *kỷ lục `Macro F1` & `disgust` trên Val*) | `3.696.309` | `70,12%` *(+LA `τ=0.1`: `70,16%`)* | **`66,71%`** *(`disgust` **`59,02%`**, Balanced **`64,54%`**)* | `69,94%` / `65,66%` *(+LA `τ=0.1`: `69,94%` / `66,30%`)* | `0,913 / 0,074` *(đáy `0,878`, T-scaled `0,905 / 0,055`)* | `0,92 ms/ảnh` (b64) | [effb0-160-v3](results/fer2013-sym-ddamfn-eac-effb0-160-v3-2026-12-01.ipynb) |
| **Run v3 (3-Seed Mean ± Std)** | `effb0_sym_ddamfn_eac` v3 (`TRAIN_SEEDS = (42, 43, 44)`, từng seed riêng lẻ) | `3.696.309` | `69,87% ± 0,22%` | `65,72% ± 0,56%` | `70,03% ± 0,26%` / `65,49% ± 0,18%` | `0,900 ± 0,011` / `0,062 ± 0,011` | `0,90 ms/ảnh` (b64) | [effb0-160-v3-3seed-test](results/fer2013-sym-ddamfn-eac-effb0-160-v3-3seed-test-2026-12-01.ipynb) |
| **Run v3 (3-Seed Ensemble)** | **Ensemble 3 seeds (`42, 43, 44`) — tổng `11,09M` (< 1× ResNet-18 `11,22M`)** | **`11.088.927`** *(3 × 3,70M)* | **`70,89%`** *(+LA `τ=0.5`: **`70,89%`**)* | `65,89%` *(+LA `τ=0.5`: **`66,58%`**, Balanced **`65,75%`**)* | `70,85%` / `66,14%` *(+LA `τ=0.4`: `70,67%` / `66,46%`)* | **`0,854 / 0,044`** *(T=`1,027`: `0,854 / 0,042`)* | `2,69 ms/ảnh` (3× b64) | [effb0-160-v3-3seed-test](results/fer2013-sym-ddamfn-eac-effb0-160-v3-3seed-test-2026-12-01.ipynb) |

### Kết quả Final Test chính thức (`test/` — `7.178` ảnh, `models = 3`, `tta = False`, `tau = 0.0`)

Đánh giá 1 lần cuối trên tập `test/` của FER2013 bằng **v3 3-Seed Ensemble** (1-view, không TTA, không chỉnh prior `tau = 0.0`), ghi nhận minh bạch `493 / 7.178 (6,87%)` ảnh trùng pixel `MD5` cố hữu giữa `train/` và `test/` của bộ dữ liệu FER2013 gốc:

- **Test Accuracy:** **`72,21%`** (`5.183 / 7.178`) · **Test Macro F1:** **`70,80%`** · **Balanced Accuracy:** **`69,21%`** · **Composite:** **`71,50%`**
- **Test NLL:** **`0,8234`** · **Test ECE (15 bins):** **`0,0410`**

**Lưu ý rò rỉ train/test:** `493` ảnh test trùng pixel với ảnh trong `train/`, mô hình đã thấy chúng (kèm nhãn) khi huấn luyện nên có thể làm điểm test cao hơn thực tế. Kể cả khi giả sử cả `493` ảnh này đều đoán đúng, accuracy trên `6.685` ảnh còn lại vẫn ≥ `(5.183 − 493) / 6.685 = 70,16%`. `evaluate_final_test` nay xuất thêm `test_ens3_breakdown.csv`: điểm test của **từng seed riêng lẻ** và của ensemble, trên 3 tập con `all`, `no_exact_duplicates` (bỏ ảnh trùng `MD5`) và `no_near_duplicates` (bỏ thêm ảnh có `dHash` bằng ảnh train). Khi huấn luyện lại 3 seeds, ensemble đạt `72,61%` trên toàn bộ test và `70,89%` khi bỏ `493` ảnh trùng; trung bình 1 model là `70,95%` và `69,26%`. Xem [tổng hợp kết quả](../../docs/results-sym-ddamfn-eac.md), gồm cả bảng đối chứng BSD/EAC.

| Lớp cảm xúc | Support | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| `angry` | `958` | `67,58%` | `64,61%` | `66,06%` |
| `disgust` | `111` | **`88,16%`** | `60,36%` | **`71,66%`** |
| `fear` | `1.024` | `65,75%` | `51,56%` | `57,80%` |
| `happy` | `1.774` | `89,12%` | **`90,02%`** | **`89,57%`** |
| `neutral` | `1.233` | `60,21%` | `77,70%` | `67,85%` |
| `sad` | `1.247` | `62,69%` | `59,82%` | `61,22%` |
| `surprise` | `831` | `82,47%` | `80,39%` | **`81,41%`** |
| **Tổng / Macro avg** | **`7.178`** | **`73,71%`** | **`69,21%`** | **`70,80%`** |

### Kết quả theo Hệ quy chiếu chuẩn FER2013 (`OFFICIAL_FER2013_SPLIT = True`, `Training 28.709 / PublicTest 3.589 / PrivateTest 3.589`)

Chạy trên chính dataset `msambare/fer2013` với `effb0_sym_ddamfn_eac` (`3,70M`/seed, seeds `42, 43, 44`, `split_fingerprint = e6928d99ca...`, notebook kết quả: [effb0-160-v3-official-3seed-privatetest](results/fer2013-sym-ddamfn-eac-effb0-160-v3-official-3seed-privatetest-2026-12-08.ipynb)):
- **Validation (`PublicTest`, `3.589` ảnh):** trung bình 1 model `71,36% ± 0,40%` (`69,95%` Macro-F1); ensemble 3 seeds `72,11%` (`70,94%` Macro-F1, ECE `0,0513`).
- **Kiểm toán trùng lặp `Training` vs. `PrivateTest`:** `288 / 3.589` (`8,02%`) ảnh trùng pixel `MD5` (`314 / 3.589 = 8,75%` tính cả `dHash`).

| Chế độ đánh giá (`PrivateTest`) | Mô hình | Toàn bộ (`3.589` ảnh) | Bỏ `288` ảnh trùng MD5 (`3.301`) | Macro-F1 (All / Clean) | NLL / ECE (All) |
|---|---|---:|---:|---:|---:|
| **Single-View (`1×`)** | 1 model (mean ± std) | `72,93% ± 0,48%` | `71,16% ± 0,56%` | `72,68%` / `69,71%` | `0,8231` / `0,0563` |
| **Single-View (`1×`)** | **3-Seed Ensemble (`11,09M`)** | **`73,64%`** | **`71,86%`** | **`73,32%`** / `70,24%` | `0,7784` / `0,0421` |
| **10-Crop TTA (`10×`)** | **1 model (mean ± std)** | **`73,44% ± 0,11%`** | **`71,65% ± 0,17%`** | `72,52%` / `69,29%` | `0,7872` / `0,0427` |
| **10-Crop TTA (`10×`)** | **3-Seed Ensemble (`11,09M`)** | **`74,17%`** | **`72,37%`** | **`73,38%`** / `70,16%` | **`0,7542` / `0,0352`** |

---

## 5. Kiểm tra cục bộ (CPU, dữ liệu tổng hợp)

```powershell
.\.venv\Scripts\python.exe notebooks/sym-ddamfn-eac/verify_notebook.py
```

Script tự động kiểm tra định dạng notebook sạch (không lưu output), tất cả 8 preset, đẳng thức Exact CAM (`mean(CAM) + bias == logits`), tính chất Zero-Init và đồng biến lật ngang của `BSD`, phân nhóm LLRD, gradient 2 nhánh `EAC`, bộ lọc trùng MD5/dHash, cache đĩa 1 kênh, chạy huấn luyện đầu–cuối cho cả `mfn_sym_ddamfn_eac` và `effb0_sym_ddamfn_eac`, xuất ảnh trực quan `BSD / DDAN / EAC`, bảng điểm test theo từng seed và theo tập con bỏ ảnh trùng `MD5`/`dHash` với train, chế độ `OFFICIAL_FER2013_SPLIT` (`Train/PublicTest/PrivateTest`) + `10-Crop TTA`, nạp lại checkpoint EMA và bảo đảm không sửa đổi bất kỳ notebook nào khác trong repo.
