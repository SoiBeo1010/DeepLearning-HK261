# DeepLearning-HK261 — Compact FER2013 Recognition (`SymDDAMFN + EAC v3`)

Dự án môn **CO3133 — Deep Learning and Applications**: nhận diện cảm xúc khuôn mặt 7 lớp trên **FER2013** (`angry, disgust, fear, happy, neutral, sad, surprise`) bằng kiến trúc gọn nhẹ **`SymDDAMFN + EAC v3`** (`3,70M` tham số/model, `11,09M` cho 3-seed ensemble — nhỏ hơn một mạng ResNet-18 đơn lẻ `11,22M`), đi kèm kiểm toán rò rỉ dữ liệu trùng lặp `MD5`/`dHash`, thí nghiệm đối chứng 2×2 và báo cáo khoa học định dạng **Springer LNCS** tại [report/main.tex](report/main.tex).

## Kết quả chính

### 1. Hệ quy chiếu chuẩn FER2013 (`Official Split`: `28.709` Train / `3.589` PublicTest Val / `3.589` PrivateTest)

Chạy `effb0_sym_ddamfn_eac` (`160×160`, seeds `42, 43, 44`, `split_fingerprint = e6928d99ca...`, log đầy đủ trong [fer2013-sym-ddamfn-eac-effb0-160-v3-official-3seed-privatetest-2026-12-08.ipynb](notebooks/sym-ddamfn-eac/results/fer2013-sym-ddamfn-eac-effb0-160-v3-official-3seed-privatetest-2026-12-08.ipynb)):

| Chế độ đánh giá (`PrivateTest`) | Mô hình | Tham số | Toàn bộ (`3.589`) | Bỏ `288` ảnh trùng MD5 (`3.301`) | Macro-F1 (All / Clean) | ECE (All) |
|---|---|---:|---:|---:|---:|---:|
| Single-View (`1×`) | 1 model (mean ± std) | `3,70M` | `72,93% ± 0,48%` | `71,16% ± 0,56%` | `72,68%` / `69,71%` | `0,0563` |
| Single-View (`1×`) | 3-Seed Ensemble | `11,09M` | `73,64%` | `71,86%` | `73,32%` / `70,24%` | `0,0421` |
| **10-Crop TTA (`10×`)** | **1 model (mean ± std)** | **`3,70M`** | **`73,44% ± 0,11%`** | **`71,65% ± 0,17%`** | `72,52%` / `69,29%` | `0,0427` |
| **10-Crop TTA (`10×`)** | **3-Seed Ensemble** | **`11,09M`** | **`74,17%`** | **`72,37%`** | **`73,38%`** / `70,16%` | **`0,0352`** |

### 2. Kiểm soát rò rỉ & Ablation 2×2 (`24.696` Train sạch / `2.738` Val / `7.178` Combined Test)

Tất cả 4 cấu hình đối chứng chia nhóm theo 64-bit `dHash` (`split_fingerprint = b29031b0e5...`, seeds `42, 43, 44`, cùng `MixUp = 0.30`; chi tiết ở [docs/results-sym-ddamfn-eac.md](docs/results-sym-ddamfn-eac.md)):

| Cấu hình | BSD | EAC | Val Acc (1 model) | Val Macro-F1 | Val Acc (3-seed ens) |
|---|---|---|---:|---:|---:|
| `effb0_ddamfn_base` | Tắt | Tắt | `68,82% ± 0,42%` | `64,16% ± 0,96%` | `71,04%` |
| `effb0_ddamfn_bsd` | Bật | Tắt | `68,88% ± 0,29%` | `64,31% ± 0,88%` | `70,23%` |
| **`effb0_ddamfn_eac`** | **Tắt** | **Bật** | **`70,25% ± 0,56%`** | `65,68% ± 0,60%` | **`71,62%`** |
| `effb0_sym_ddamfn_eac` | Bật | Bật | `69,81% ± 0,27%` | **`65,71% ± 0,64%`** | `70,82%` |

- **EAC** giúp tăng **`+0,93` đến `+1,42` pp** trên cả 6 cặp seed và giảm ECE ~33%; trong khi **BSD** không cho cải thiện đo được (`+0,06` / `−0,44` pp) do ảnh FER2013 chưa căn chỉnh góc mặt theo landmark.
- Trên tập test gộp `7.178` ảnh (Protocol A), `effb0_sym_ddamfn_eac` đạt `70,95% ± 0,31%` (1 model) và `72,61%` (3-seed ensemble); sau khi bỏ **`493` ảnh trùng pixel MD5** với tập train, độ chính xác còn `69,26%` / `70,89%` — định lượng rõ mức độ phóng đại **~1,7 pp** vốn có của FER2013 (và **~1,8 pp** trên `PrivateTest` với `288` ảnh trùng).

## Cấu trúc dự án

```text
DL/
├── main.py                      # Điểm chạy CLI nhận diện webcam / ảnh tĩnh
├── src/fer/                     # Gói Python có thể cài đặt & kiểm thử
│   ├── sym_ddamfn.py            # Kiến trúc SymDDAMFN + EAC v3 (EffB0-HiRes, MFN, BSD, Bounded DDAN)
│   ├── losses.py                # SymDDAMFNEACLoss, ModelEMA, synchronized MixUp/CutMix & Erasing
│   ├── data.py                  # Lọc trùng MD5/dHash, Official Split, 10-Crop TTA & ECE/Macro-F1
│   ├── predictor.py             # EmotionRecognizer tự động nhận diện SymDDAMFN (1/3 seeds) & CCT_ResNet
│   ├── app.py                   # Ứng dụng CLI webcam / ảnh + Haar Cascade + --tta-flip
│   ├── config.py                # Hằng số lớp, độ phân giải & InferenceConfig
│   ├── model.py                 # Mô hình CCT_ResNet legacy (giữ tương thích ngược)
│   └── training.py              # Pipeline huấn luyện cục bộ CCT_ResNet legacy
├── notebooks/
│   ├── sym-ddamfn-eac/          # Notebook nghiên cứu chính (Kaggle 1-click), verify_notebook.py & results/
│   └── archive/                 # 5 họ mô hình thử nghiệm trước (ResNet-18, ConvNeXt-MRA, CCT, Custom CNN, Pair Correction)
├── report/                      # Báo cáo khoa học Springer LNCS (main.tex, references.bib, figures/)
├── docs/                        # Tổng hợp kết quả ablation, review nội bộ & tài liệu kiến trúc CCT legacy
├── models/                      # Nơi đặt checkpoint cục bộ (gitignored) & hướng dẫn định dạng weights
├── tests/                       # Kiểm thử đơn vị cho SymDDAMFN, losses, data, predictor, CLI & training
├── pyproject.toml
├── requirements.txt
└── requirements-notebook.txt
```

| Nhóm | Vai trò | Đường dẫn |
|---|---|---|
| **SymDDAMFN + EAC v3 (Chính)** | Mô hình trung tâm của báo cáo (Protocol A & B) | [Kaggle Notebook](notebooks/sym-ddamfn-eac/fer2013-sym-ddamfn-eac-kaggle.ipynb) · [README](notebooks/sym-ddamfn-eac/README.md) |
| **Báo cáo Springer LNCS** | Báo cáo LaTeX hoàn chỉnh, 30 trích dẫn, 4 hình vẽ | [main.tex](report/main.tex) · [README](report/README.md) |
| **Các thử nghiệm lưu trữ** | 5 họ kiến trúc khảo sát trước khi chọn SymDDAMFN | [notebooks/archive/README.md](notebooks/archive/README.md) |

## Cài đặt

Đã kiểm chứng trên **Python 3.13**, PyTorch 2.11 và torchvision 0.26 (Windows). Gói `fer` hỗ trợ Python `>= 3.10`.

```powershell
git clone https://github.com/SoiBeo1010/DeepLearning-HK261.git
cd DeepLearning-HK261
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-notebook.txt
.\.venv\Scripts\python.exe -m pip install -e .
```

Nếu chỉ cần chạy nhận diện webcam/ảnh nhẹ, dùng `requirements.txt` thay cho `requirements-notebook.txt`. Với phiên bản Python khác 3.13, dùng `pip install -e ".[train]"`.

## Chạy nhận diện cục bộ (Webcam / Ảnh tĩnh)

`EmotionRecognizer` và CLI (`main.py` / `fer`) tự động nhận diện định dạng checkpoint:
- **Checkpoint `SymDDAMFN + EAC v3`** (từ Kaggle `best_checkpoint.pth`, chứa `model_config` + `model_state_dict`, ảnh `160×160` cho `effb0` hoặc `112×112` cho `mfn`) — hỗ trợ truyền **1 hoặc nhiều checkpoint** qua `--weights` để chạy **3-seed logit ensemble** cùng `--tta-flip`.
- **Checkpoint `CCT_ResNet` legacy** (raw `state_dict`, ảnh `224×224`, mặc định nếu có `models/cct_resnet_fer2013_best.pth`).

Weights không được đưa lên GitHub; xem hướng dẫn chi tiết tại [models/README.md](models/README.md).

```powershell
# Chạy với 1 checkpoint SymDDAMFN + EAC v3 (tự dùng 160x160)
.\.venv\Scripts\python.exe main.py --weights models/sym_ddamfn_eac_best.pth

# Chạy 3-seed logit ensemble + flip TTA trên ảnh tĩnh (không mở webcam)
.\.venv\Scripts\python.exe main.py `
  --weights models/seed_42.pth models/seed_43.pth models/seed_44.pth `
  --tta-flip --image data/example.jpg --output outputs/result.jpg --min-face-size 40

# Chạy mặc định (tự chọn models/sym_ddamfn_eac_best.pth nếu có, hoặc fallback CCT_ResNet)
.\.venv\Scripts\python.exe main.py --camera 0 --device auto
```

## Tái lập thí nghiệm trên Kaggle

Notebook [fer2013-sym-ddamfn-eac-kaggle.ipynb](notebooks/sym-ddamfn-eac/fer2013-sym-ddamfn-eac-kaggle.ipynb) được giữ tự chứa (standalone) để chạy 1-click trên Kaggle GPU (T4/P100) với bộ dữ liệu `msambare/fer2013`:

1. **Chế độ Protocol A (Ablation 2×2 sạch lọc trùng):** Giữ `OFFICIAL_FER2013_SPLIT = False`, chọn `EXPERIMENT` trong 4 preset `effb0_ddamfn_{base,bsd,eac}` và `effb0_sym_ddamfn_eac`, `TRAIN_SEEDS = (42, 43, 44)`.
2. **Chế độ Protocol B (Hệ quy chiếu chuẩn FER2013 + 10-Crop TTA):** Đặt `OFFICIAL_FER2013_SPLIT = True` ở cell 3 và `RUN_FINAL_TEST = True` ở cell cuối. Notebook tự tách `PublicTest_*` làm validation (`3.589`) và `PrivateTest_*` làm test (`3.589`), đồng thời xuất cả bảng điểm toàn bộ và bảng điểm sạch bỏ `288` ảnh trùng MD5.

Hướng dẫn chi tiết hơn nằm ở [notebooks/sym-ddamfn-eac/README.md](notebooks/sym-ddamfn-eac/README.md).

## Kiểm thử & Xác minh

```powershell
# 1. Toàn bộ unit test cho gói src/fer/ (SymDDAMFN, BSD, DDAN, EAC, data, CLI & CCT legacy)
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 2. Kiểm tra đầu-cuối notebook Kaggle trên CPU bằng dữ liệu tổng hợp
.\.venv\Scripts\python.exe notebooks/sym-ddamfn-eac/verify_notebook.py

# 3. Kiểm tra nhất quán gói cài đặt
.\.venv\Scripts\python.exe -m pip check
```

## Nguồn gốc thành phần & Đóng góp (Attribution)

Nhằm minh bạch ranh giới giữa thành phần kế thừa và mã nguồn do nhóm tự xây dựng:
- **Thành phần kế thừa / thư viện chuẩn:** Backbone `EfficientNet-B0` và `ResNet-18` từ `torchvision` (khởi tạo ImageNet); ý tưởng `MixConv` / `MixedFeatureNet` và Coordinate Attention theo DDAMFN (Zhang et al., 2023); hàm mất mát Erasing Attention Consistency (EAC, Zhang et al., ECCV 2022); phân loại khuôn mặt Haar Cascade của OpenCV.
- **Thành phần nhóm tự thiết kế và triển khai:** Biến thể `EfficientNet-B0` giữ độ phân giải `10×10` (`stage 6 stride=1`), khối `BilateralSymmetryDecomposition (BSD)` khởi tạo zero-init và đồng biến lật ngang, `Bounded DDAN v3` với hợp nhất residual và phạt tương quan Pearson không trung bình, quy trình kiểm toán trùng lặp pixel `MD5`/`dHash` trên cả train/val lẫn test (`Protocol A & B`), đánh giá `10-Crop TTA` song song tập sạch/gốc, gói Python mô-đun hóa `src/fer/`, bộ kiểm thử tự động `tests/` + `verify_notebook.py` và báo cáo Springer LNCS `report/`.
