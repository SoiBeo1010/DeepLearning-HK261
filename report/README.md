# Springer LNCS Report — SymDDAMFN + EAC v3 (FER2013)

Thư mục này chứa toàn bộ mã nguồn LaTeX chuẩn **Springer LNCS** cho báo cáo bài tập lớn môn **CO3133 – Deep Learning and Applications** (dựa trên mô hình `sym-ddamfn-eac` và số liệu thực nghiệm mới nhất từ `ablation-v3-2026-12-07`).

## Cấu trúc tệp

- `main.tex` — Bản thảo đầy đủ bằng tiếng Anh sử dụng `\documentclass[runningheads]{llncs}` và `\bibliographystyle{splncs04}` (không chỉnh sửa lề hay cỡ chữ của template LNCS), gồm 8 bảng (gồm cả kết quả hệ quy chiếu chuẩn FER2013 `PrivateTest` 1-view & 10-crop từ `fer2013-sym-ddamfn-eac-effb0-160-v3-official-3seed-privatetest-2026-12-08.ipynb`) và 4 hình.
- `references.bib` — 30 tài liệu tham khảo học thuật đã kiểm chứng (FER2013, FERPlus, Tang 2013, Pramerdorfer & Kampel 2016, mini-Xception, Georgescu et al. 2019, Deep-Emotion, LHC-Net, ResMaskingNet, VGGNet, DDAMFN, EAC, SCN, RUL, Mitra & Liu 2004, Baddar & Ro 2016, Deep Ensembles, EfficientNet, MixConv, Coordinate Attention, CAM, MixUp, CutMix, Random Erasing, Multi-Sample Dropout, Calibration/ECE, Logit Adjustment, AdamW, Label Smoothing).
- `figures/` — 4 hình chất lượng xuất bản được sinh trực tiếp từ dữ liệu thực nghiệm thực tế:
  - `fig1_architecture.pdf` — Sơ đồ kiến trúc `SymDDAMFN + EAC v3` (vector PDF).
  - `fig2_ablation_curves.pdf` — Kết quả ablation $2\times 2$ trên validation và đường cong Val NLL / ECE theo epoch (vector PDF).
  - `fig3_test_confusion.pdf` — Ma trận nhầm lẫn chuẩn hóa theo hàng và Precision/Recall/F1 từng lớp trên tập test (vector PDF).
  - `fig4_qualitative_maps.png` — Trực quan hóa thực tế BSD ($F_{\text{sym}}, |F_{\text{asym}}|$), Bounded DDAN Heads và Exact CAM gốc vs. lật ngược trên 4 ảnh validation thật (gồm 1 ca lỗi tiêu biểu `fear -> sad`).

## Cách biên dịch ra PDF trên Overleaf (khuyến nghị)

1. Mở template chính thức **Springer Lecture Notes in Computer Science (LNCS)** trên Overleaf (đã tích hợp sẵn `llncs.cls` và `splncs04.bst`).
2. Tải lên `main.tex`, `references.bib`, và thư mục `figures/` (4 tệp hình ảnh) thay cho `samplepaper.tex`.
3. Kiểm tra lại thông tin tác giả (`\author`, `\institute`, email/MSSV) ở đầu `main.tex`.
4. Chọn compiler **pdfLaTeX** và bấm **Recompile** để xuất tệp PDF nộp bài.

## Biên dịch cục bộ (nếu máy có cài TeX Live / MiKTeX kèm gói `llncs`)

```bash
cd report
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```
