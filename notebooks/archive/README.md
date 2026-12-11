# Archived Exploratory Experiments

This directory preserves earlier exploratory FER2013 model families developed prior to finalizing **`SymDDAMFN + EAC v3`** ([`notebooks/sym-ddamfn-eac/`](../sym-ddamfn-eac/)) as the main research model in [`report/main.tex`](../../report/main.tex).

| Folder | Architecture Family | Status | Notes |
|---|---|---|---|
| [`resnet18/`](resnet18/) | ResNet-18 (`11.22M`, `224×224`, ResCA + Gated Avg/GeM) | Exploratory (v1–v3 val runs) | Reached `70.23%` single-seed clean validation accuracy; superseded by compact `3.70M` SymDDAMFN + EAC. |
| [`convnext-mra/`](convnext-mra/) | ConvNeXt-Tiny + Multi-Region Attention (`~28M`) | Prototype (unreported) | Heavier backbone designed for comparison; not included in the final report. |
| [`cct/`](cct/) | Compact Convolutional Transformer + ResNet-18 (`23.82M`) | Initial baseline | Original legacy model used by early `src/fer/model.py` and `models/cct_resnet_fer2013_best.pth`. |
| [`custom-cnn/`](custom-cnn/) | From-scratch Custom CNN | Initial baseline | Early lightweight baseline prior to pretrained transfer learning. |
| [`pair-correction/`](pair-correction/) | MobileNetV3 + Pair Correction | Exploratory | Early class-pair confusion study. |
