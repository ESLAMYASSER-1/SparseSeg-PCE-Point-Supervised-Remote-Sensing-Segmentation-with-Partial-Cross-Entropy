# Point-Supervised Remote Sensing Image Segmentation

Weakly-supervised semantic segmentation of satellite and aerial imagery using **Sparse Point Annotations** based on the **Landvisor Deep Learning Framework**.

---

## 🎯 Key Capabilities & Implementation Highlights

- **Loss Functions**:
  - **Standard Partial Cross-Entropy Loss ($pCE$)**: Masked cross-entropy evaluating gradients strictly at labeled point coordinates.
  - **Partial Focal Cross-Entropy Loss ($pfCE$)**: Landvisor custom loss featuring confidence-adaptive focal modulation:
    $$\mathcal{L}_{pfCE} = \frac{\sum \left(\text{Focal Loss}(pre, GT) \times MASK_{\text{labeled}}\right)}{\sum MASK_{\text{labeled}}}$$
- **Simulated Point Label Generator**:
  - Class-balanced point sampling ($K$ points per class present in the image).
  - Fraction-based sampling ($p\%$ of valid pixels).
  - Strict void/ignore index masking.
- **Remote Sensing Segmentation Network**:
  - ImageNet pre-trained transfer learning baseline using **ResNet-18 U-Net**.
  - Multi-scale skip connections and bilinear upsampling decoder.
- **Evaluation & Visual Analytics**:
  - Evaluated on **100% full dense ground-truth masks** via running confusion matrices (mIoU, Pixel Accuracy, Macro F1, Per-Class IoU).
  - 5-panel side-by-side visualization (Original Image, Point Overlays, Ground Truth, pCE Prediction, pfCE Prediction).
- **Technical Report**: Full technical report available in [`REPORT.md`](REPORT.md).

---

## 📁 Project Structure

```
jobAssignment/
├── README.md                      # Project documentation and quickstart
├── REPORT.md                      # Comprehensive Technical Report (Method, Hypotheses, Results)
├── requirements.txt               # Dependencies
├── data/                          # Benchmark remote sensing dataset (train/val images & masks)
├── checkpoints/                   # Saved model weights & training artifacts
├── reports/
│   ├── experiment_results.json    # Quantitative metrics across the 2-factor matrix
│   └── figures/                   # Prediction panels and mIoU vs. Point Budget curves
└── src/
    ├── main.py                    # Standalone CLI entrypoint
    ├── models/
    │   ├── __init__.py
    │   └── unet.py                # ResNet-18/34 U-Net with ImageNet pre-trained transfer learning
    ├── data/
    │   ├── __init__.py
    │   ├── dataset.py             # RemoteSensingDataset with point simulation
    │   ├── transforms.py          # Remote sensing data augmentations (flips, 90° rotations)
    │   └── download.py            # Benchmark dataset generator and loader
    ├── utils/
    │   ├── __init__.py
    │   ├── PCELoss.py             # PartialCrossEntropyLoss & PartialFocalLoss (pfCE)
    │   ├── MakePointLabels.py     # Class-balanced and fraction point sampler
    │   ├── Metrics.py             # SegmentationEvaluator with mIoU and running confusion matrix
    │   └── visualization.py       # 5-panel comparison plot generator
    ├── train/
    │   ├── __init__.py
    │   └── trainer.py             # Point-supervised trainer with full-mask validation
    ├── evaluation/
    │   ├── __init__.py
    │   └── evaluate.py            # Full-mask evaluation and visualization saver
    └── notebooks/
        └── main.ipynb             # Interactive Jupyter Notebook for the entire assignment
```

---

## 📊 Summary of Experimental Results

| Experiment ID | Loss Formulation | Point Budget ($K$) | Validation mIoU | Overall Pixel Acc | Macro F1 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `ce_k1` | Standard Partial CE | 1 pt / class | 0.1758 | 0.1375 | 0.2234 |
| `ce_k5` | Standard Partial CE | 5 pts / class | 0.1794 | 0.2680 | 0.2420 |
| `ce_k20` | Standard Partial CE | 20 pts / class | **0.2360** | 0.4263 | **0.2889** |
| `focal_k1` | Partial Focal CE ($pfCE$) | 1 pt / class | 0.0413 | 0.2064 | 0.0684 |
| `focal_k5` | Partial Focal CE ($pfCE$) | 5 pts / class | 0.0753 | 0.3763 | 0.1094 |
| `focal_k20` | Partial Focal CE ($pfCE$) | 20 pts / class | 0.1909 | **0.4398** | 0.2541 |

*For detailed scientific analysis, theoretical formulation, and qualitative figures, see [REPORT.md](REPORT.md).*
