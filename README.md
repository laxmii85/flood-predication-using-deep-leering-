# 🌊 Sentinel-1 SAR Flood Segmentation (Swath-Gap Aware)

Deep learning pipeline for flood segmentation using Sentinel-1 SAR imagery with swath-gap aware preprocessing and U-Net/U-Net++ models.

The project improves flood detection reliability by preventing the model from learning from missing radar signal regions.

---

## 📊 Dataset

ETCI-2021 Flood Detection Dataset  
Kaggle Link: https://www.kaggle.com/datasets/aninda/etci-2021-competition-on-flood-detection

Structure:

region/
 └── tiles/
      ├── vv/               (VV polarization)
      ├── vh/               (VH polarization)
      ├── flood_label/      (Flood mask)
      └── water_body_label/

---

## 🧠 Swath Gap Problem

SAR images contain missing-signal regions called swath gaps.

If used directly:
- Model predicts water in empty regions
- False flood detections increase
- IoU decreases

### Solution
Detect invalid pixels and train only on valid SAR information.

---

## ⚙️ Pipeline

EDA → Swath Gap Detection → Gap Mask → 4-Channel Input → U-Net/U-Net++ → CRF → Evaluation

---

## 🧹 Preprocessing

Swath-gap detection rule:

VV < 0.02 AND VH < 0.02 → Invalid pixel

Gap Mask:
1 = Valid pixel  
0 = Missing signal

Final model input channels:

| Channel | Meaning |
|------|------|
| VV | Backscatter intensity |
| VH | Cross polarization |
| VV/VH | Water sensitivity |
| Gap Mask | Ignore missing signal |

---

## 🤖 Model

Models:
- U-Net
- U-Net++

Loss Function:
Dice Loss + Focal Loss

Optimizer:
Adam + Cosine LR Scheduler + Mixed Precision

---

## 📈 Evaluation Metrics
- IoU
- Dice Score
- Precision
- Recall
- Accuracy

---

## 🏁 Results

Accuracy: 97.77%  
IoU: 31.68%

Note:  
High accuracy occurs due to class imbalance (non-flood pixels dominate).  
IoU is the primary performance metric.

---

## 📚 Comparison with Papers

| Method | IoU |
|------|------|
| UNet++ + EfficientNet-B7 | 84.77% |
| UNet Ensemble + CRF | 76.54% |
| ETCI 2021 Winner | 76.81% |
| Our Implementation | 31.68% |

---

## 💾 Outputs

training_outputs/
 ├── checkpoints/best_model.pth
 ├── training_history.csv
 ├── training_curves.png
 ├── predictions_visualization.png
 └── logs/

---

## ▶️ How to Run

Install dependencies:

pip install numpy pandas matplotlib seaborn opencv-python pillow tqdm  
pip install albumentations segmentation-models-pytorch timm tensorboard

Run notebooks:

1) flood_segmentation_eda_preprocessing_ETCI.ipynb  
2) flood_segmentation_training_COMPLETE_FIXED.ipynb

---

## 🚧 Future Work

This project is still under active development.

We are currently working on:
- Improving IoU performance
- Reducing class imbalance effects
- Better swath-gap handling strategies
- Enhancing boundary detection accuracy
- Model architecture improvements

---

## 📌 Contributions
- Swath-gap aware preprocessing
- Gap mask based training
- SAR feature engineering
- Stable training on imbalanced dataset

---

## 👨‍💻 Author
Laxmi Prajapati
