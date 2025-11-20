# MRI Classification Using MedicalNet 3D ResNet Features
### Segmentation-Guided Feature Extraction for Brain MRI Classification

This repository provides a **robust, generalizable classification workflow** for 3D brain MRI by combining:

- **Segmentation masks** to isolate anatomical regions of interest  
- **MedicalNet 3D ResNet-18 pretrained backbone**  
- **512-dimensional global semantic embeddings from layer4**  
- **XGBoost classifier** for final prediction  

This hybrid feature-based approach avoids heavy end-to-end 3D CNN training and achieves strong performance even with small datasets.

---

# Method Overview

Most medical imaging datasets are small. Training a full 3D CNN from scratch often results in:

- Overfitting  
- Long training times  
- Large GPU memory requirements  
- Poor generalization  

To address this, we use:

1. **A 3D segmentation mask** to extract only the relevant anatomical region  
2. **MedicalNet ResNet18**, pretrained on 23 medical datasets  
3. **Layer4 backbone features** (high-level semantics)  
4. **Adaptive global average pooling** to get a compact **512-D feature vector**  
5. **XGBoost classifier**, which performs extremely well on tabular feature vectors  

This gives the power of deep learning combined with the simplicity of classical ML.

---

# Dataset Structure (nnU-Net Style)

Organize the dataset as:

```
dataset/
    0/
        images/
            xxx.nii.gz
        labels/
            xxx.nii.gz
    1/
        images/
            yyy.nii.gz
        labels/
            yyy.nii.gz
```

Where:

- `0/` = class label 0
- `1/` = class label 1
- each image has a corresponding mask with the same filename

---

# 🔍 Step-by-Step Pipeline

## **1. ROI Extraction Using Mask**

For each MRI:

```
ROI = image * (mask > 0)
```

This removes background and focuses the network on the anatomy.

---

## **2. Preprocessing**

The ROI is:

- padded or cropped  
- resized to **112 × 112 × 16**  
- normalized (mean/std)

This matches the expected input shape of MedicalNet.

---

## **3. MedicalNet Backbone (3D ResNet-18)**

MedicalNet architecture:

```
conv1 → bn1 → relu → maxpool
layer1 → layer2 → layer3 → layer4 → conv_seg
```

We **do not use the segmentation head** (`conv_seg`).

Instead, we extract deep semantic features from:

### layer4  
(the final residual block)

Layer4 contains rich global representation learned from 23 medical datasets, making it highly suitable for classification tasks.

---

## **4. 512-D Feature Extraction (Global Average Pooling)**

Layer4 output shape:

```
(B, 512, d, h, w)
```

We apply:

```
GAP → (1, 512, 1, 1, 1)
Flatten → 512-D embedding
```

Thus, **each MRI is represented by a 512-dimensional feature vector**.

These embeddings are:

- compact  
- informative  
- generalizable  
- fixed-length (easy for ML models)

---

## **5. Classification Using XGBoost**

With `features.npy` (N × 512) and `labels.npy`:

- Features are standardized using `StandardScaler`
- XGBoost is trained with:
  - depth 5  
  - 400 trees  
  - learning rate 0.05  

Outputs:

```
classifier.pkl
scaler.pkl
```

This avoids the need to train or fine-tune any CNN layers.

---

## **6. Inference Pipeline**

Given a new MRI + mask:

1. Extract ROI  
2. Resize & normalize  
3. Compute 512-D MedicalNet feature  
4. Scale with saved scaler  
5. Classify with XGBoost  
6. Output class + probability  

Example output:

```
Prediction: 1
Probability: 0.873
```

---

# Key Files in Repository

| File | Description |
|------|-------------|
| `brain_model.py` | Loads MedicalNet backbone & extracts 512-D features |
| `extract_features.py` | Extracts features from dataset into `.npy` & `.csv` |
| `train_classifier.py` | Trains XGBoost classifier & saves `classifier.pkl` |
| `inference.py` | Runs classification on a new MRI case |

---

# Summary

```
Segmentation → ROI → Resize → MedicalNet layer4 → 512-D embedding → XGBoost
```

This approach achieves **strong, stable, and repeatable classification results** using pretrained 3D CNN representations and lightweight ML models.

