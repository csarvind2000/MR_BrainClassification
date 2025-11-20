import os
import sys
import numpy as np
import nibabel as nib
import torch
import torch.nn as nn
import torch.nn.functional as F
from types import SimpleNamespace
from collections import OrderedDict

# ------------------ CONFIG ------------------
MEDICALNET_DIR = "MedicalNet"
PRETRAINED_PATH = "MedicalNet/pretrain/resnet_18_23dataset.pth"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Classification feature size (ResNet18 output planes = 512)
FEATURE_DIM = 512
TARGET_SHAPE = (112, 112, 16)

# Allow importing MedicalNet
sys.path.append(MEDICALNET_DIR)
from model import generate_model


# ----------------------------------------------------------
# Load MedicalNet backbone (ResNet18)
# ----------------------------------------------------------
def load_medicalnet_backbone():
    print("Loading MedicalNet ResNet-18 backbone...")

    opt = SimpleNamespace(
        model='resnet',
        model_depth=18,
        input_W=TARGET_SHAPE[0],
        input_H=TARGET_SHAPE[1],
        input_D=TARGET_SHAPE[2],
        resnet_shortcut='B',
        no_cuda=True,
        n_seg_classes=1,
        gpu_id=[0],
        phase='test',
        pretrain_path='',
        new_layer_names=[]
    )

    # segmentation model, but backbone is still ResNet
    model, _ = generate_model(opt)

    # ---- load pretrained weights manually ----
    ckpt = torch.load(PRETRAINED_PATH, map_location='cpu')
    state_dict = ckpt.get("state_dict", ckpt)

    new_state = OrderedDict()
    for k, v in state_dict.items():
        if k.startswith("module."):
            k = k[len("module."):]
        new_state[k] = v

    _ = model.load_state_dict(new_state, strict=False)

    # Freeze parameters
    for p in model.parameters():
        p.requires_grad = False

    model = model.to(DEVICE)
    model.eval()

    print("MedicalNet backbone ready.\n")
    return model


# Global model instance
backbone = load_medicalnet_backbone()


# ----------------------------------------------------------
# LOAD MRI + MASK → preprocess → return tensor
# ----------------------------------------------------------
def load_mri_with_mask(image_path, mask_path):
    img = nib.load(image_path).get_fdata().astype(np.float32)
    mask = nib.load(mask_path).get_fdata().astype(np.uint8)

    if img.shape != mask.shape:
        raise ValueError("Shape mismatch between image and mask")

    # Keep ROI only
    img = img * (mask > 0)

    # Pad smaller volumes
    pads = []
    for i in range(3):
        diff = max(0, TARGET_SHAPE[i] - img.shape[i])
        pads.append((diff // 2, diff - diff // 2))
    img = np.pad(img, pads, mode="constant")

    # Center crop to target shape
    sx = (img.shape[0] - TARGET_SHAPE[0]) // 2
    sy = (img.shape[1] - TARGET_SHAPE[1]) // 2
    sz = (img.shape[2] - TARGET_SHAPE[2]) // 2
    img = img[sx: sx+TARGET_SHAPE[0],
              sy: sy+TARGET_SHAPE[1],
              sz: sz+TARGET_SHAPE[2]]

    # Normalize
    img = (img - img.mean()) / (img.std() + 1e-5)

    # Add channel: (1, D, H, W)
    img = img[np.newaxis, ...]
    return torch.tensor(img, dtype=torch.float32)


# ----------------------------------------------------------
# Extract 512-D CLASSIFICATION FEATURE from layer4
# ----------------------------------------------------------
def extract_feature(image_path, mask_path):
    x = load_mri_with_mask(image_path, mask_path)
    x = x.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        f = backbone.conv1(x)
        f = backbone.bn1(f)
        f = backbone.relu(f)
        f = backbone.maxpool(f)

        f = backbone.layer1(f)
        f = backbone.layer2(f)
        f = backbone.layer3(f)
        f = backbone.layer4(f)     # <-- BEST semantic layer

        # Global average pool → (1, 512, 1,1,1)
        f = F.adaptive_avg_pool3d(f, (1,1,1))

    # Flatten → (512,)
    feat = f.view(-1).cpu().numpy()
    return feat
