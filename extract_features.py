import os
import numpy as np
import pandas as pd
from brain_model import extract_feature

DATASET_ROOT = "dataset"   # folder with 0/ and 1/


# ----------------------------------------------------------
# Scan nnU-Net style folders
# ----------------------------------------------------------
def scan_dataset():
    samples = []

    for class_name in sorted(os.listdir(DATASET_ROOT)):
        class_dir = os.path.join(DATASET_ROOT, class_name)
        if not os.path.isdir(class_dir):
            continue

        label = int(class_name)
        images = os.path.join(class_dir, "images")
        labels = os.path.join(class_dir, "labels")

        for fname in sorted(os.listdir(images)):
            if not fname.endswith(".nii.gz"):
                continue

            img = os.path.join(images, fname)
            msk = os.path.join(labels, fname)

            if not os.path.exists(msk):
                print("Mask missing:", img)
                continue

            samples.append((img, msk, label))

    print("Total samples found:", len(samples))
    return samples


# ----------------------------------------------------------
# Extract + Save
# ----------------------------------------------------------
def main():
    samples = scan_dataset()

    feat_list = []
    labels = []

    for i, (img, msk, lab) in enumerate(samples):
        print(f"[{i+1}/{len(samples)}] Extracting: {img}")
        f = extract_feature(img, msk)
        feat_list.append(f)
        labels.append(lab)

    X = np.vstack(feat_list)
    y = np.array(labels)

    # Save CSV
    pd.DataFrame(X).to_csv("features.csv", index=False)
    pd.DataFrame({"label": y}).to_csv("labels.csv", index=False)

    # Save NPY (recommended)
    np.save("features.npy", X)
    np.save("labels.npy", y)

    print("\nSaved feature files:")
    print(" - features.csv")
    print(" - labels.csv")
    print(" - features.npy")
    print(" - labels.npy")


if __name__ == "__main__":
    main()
