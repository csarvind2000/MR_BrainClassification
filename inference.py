# inference.py
import pickle
import numpy as np
from brain_model import extract_feature

clf = pickle.load(open("classifier.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

def predict_case(image_path, mask_path):
    feat = extract_feature(image_path, mask_path)
    #print(feat)
    feat = feat.reshape(1, -1)

    feat = scaler.transform(feat)

    pred = clf.predict(feat)[0]
    prob = clf.predict_proba(feat)[0, 1]   # probability of class=1

    return pred, prob


if __name__ == "__main__":
    img = "dataset/0/images/070.nii.gz"
    msk = "dataset/0/labels/070.nii.gz"

    pred, prob = predict_case(img, msk)
    print("Prediction:", pred, "   Probability:", prob)
