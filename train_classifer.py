# train_classifier.py
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier

X = np.load("features.npy")
y = np.load("labels.npy")

Xtr, Xte, ytr, yte = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

scaler = StandardScaler()
Xtr = scaler.fit_transform(Xtr)
Xte = scaler.transform(Xte)

clf = XGBClassifier(
    max_depth=5,
    n_estimators=400,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.9,
    random_state=42,
    n_jobs=-1
)

print("Training XGBoost...")
clf.fit(Xtr, ytr)

pred = clf.predict(Xte)
print("Test Accuracy:", accuracy_score(yte, pred))

# Save
pickle.dump(clf, open("classifier.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))
print("Saved classifier.pkl and scaler.pkl")
