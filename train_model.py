import pandas as pd
import pickle

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# LOAD DATASET
bc = load_breast_cancer(as_frame=True)

df = bc.frame

# SAVE DATASET CSV
df.to_csv("dataset.csv", index=False)

# CLEAN DATA
df_clean = df.dropna().copy()

# FEATURES
X = df_clean.drop('target', axis=1)
y = df_clean['target']

# SCALING
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# MODEL
model = SVC(
    kernel='rbf',
    C=1.0,
    gamma='scale',
    probability=True,
    random_state=42
)

model.fit(X_train, y_train)

# SAVE MODEL
with open("model.pkl", "wb") as file:
    pickle.dump(model, file)

# SAVE SCALER
with open("scaler.pkl", "wb") as file:
    pickle.dump(scaler, file)

print("Model and scaler saved successfully!")