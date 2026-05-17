import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (accuracy_score, classification_report,
    confusion_matrix, roc_auc_score, roc_curve)
from sklearn.decomposition import PCA

st.set_page_config(page_title="Breast Cancer - SVM Classification", layout="wide")
st.title("🔬 Breast Cancer Detection — SVM Classification")
st.markdown("**Dataset:** Breast Cancer Wisconsin | **Target:** Malignant/Benign | **Algorithm:** SVC")
st.divider()

# ── DATA LOADING ───────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    from sklearn.datasets import load_breast_cancer
    bc = load_breast_cancer(as_frame=True)
    df = bc.frame
    return df

df = load_data()

st.subheader("📊 Dataset Overview")
st.dataframe(df.head(), use_container_width=True)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Records", df.shape[0])
c2.metric("Features", df.shape[1] - 1)
c3.metric("Malignant", int((df['target'] == 0).sum()))
c4.metric("Benign", int((df['target'] == 1).sum()))

# ── EDA ────────────────────────────────────────────────────────────────────────
st.subheader("🔍 Exploratory Data Analysis")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# Class distribution pie
df['target'].value_counts().plot(kind='pie', autopct='%1.1f%%', ax=axes[0],
    colors=['#e74c3c', '#2ecc71'], labels=['Malignant', 'Benign'])
axes[0].set_title("Class Distribution")

# Top feature means by class
top_feats = ['mean radius', 'mean texture', 'mean perimeter', 'mean area', 'mean smoothness']
df.groupby('target')[top_feats].mean().T.plot(kind='bar', ax=axes[1],
    color=['#e74c3c', '#2ecc71'])
axes[1].set_title("Mean Feature Values by Class")
axes[1].legend(['Malignant', 'Benign'])
axes[1].tick_params(axis='x', rotation=30)

# Boxplot
sns.boxplot(data=df, x='target', y='mean radius', palette=['#e74c3c', '#2ecc71'], ax=axes[2])
axes[2].set_title("Mean Radius by Class")
axes[2].set_xticklabels(['Malignant', 'Benign'])

plt.tight_layout()
st.pyplot(fig)
plt.close()

# Heatmap on first 10 features
st.subheader("🔥 Correlation Heatmap (Top 10 Features)")
fig2, ax2 = plt.subplots(figsize=(12, 7))
feat_cols = [c for c in df.columns if c != 'target'][:10]
sns.heatmap(df[feat_cols + ['target']].corr(), annot=True, fmt=".2f",
            cmap='coolwarm', ax=ax2, linewidths=0.4)
plt.tight_layout()
st.pyplot(fig2)
plt.close()

# ── DATA CLEANING ──────────────────────────────────────────────────────────────
st.subheader("🧹 Data Cleaning")
df_clean = df.dropna().copy()
st.write(f"Shape after cleaning: {df_clean.shape} | Missing: {df_clean.isnull().sum().sum()}")

X = df_clean.drop('target', axis=1)
y = df_clean['target']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ── SIDEBAR ────────────────────────────────────────────────────────────────────
st.sidebar.header("⚙️ SVM Hyperparameters")
kernel = st.sidebar.selectbox("Kernel", ["rbf", "linear", "poly", "sigmoid"])
C_val = st.sidebar.slider("C (Regularization)", 0.01, 10.0, 1.0, 0.01)
gamma = st.sidebar.selectbox("Gamma", ["scale", "auto"])
test_size = st.sidebar.slider("Test Size", 0.1, 0.4, 0.2, 0.05)

# ── MODEL TRAINING ─────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=test_size, random_state=42, stratify=y)

model = SVC(kernel=kernel, C=C_val, gamma=gamma, probability=True, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# ── RESULTS ────────────────────────────────────────────────────────────────────
st.subheader("📈 Model Performance")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Accuracy", f"{accuracy_score(y_test, y_pred):.4f}")
c2.metric("ROC-AUC", f"{roc_auc_score(y_test, y_prob):.4f}")
c3.metric("Kernel", kernel)
c4.metric("C", C_val)
st.code(classification_report(y_test, y_pred, target_names=['Malignant', 'Benign']))

fig3, axes3 = plt.subplots(1, 3, figsize=(16, 4))

sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues', ax=axes3[0],
    xticklabels=['Malignant', 'Benign'], yticklabels=['Malignant', 'Benign'])
axes3[0].set_title("Confusion Matrix")

fpr, tpr, _ = roc_curve(y_test, y_prob)
axes3[1].plot(fpr, tpr, color='purple', lw=2, label=f'AUC = {roc_auc_score(y_test, y_prob):.3f}')
axes3[1].plot([0, 1], [0, 1], 'k--')
axes3[1].set_title("ROC Curve")
axes3[1].set_xlabel("FPR"); axes3[1].set_ylabel("TPR")
axes3[1].legend()

# PCA 2D visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
colors = {0: '#e74c3c', 1: '#2ecc71'}
for label, name in {0: 'Malignant', 1: 'Benign'}.items():
    mask = y.values == label
    axes3[2].scatter(X_pca[mask, 0], X_pca[mask, 1],
                     c=colors[label], label=name, alpha=0.5, s=20)
axes3[2].set_title("PCA 2D Projection")
axes3[2].legend()

plt.tight_layout()
st.pyplot(fig3)
plt.close()

# ── LIVE PREDICTION ────────────────────────────────────────────────────────────
st.subheader("🎯 Predict for a New Sample")
st.info("Adjust the top 5 most important features below:")
col1, col2, col3 = st.columns(3)
radius = col1.number_input("Mean Radius", 6.0, 30.0, 14.0)
texture = col2.number_input("Mean Texture", 9.0, 40.0, 19.0)
perimeter = col3.number_input("Mean Perimeter", 40.0, 200.0, 92.0)
area = col1.number_input("Mean Area", 140.0, 2600.0, 655.0)
smoothness = col2.number_input("Mean Smoothness", 0.05, 0.17, 0.096)

if st.button("🔮 Predict", use_container_width=True):
    # Build a sample with mean values for all features, override top 5
    sample = X.mean().values.reshape(1, -1).copy()
    feat_names = list(X.columns)
    for feat, val in [('mean radius', radius), ('mean texture', texture),
                      ('mean perimeter', perimeter), ('mean area', area),
                      ('mean smoothness', smoothness)]:
        if feat in feat_names:
            sample[0][feat_names.index(feat)] = val
    sample_scaled = scaler.transform(sample)
    pred = model.predict(sample_scaled)[0]
    prob = model.predict_proba(sample_scaled)[0]
    if pred == 1:
        st.success(f"✅ **Benign** — Confidence: {prob[1]:.2%}")
    else:
        st.error(f"⚠️ **Malignant** — Confidence: {prob[0]:.2%}")