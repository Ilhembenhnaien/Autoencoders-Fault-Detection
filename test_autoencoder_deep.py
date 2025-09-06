import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc

# --- 1. Charger modèle et scaler ---
model = tf.keras.models.load_model("model_deep_autoencoder/deep_autoencoder.keras")
scaler = joblib.load("model_deep_autoencoder/scaler_robust.save")
print("✅ Deep Autoencoder et scaler chargés.")

# --- 2. Charger données test ---
df_test = pd.read_excel("datatestauto.xlsx")
data_test = df_test.values.astype(float)
X_test = data_test[:, :-1]   # features
y_true = data_test[:, -1].astype(int)

X_test_scaled = scaler.transform(X_test)
recon = model.predict(X_test_scaled, verbose=0)

# --- 3. Reconstruction error ---
mse_per_feature = np.square(X_test_scaled - recon)
mse_total = np.mean(mse_per_feature, axis=1)

# --- 4. Seuil global ---
threshold_global = np.load("model_deep_autoencoder/mse_threshold_global.npy")
y_pred = (mse_total > threshold_global).astype(int)

# --- 5. Rapport final ---
print("\n📌 Rapport classification final :")
print(classification_report(y_true, y_pred, target_names=["Normal","Anomaly"]))

cm = confusion_matrix(y_true, y_pred)
print("Matrice de confusion :\n", cm)

# === Figures ===

# (a) Matrice de confusion
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Normal","Anomaly"], yticklabels=["Normal","Anomaly"])
plt.title("Confusion Matrix - Deep Autoencoder")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()

# (b) Histogramme des erreurs
plt.figure(figsize=(6,4))
plt.hist(mse_total[y_true==0], bins=50, alpha=0.6, label="Normal")
plt.hist(mse_total[y_true==1], bins=50, alpha=0.6, label="Anomaly")
plt.axvline(threshold_global, color="red", linestyle="--", label="Threshold")
plt.title("Reconstruction Error Distribution - Deep Autoencoder")
plt.xlabel("MSE")
plt.ylabel("Frequency")
plt.legend()
plt.show()

# (c) ROC curve
fpr, tpr, _ = roc_curve(y_true, mse_total)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(6,4))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
plt.plot([0,1], [0,1], "k--")
plt.title("ROC Curve - Deep Autoencoder")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.grid(True)
plt.show()
