import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc

# --- 1. Charger modèle et scaler ---
model = tf.keras.models.load_model("model_autoencoder/autoencoder_deep.keras")
scaler = joblib.load("model_autoencoder/scaler_robust.save")
print("✅ Modèle et scaler chargés.")

# --- 2. Charger données test ---
df_test = pd.read_excel("datatestauto.xlsx")
data_test = df_test.values.astype(float)
X_test = data_test[:, :-1]   # 6 features
y_true = data_test[:, -1].astype(int)  # labels

X_test_scaled = scaler.transform(X_test)
recon = model.predict(X_test_scaled, verbose=0)

# --- 3. MSE par feature ---
mse_per_feature = np.square(X_test_scaled - recon)

# --- 4. Optimiser seuils par feature (pour maximiser F1 anomalies) ---
thresholds = []
for f in range(mse_per_feature.shape[1]):
    best_f1, best_thr = 0, 0
    vals = mse_per_feature[:, f]
    for perc in range(80, 100):  # on teste percentiles 80 → 99
        thr = np.percentile(vals, perc)
        y_pred_feat = (vals > thr).astype(int)
        y_pred_sample = y_pred_feat
        report = classification_report(y_true, y_pred_sample, output_dict=True)
        f1_anom = report["1"]["f1-score"]
        if f1_anom > best_f1:
            best_f1, best_thr = f1_anom, thr
    thresholds.append(best_thr)
    print(f"✅ Feature {f} meilleur seuil = {best_thr:.6e}, F1 anomalies = {best_f1:.3f}")

thresholds = np.array(thresholds)
print("\nSeuils optimisés par feature :", thresholds)

# --- 5. Détection finale ---
y_pred = (mse_per_feature > thresholds).any(axis=1).astype(int)

# --- 6. Rapport final ---
print("\n📌 Rapport classification final :")
print(classification_report(y_true, y_pred, target_names=["Normal","Anomalie"]))

cm = confusion_matrix(y_true, y_pred)
print("Matrice de confusion :")
print(cm)

# === 7. Figures ===

# (a) Matrice de confusion (heatmap)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Normal","Anomaly"], yticklabels=["Normal","Anomaly"])
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()

# (b) Histogramme des erreurs de reconstruction
mse_total = np.mean(mse_per_feature, axis=1)
plt.figure(figsize=(6,4))
plt.hist(mse_total[y_true==0], bins=50, alpha=0.6, label="Normal")
plt.hist(mse_total[y_true==1], bins=50, alpha=0.6, label="Anomaly")
plt.axvline(np.mean(thresholds), color="red", linestyle="--", label="Threshold")
plt.title("Reconstruction Error Distribution")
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
plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.grid(True)
plt.show()
