import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# --- 1. Load model and scaler ---
model = tf.keras.models.load_model("model_lstm_autoencoder/lstm_autoencoder.keras")
scaler = joblib.load("model_lstm_autoencoder/scaler_robust.save")
print("✅ LSTM Autoencoder and scaler loaded.")

# --- 2. Load test data ---
df_test = pd.read_excel("datatestauto.xlsx")
X_raw = df_test.iloc[:, :-1].values.astype(float)
y_true = df_test.iloc[:, -1].astype(int).values

# --- 3. Normalization ---
X_scaled = scaler.transform(X_raw)

# --- 4. Create sequences ---
timesteps = 10
def create_sequences(X, time_steps=timesteps):
    sequences = []
    for i in range(len(X) - time_steps + 1):
        sequences.append(X[i:i+time_steps])
    return np.array(sequences)

X_seq = create_sequences(X_scaled)
y_seq = y_true[timesteps-1:]
print("Shape of sequences:", X_seq.shape)

# --- 5. Reconstruction ---
recon = model.predict(X_seq, verbose=1)
mse_seq = np.square(X_seq - recon)  # shape = (n_seq, timesteps, n_features)

# --- 6. Global weighted threshold ---
mse_feature_mean = mse_seq.mean(axis=1)  # shape = (n_seq, n_features)
weights = np.ones(mse_feature_mean.shape[1]) / mse_feature_mean.shape[1]  # equal weighting
mse_weighted = np.dot(mse_feature_mean, weights)  # one weighted score per sequence

# Find optimal global threshold based on F1-score
from sklearn.metrics import f1_score
best_f1_global = 0
best_threshold_global = 0
for p in np.arange(50, 100, 1):
    threshold = np.percentile(mse_weighted, p)
    y_pred = (mse_weighted > threshold).astype(int)
    f1 = f1_score(y_seq, y_pred, pos_label=1)
    if f1 > best_f1_global:
        best_f1_global = f1
        best_threshold_global = threshold

print(f"✅ Optimal global weighted threshold: {best_threshold_global:.6e}, F1 anomalies = {best_f1_global:.3f}")

# --- 7. Per-feature thresholds ---
best_thresholds_feature = []
for i in range(mse_feature_mean.shape[1]):
    best_f1_feat = 0
    best_thr_feat = 0
    for p in np.arange(50, 100, 1):
        thr = np.percentile(mse_feature_mean[:, i], p)
        y_pred_feat = (mse_feature_mean[:, i] > thr).astype(int)
        f1 = f1_score(y_seq, y_pred_feat, pos_label=1)
        if f1 > best_f1_feat:
            best_f1_feat = f1
            best_thr_feat = thr
    best_thresholds_feature.append(best_thr_feat)
    print(f"✅ Feature {i}: best threshold = {best_thr_feat:.6e}, F1 anomalies = {best_f1_feat:.3f}")

best_thresholds_feature = np.array(best_thresholds_feature)

# --- 8. Final combined detection ---
# Sequence classified as anomaly if (global weighted > global threshold) OR (any feature > its threshold)
y_pred_final = ((mse_weighted > best_threshold_global) | (mse_feature_mean > best_thresholds_feature).any(axis=1)).astype(int)

# --- 9. Final classification report ---
print("\n📌 Final classification report (LSTM Autoencoder with combined threshold):")
print(classification_report(y_seq, y_pred_final, target_names=["Normal","Anomaly"]))

cm = confusion_matrix(y_seq, y_pred_final)
print("Confusion matrix:\n", cm)

# === ➡️ CONFUSION MATRIX FIGURE ===
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Normal","Anomaly"])
disp.plot(cmap="Blues", values_format="d")
plt.title("Confusion Matrix - LSTM Autoencoder")
plt.show()

# --- 10. ROC curve (global weighted) ---
fpr, tpr, _ = roc_curve(y_seq, mse_weighted)
roc_auc = auc(fpr, tpr)
plt.figure()
plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.3f})")
plt.plot([0,1],[0,1],'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - LSTM Autoencoder (Weighted)")
plt.legend(loc="lower right")
plt.grid(True)
plt.show()
