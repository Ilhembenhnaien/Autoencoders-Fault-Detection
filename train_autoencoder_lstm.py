import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import RobustScaler
import matplotlib.pyplot as plt
import joblib
import os

# --- 1. Charger données normales ---
df = pd.read_excel("datatrainauto.xlsx")  # inclure uniquement les lignes normales
data = df.values.astype(float)

print("Shape données :", data.shape)

# --- 2. Normalisation robuste ---
scaler = RobustScaler()
data_scaled = scaler.fit_transform(data)

# --- 3. Créer des séquences pour LSTM ---
timesteps = 10

def create_sequences(X, time_steps=timesteps):
    sequences = []
    for i in range(len(X) - time_steps + 1):
        seq = X[i:i+time_steps]
        sequences.append(seq)
    return np.array(sequences)

X_seq = create_sequences(data_scaled)
print("Shape séquences :", X_seq.shape)

# --- 4. Définir LSTM Autoencoder ---
input_dim = X_seq.shape[2]

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(timesteps, input_dim)),
    tf.keras.layers.LSTM(64, activation='relu', return_sequences=True),
    tf.keras.layers.LSTM(32, activation='relu', return_sequences=False),
    tf.keras.layers.RepeatVector(timesteps),
    tf.keras.layers.LSTM(32, activation='relu', return_sequences=True),
    tf.keras.layers.LSTM(64, activation='relu', return_sequences=True),
    tf.keras.layers.TimeDistributed(tf.keras.layers.Dense(input_dim))
])

model.compile(optimizer='adam', loss='mse')
model.summary()

# --- 5. Callbacks ---
callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
]

# --- 6. Entraînement ---
history = model.fit(
    X_seq, X_seq,
    epochs=200,
    batch_size=64,
    validation_split=0.2,
    verbose=1,
    callbacks=callbacks
)

# --- 7. Courbe de perte ---
plt.figure(figsize=(6,4))
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title("Loss Curve LSTM Autoencoder")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.show()

# --- 8. Calcul du MSE par séquence et seuil ---
recon = model.predict(X_seq)
mse_seq = np.mean(np.square(X_seq - recon), axis=(1,2))
threshold_global = np.percentile(mse_seq, 80)
print(f"Seuil global (percentile 80) : {threshold_global:.6f}")

# --- 9. Sauvegarde ---
output_dir = "model_lstm_autoencoder"
os.makedirs(output_dir, exist_ok=True)
model.save(f"{output_dir}/lstm_autoencoder.keras")
joblib.dump(scaler, f"{output_dir}/scaler_robust.save")
np.save(f"{output_dir}/mse_threshold_global.npy", threshold_global)
print("✅ LSTM Autoencoder, scaler et seuil sauvegardés")
