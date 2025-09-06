import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import RobustScaler
import matplotlib.pyplot as plt
import joblib
import os

# --- 1. Charger données normales ---
df = pd.read_excel("datatrainauto.xlsx")
data = df.values.astype(float)
print("Shape données :", data.shape)

# --- 2. Normalisation robuste ---
scaler = RobustScaler()
data_scaled = scaler.fit_transform(data)

# --- 3. Deep Autoencoder ---
input_dim = data_scaled.shape[1]

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(input_dim,)),
    tf.keras.layers.Dense(256, activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.2),
    
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.BatchNormalization(),
    
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.BatchNormalization(),
    
    # --- Bottleneck (latent space) ---
    tf.keras.layers.Dense(16, activation='relu', name="latent_space"),
    
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.BatchNormalization(),
    
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.2),
    
    tf.keras.layers.Dense(256, activation='relu'),
    
    tf.keras.layers.Dense(input_dim, activation='linear')
])

model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss='mse')
model.summary()

# --- 4. Callbacks ---
callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
]

# --- 5. Entraînement ---
history = model.fit(
    data_scaled, data_scaled,
    epochs=300,
    batch_size=128,
    validation_split=0.2,
    verbose=1,
    callbacks=callbacks
)

# --- 6. Courbe de perte ---
plt.figure(figsize=(6,4))
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title("Loss Curve - Deep Autoencoder")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.show()

# --- 7. Reconstruction & seuil ---
reconstructions = model.predict(data_scaled)
mse_train = np.mean(np.square(data_scaled - reconstructions), axis=1)
threshold_global = np.percentile(mse_train, 95)  # un peu plus strict
print(f"Seuil global (percentile 95) : {threshold_global:.6f}")

# --- 8. Sauvegarde ---
output_dir = "model_deep_autoencoder"
os.makedirs(output_dir, exist_ok=True)
model.save(f"{output_dir}/deep_autoencoder.keras")
joblib.dump(scaler, f"{output_dir}/scaler_robust.save")
np.save(f"{output_dir}/mse_threshold_global.npy", threshold_global)
print("✅ Deep Autoencoder, scaler et seuil sauvegardés")
