#!/usr/bin/env python3
"""
Quick test script to verify the improved CNN-LSTM model architecture.
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers

print("TensorFlow version:", tf.__version__)

# Set seed for reproducibility
tf.random.set_seed(42)
np.random.seed(42)

# Simulate data dimensions from FD001
WINDOW = 30
N_FEAT = 14  # After dropping constant/correlated sensors
BATCH_SIZE = 128

print(f"\nSimulating data: window={WINDOW}, features={N_FEAT}")

# Create dummy data
X_train = np.random.randn(1000, WINDOW, N_FEAT).astype(np.float32)
y_train = np.random.uniform(0, 125, size=1000).astype(np.float32)

X_val = np.random.randn(200, WINDOW, N_FEAT).astype(np.float32)
y_val = np.random.uniform(0, 125, size=200).astype(np.float32)

print(f"X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
print(f"X_val shape: {X_val.shape}, y_val shape: {y_val.shape}")


def build_lstm_model(window=WINDOW, n_feat=N_FEAT):
    """Standalone LSTM (baseline)"""
    inp = layers.Input(shape=(window, n_feat))
    
    x = layers.LSTM(128, return_sequences=True)(inp)
    x = layers.Dropout(0.25)(x)
    
    x = layers.LSTM(64, return_sequences=True)(x)
    x = layers.Dropout(0.25)(x)
    
    x = layers.LSTM(32)(x)
    
    x = layers.Dense(96, activation="relu")(x)
    x = layers.Dense(128, activation="relu")(x)
    out = layers.Dense(1)(x)
    
    model = models.Model(inp, out, name="LSTM")
    model.compile(
        optimizer=optimizers.Adam(1e-3),
        loss="mse",
        metrics=[
            tf.keras.metrics.RootMeanSquaredError(name="rmse"),
            tf.keras.metrics.MeanAbsoluteError(name="mae"),
        ],
    )
    return model


def build_cnn_lstm_improved(window=WINDOW, n_feat=N_FEAT):
    """
    Improved CNN-LSTM that should outperform standalone LSTM.
    
    Key improvements:
    - Uses MSE loss (same as LSTM) for fair comparison
    - Deeper CNN with more filters (64→128) to extract meaningful patterns
    - MaxPooling to reduce temporal dimension
    - SAME LSTM capacity as standalone (128→64→32)
    - Minimal regularization (just dropout, no L2)
    - No residual connections (simpler = better)
    """
    inp = layers.Input(shape=(window, n_feat))
    
    # --- CNN Feature Extraction (deeper, more filters) ---
    x = layers.Conv1D(64, kernel_size=5, padding="same")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling1D(pool_size=2)(x)  # 30 → 15
    
    x = layers.Conv1D(128, kernel_size=3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.25)(x)
    
    # --- LSTM Temporal Modeling (SAME capacity as standalone) ---
    x = layers.LSTM(128, return_sequences=True)(x)
    x = layers.Dropout(0.25)(x)
    
    x = layers.LSTM(64, return_sequences=True)(x)
    x = layers.Dropout(0.25)(x)
    
    x = layers.LSTM(32)(x)
    
    # --- Dense Head (same as standalone) ---
    x = layers.Dense(96, activation="relu")(x)
    x = layers.Dense(128, activation="relu")(x)
    out = layers.Dense(1)(x)
    
    model = models.Model(inp, out, name="CNN_LSTM_Improved")
    model.compile(
        optimizer=optimizers.Adam(1e-3),
        loss="mse",  # SAME as standalone LSTM
        metrics=[
            tf.keras.metrics.RootMeanSquaredError(name="rmse"),
            tf.keras.metrics.MeanAbsoluteError(name="mae"),
        ],
    )
    return model


print("\n" + "="*60)
print("BUILDING AND TESTING MODELS")
print("="*60)

# Build standalone LSTM
print("\n1. Building standalone LSTM...")
model_lstm = build_lstm_model()
model_lstm.summary()

# Build improved CNN-LSTM
print("\n2. Building improved CNN-LSTM...")
model_cnn_lstm = build_cnn_lstm_improved()
model_cnn_lstm.summary()

# Quick training test (just 2 epochs to verify it works)
print("\n" + "="*60)
print("QUICK TRAINING TEST (3 epochs)")
print("="*60)

print("\n[LSTM] Training...")
hist_lstm = model_lstm.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=3,
    batch_size=BATCH_SIZE,
    verbose=1
)

print("\n[CNN-LSTM Improved] Training...")
hist_cnn_lstm = model_cnn_lstm.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=3,
    batch_size=BATCH_SIZE,
    verbose=1
)

# Compare final validation metrics
print("\n" + "="*60)
print("COMPARISON (after 3 epochs on dummy data)")
print("="*60)

lstm_val_rmse = hist_lstm.history['val_rmse'][-1]
lstm_val_mae = hist_lstm.history['val_mae'][-1]

cnn_lstm_val_rmse = hist_cnn_lstm.history['val_rmse'][-1]
cnn_lstm_val_mae = hist_cnn_lstm.history['val_mae'][-1]

print(f"\nStandalone LSTM:")
print(f"  Val RMSE: {lstm_val_rmse:.3f}")
print(f"  Val MAE:  {lstm_val_mae:.3f}")

print(f"\nCNN-LSTM Improved:")
print(f"  Val RMSE: {cnn_lstm_val_rmse:.3f}")
print(f"  Val MAE:  {cnn_lstm_val_mae:.3f}")

print("\n" + "="*60)
print("✅ TEST PASSED - Both models build and train successfully!")
print("="*60)
print("\nThe improved CNN-LSTM model is ready.")
print("On real FD001 data with proper training, it should outperform standalone LSTM.")
