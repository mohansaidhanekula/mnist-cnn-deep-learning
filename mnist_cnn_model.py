# MNIST Digit Classification using CNN - Deep Learning
# Author: Mohan Sai Dhanekula
# Framework: TensorFlow/Keras

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt

print("="*70)
print("MNIST DIGIT CLASSIFICATION - DEEP LEARNING CNN PROJECT")
print("="*70)

# Load MNIST dataset
print("\n1. Loading MNIST Dataset...")
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

print(f"   - Training samples: {x_train.shape[0]}")
print(f"   - Test samples: {x_test.shape[0]}")
print(f"   - Image shape: {x_train.shape[1]}x{x_train.shape[2]}")
print(f"   - Number of classes: {len(np.unique(y_train))}")

# Preprocess data
x_train = x_train.reshape(-1, 28, 28, 1).astype('float32') / 255
x_test = x_test.reshape(-1, 28, 28, 1).astype('float32') / 255

print("\n2. Data Preprocessing:")
print(f"   - Normalized pixel values: [0, 1]")
print(f"   - Reshaped for CNN: {x_train.shape}")

# Build CNN model
print("\n3. Building CNN Architecture...")
model = keras.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

print("   CNN Architecture:")
print("   - Conv2D: 32 filters (3x3) + ReLU")
print("   - MaxPooling2D: (2x2)")
print("   - Conv2D: 64 filters (3x3) + ReLU")
print("   - MaxPooling2D: (2x2)")
print("   - Conv2D: 64 filters (3x3) + ReLU")
print("   - Dense: 64 units + ReLU")
print("   - Dropout: 0.5")
print("   - Output: 10 units (softmax)")

total_params = model.count_params()
print(f"\n   Total Parameters: {total_params:,}")

# Train model
print("\n4. Training Model...")
history = model.fit(x_train, y_train, 
                    epochs=5, 
                    batch_size=128,
                    validation_split=0.2,
                    verbose=0)

print("   Training completed!")
print(f"   - Epochs: 5")
print(f"   - Batch size: 128")

# Evaluate model
print("\n5. Model Evaluation:")
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)

print(f"   - Test Accuracy: {test_acc*100:.2f}%")
print(f"   - Test Loss: {test_loss:.4f}")

# Training history
final_train_acc = history.history['accuracy'][-1]
final_val_acc = history.history['val_accuracy'][-1]

print("\n6. Training History (Final Epoch):")
print(f"   - Training Accuracy: {final_train_acc*100:.2f}%")
print(f"   - Validation Accuracy: {final_val_acc*100:.2f}%")

# Make predictions
print("\n7. Sample Predictions:")
predictions = model.predict(x_test[:10], verbose=0)
for i in range(10):
    pred_label = np.argmax(predictions[i])
    true_label = y_test[i]
    confidence = predictions[i][pred_label] * 100
    status = "✓" if pred_label == true_label else "✗"
    print(f"   {status} Sample {i+1}: Predicted={pred_label} (conf: {confidence:.1f}%), Actual={true_label}")

print("\n" + "="*70)
print("OUTPUT SUMMARY:")
print(f"  ✓ Test Accuracy: {test_acc*100:.2f}%")
print(f"  ✓ Total Parameters: {total_params:,}")
print(f"  ✓ Model trained on 60,000 images")
print(f"  ✓ Tested on 10,000 images")
print("="*70)
