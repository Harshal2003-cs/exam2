# Import necessary libraries
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler

# Generate a simple 2D dataset for binary classification
X, y = make_moons(n_samples=500, noise=0.2, random_state=42)

# Normalize input data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Build the two-layered neural network
model = Sequential()
model.add(Dense(8, input_dim=2, activation='relu'))   # First hidden layer with ReLU
model.add(Dense(1, activation='sigmoid'))             # Output layer with Sigmoid

# Compile the model
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Train the model
print("Training the Neural Network...\n")
history = model.fit(X_train, y_train, epochs=50, batch_size=8, verbose=1)

# Evaluate the model
loss, accuracy = model.evaluate(X_test, y_test)
print("\nModel Evaluation:")
print("Test Loss:", loss)
print("Test Accuracy:", accuracy)

# Predict the test results
y_pred = (model.predict(X_test) > 0.5).astype(int)

# Display some predictions
print("\nActual vs Predicted:")
for i in range(10):
    print(f"Actual: {y_test[i]}, Predicted: {y_pred[i][0]}")
