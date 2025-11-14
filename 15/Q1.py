# Import required libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Load the dataset
data = pd.read_csv("house_price_multiple.csv")
print("Initial Dataset:\n", data.head())

# Drop missing values if any
data = data.dropna()

# Create a new column: 1 if price > average price, else 0
avg_price = data['price'].mean()
data['price_category'] = np.where(data['price'] > avg_price, 1, 0)

print("\nAverage House Price:", avg_price)
print("\nUpdated Dataset with Category:\n", data.head())

# Split dataset into features (X) and target (y)
X = data[['area', 'bedrooms', 'age']]
y = data['price_category']

# Normalize feature values for better ANN performance
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split into training and test sets (80-20)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Create an Artificial Neural Network model
model = Sequential()
model.add(Dense(8, input_dim=3, activation='relu'))   # Input layer + first hidden layer
model.add(Dense(4, activation='relu'))                # Second hidden layer
model.add(Dense(1, activation='sigmoid'))             # Output layer (binary classification)

# Compile the ANN
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Train the model
print("\nTraining the ANN model...\n")
history = model.fit(X_train, y_train, epochs=50, batch_size=4, verbose=1)

# Evaluate the model
loss, accuracy = model.evaluate(X_test, y_test)
print("\nModel Evaluation:")
print("Test Loss:", loss)
print("Test Accuracy:", accuracy)

# Predict the category for test data
y_pred = (model.predict(X_test) > 0.5).astype(int)

# Combine actual vs predicted
result = pd.DataFrame({'Actual': y_test.values, 'Predicted': y_pred.flatten()})
print("\nActual vs Predicted House Price Category:")
print(result)
