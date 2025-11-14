# Import required libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load the California Housing dataset (replacement for Boston dataset)
housing = fetch_california_housing(as_frame=True)
df = housing.frame

# Display first few records
print("California Housing Dataset:")
print(df.head())

# Select one feature (e.g., average number of rooms) and target (house value)
X = df[['AveRooms']]       # Independent variable
y = df['MedHouseVal']      # Dependent variable

# Split the dataset into training and testing data (80% - 20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create and train the Simple Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict on test data
y_pred = model.predict(X_test)

# Print model parameters
print("\nModel Coefficient (Slope):", model.coef_[0])
print("Model Intercept:", model.intercept_)

# Evaluate model performance
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print("\nMean Squared Error:", mse)
print("R² Score:", r2)

# Plot the regression line
plt.scatter(X_test, y_test, color='blue', label="Actual Values")
plt.plot(X_test, y_pred, color='red', linewidth=2, label="Regression Line")
plt.xlabel("Average Number of Rooms (AveRooms)")
plt.ylabel("Median House Value (in $100,000s)")
plt.title("Simple Linear Regression on Housing Dataset")
plt.legend()
plt.show()
