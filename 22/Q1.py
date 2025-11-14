# Import required libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load the dataset
data = pd.read_csv("house_prices.csv")
print("Initial Dataset:\n", data.head())

# Check for null values
print("\nChecking for null values:")
print(data.isnull().sum())

# Remove null values if present
data = data.dropna()
print("\nAfter removing null values:\n", data.head())

# Select independent and dependent variables
X = data[['area']]   # Feature (square feet)
y = data['price']    # Target (price)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create and train the Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict prices for test data
y_pred = model.predict(X_test)

# Compare actual vs predicted values
result = pd.DataFrame({'Actual Price': y_test, 'Predicted Price': y_pred})
print("\nComparison of Actual and Predicted Prices:\n", result)

# Plot the regression line
plt.scatter(X, y, color='blue', label='Actual Data')
plt.plot(X_test, y_pred, color='red', linewidth=2, label='Regression Line')
plt.xlabel("Area (in sq. ft.)")
plt.ylabel("Price")
plt.title("House Price Prediction using Linear Regression")
plt.legend()
plt.show()
