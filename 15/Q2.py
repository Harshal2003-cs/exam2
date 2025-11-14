# Import required libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# Load the dataset
data = pd.read_csv("house_price_multiple.csv")
print("Initial Dataset:\n", data.head())

# Check for null values
print("\nChecking for null values:\n", data.isnull().sum())

# Remove rows with missing values if any
data = data.dropna()

# Separate input features and target variable
X = data[['area', 'bedrooms', 'age']]   # Independent variables
y = data['price']                       # Dependent variable

# Split the dataset into training (80%) and testing (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create and train the Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict on test data
y_pred = model.predict(X_test)

# Compare actual vs predicted prices
result = pd.DataFrame({'Actual Price': y_test, 'Predicted Price': y_pred})
print("\nActual vs Predicted Prices:\n", result)

# Print model coefficients
print("\nModel Coefficients:", model.coef_)
print("Model Intercept:", model.intercept_)

# Plot actual vs predicted values for visualization
plt.scatter(y_test, y_pred, color='blue')
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted House Prices")
plt.show()
