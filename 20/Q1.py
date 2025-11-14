# Import required libraries
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge, Lasso
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
from math import sqrt

# Load dataset
data = pd.read_csv('boston_houses.csv')
print("Sample data:\n", data.head())

# Define features and target
X = data[['RM']]
y = data['Price']

# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Ridge Regression model
ridge_model = Ridge(alpha=1.0)
ridge_model.fit(X_train, y_train)

# Lasso Regression model
lasso_model = Lasso(alpha=0.1)
lasso_model.fit(X_train, y_train)

# Predict house price for 5 rooms (as DataFrame to avoid warnings)
ridge_pred_5 = ridge_model.predict(pd.DataFrame([[5]], columns=['RM']))
lasso_pred_5 = lasso_model.predict(pd.DataFrame([[5]], columns=['RM']))

print(f"\nPredicted price for 5-room house (Ridge): {ridge_pred_5[0]:.2f}")
print(f"Predicted price for 5-room house (Lasso): {lasso_pred_5[0]:.2f}")

# Predict on test data
ridge_pred = ridge_model.predict(X_test)
lasso_pred = lasso_model.predict(X_test)

# Calculate RMSE manually (to avoid version issues)
ridge_rmse = sqrt(mean_squared_error(y_test, ridge_pred))
lasso_rmse = sqrt(mean_squared_error(y_test, lasso_pred))

print(f"\nRidge Regression RMSE: {ridge_rmse:.2f}")
print(f"Lasso Regression RMSE: {lasso_rmse:.2f}")

# Plot comparison
plt.scatter(X, y, color='blue', label='Actual Data')
plt.plot(X, ridge_model.predict(X), color='red', label='Ridge Regression')
plt.plot(X, lasso_model.predict(X), color='green', label='Lasso Regression')
plt.xlabel('Number of Rooms (RM)')
plt.ylabel('Price')
plt.title('Ridge vs Lasso Regression (Boston Houses)')
plt.legend()
plt.show()
