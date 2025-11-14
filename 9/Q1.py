# Import required libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset
data = pd.read_csv('boston_houses.csv')

# Use only RM and Price columns
data = data[['RM', 'Price']]
data = data.dropna()

# Split into X and y
X = data[['RM']]
y = data['Price']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Ridge Regression
ridge_model = Ridge(alpha=1.0)
ridge_model.fit(X_train, y_train)

# Lasso Regression
lasso_model = Lasso(alpha=0.1)
lasso_model.fit(X_train, y_train)

# Predictions
ridge_pred = ridge_model.predict(X_test)
lasso_pred = lasso_model.predict(X_test)

# Evaluation
print("Ridge Regression Results:")
print("MSE:", mean_squared_error(y_test, ridge_pred))
print("R² Score:", r2_score(y_test, ridge_pred))

print("\nLasso Regression Results:")
print("MSE:", mean_squared_error(y_test, lasso_pred))
print("R² Score:", r2_score(y_test, lasso_pred))

# Predict price for 5 rooms
sample = pd.DataFrame({'RM': [5]})
ridge_price = ridge_model.predict(sample)[0]
lasso_price = lasso_model.predict(sample)[0]

print("\nPredicted price (Ridge) for 5 rooms:", round(ridge_price, 2))
print("Predicted price (Lasso) for 5 rooms:", round(lasso_price, 2))

# Plot results
plt.scatter(X, y, color='gray', label='Actual Data')
plt.plot(X, ridge_model.predict(X), color='blue', label='Ridge Regression Line')
plt.plot(X, lasso_model.predict(X), color='red', linestyle='--', label='Lasso Regression Line')
plt.xlabel('Average Number of Rooms (RM)')
plt.ylabel('House Price')
plt.title('Ridge vs Lasso Regression (Boston Houses)')
plt.legend()
plt.show()
