# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load dataset
data = pd.read_csv("house_price.csv")
print("Sample Data:\n", data.head())

# Separate features and target
X = data[['area']].values   # Independent variable
y = data['price'].values    # Dependent variable

# Create polynomial features (degree 2)
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)

# Fit polynomial regression model
model = LinearRegression()
model.fit(X_poly, y)

# Predict values
y_pred = model.predict(X_poly)

# Evaluate model
r2 = r2_score(y, y_pred)
print("\nModel R² Score:", r2)

# Predict price for a new area (e.g., 3000 sq.ft)
new_area = np.array([[3000]])
new_area_poly = poly.transform(new_area)
pred_price = model.predict(new_area_poly)
print("Predicted price for area 3000 sq.ft:", round(pred_price[0], 2))

# Plot results
plt.scatter(X, y, color='blue', label='Actual Data')
plt.plot(X, y_pred, color='red', label='Polynomial Regression Line')
plt.xlabel("Area (sq.ft)")
plt.ylabel("Price")
plt.title("Polynomial Regression on House Price Dataset")
plt.legend()
plt.show()
