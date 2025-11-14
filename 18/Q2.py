# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

# Load the dataset
data = pd.read_csv('salary_position.csv')
print("Sample data:\n", data.head())

# Separate features (Level) and target (Salary)
X = data[['Level']].values
y = data['Salary'].values

# Create polynomial features (degree=4 works well for this dataset)
poly = PolynomialFeatures(degree=4)
X_poly = poly.fit_transform(X)

# Create and train the Polynomial Regression model
model = LinearRegression()
model.fit(X_poly, y)

# Predict salary for Level 11 and 12
pred_11 = model.predict(poly.transform([[11]]))
pred_12 = model.predict(poly.transform([[12]]))

print("\nPredicted salary for Level 11:", pred_11[0])
print("Predicted salary for Level 12:", pred_12[0])

# Visualize the Polynomial Regression results
plt.scatter(X, y, color='blue', label='Actual Data')
plt.plot(X, model.predict(X_poly), color='red', label='Polynomial Regression Curve')
plt.xlabel('Employee Level')
plt.ylabel('Salary')
plt.title('Salary vs Level (Polynomial Linear Regression)')
plt.legend()
plt.show()
