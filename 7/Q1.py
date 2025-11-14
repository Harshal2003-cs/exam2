# Import required libraries
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# Load the dataset
data = pd.read_csv('salary_position.csv')
print("Sample data:\n", data.head())

# Separate features (Level) and target (Salary)
X = data[['Level']]
y = data['Salary']

# Create and train the model
model = LinearRegression()
model.fit(X, y)

# Predict salary for Level 11 and 12
pred_11 = model.predict([[11]])
pred_12 = model.predict([[12]])

print("\nPredicted salary for Level 11:", pred_11[0])
print("Predicted salary for Level 12:", pred_12[0])

# Plot the regression line
plt.scatter(X, y, color='blue', label='Actual Data')
plt.plot(X, model.predict(X), color='red', label='Regression Line')
plt.xlabel('Employee Level')
plt.ylabel('Salary')
plt.title('Salary vs Level (Simple Linear Regression)')
plt.legend()
plt.show()
