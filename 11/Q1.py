import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

# Load California Housing dataset
housing = fetch_california_housing()
dataset = pd.DataFrame(housing.data, columns=housing.feature_names)
dataset['MedHouseVal'] = housing.target

print(dataset.head(5))

# Take one feature for simplicity (for example 'AveRooms')
x = dataset[['AveRooms']].values
y = dataset['MedHouseVal'].values

# Apply Polynomial Regression
p_r = PolynomialFeatures(degree=4)
x_poly = p_r.fit_transform(x)
lin_reg = LinearRegression()
lin_reg.fit(x_poly, y)

# Predict the values
y_pred = lin_reg.predict(x_poly)

# Compare actual and predicted
df = pd.DataFrame({'Real Values': y, 'Predicted Values': y_pred})
print(df.head(10))

# Visualization
x_grid = np.arange(min(x), max(x), 0.1)
x_grid = x_grid.reshape((len(x_grid), 1))

plt.scatter(x, y, color='yellow')
plt.scatter(x, y_pred, color='red')
plt.plot(x_grid, lin_reg.predict(p_r.fit_transform(x_grid)), color='black')
plt.title('Polynomial Regression - California Housing Dataset')
plt.xlabel('Average Number of Rooms (AveRooms)')
plt.ylabel('Median House Value (MedHouseVal)')
plt.show()
