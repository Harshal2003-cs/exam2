# Import necessary libraries
import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv('employees.csv')   # make sure your dataset is in same folder
print("First 5 rows of dataset:")
print(data.head())

# Check and remove null values
print("\nChecking for missing values:")
print(data.isnull().sum())

data = data.dropna()
print("\nAfter removing missing values:")
print(data.isnull().sum())

# Select the columns for clustering (example: Age and Income)
X = data[['Age', 'Income']]

# Apply K-Means Clustering
kmeans = KMeans(n_clusters=3, random_state=0)
data['Cluster'] = kmeans.fit_predict(X)

# Print cluster centers
print("\nCluster Centers:")
print(kmeans.cluster_centers_)

# Print few classified records
print("\nSample Classified Data:")
print(data.head())

# Visualize the clusters
plt.scatter(X['Age'], X['Income'], c=data['Cluster'], cmap='rainbow')
plt.xlabel('Age')
plt.ylabel('Income')
plt.title('Employee Income Group Clustering')
plt.show()
