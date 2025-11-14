# Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Load the dataset
data = pd.read_csv("mall_customers.csv")

# Display first few rows
print("Sample Data:\n", data.head())

# Check and remove null values
print("\nMissing values before cleaning:\n", data.isnull().sum())
data = data.dropna()
print("\nMissing values after cleaning:\n", data.isnull().sum())

# Select useful features (Annual Income and Spending Score)
X = data[['Annual Income (k$)', 'Spending Score (1-100)']]

# Apply K-Means algorithm
kmeans = KMeans(n_clusters=5, random_state=0)
data['Cluster'] = kmeans.fit_predict(X)

# Display cluster centers
print("\nCluster Centers:\n", kmeans.cluster_centers_)

# Plot clusters
plt.figure(figsize=(8,6))
plt.scatter(X.iloc[:, 0], X.iloc[:, 1], c=data['Cluster'], cmap='rainbow', s=50)
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1],
            color='black', marker='x', s=100, label='Centroids')
plt.title('K-Means Clustering of Mall Customers')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.legend()
plt.show()
