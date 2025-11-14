# Import necessary libraries
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
import matplotlib.pyplot as plt
import scipy.cluster.hierarchy as sch

# Load the dataset
data = pd.read_csv("Wholesale_customers_data.csv")
print("Initial Dataset:\n", data.head())

# Check for missing values
print("\nChecking for missing values:\n", data.isnull().sum())

# Drop null values if any
data = data.dropna()

# Select features related to annual spending
X = data[['Fresh', 'Milk', 'Grocery', 'Frozen', 'Detergents_Paper', 'Delicatessen']]

# Normalize the data (important for clustering)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Visualize the dendrogram to decide number of clusters
plt.figure(figsize=(8, 6))
plt.title("Dendrogram for Agglomerative Clustering")
dendrogram = sch.dendrogram(sch.linkage(X_scaled, method='ward'))
plt.xlabel("Customers")
plt.ylabel("Euclidean Distance")
plt.show()

# Apply Agglomerative Clustering (you can change n_clusters after checking the dendrogram)
cluster = AgglomerativeClustering(n_clusters=3, metric='euclidean', linkage='ward')
data['Cluster'] = cluster.fit_predict(X_scaled)

# Display cluster results
print("\nClustered Data:\n", data[['Region', 'Fresh', 'Milk', 'Grocery', 'Cluster']].head())

# Plot clusters using two spending features for visualization
plt.figure(figsize=(7, 5))
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=data['Cluster'], cmap='rainbow')
plt.title("Agglomerative Clustering of Wholesale Customers")
plt.xlabel("Fresh (scaled)")
plt.ylabel("Milk (scaled)")
plt.show()
