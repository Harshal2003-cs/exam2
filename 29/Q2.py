# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")

# =========================
# Step 1: Load the dataset
# =========================
# Sample employee data (you can replace with 'employee.csv' if you have a file)
data = {
    'EmployeeID': [101, 102, 103, 104, 105, 106, 107, 108, 109, 110],
    'Age': [25, 27, 29, 32, 35, 40, 45, 48, 50, 55],
    'Salary': [25000, 28000, 30000, 40000, 45000, 60000, 80000, 85000, 90000, 100000]
}

df = pd.DataFrame(data)
print("Sample Data:\n", df.head())

# =========================
# Step 2: Data Preprocessing
# =========================
# Drop missing/null values (if any)
df.dropna(inplace=True)

# Select features for clustering (e.g., Age and Salary)
X = df[['Age', 'Salary']]

# =========================
# Step 3: Find optimal K using Elbow Method
# =========================
inertia = []
K = range(1, 10)

for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X)
    inertia.append(kmeans.inertia_)

# Plot Elbow graph
plt.plot(K, inertia, 'bo-')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.title('Elbow Method to Find Optimal k')
plt.show()

# =========================
# Step 4: Find optimal K using Silhouette Score
# =========================
silhouette_scores = []
for k in range(2, 10):
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(X)
    score = silhouette_score(X, labels)
    silhouette_scores.append(score)

best_k = np.argmax(silhouette_scores) + 2  # +2 because range starts from 2
print(f"\nBest k based on Silhouette Score: {best_k}")
print("Silhouette Scores for k=2 to 9:", silhouette_scores)

# =========================
# Step 5: Train Final Model
# =========================
final_model = KMeans(n_clusters=best_k, random_state=42)
df['Cluster'] = final_model.fit_predict(X)

# =========================
# Step 6: Display results
# =========================
print("\nClustered Data:\n", df)

# =========================
# Step 7: Visualize the clusters
# =========================
plt.figure(figsize=(7, 5))
plt.scatter(df['Age'], df['Salary'], c=df['Cluster'], cmap='rainbow', s=100)
plt.xlabel('Age')
plt.ylabel('Salary')
plt.title('Employee Income Clusters')
plt.show()
