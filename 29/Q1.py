# Import necessary libraries
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
import warnings

# Ignore unnecessary warnings
warnings.filterwarnings("ignore")

# Load Iris dataset
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = pd.Series(iris.target)

print("Sample Data:")
print(X.head())

# Step 1: Reduce dimensions from 4D → 2D using PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

print("\nExplained Variance Ratio by 2 Components:", pca.explained_variance_ratio_)

# Step 2: Split data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X_pca, y, test_size=0.2, random_state=42, stratify=y
)

# Step 3: Train a classifier (SVM)
model = SVC(kernel='rbf', C=1.0, gamma='auto')
model.fit(X_train, y_train)

# Step 4: Evaluate accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# Step 5: Predict new flower type
sample_input = [[5.1, 3.5, 1.4, 0.2]]  # Example measurements

# Reduce new data to 2D using same PCA transformation
sample_pca = pca.transform(sample_input)

# Predict
pred = model.predict(sample_pca)
print("\nGiven Input:", sample_input)
print("Predicted Flower Type:", iris.target_names[pred[0]])
