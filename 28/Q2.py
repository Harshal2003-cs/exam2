# Import necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")

# Load the Iris dataset
data = pd.read_csv("iris.csv")
print("Sample Data:\n", data.head())

# Separate features and target
X = data.iloc[:, :-1]   # sepal length, sepal width, petal length, petal width
y = data.iloc[:, -1]    # species (already numeric in your CSV)

# Split dataset into training (80%) and testing (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Define SVM kernels
kernels = ['linear', 'poly', 'rbf', 'sigmoid']

print("\n=== Accuracy for Different SVM Kernels ===")
best_kernel = None
best_acc = 0

# Train and test models with different kernels
for kernel in kernels:
    model = SVC(kernel=kernel)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"{kernel.capitalize()} Kernel Accuracy: {acc:.4f}")
    if acc > best_acc:
        best_acc = acc
        best_kernel = kernel

# Train final model using the best kernel
final_model = SVC(kernel=best_kernel)
final_model.fit(X_train, y_train)

# Predict flower type for a given input
sample_input = [[5.1, 3.5, 1.4, 0.2]]
pred_class = final_model.predict(sample_input)[0]

print(f"\nGiven Input: {sample_input}")
print(f"Predicted Flower Type (numeric): {pred_class}")

# Predict on test set again
y_pred_final = final_model.predict(X_test)

# Classification report (handles numeric targets)
print("\nClassification Report:\n",
      classification_report(y_test, y_pred_final, zero_division=0))
