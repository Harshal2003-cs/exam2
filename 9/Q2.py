# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load dataset
data = pd.read_csv('universalbank.csv')

# Drop unnecessary columns if they exist
if 'ID' in data.columns:
    data = data.drop(['ID', 'ZIP Code'], axis=1)

# Convert categorical columns if needed
if 'Education' in data.columns:
    data = pd.get_dummies(data, columns=['Education'], drop_first=True)

# Define features and target variable
X = data.drop('Personal Loan', axis=1)
y = data['Personal Loan']

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Scale the data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Create and train SVM model (Linear Kernel)
svm_model = SVC(kernel='linear', C=1)
svm_model.fit(X_train, y_train)

# Make predictions
y_pred = svm_model.predict(X_test)

# Display results
print("Model Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Visualizing only with 2 features (for example: Income vs Age)
X_vis = data[['Income', 'Age']].values
y_vis = y.values

# Fit new SVM for visualization
svc_vis = SVC(kernel='linear', C=1)
svc_vis.fit(X_vis, y_vis)

# Plot decision boundary
x_min, x_max = X_vis[:, 0].min() - 10, X_vis[:, 0].max() + 10
y_min, y_max = X_vis[:, 1].min() - 5, X_vis[:, 1].max() + 5
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300), np.linspace(y_min, y_max, 300))

Z = svc_vis.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.coolwarm)
plt.scatter(X_vis[:, 0], X_vis[:, 1], c=y_vis, edgecolors='k', cmap=plt.cm.coolwarm)
plt.xlabel('Income')
plt.ylabel('Age')
plt.title('Linear SVM - Universal Bank')
plt.show()
