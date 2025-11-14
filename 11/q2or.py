# Import necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

# Load dataset (make sure 'banknote_authentication.csv' is in the same folder)
data = pd.read_csv("banknote_authentication.csv")

# Show first few rows
print("First five rows of dataset:\n", data.head())

# Split into features (X) and target (y)
X = data.drop('class', axis=1)
y = data['class']

# Split data into training and testing parts
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Create and train Decision Tree model
model = DecisionTreeClassifier(criterion='entropy', random_state=42)
model.fit(X_train, y_train)

# Predict on test data
y_pred = model.predict(X_test)

# Evaluate the model
print("\nAccuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# --------------------------
# 🎯 Visualize the Decision Tree
# --------------------------
plt.figure(figsize=(15,10))
plot_tree(model, 
          feature_names=X.columns, 
          class_names=['Forged', 'Genuine'],
          filled=True, 
          rounded=True, 
          fontsize=10)
plt.title("Decision Tree - Banknote Authentication")
plt.show()
