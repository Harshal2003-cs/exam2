# Import required libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt

# Load the dataset
data = pd.read_csv("crash.csv")

# Display first few records
print("Sample Data:\n", data.head())

# Check for null values and remove them if any
print("\nNull values before cleaning:\n", data.isnull().sum())
data = data.dropna()
print("\nNull values after cleaning:\n", data.isnull().sum())

# Select independent and dependent variables
X = data[['age', 'speed']]
y = data['fate']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=10)

# Create and train the model
model = LogisticRegression()
model.fit(X_train, y_train)

# Predict on test data
y_pred = model.predict(X_test)

# Evaluate the model
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Plotting decision boundary (for understanding)
plt.scatter(data['age'], data['speed'], c=data['fate'], cmap='bwr')
plt.xlabel('Age of Passenger')
plt.ylabel('Speed of Vehicle (mph)')
plt.title('Crash Survivability based on Age and Speed')
plt.show()
