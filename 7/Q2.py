# Import necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load the dataset
data = pd.read_csv('weather.csv')
print("Sample data:\n", data.head())

# Convert categorical columns into numeric values
data.replace({'Outlook': {'Sunny': 0, 'Overcast': 1, 'Rain': 2},
              'Temperature': {'Hot': 0, 'Mild': 1, 'Cool': 2},
              'Humidity': {'High': 0, 'Normal': 1},
              'Windy': {'FALSE': 0, 'TRUE': 1},
              'Play': {'No': 0, 'Yes': 1}}, inplace=True)

# Split the data into input features (X) and target variable (y)
X = data[['Outlook', 'Temperature', 'Humidity', 'Windy']]
y = data['Play']

# Divide dataset into training and testing parts
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)

# Create and train Naive Bayes model
model = GaussianNB()
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("Accuracy:", accuracy_score(y_test, y_pred))
