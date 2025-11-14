# Import required libraries
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt

# Create dataset
data = pd.DataFrame({
    'Outlook': ['Sunny', 'Sunny', 'Overcast', 'Rain', 'Rain', 'Rain', 'Overcast',
                'Sunny', 'Sunny', 'Rain', 'Sunny', 'Overcast', 'Overcast', 'Rain'],
    'Temperature': ['Hot', 'Hot', 'Hot', 'Mild', 'Cool', 'Cool', 'Cool',
                    'Mild', 'Cool', 'Mild', 'Mild', 'Mild', 'Hot', 'Mild'],
    'Humidity': ['High', 'High', 'High', 'High', 'Normal', 'Normal', 'Normal',
                 'High', 'Normal', 'Normal', 'High', 'High', 'Normal', 'High'],
    'Wind': ['Weak', 'Strong', 'Weak', 'Weak', 'Weak', 'Strong', 'Strong',
             'Weak', 'Weak', 'Weak', 'Strong', 'Strong', 'Weak', 'Strong'],
    'PlayTennis': ['No', 'No', 'Yes', 'Yes', 'Yes', 'No', 'Yes',
                   'No', 'Yes', 'Yes', 'Yes', 'Yes', 'Yes', 'No']
})

print("Sample Dataset:\n", data.head())

# Encode categorical columns
encoders = {}
for col in data.columns:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    encoders[col] = le

# Features and target
X = data[['Outlook', 'Temperature', 'Humidity', 'Wind']]
y = data['PlayTennis']

# Train Decision Tree
model = DecisionTreeClassifier(criterion='entropy', random_state=0)
model.fit(X, y)

# Test sample
sample = pd.DataFrame([{
    'Outlook': encoders['Outlook'].transform(['Sunny'])[0],
    'Temperature': encoders['Temperature'].transform(['Cool'])[0],
    'Humidity': encoders['Humidity'].transform(['High'])[0],
    'Wind': encoders['Wind'].transform(['Strong'])[0]
}])

# Prediction
prediction = model.predict(sample)
predicted_label = encoders['PlayTennis'].inverse_transform(prediction)[0]
print("\nPrediction for given weather condition:", predicted_label)

# ---- Display Decision Tree ----
plt.figure(figsize=(12, 8))
plot_tree(
    model,
    feature_names=['Outlook', 'Temperature', 'Humidity', 'Wind'],
    class_names=encoders['PlayTennis'].classes_,
    filled=True,
    rounded=True,
    fontsize=10
)
plt.title("Decision Tree for Play Tennis")
plt.show()
