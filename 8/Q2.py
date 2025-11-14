# Import required libraries
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt

# Sample dataset
data = {
    'Outlook': ['Sunny', 'Sunny', 'Overcast', 'Rain', 'Rain', 'Rain', 'Overcast',
                'Sunny', 'Sunny', 'Rain', 'Sunny', 'Overcast', 'Overcast', 'Rain'],
    'Temperature': ['Hot', 'Hot', 'Hot', 'Mild', 'Cool', 'Cool', 'Cool',
                    'Mild', 'Cool', 'Mild', 'Mild', 'Mild', 'Hot', 'Mild'],
    'Humidity': ['High', 'High', 'High', 'High', 'Normal', 'Normal', 'Normal',
                 'High', 'Normal', 'Normal', 'Normal', 'High', 'Normal', 'High'],
    'Wind': ['Weak', 'Strong', 'Weak', 'Weak', 'Weak', 'Strong', 'Strong',
             'Weak', 'Weak', 'Weak', 'Strong', 'Strong', 'Weak', 'Strong'],
    'PlayTennis': ['No', 'No', 'Yes', 'Yes', 'Yes', 'No', 'Yes',
                   'No', 'Yes', 'Yes', 'Yes', 'Yes', 'Yes', 'No']
}

# Create a DataFrame
df = pd.DataFrame(data)

# Convert categorical values into numbers
df_encoded = pd.get_dummies(df.drop('PlayTennis', axis=1))
y = df['PlayTennis']

# Train Decision Tree
model = DecisionTreeClassifier(criterion='entropy', random_state=0)
model.fit(df_encoded, y)

# Visualize the tree
plt.figure(figsize=(12,6))
plot_tree(model, feature_names=df_encoded.columns, class_names=['No', 'Yes'], filled=True)
plt.title("Decision Tree - Play Tennis")
plt.show()

# Test the model with a sample
sample = pd.DataFrame({
    'Outlook': ['Sunny'],
    'Temperature': ['Cool'],
    'Humidity': ['High'],
    'Wind': ['Strong']
})

sample_encoded = pd.get_dummies(sample)
sample_encoded = sample_encoded.reindex(columns=df_encoded.columns, fill_value=0)

prediction = model.predict(sample_encoded)
print("Predicted Decision:", prediction[0])
