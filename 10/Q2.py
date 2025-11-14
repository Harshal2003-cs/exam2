# Import required libraries
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.datasets import load_iris

# Load Iris dataset
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = iris.target_names[iris.target]

# Display first few rows
print("Original Iris Dataset:")
print(df.head())

# Convert categorical values (species) into numeric using LabelEncoder
le = LabelEncoder()
df['species_num'] = le.fit_transform(df['species'])

print("\nAfter converting categorical values to numeric:")
print(df[['species', 'species_num']].head())

# Prepare scatter plot
plt.figure(figsize=(8, 6))
sns.scatterplot(
    x='sepal length (cm)',
    y='petal length (cm)',
    hue='species',
    data=df,
    palette='Set2',
    s=80
)

# Add title and labels
plt.title("Scatter Plot for Iris Dataset")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title='Species')
plt.show()
