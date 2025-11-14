# Step 1: Import required libraries
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

# Step 2: Sample groceries dataset
# Each list represents a single customer's basket
transactions = [
    ['milk', 'bread', 'eggs'],
    ['bread', 'butter'],
    ['milk', 'bread', 'butter', 'eggs'],
    ['bread', 'eggs'],
    ['milk', 'bread', 'butter'],
    ['milk', 'eggs'],
    ['bread', 'butter', 'eggs'],
    ['milk', 'bread', 'butter', 'eggs']
]

# Step 3: Convert dataset into one-hot encoded DataFrame
te = TransactionEncoder()
te_ary = te.fit(transactions).transform(transactions)
df = pd.DataFrame(te_ary, columns=te.columns_)

print("Transaction DataFrame:\n")
print(df)

# Step 4: Apply Apriori algorithm with min support = 0.25
frequent_itemsets = apriori(df, min_support=0.25, use_colnames=True)
print("\nFrequent Itemsets with support >= 0.25:\n")
print(frequent_itemsets)

# Step 5: Generate association rules (optional)
rules = association_rules(frequent_itemsets, metric="support", min_threshold=0.25)
print("\nAssociation Rules:\n")
print(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']])
