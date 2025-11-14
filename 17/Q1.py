# Import required libraries
import pandas as pd
import warnings
warnings.filterwarnings('ignore')   # 👈 Suppress warnings for cleaner output

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

# Load the dataset
data = pd.read_csv("pima_indians_diabetes.csv")
print("First five rows of the dataset:\n", data.head(), "\n")

# Split data into input (X) and output (y)
X = data.drop("Outcome", axis=1)
y = data["Outcome"]

# Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Bagging (Random Forest) ---
rf = RandomForestClassifier(random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
print("Random Forest (Bagging) Accuracy:", accuracy_score(y_test, rf_pred))
print(classification_report(y_test, rf_pred))

# --- Boosting (AdaBoost) ---
ab = AdaBoostClassifier(random_state=42)
ab.fit(X_train, y_train)
ab_pred = ab.predict(X_test)
print("\nAdaBoost (Boosting) Accuracy:", accuracy_score(y_test, ab_pred))
print(classification_report(y_test, ab_pred))

# --- Gradient Boosting ---
gb = GradientBoostingClassifier(random_state=42)
gb.fit(X_train, y_train)
gb_pred = gb.predict(X_test)
print("\nGradient Boosting Accuracy:", accuracy_score(y_test, gb_pred))
print(classification_report(y_test, gb_pred))

# --- Voting Classifier ---
voting = VotingClassifier(estimators=[('rf', rf), ('ab', ab), ('gb', gb)], voting='hard')
voting.fit(X_train, y_train)
v_pred = voting.predict(X_test)
print("\nVoting Classifier Accuracy:", accuracy_score(y_test, v_pred))
print(classification_report(y_test, v_pred))

# --- Stacking Classifier ---
stack = StackingClassifier(estimators=[('rf', rf), ('ab', ab), ('gb', gb)],
                           final_estimator=LogisticRegression(), passthrough=True)
stack.fit(X_train, y_train)
s_pred = stack.predict(X_test)
print("\nStacking Classifier Accuracy:", accuracy_score(y_test, s_pred))
print(classification_report(y_test, s_pred))

# --- Compare models ---
comparison = pd.DataFrame({
    "Model": [
        "Random Forest (Bagging)",
        "AdaBoost (Boosting)",
        "Gradient Boosting",
        "Voting Classifier",
        "Stacking Classifier"
    ],
    "Accuracy": [
        accuracy_score(y_test, rf_pred),
        accuracy_score(y_test, ab_pred),
        accuracy_score(y_test, gb_pred),
        accuracy_score(y_test, v_pred),
        accuracy_score(y_test, s_pred)
    ]
})

print("\n=== Model Comparison ===")
print(comparison)
