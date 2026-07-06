import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load datasets
train_data = pd.read_csv("customer_churn_dataset-training-master.csv")
test_data = pd.read_csv("customer_churn_dataset-testing-master.csv")

print("Training Dataset:")
print(train_data.head())

print("\nTesting Dataset:")
print(test_data.head())

# Drop missing values
train_data = train_data.dropna()
test_data = test_data.dropna()

# Separate features and target
X_train = train_data.drop("Churn", axis=1)
y_train = train_data["Churn"]

X_test = test_data.drop("Churn", axis=1)
y_test = test_data["Churn"]

# 🔥 Convert categorical columns to numeric (IMPORTANT FIX)
X_train = pd.get_dummies(X_train, drop_first=True)
X_test = pd.get_dummies(X_test, drop_first=True)

# Make sure both have same columns
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

# Train model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel trained successfully!")
print("Accuracy:", accuracy)
print("Reached training section")