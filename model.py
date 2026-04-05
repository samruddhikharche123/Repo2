import pandas as pd
from sklearn.tree import DecisionTreeClassifier
import pickle

# Load dataset
df = pd.read_csv("customer_data (1).csv")

# Features and Target
X = df[["Age", "Salary", "Gender", "Previous_Purchases"]]
y = df["Purchased"]

# Model
model = DecisionTreeClassifier()
model.fit(X, y)


pre_array = model.predict([[22,20000,0,1]])
print(pre_array)

# Save model
with open("trained_model.pkl", "wb") as fh:
    pickle.dump(model, fh)

