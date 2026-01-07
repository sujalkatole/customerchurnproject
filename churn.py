import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression

# -----------------------------
# 1. Load data
# -----------------------------
df = pd.read_csv("customer_churn.csv")

# -----------------------------
# 2. Encode categorical columns
# -----------------------------
le = LabelEncoder()

df['gender'] = le.fit_transform(df['gender'])
df['contract_type'] = le.fit_transform(df['contract_type'])
df['payment_method'] = le.fit_transform(df['payment_method'])
df['churn'] = le.fit_transform(df['churn'])

# -----------------------------
# 3. Feature selection
# -----------------------------
X = df[['age', 'tenure', 'monthly_charges', 'contract_type', 'payment_method']]
y = df['churn']

# -----------------------------
# 4. Feature scaling (VERY IMPORTANT)
# -----------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -----------------------------
# 5. Train Logistic Regression
# -----------------------------
model = LogisticRegression(C=0.5)
model.fit(X_scaled, y)

# -----------------------------
# 6. Predictions
# -----------------------------
df['churn_probability'] = model.predict_proba(X_scaled)[:, 1] * 100
df['churn_prediction'] = model.predict(X_scaled)

df['churn_prediction'] = df['churn_prediction'].map({1: 'Yes', 0: 'No'})

# -----------------------------
# 7. Show customers likely to leave
# -----------------------------
high_risk_customers = df[df['churn_prediction'] == 'Yes']

print("\nCustomers Likely to Leave:\n")
print(
    high_risk_customers[
        ['customer_name', 'age', 'tenure', 'monthly_charges',
         'contract_type', 'payment_method', 'churn_probability']
    ]
)
