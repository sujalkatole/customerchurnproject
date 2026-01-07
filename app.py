import streamlit as st
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression

# --------------------------------
# Page config
# --------------------------------
st.set_page_config(page_title="Customer Churn Dashboard", layout="wide")
st.title("📊 Customer Churn Prediction System")

# --------------------------------
# CSV UPLOADER
# --------------------------------
uploaded_file = st.file_uploader(
    "📁 Upload Customer Churn CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    # --------------------------------
    # Load dataset
    # --------------------------------
    df = pd.read_csv(uploaded_file)

    # --------------------------------
    # Show dataset
    # --------------------------------
    st.subheader("📄 Uploaded Dataset")
    st.dataframe(df, use_container_width=True)

    st.divider()

    # --------------------------------
    # Encode categorical columns
    # --------------------------------
    le = LabelEncoder()
    df['gender'] = le.fit_transform(df['gender'])
    df['contract_type'] = le.fit_transform(df['contract_type'])
    df['payment_method'] = le.fit_transform(df['payment_method'])
    df['churn'] = le.fit_transform(df['churn'])

    # --------------------------------
    # Feature selection
    # --------------------------------
    X = df[['age', 'tenure', 'monthly_charges', 'contract_type', 'payment_method']]
    y = df['churn']

    # --------------------------------
    # Scale features
    # --------------------------------
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # --------------------------------
    # Train model
    # --------------------------------
    model = LogisticRegression(C=0.5)
    model.fit(X_scaled, y)

    # --------------------------------
    # Predictions
    # --------------------------------
    df['churn_probability'] = model.predict_proba(X_scaled)[:, 1] * 100
    df['churn_prediction'] = model.predict(X_scaled)
    df['churn_prediction'] = df['churn_prediction'].map({1: 'Yes', 0: 'No'})

    # --------------------------------
    # Sidebar filter
    # --------------------------------
    st.sidebar.header("⚙️ Filter")
    threshold = st.sidebar.slider(
        "Churn Probability Threshold (%)",
        0, 100, 60
    )

    # --------------------------------
    # Dashboard
    # --------------------------------
    st.subheader("📉 Churn Dashboard")

    high_risk = df[df['churn_probability'] >= threshold]

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Customers", len(df))
    col2.metric("High Risk Customers", len(high_risk))
    col3.metric("Churn Rate (%)", round((len(high_risk) / len(df)) * 100, 2))

    # --------------------------------
    # High-risk table
    # --------------------------------
    st.subheader("🚨 Customers Likely to Leave")

    st.dataframe(
        high_risk[
            ['customer_name', 'age', 'tenure',
             'monthly_charges', 'contract_type',
             'payment_method', 'churn_probability']
        ].sort_values(by='churn_probability', ascending=False),
        use_container_width=True
    )

else:
    st.info("👆 Please upload a CSV file to start churn prediction.")
