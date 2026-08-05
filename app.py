import streamlit as st
import joblib
import pandas as pd

# ==========================
# Page Configuration
# ==========================

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# ==========================
# Sidebar
# ==========================

st.sidebar.title("💳 Project Information")

st.sidebar.write("""
### Credit Card Fraud Detection

**Algorithm:** Random Forest

**Language:** Python

**Framework:** Streamlit

**Dataset:** Credit Card Fraud Dataset

**Goal:** Detect Fraudulent Transactions
""")

# ==========================
# Load Model
# ==========================

@st.cache_resource
def load_model():
    return joblib.load("random_forest_model.pkl")

model = load_model()

# ==========================
# Title
# ==========================

st.title("💳 Credit Card Fraud Detection System")

st.write("""
This application uses a Machine Learning model to identify
fraudulent credit card transactions.
""")

st.success("✅ Random Forest Model Loaded Successfully")

# ==========================
# Upload Dataset
# ==========================

st.header("📂 Upload Transaction Dataset")

uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.success("✅ Dataset Uploaded Successfully")

    # ==========================
    # Dataset Preview
    # ==========================

    st.subheader("📊 Dataset Preview")

    st.dataframe(
        df.head(),
        use_container_width=True
    )

    # ==========================
    # Dataset Information
    # ==========================

    st.subheader("📈 Dataset Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Total Rows",
            df.shape[0]
        )

    with col2:
        st.metric(
            "Total Columns",
            df.shape[1]
        )

    with col3:
        st.metric(
            "Missing Values",
            df.isnull().sum().sum()
        )

    # ==========================
    # Prediction
    # ==========================

    st.subheader("🤖 Fraud Prediction")

    if st.button("Start Prediction"):

        try:

            input_df = df.copy()

            remove_columns = [
                "Class",
                "Unnamed: 0"
            ]

            for col in remove_columns:
                if col in input_df.columns:
                    input_df.drop(
                        col,
                        axis=1,
                        inplace=True
                    )

            expected_features = model.n_features_in_

            if input_df.shape[1] != expected_features:

                st.error(
                    f"""
Model expects {expected_features} features,
but uploaded dataset contains {input_df.shape[1]} features.
"""
                )

            else:

                prediction = model.predict(input_df)

                df["Prediction"] = prediction

                df["Prediction Label"] = df["Prediction"].map(
                    {
                        0: "Normal Transaction",
                        1: "Fraud Transaction"
                    }
                )

                st.success("✅ Prediction Completed Successfully")

                st.dataframe(
                    df.head(),
                    use_container_width=True
                )

                # ==========================
                # Prediction Summary
                # ==========================

                fraud = (prediction == 1).sum()
                normal = (prediction == 0).sum()

                st.subheader("📊 Prediction Summary")

                c1, c2 = st.columns(2)

                with c1:
                    st.metric(
                        "Normal Transactions",
                        normal
                    )

                with c2:
                    st.metric(
                        "Fraud Transactions",
                        fraud
                    )

                # ==========================
                # Bar Chart
                # ==========================

                chart_data = pd.DataFrame(
                    {
                        "Transaction Type": [
                            "Normal",
                            "Fraud"
                        ],
                        "Count": [
                            normal,
                            fraud
                        ]
                    }
                )

                st.subheader("📈 Prediction Distribution")

                st.bar_chart(
                    chart_data.set_index("Transaction Type")
                )

                # ==========================
                # Fraud Transactions
                # ==========================

                st.subheader("🚨 Fraud Transactions")

                fraud_df = df[df["Prediction"] == 1]

                if len(fraud_df) > 0:
                    st.dataframe(
                        fraud_df,
                        use_container_width=True
                    )
                else:
                    st.success("No Fraud Transactions Found")

                # ==========================
                # Download Report
                # ==========================

                csv = df.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    label="⬇️ Download Prediction Report",
                    data=csv,
                    file_name="fraud_prediction_report.csv",
                    mime="text/csv"
                )

        except Exception as e:

            st.error(f"Prediction Error : {e}")