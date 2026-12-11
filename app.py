
import streamlit as st
import pandas as pd
import joblib

# Load model and preprocessor
model = joblib.load("Notebooks/random_forest_model.pkl")
preprocessor = joblib.load("Notebooks/preprocessor.pkl")

drop_cols = [
    "label", "src_ip", "dst_ip",
    "attack_instance_id", "session_id",
    "attack_family", "attack_stage"
]


def predict_attack(data):
    x = data.drop(columns=drop_cols, errors="ignore")
    x = preprocessor.transform(x)
    return model.predict(x)


def main():
    st.title("Network Intrusion Detection System")
    st.subheader("AI-Based Network Attack Detection")

    uploaded_file = st.file_uploader(
        "Upload Network Traffic CSV", type=["csv"]
    )

    if uploaded_file is not None:
        data = pd.read_csv(uploaded_file)

        # CSV Validation
        required_cols = list(preprocessor.feature_names_in_)

        missing_cols = [col for col in required_cols if col not in data.columns]

        if missing_cols:
            st.error(f"Missing required columns: {missing_cols}")
            st.stop()

        st.subheader("Uploaded Dataset")
        st.dataframe(data.head())

        # Missing Value
        if data[required_cols].isnull().sum().sum() > 0:
            st.error("Uploaded CSV contains missing values. Please clean your dataset.")
            st.stop()

        if st.button("Predict Attacks"):
            predictions = predict_attack(data)
            data["Predicted_Attack"] = predictions

            attack_count = (predictions != "NORMAL").sum()
            normal_count = (predictions == "NORMAL").sum()

            st.subheader("Attack Detection Summary")

            col1, col2 = st.columns(2)

            col1.metric("Normal Traffic", normal_count)
            col2.metric("Attacks Detected", attack_count)

            if attack_count > 0:
                st.error(f"{attack_count} suspicious records detected!")
            else:
                st.success("No attacks detected!")

            st.subheader("Attack Types")
            st.write(data["Predicted_Attack"].value_counts())

            st.subheader("Prediction Results")
            st.dataframe(data)

            st.download_button(
                "Download Results",
                data=data.to_csv(index=False),
                file_name="NIDS_Predictions.csv",
                mime="text/csv"
            )

    if st.button("About"):
        st.write("NIDS - Machine Learning Based Network Attack Detection")
        st.write("Built using Python, Random Forest and Streamlit.")


if __name__ == "__main__":
    main()
