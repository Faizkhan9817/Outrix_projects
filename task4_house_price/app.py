import streamlit as st
import joblib
import pandas as pd
import os

# Set page configuration
st.set_page_config(page_title="House Price Predictor", layout="centered")

def load_model():
    """Load the trained house price prediction model."""
    if os.path.exists("house_model.pkl"):
        return joblib.load("house_model.pkl")
    else:
        st.error("Model file 'house_model.pkl' not found. Please run model.py first.")
        return None

def main():
    st.title("🏠 House Price Prediction App")
    st.write("Enter the house details below to estimate the sale price.")

    # 1. Load the model
    model = load_model()

    if model is not None:
        # Create input layout
        col1, col2 = st.columns(2)

        with col1:
            lot_area = st.number_input("Lot Area (sq ft)", min_value=100, max_value=500000, value=10000)
            overall_qual = st.slider("Overall Quality (1-10)", 1, 10, 5)
            year_built = st.number_input("Year Built", min_value=1800, max_value=2026, value=2000)

        with col2:
            gr_liv_area = st.number_input("Above Ground Living Area (sq ft)", min_value=300, max_value=10000, value=1500)
            full_bath = st.number_input("Full Bathrooms", min_value=0, max_value=10, value=2)
            garage_cars = st.number_input("Garage Car Capacity", min_value=0, max_value=5, value=2)
            
        # Additional features needed by the model but not in inputs (using defaults/means if necessary)
        # Based on preprocess.py: LotArea, OverallQual, YearBuilt, TotalBsmtSF, GrLivArea, FullBath, GarageCars
        # We need to add TotalBsmtSF to the inputs or use a placeholder
        total_bsmt_sf = st.number_input("Total Basement Area (sq ft)", min_value=0, max_value=10000, value=1000)

        # Create feature dataframe
        input_data = pd.DataFrame({
            'LotArea': [lot_area],
            'OverallQual': [overall_qual],
            'YearBuilt': [year_built],
            'TotalBsmtSF': [total_bsmt_sf],
            'GrLivArea': [gr_liv_area],
            'FullBath': [full_bath],
            'GarageCars': [garage_cars]
        })

        # 3. On clicking 'Predict Price', show prediction
        if st.button("Predict Price", type="primary"):
            prediction = model.predict(input_data)[0]
            st.success(f"### Estimated Sale Price: ${prediction:,.2f}")

        # 4. Shows the prediction_plot.png as a reference chart
        st.divider()
        st.subheader("Model Performance Reference")
        if os.path.exists("prediction_plot.png"):
            st.image("prediction_plot.png", caption="Actual vs Predicted Prices (Test Set)")
        else:
            st.info("Performance plot not found. Run model.py to generate it.")

if __name__ == "__main__":
    main()
