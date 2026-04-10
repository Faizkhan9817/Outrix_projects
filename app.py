import streamlit as st
import joblib
import pandas as pd
import os

# Set page configuration
st.set_page_config(page_title="House Price Predictor", layout="centered")

# 1. Loads house_model.pkl using joblib
@st.cache_resource
def load_model():
    if os.path.exists("house_model.pkl"):
        try:
            return joblib.load("house_model.pkl")
        except Exception as e:
            st.error(f"Error loading model: {e}")
            return None
    return None

model = load_model()

st.title("🏡 House Price Prediction App")
st.write("Adjust the features below to predict the sale price of a house.")

if model is None:
    st.warning("⚠️ Model file 'house_model.pkl' not found. Please ensure you have trained the model by running 'python model.py'.")
else:
    # 2. Shows sliders/inputs for requested features
    # Note: TotalBsmtSF is included as it was a feature used in training (preprocess.py)
    
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            lot_area = st.number_input("Lot Area (sq ft)", min_value=0, value=5000, step=100)
            overall_qual = st.slider("Overall Quality (1-10)", 1, 10, 5)
            year_built = st.number_input("Year Built", min_value=1800, max_value=2024, value=2000)
            total_bsmt_sf = st.number_input("Total Basement Area (sq ft)", min_value=0, value=1000)
            
        with col2:
            gr_liv_area = st.number_input("Living Area (sq ft)", min_value=0, value=1500)
            full_bath = st.number_input("Full Bathrooms", min_value=0, max_value=10, value=2)
            garage_cars = st.number_input("Garage Car Capacity", min_value=0, max_value=10, value=2)

        # 3. On clicking 'Predict Price', shows the predicted price
        submitted = st.form_submit_button("Predict Price")
        
        if submitted:
            # Prepare data in the exact same order as used during training
            features = ['LotArea', 'OverallQual', 'YearBuilt', 'TotalBsmtSF', 'GrLivArea', 'FullBath', 'GarageCars']
            input_df = pd.DataFrame([[
                lot_area, overall_qual, year_built, total_bsmt_sf, gr_liv_area, full_bath, garage_cars
            ]], columns=features)
            
            prediction = model.predict(input_df)[0]
            
            st.markdown("---")
            st.subheader("Prediction Result")
            st.success(f"The estimated house price is: **${prediction:,.2f}**")

# 4. Shows the prediction_plot.png as a reference chart below
st.markdown("---")
st.subheader("Model Evaluation Reference")
if os.path.exists("prediction_plot.png"):
    st.image("prediction_plot.png", caption="Model Accuracy: Actual vs. Predicted Prices")
else:
    st.info("ℹ️ Performance plot 'prediction_plot.png' not found. Run the training script to generate this chart.")
