import streamlit as st
import pandas as pd
import joblib
import numpy as np
from PIL import Image

def main():
    st.set_page_config(page_title="Customer Segmentation Dashboard", layout="wide")
    
    # 6. Has a clean header 'Customer Segmentation Dashboard'
    st.title("Customer Segmentation Dashboard")
    st.write("Analyze customer segments and predict the cluster for new customers.")

    # 1. Loads kmeans_model.pkl
    try:
        model = joblib.load('kmeans_model.pkl')
    except FileNotFoundError:
        st.error("Model file 'kmeans_model.pkl' not found. Please run 'clustering.py' first.")
        return

    # Cluster names dictionary
    cluster_labels = {
        0: 'Mid Income Mid Spenders',
        1: 'High Income High Spenders',
        2: 'Low Income High Spenders',
        3: 'High Income Low Spenders',
        4: 'Low Income Low Spenders'
    }

    # 2. Shows a sidebar with sliders for Annual Income (0-150) and Spending Score (0-100)
    st.sidebar.header("Predict New Customer Segment")
    income = st.sidebar.slider("Annual Income (k$)", 0, 150, 50)
    spending = st.sidebar.slider("Spending Score (1-100)", 0, 100, 50)

    # 3. Predicts which cluster a new customer belongs to and shows their segment label
    if st.sidebar.button("Predict Segment"):
        new_data = np.array([[income, spending]])
        prediction = model.predict(new_data)[0]
        label = cluster_labels[prediction]
        
        st.sidebar.success(f"Cluster: {prediction}")
        st.sidebar.info(f"Segment: **{label}**")

    # Layout for plots
    col1, col2 = st.columns(2)

    with col1:
        # 4. Displays the cluster_plot.png showing all customer segments
        st.subheader("Customer Segments Visualization")
        try:
            cluster_img = Image.open('cluster_plot.png')
            st.image(cluster_img, use_container_width=True)
        except FileNotFoundError:
            st.warning("Cluster plot 'cluster_plot.png' not found.")

    with col2:
        # 5. Shows the elbow_plot.png
        st.subheader("Elbow Method (Optimal K)")
        try:
            elbow_img = Image.open('elbow_plot.png')
            st.image(elbow_img, use_container_width=True)
        except FileNotFoundError:
            st.warning("Elbow plot 'elbow_plot.png' not found.")

if __name__ == "__main__":
    main()
