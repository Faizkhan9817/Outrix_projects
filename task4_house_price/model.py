import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from preprocess import load_and_preprocess_data

def train_and_evaluate():
    # 1. Imports the preprocessed data from preprocess.py
    try:
        X_train, X_test, y_train, y_test = load_and_preprocess_data("house_data.csv")
    except FileNotFoundError:
        print("Error: house_data.csv not found. Please ensure it is in the project directory.")
        return

    # 2. Trains a LinearRegression model from sklearn
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    lr_preds = lr_model.predict(X_test)

    # 3. Also trains a RandomForestRegressor for comparison
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    rf_preds = rf_model.predict(X_test)

    # 4. Evaluates both using RMSE and R² score
    lr_rmse = np.sqrt(mean_squared_error(y_test, lr_preds))
    lr_r2 = r2_score(y_test, lr_preds)

    rf_rmse = np.sqrt(mean_squared_error(y_test, rf_preds))
    rf_r2 = r2_score(y_test, rf_preds)

    # 5. Prints a comparison table
    results = pd.DataFrame({
        'Model': ['Linear Regression', 'Random Forest'],
        'RMSE': [lr_rmse, rf_rmse],
        'R² Score': [lr_r2, rf_r2]
    })
    print("\nModel Comparison Table:")
    print(results.to_string(index=False))

    # 6. Saves the best model using joblib as house_model.pkl
    if rf_r2 > lr_r2:
        best_model = rf_model
        best_preds = rf_preds
        print("\nSaving Random Forest as the best model.")
    else:
        best_model = lr_model
        best_preds = lr_preds
        print("\nSaving Linear Regression as the best model.")
    
    joblib.dump(best_model, "house_model.pkl")

    # 7. Plots actual vs predicted prices using matplotlib and saves as prediction_plot.png
    plt.figure(figsize=(10, 6))
    plt.scatter(y_test, best_preds, alpha=0.5, color='blue', label='Predicted vs Actual')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Prediction')
    plt.xlabel('Actual Price')
    plt.ylabel('Predicted Price')
    plt.title('House Price Prediction: Actual vs Predicted')
    plt.legend()
    plt.grid(True)
    plt.savefig("prediction_plot.png")
    print("Plot saved as prediction_plot.png")

if __name__ == "__main__":
    train_and_evaluate()
