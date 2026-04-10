import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from preprocess import load_and_preprocess_data

def train_and_evaluate():
    # 1. Imports the preprocessed data from preprocess.py
    print("Loading and preprocessing data...")
    try:
        X_train, X_test, y_train, y_test = load_and_preprocess_data("house_data.csv")
    except Exception as e:
        print(f"Error loading data: {e}")
        print("\nNote: Ensure house_data.csv exists with the correct columns.")
        return

    # 2. Trains a LinearRegression model from sklearn
    print("Training Linear Regression...")
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    lr_preds = lr_model.predict(X_test)

    # 3. Trains a RandomForestRegressor for comparison
    print("Training Random Forest Regressor...")
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    rf_preds = rf_model.predict(X_test)

    # 4. Evaluates both using RMSE and R² score
    results = []
    models_to_compare = [
        ("Linear Regression", lr_model, lr_preds),
        ("Random Forest", rf_model, rf_preds)
    ]

    for name, model, preds in models_to_compare:
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)
        results.append({
            "Model": name, 
            "RMSE": rmse, 
            "R2 Score": r2, 
            "Object": model, 
            "Preds": preds
        })

    # 5. Prints a comparison table
    results_df = pd.DataFrame(results).drop(columns=["Object", "Preds"])
    print("\nModel Comparison Results:")
    print("-" * 40)
    print(results_df.to_string(index=False))
    print("-" * 40)

    # 6. Saves the best model using joblib as house_model.pkl
    # We select the model with the highest R2 score
    best_idx = results_df["R2 Score"].idxmax()
    best_model_info = results[best_idx]
    joblib.dump(best_model_info["Object"], "house_model.pkl")
    print(f"Best model '{best_model_info['Model']}' saved to 'house_model.pkl'")

    # 7. Plots actual vs predicted prices using matplotlib and saves as prediction_plot.png
    plt.figure(figsize=(10, 6))
    plt.scatter(y_test, best_model_info["Preds"], alpha=0.6, color='blue', label='Predictions')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Prediction')
    plt.xlabel("Actual SalePrice")
    plt.ylabel("Predicted SalePrice")
    plt.title(f"Actual vs Predicted Prices ({best_model_info['Model']})")
    plt.legend()
    plt.tight_layout()
    plt.savefig("prediction_plot.png")
    print("Plot saved as 'prediction_plot.png'")

if __name__ == "__main__":
    train_and_evaluate()
