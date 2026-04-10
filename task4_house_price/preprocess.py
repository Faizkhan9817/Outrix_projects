import pandas as pd
from sklearn.model_selection import train_test_split

def load_and_preprocess_data(file_path):
    """
    Loads house_data.csv, drops missing values in key columns,
    selects numeric features, and splits into train/test sets.
    """
    # 1. Load the CSV
    df = pd.read_csv(file_path)
    
    # Key columns as requested
    key_columns = [
        'LotArea', 'OverallQual', 'YearBuilt', 'TotalBsmtSF', 
        'GrLivArea', 'FullBath', 'GarageCars', 'SalePrice'
    ]
    
    # 2. Drops rows with missing values in key columns
    df = df.dropna(subset=key_columns)
    
    # 3. Selects numeric features for training
    X = df[['LotArea', 'OverallQual', 'YearBuilt', 'TotalBsmtSF', 'GrLivArea', 'FullBath', 'GarageCars']]
    y = df['SalePrice']
    
    # 4. Splits data into 80/20 train-test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    try:
        X_train, X_test, y_train, y_test = load_and_preprocess_data("house_data.csv")
        print("Data loaded and preprocessed successfully.")
        print(f"X_train shape: {X_train.shape}")
        print(f"X_test shape: {X_test.shape}")
    except FileNotFoundError:
        print("Error: house_data.csv not found. Please ensure it's in the same directory.")
    except Exception as e:
        print(f"An error occurred: {e}")
