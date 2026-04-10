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
    
    # Ensure key columns exist in the dataframe before dropping
    existing_key_columns = [col for col in key_columns if col in df.columns]
    
    # 2. Drops rows with missing values in key columns
    df = df.dropna(subset=existing_key_columns)
    
    # 3. Selects these numeric features for training
    features = ['LotArea', 'OverallQual', 'YearBuilt', 'TotalBsmtSF', 'GrLivArea', 'FullBath', 'GarageCars']
    
    # Check if all requested features and target exist
    if not all(col in df.columns for col in features + ['SalePrice']):
        missing = [col for col in features + ['SalePrice'] if col not in df.columns]
        raise ValueError(f"Missing columns in CSV: {missing}")

    X = df[features]
    y = df['SalePrice']
    
    # 4. Splits data into 80/20 train-test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 5. Returns X_train, X_test, y_train, y_test
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    try:
        # Assuming the CSV is in the same directory
        X_train, X_test, y_train, y_test = load_and_preprocess_data("house_data.csv")
        print("Data loaded and preprocessed successfully.")
        print(f"X_train shape: {X_train.shape}")
        print(f"X_test shape: {X_test.shape}")
        print(f"y_train shape: {y_train.shape}")
        print(f"y_test shape: {y_test.shape}")
    except Exception as e:
        print(f"Error: {e}")
