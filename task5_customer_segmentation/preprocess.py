import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_data(file_path):
    df = pd.read_csv(file_path)
    return df

def preprocess_data(df):
    # Select features for clustering
    X = df[['Annual Income (k$)', 'Spending Score (1-100)']]
    
    # Scale the features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    return X_scaled, scaler

if __name__ == "__main__":
    df = load_data('Mall_Customers.csv')
    X_scaled, scaler = preprocess_data(df)
    print("Preprocessing complete. Scaled features shape:", X_scaled.shape)
