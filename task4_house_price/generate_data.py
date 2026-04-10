import pandas as pd
import numpy as np

# Set random seed for reproducibility
np.random.seed(42)

# Generate synthetic house data
n_samples = 1000
data = {
    'LotArea': np.random.randint(5000, 20000, n_samples),
    'OverallQual': np.random.randint(1, 11, n_samples),
    'YearBuilt': np.random.randint(1950, 2024, n_samples),
    'TotalBsmtSF': np.random.randint(500, 2500, n_samples),
    'GrLivArea': np.random.randint(800, 4000, n_samples),
    'FullBath': np.random.randint(1, 4, n_samples),
    'GarageCars': np.random.randint(0, 4, n_samples)
}

# Create a target 'SalePrice' based on features
data['SalePrice'] = (
    data['LotArea'] * 5 + 
    data['OverallQual'] * 20000 + 
    (2024 - data['YearBuilt']) * -500 + 
    data['TotalBsmtSF'] * 50 + 
    data['GrLivArea'] * 100 + 
    data['FullBath'] * 15000 + 
    data['GarageCars'] * 10000 + 
    np.random.normal(0, 10000, n_samples)
)

# Convert to DataFrame and save
df = pd.DataFrame(data)
df.to_csv('task4_house_price/house_data.csv', index=False)
print("Synthetic house_data.csv created successfully.")
