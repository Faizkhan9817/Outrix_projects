import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns
from preprocess import load_data, preprocess_data

def find_optimal_clusters(X_scaled):
    wcss = []
    for i in range(1, 11):
        kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
        kmeans.fit(X_scaled)
        wcss.append(kmeans.inertia_)
    
    # Save the elbow plot
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, 11), wcss, marker='o', linestyle='--')
    plt.title('Elbow Method')
    plt.xlabel('Number of Clusters')
    plt.ylabel('WCSS')
    plt.savefig('elbow_plot.png')
    plt.close()

def train_kmeans(X_scaled, n_clusters=5):
    kmeans = KMeans(n_clusters=n_clusters, init='k-means++', random_state=42)
    clusters = kmeans.fit_predict(X_scaled)
    return kmeans, clusters

if __name__ == "__main__":
    df = load_data('Mall_Customers.csv')
    X_scaled, scaler = preprocess_data(df)
    
    # Optional: run find_optimal_clusters(X_scaled) to see the elbow
    
    kmeans, clusters = train_kmeans(X_scaled, n_clusters=5)
    df['Cluster'] = clusters
    
    # Save the clustered data
    df.to_csv('clustered_customers.csv', index=False)
    print("K-Means clustering complete. Clustered data saved to 'clustered_customers.csv'.")
