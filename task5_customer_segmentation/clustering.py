import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
import joblib

def main():
    # 1. Loads the CSV
    df = pd.read_csv('Mall_Customers.csv')
    
    # 2. Uses Annual Income and Spending Score as features
    X = df[['Annual Income (k$)', 'Spending Score (1-100)']]
    
    # 3. Finds optimal K using the Elbow Method and saves elbow_plot.png
    wcss = []
    for i in range(1, 11):
        kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, 11), wcss, marker='o', linestyle='--')
    plt.title('Elbow Method')
    plt.xlabel('Number of Clusters')
    plt.ylabel('WCSS')
    plt.savefig('elbow_plot.png')
    plt.close()
    print("Elbow plot saved as 'elbow_plot.png'.")

    # 4. Trains KMeans with k=5
    k = 5
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42)
    y_kmeans = kmeans.fit_predict(X)

    # 5. Assigns cluster labels to each customer
    df['Cluster'] = y_kmeans

    # 6. Saves scatter plot of clusters with different colors as cluster_plot.png
    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        x='Annual Income (k$)', 
        y='Spending Score (1-100)', 
        hue='Cluster', 
        data=df, 
        palette='viridis', 
        s=100,
        legend='full'
    )
    plt.scatter(
        kmeans.cluster_centers_[:, 0], 
        kmeans.cluster_centers_[:, 1], 
        s=300, c='red', marker='X', label='Centroids'
    )
    plt.title('Customer Segments (k=5)')
    plt.xlabel('Annual Income (k$)')
    plt.ylabel('Spending Score (1-100)')
    plt.legend()
    plt.savefig('cluster_plot.png')
    plt.close()
    print("Cluster plot saved as 'cluster_plot.png'.")

    # 7. Saves the kmeans model as kmeans_model.pkl
    joblib.dump(kmeans, 'kmeans_model.pkl')
    print("Model saved as 'kmeans_model.pkl'.")

    # 8. Prints cluster summary (avg income, avg spending per cluster)
    summary = df.groupby('Cluster').agg({
        'Annual Income (k$)': 'mean',
        'Spending Score (1-100)': 'mean'
    }).reset_index()
    
    # Mapping cluster numbers to descriptive names
    cluster_labels = {
        0: 'Mid Income Mid Spenders',
        1: 'High Income High Spenders',
        2: 'Low Income High Spenders',
        3: 'High Income Low Spenders',
        4: 'Low Income Low Spenders'
    }
    summary['Cluster Name'] = summary['Cluster'].map(cluster_labels)
    
    print("\nCluster Summary:")
    print(summary[['Cluster', 'Cluster Name', 'Annual Income (k$)', 'Spending Score (1-100)']].to_string(index=False))

if __name__ == "__main__":
    main()
