import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("dataset/Mall_Customers.csv")

# Select features
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# Scale data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Elbow Method
wcss = []

for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

# Plot Elbow Graph
plt.figure(figsize=(8,5))
plt.plot(range(1,11), wcss, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.savefig("images/elbow_method.png")
plt.show()

# Train KMeans
kmeans = KMeans(n_clusters=5, random_state=42)
y_kmeans = kmeans.fit_predict(X_scaled)

# Add clusters to dataframe
df['Cluster'] = y_kmeans

# Plot Clusters
plt.figure(figsize=(8,6))

plt.scatter(
    X_scaled[y_kmeans == 0, 0],
    X_scaled[y_kmeans == 0, 1],
    s=50,
    label='Cluster 1'
)

plt.scatter(
    X_scaled[y_kmeans == 1, 0],
    X_scaled[y_kmeans == 1, 1],
    s=50,
    label='Cluster 2'
)

plt.scatter(
    X_scaled[y_kmeans == 2, 0],
    X_scaled[y_kmeans == 2, 1],
    s=50,
    label='Cluster 3'
)

plt.scatter(
    X_scaled[y_kmeans == 3, 0],
    X_scaled[y_kmeans == 3, 1],
    s=50,
    label='Cluster 4'
)

plt.scatter(
    X_scaled[y_kmeans == 4, 0],
    X_scaled[y_kmeans == 4, 1],
    s=50,
    label='Cluster 5'
)

plt.title("Customer Segments")
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.legend()

plt.savefig("images/customer_clusters.png")
plt.show()

# Save clustered data
df.to_csv("customer_segments.csv", index=False)

print("Project completed successfully!")
# Cluster Analysis
cluster_summary = df.groupby('Cluster').mean(numeric_only=True)

print("\nCluster Summary:")
print(cluster_summary)

# Save summary
cluster_summary.to_csv("cluster_summary.csv")

print("\nCluster summary saved successfully!")