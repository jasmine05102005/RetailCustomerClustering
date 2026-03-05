# K-Means Clustering for Mall Customers
import pandas as pd
import matplotlib
matplotlib.use('TkAgg')   # Ensure matplotlib uses a GUI backend
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Step 1: Load Dataset
data = pd.read_csv("Mall_Customers.csv")
print(data.head())

# Step 2: Select Features (Annual Income & Spending Score)
X = data[['Annual Income (k$)', 'Spending Score (1-100)']]

# Step 3: Visualize Original Data
plt.figure(figsize=(6,4))
plt.scatter(X['Annual Income (k$)'], X['Spending Score (1-100)'])
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.title('Customers')
plt.show(block=True)   # <-- Add block=True

# Step 4: Find Optimal Clusters using Elbow Method
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(6,4))
plt.plot(range(1, 11), wcss, marker='o')
plt.xlabel('Number of Clusters')
plt.ylabel('WCSS')
plt.title('Elbow Method')
plt.show(block=True)   # <-- Add block=True

# Step 5: Apply K-Means with optimal clusters (usually 5)
kmeans = KMeans(n_clusters=5, init='k-means++', random_state=42)
y_kmeans = kmeans.fit_predict(X)

# Step 6: Visualize Clusters
plt.figure(figsize=(6,4))
colors = ['red', 'blue', 'green', 'cyan', 'magenta']

for i in range(5):
    plt.scatter(X.values[y_kmeans==i, 0], X.values[y_kmeans==i, 1],
                s=50, c=colors[i], label=f'Cluster {i+1}')

# Plot Centroids
plt.scatter(kmeans.cluster_centers_[:,0], kmeans.cluster_centers_[:,1],
            s=200, c='yellow', label='Centroids', marker='X')

plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.title('Customer Segments')
plt.legend()
plt.show(block=True)   
