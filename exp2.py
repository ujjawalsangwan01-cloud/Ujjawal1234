from sklearn.cluster import DBSCAN
from sklearn.datasets import make_blobs

X, _ = make_blobs(n_samples=300, centers=1, cluster_std=0.5, random_state=42)
outliers = np.random.uniform(low=-5, high=5, size=(20, 2)) # Synthetic anomalies
X = np.vstack([X, outliers])


dbscan = DBSCAN(eps=0.5, min_samples=5)
clusters = dbscan.fit_predict(X)


kmeans = KMeans(n_clusters=2).fit_predict(X)


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
ax1.scatter(X[:, 0], X[:, 1], c=clusters, cmap='Paired')
ax1.set_title('DBSCAN (Noise points in -1)')
ax2.scatter(X[:, 0], X[:, 1], c=kmeans, cmap='viridis')
ax2.set_title('K-Means (Forces noise into clusters)')
plt.show()