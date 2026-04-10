from sklearn.decomposition import PCA
from sklearn.datasets import fetch_openml

mnist = fetch_openml('mnist_784', version=1, as_frame=False)
X, y = mnist.data[:2000], mnist.target[:2000].astype(int)

pca_2d = PCA(n_components=2)
X_2d = pca_2d.fit_transform(X)


pca_full = PCA().fit(X)
cumulative_variance = np.cumsum(pca_full.explained_variance_ratio_)
n_95 = np.argmax(cumulative_variance >= 0.95) + 1

plt.scatter(X_2d[:, 0], X_2d[:, 1], c=y, cmap='tab10', alpha=0.5)
plt.colorbar()
plt.title(f'MNIST 2D Projection (95% variance at {n_95} components)')
plt.show()