from sklearn.datasets import load_iris
from sklearn.pipeline import Pipeline
from sklearn.metrics import adjusted_rand_score

iris = load_iris()
X, y = iris.data, iris.target

km_raw = KMeans(n_clusters=3, random_state=42).fit(X)
ari_raw = adjusted_rand_score(y, km_raw.labels_)

pipeline = Pipeline([
    ('pca', PCA(n_components=2)),
    ('kmeans', KMeans(n_clusters=3, random_state=42))
])
pipeline.fit(X)
ari_pca = adjusted_rand_score(y, pipeline.named_steps['kmeans'].labels_)

print(f"ARI Score - Before PCA: {ari_raw:.3f} | After PCA: {ari_pca:.3f}")