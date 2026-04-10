import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

np.random.seed(42)
data = pd.DataFrame({
    'Annual_Income': np.random.randint(20000, 100000, 200),
    'Spending_Score': np.random.randint(1, 100, 200),
    'Age': np.random.randint(18, 70, 200)
})


scaler = StandardScaler()
scaled_data = scaler.fit_transform(data)


wcss = []
sil_scores = []
K_range = range(2, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42)
    kmeans.fit(scaled_data)
    wcss.append(kmeans.inertia_)
    sil_scores.append(silhouette_score(scaled_data, kmeans.labels_))


fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(K_range, wcss, 'bx-')
ax[0].set_title('Elbow Method')
ax[1].plot(K_range, sil_scores, 'rx-')
ax[1].set_title('Silhouette Scores')
plt.show()


optimal_k = 5
kmeans = KMeans(n_clusters=optimal_k, random_state=42)
data['Cluster'] = kmeans.fit_transform(scaled_data).argmax(axis=1)

plt.scatter(data['Annual_Income'], data['Spending_Score'], c=data['Cluster'], cmap='viridis')
plt.xlabel('Annual Income')
plt.ylabel('Spending Score')
plt.title('Customer Segments')
plt.show()