from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import learning_curve

 
X_rf, y_rf = make_blobs(n_samples=500, n_features=5, centers=2, random_state=42)

rf = RandomForestClassifier(n_estimators=100, oob_score=True, random_state=42)
rf.fit(X_rf, y_rf)

 
importances = rf.feature_importances_
plt.bar(range(len(importances)), importances)
plt.title('Feature Importances (Loan Default)')
plt.show()

print(f"OOB Score: {rf.oob_score_:.3f}")