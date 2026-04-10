from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.datasets import load_breast_cancer

cancer = load_breast_cancer()
X_svm = cancer.data[:, :2] # Using 2 features for visualization
y_svm = cancer.target

param_grid = {'C': [0.1, 1, 10], 'gamma': [0.1, 0.01], 'kernel': ['rbf', 'poly']}
grid = GridSearchCV(SVC(), param_grid, refit=True)
grid.fit(X_svm, y_svm)

print(f"Best Configuration: {grid.best_params_}")