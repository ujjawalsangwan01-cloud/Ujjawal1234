from sklearn.metrics import accuracy_score, f1_score

models = {
    'LR': LogisticRegression(max_iter=1000),
    'SVM': SVC(probability=True),
    'RF': RandomForestClassifier()
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    results[name] = {
        'Accuracy': accuracy_score(y_test, preds),
        'F1': f1_score(y_test, preds)
    }

comparison_df = pd.DataFrame(results).T
print(comparison_df)