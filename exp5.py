from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import roc_curve, auc, classification_report

X_log, y_log = make_blobs(n_samples=500, centers=2, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X_log, y_log, test_size=0.3)

log_reg = LogisticRegression(penalty='l2', C=1.0)
log_reg.fit(X_train, y_train)

y_score = log_reg.decision_function(X_test)
fpr, tpr, _ = roc_curve(y_test, y_score)
roc_auc = auc(fpr, tpr)

plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.2f}')
plt.plot([0, 1], [0, 1], 'k--')
plt.title('ROC Curve - Diabetes Prediction')
plt.legend()
plt.show()