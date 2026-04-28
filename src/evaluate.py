from sklearn.metrics import accuracy_score, recall_score, confusion_matrix, roc_curve, auc

def evaluate_model(model, X_test, y_test, threshold=0.4):
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    acc = accuracy_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp)

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    return {
    "accuracy": acc,
    "recall": recall,
    "specificity": specificity,
    "confusion_matrix": cm.tolist(),
    "fpr": fpr.tolist(),
    "tpr": tpr.tolist(),
    "auc": roc_auc
}