import json
import matplotlib.pyplot as plt
import seaborn as sns

from preprocess import load_data, clean_data, encode_data
from train import train_models
from evaluate import evaluate_model

# Load + preprocess
df = load_data("../data/raw/churn.csv")
df = clean_data(df)
X, y = encode_data(df)

# Train
models, X_test, y_test = train_models(X, y)

#Evalutae
lr_results = evaluate_model(models["lr"], X_test, y_test, threshold=0.4)
rf_results = evaluate_model(models["rf"], X_test, y_test, threshold=0.4)
xgb_results = evaluate_model(models["xgb"], X_test, y_test, threshold=0.4)

# Save metrics
with open("../outputs/metrics/lr_results.json", "w") as f:
    json.dump(lr_results, f, indent=4)

with open("../outputs/metrics/rf_results.json", "w") as f:
    json.dump(rf_results, f, indent=4)

# Confusion matrix plot (LR)
cm = lr_results["confusion_matrix"]

plt.figure()
sns.heatmap(cm, annot=True, fmt="d")
plt.title("Logistic Regression Confusion Matrix")
plt.savefig("../outputs/plots/confusion_matrix_lr.png")
plt.close()

# ROC Curve
plt.figure()
plt.plot(lr_results["fpr"], lr_results["tpr"], label=f"LR AUC = {lr_results['auc']:.2f}")
plt.plot(rf_results["fpr"], rf_results["tpr"], label=f"RF AUC = {rf_results['auc']:.2f}")
plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("FPR")
plt.ylabel("TPR")
plt.title("ROC Curve")
plt.legend()

plt.savefig("../outputs/plots/roc_curve.png")
plt.close()

print("Pipeline completed. Check outputs folder.")