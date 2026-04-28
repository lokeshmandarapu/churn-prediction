from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


def train_models(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # scale numeric features for LR
    num_cols = X_train.select_dtypes(include=["int64", "float64"]).columns

    scaler = StandardScaler()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])

    # 1. Logistic Regression (baseline + imbalance handled)
    lr_model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    )
    lr_model.fit(X_train, y_train)

    # 2. Random Forest
    rf_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        random_state=42,
        class_weight="balanced"
    )
    rf_model.fit(X_train, y_train)

    # 3. XGBoost
    xgb_model = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42
    )
    xgb_model.fit(X_train, y_train)

    return {
        "lr": lr_model,
        "rf": rf_model,
        "xgb": xgb_model
    }, X_test, y_test