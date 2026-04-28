import pandas as pd

def load_data(path):
    return pd.read_csv(path)

def clean_data(df):
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna()
    df = df.drop("customerID", axis=1)
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    return df

def encode_data(df):
    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    cat_cols = X.select_dtypes(include=["object", "string"]).columns
    X = pd.get_dummies(X, columns=cat_cols, drop_first=True)

    return X, y