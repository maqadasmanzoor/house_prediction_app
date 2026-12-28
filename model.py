import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error
)

# Load the same CSV used in the original notebook
df = pd.read_csv("HousePricePrediction.csv")

# Keep the original notebook's preprocessing approach
df.drop(["Id"], axis=1, inplace=True)
df["SalePrice"] = df["SalePrice"].fillna(df["SalePrice"].mean())
df = df.dropna()

# Keep the original notebook's categorical encoding
categorical_columns = ["MSZoning", "LotConfig", "BldgType", "Exterior1st"]
df = pd.get_dummies(df, columns=categorical_columns, drop_first=True)

# Keep the original train/test split
X = df.drop(["SalePrice"], axis=1)
Y = df["SalePrice"]

X_train, X_test, y_train, y_test = train_test_split(
    X, Y, test_size=0.2, random_state=0
)

# Keep the original scaling and Linear Regression model
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LinearRegression()
model.fit(X_train_scaled, y_train)

# Metrics from the original model
y_pred = model.predict(X_test_scaled)
metrics = {
    "r2": r2_score(y_test, y_pred),
    "mae": mean_absolute_error(y_test, y_pred),
    "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
    "mape": mean_absolute_percentage_error(y_test, y_pred)
}

# Keep the exact encoded feature order for website predictions
model_columns = X.columns.tolist()

# Original, unencoded dataset values used to populate dropdowns
raw_data = pd.read_csv("HousePricePrediction.csv")
dropdown_options = {
    col: sorted(raw_data[col].dropna().astype(str).unique().tolist())
    for col in categorical_columns
}
