"""
CodeAlpha Task 3: Car Price Prediction with Machine Learning

Expected common dataset: CarPrice_Assignment.csv
Target column: price
This script handles numeric and categorical input columns automatically.
Change DATA_FILE and TARGET_COLUMN if your supplied dataset differs.
Run: python task3_car_price_prediction.py
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_FILE = "CarPrice_Assignment.csv"
TARGET_COLUMN = "price"

if not Path(DATA_FILE).exists():
    raise FileNotFoundError(
        f"Cannot find {DATA_FILE}. Put your car dataset beside this script "
        "or update DATA_FILE."
    )

df = pd.read_csv(DATA_FILE)
df.columns = df.columns.str.strip()

# Remove common identifier columns; they usually do not describe the car itself.
id_columns = [c for c in df.columns if c.lower() in {"car_id", "id", "unnamed: 0"}]
df = df.drop(columns=id_columns, errors="ignore")

if TARGET_COLUMN not in df.columns:
    raise ValueError(
        f"Target '{TARGET_COLUMN}' not found. Available columns: {df.columns.tolist()}"
    )

df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
df = df.dropna(subset=[TARGET_COLUMN]).drop_duplicates()

# Convert text columns into model-ready categories through the preprocessing pipeline.
X = df.drop(columns=[TARGET_COLUMN])
y = df[TARGET_COLUMN]

numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features),
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=300, random_state=42, min_samples_leaf=1
    )),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

model.fit(X_train, y_train)
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = mean_squared_error(y_test, predictions) ** 0.5
r2 = r2_score(y_test, predictions)

print("Mean Absolute Error:", round(mae, 2))
print("Root Mean Squared Error:", round(rmse, 2))
print("R-squared:", round(r2, 4))

plt.figure(figsize=(7, 6))
sns.scatterplot(x=y_test, y=predictions)
low = min(y_test.min(), predictions.min())
high = max(y_test.max(), predictions.max())
plt.plot([low, high], [low, high], linestyle="--")
plt.xlabel("Actual car price")
plt.ylabel("Predicted car price")
plt.title("Actual vs predicted car prices")
plt.tight_layout()
plt.savefig("car_price_predictions.png")
plt.show()

joblib.dump(model, "car_price_model.joblib")
print("\nSaved model as car_price_model.joblib")
