"""
train.py
Trains a RandomForest model on the California Housing dataset and saves it.

Run:
    python train.py
"""

import joblib
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

print("Loading dataset...")
data = fetch_california_housing(as_frame=True)
X = data.data
y = data.target  # median house value in $100,000s

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training model...")
model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

preds = model.predict(X_test)
mae = mean_absolute_error(y_test, preds)
r2 = r2_score(y_test, preds)
print(f"MAE: {mae:.3f}  (x $100,000)")
print(f"R2 score: {r2:.3f}")

joblib.dump(model, "house_price_model.joblib")
joblib.dump(list(X.columns), "feature_names.joblib")
print("Saved model to house_price_model.joblib")
