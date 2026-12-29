import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, r2_score

df = pd.read_excel("Concrete_Data.xls").drop_duplicates()
X = df.iloc[:, 0:8]
y = df.iloc[:, 8]
mix = df.iloc[:, 0:7].astype(str).agg("-".join, axis=1)

split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train, test = next(split.split(X, y, groups=mix))

model = LinearRegression()
model.fit(X.iloc[train], y.iloc[train])
pred = model.predict(X.iloc[test])

print("MAE:", mean_absolute_error(y.iloc[test], pred))
print("R2:", r2_score(y.iloc[test], pred))
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import GroupKFold, cross_val_score

models = {
    "Linear": LinearRegression(),
    "RandomForest": RandomForestRegressor(random_state=42),
    "GradientBoost": GradientBoostingRegressor(random_state=42),
}

for name, m in models.items():
    scores = cross_val_score(
        m, X.iloc[train], y.iloc[train],
        groups=mix.iloc[train], cv=GroupKFold(5),
        scoring="neg_mean_absolute_error")
    print(name, "CV MAE:", -scores.mean())
    import joblib

best = RandomForestRegressor(random_state=42)
best.fit(X.iloc[train], y.iloc[train])
pred = best.predict(X.iloc[test])

print("FINAL MAE:", mean_absolute_error(y.iloc[test], pred))
print("FINAL R2:", r2_score(y.iloc[test], pred))

joblib.dump(best, "model.joblib")
print("Model saved")