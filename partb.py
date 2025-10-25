import pandas as pd
import numpy as np
import statsmodels.api as sm
from sklearn.metrics import mean_squared_error, r2_score

CSV_PATH = "D:/Study/WashU/25FAL/5104/project1/Concrete_Data.csv"
df = pd.read_csv(CSV_PATH)

X_all = df.iloc[:, :-1].to_numpy(dtype=float)
y_all = df.iloc[:, -1].to_numpy(dtype=float)

X_test_raw = X_all[501:631]
y_test     = y_all[501:631]
X_train_raw = np.vstack([X_all[:501], X_all[631:]])
y_train     = np.hstack([y_all[:501], y_all[631:]])

print("Train shape:", X_train_raw.shape, "Test shape:", X_test_raw.shape)

# Fit OLS on raw
X_train_ols = sm.add_constant(X_train_raw)
X_test_ols  = sm.add_constant(X_test_raw, has_constant='add')

model = sm.OLS(y_train, X_train_ols).fit()

y_pred_train = model.predict(X_train_ols)
y_pred_test  = model.predict(X_test_ols)

mse_train = mean_squared_error(y_train, y_pred_train)
mse_test  = mean_squared_error(y_test,  y_pred_test)
r2_train  = r2_score(y_train, y_pred_train)
r2_test   = r2_score(y_test,  y_pred_test)

print("\nQ1.1")
print(f"Train MSE: {mse_train:.4f}")
print(f"Test  MSE: {mse_test:.4f}")
print(f"Train R^2: {r2_train:.4f}")
print(f"Test  R^2: {r2_test:.4f}")

# Coefficients
coef = model.params
print("\nCoefficients")
print(coef)

print(model.summary())

#q2.1
feature_names = ['const'] + list(df.columns[:-1])
for name, p in zip(feature_names, model.pvalues):
    print(f"{name}: {p:.4e}")

#q2.3

print("q2.3")
# standardization
def standardize(X_train, X_test):
    mu = X_train.mean(axis=0, keepdims=True)
    sigma = X_train.std(axis=0, keepdims=True)
    X_train_std = (X_train - mu) / sigma
    X_test_std  = (X_test - mu) / sigma
    return X_train_std, X_test_std, mu, sigma

X_train_std, X_test_std, mu, sigma = standardize(X_train_raw, X_test_raw)

X_train_std_ols = sm.add_constant(X_train_std)
model_std = sm.OLS(y_train, X_train_std_ols).fit()
print(model_std.summary())

feature_names = ['const'] + list(df.columns[:-1])
for name, p in zip(feature_names, model_std.pvalues):
    print(f"{name}: {p:.4e}")

#q2.5
X_train_log = np.log1p(X_train_raw)
X_test_log  = np.log1p(X_test_raw)

X_train_log_ols = sm.add_constant(X_train_log, has_constant='add')


model_log = sm.OLS(y_train, X_train_log_ols).fit()


print(model_log.summary())


feature_names = ['const'] + list(df.columns[:-1])
print("\np-values after Log Transformation")
for name, p in zip(feature_names, model_log.pvalues):
    print(f"{name}: {p:.4e}")
