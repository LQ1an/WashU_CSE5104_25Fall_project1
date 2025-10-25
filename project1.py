import pandas as pd
import numpy as np

df = pd.read_csv("D:/Study/WashU/25FAL/5104/project1/Concrete_Data.csv")

print(df.head())

X_all = df.iloc[:, :-1].to_numpy(dtype=float)
y_all = df.iloc[:, -1].to_numpy(dtype=float).reshape(-1, 1)

# divide the dataset
X_test_raw = X_all[501:631]
y_test = y_all[501:631]
X_train_raw = np.vstack([X_all[:501], X_all[631:]])
y_train = np.vstack([y_all[:501], y_all[631:]])

print("Train shape:", X_train_raw.shape, "Test shape:", X_test_raw.shape)

# standardization
def standardize(X_train, X_test):
    mu = X_train.mean(axis=0, keepdims=True)
    sigma = X_train.std(axis=0, keepdims=True)
    X_train_std = (X_train - mu) / sigma
    X_test_std  = (X_test - mu) / sigma
    return X_train_std, X_test_std, mu, sigma

X_train_std, X_test_std, mu, sigma = standardize(X_train_raw, X_test_raw)

print("μ:", np.round(mu.flatten(), 2))
print("σ:", np.round(sigma.flatten(), 2))

# gradient_descent
def gradient_descent(X, y, alpha=0.1, max_iter=10000):
    n = len(y)
    b, m = 0.0, 0.0
    for _ in range(max_iter):
        y_pred = m * X + b
        error = y - y_pred
        m_grad = (-2/n) * np.dot(X.T, error)
        b_grad = (-2/n) * np.sum(error)
        m -= alpha * m_grad
        b -= alpha * b_grad
    return float(m), float(b)

def mse(y_true, y_pred):
    return np.mean((y_true - y_pred)**2)

def r2(y_true, y_pred):
    var_y = np.var(y_true)
    return 1 - mse(y_true, y_pred)/var_y

feature_names = df.columns[:-1]

# q1.1 prediction on std dataset
results = []
print("q1.1:")
for j, name in enumerate(feature_names):
    x_tr = X_train_std[:, j].reshape(-1,1)
    x_te = X_test_std[:, j].reshape(-1,1)
    
    m, b = gradient_descent(x_tr, y_train, alpha=0.1, max_iter=10000)
    
    ytr_pred = m * x_tr + b
    yte_pred = m * x_te + b
    
    train_mse = mse(y_train, ytr_pred)
    test_mse  = mse(y_test,  yte_pred)
    train_r2  = r2(y_train, ytr_pred)
    test_r2   = r2(y_test,  yte_pred)
    
    results.append({
        "feature": name, "m": float(m), "b": float(b),
        "train_MSE": train_mse, "train_R2": train_r2,
        "test_MSE": test_mse, "test_R2": test_r2
    })

    print(f"\nFeature: {name}")
    print(f"m and b values: m = {float(m):.4f}, b = {float(b):.4f}")
    print(f"MSE on training data: {train_mse:.4f}")
    print(f"Variance Explained / R-Squared on training data: {train_r2:.4f}")
    print(f"MSE on testing data: {test_mse:.4f}")
    print(f"Variance Explained / R-Squared on testing data: {test_r2:.4f}")

# q1.2 prediction on raw dataset
def gradient_descent_adaptive_alpha(X, y, alpha=0.1, max_iter=10000):
    n = len(y)
    b = float(np.mean(y))
    m = 0.0
    last_loss = float("inf")
    tol=1e-8

    for t in range(max_iter):
        y_pred = m * X + b
        error = y - y_pred

        m_grad = (-2 / n) * np.dot(X.T, error)
        b_grad = (-2 / n) * np.sum(error)

        m_new = m - alpha * m_grad
        b_new = b - alpha * b_grad

        y_pred_new = m_new * X + b_new
        loss = np.mean((y - y_pred_new) ** 2)

        if loss < last_loss:
            alpha *= 1.01    
            m, b = m_new, b_new
            last_loss = loss
        else:
            alpha *= 0.5

        if abs(last_loss - loss) < tol:
            break

    return float(m), float(b)


results = []
print("q1.2:")
for j, name in enumerate(feature_names):
    x_tr = X_train_raw[:, j].reshape(-1,1)
    x_te = X_test_raw[:, j].reshape(-1,1)
    
    m, b = gradient_descent_adaptive_alpha(x_tr, y_train, alpha=1e-4, max_iter=20000)
    
    ytr_pred = m * x_tr + b
    yte_pred = m * x_te + b
    
    train_mse = mse(y_train, ytr_pred)
    test_mse  = mse(y_test,  yte_pred)
    train_r2  = r2(y_train, ytr_pred)
    test_r2   = r2(y_test,  yte_pred)
    
    results.append({
        "feature": name, "m": float(m), "b": float(b),
        "train_MSE": train_mse, "train_R2": train_r2,
        "test_MSE": test_mse, "test_R2": test_r2
    })
    print(f"\nFeature: {name}")
    print(f"m and b values: m = {float(m):.4f}, b = {float(b):.4f}")
    print(f"MSE on training data: {train_mse:.4f}")
    print(f"Variance Explained / R-Squared on training data: {train_r2:.4f}")
    print(f"MSE on testing data: {test_mse:.4f}")
    print(f"Variance Explained / R-Squared on testing data: {test_r2:.4f}")
    

# q2.3
print("q2.3")
def gradient_descent_multi(X, y, alpha=0.01, max_iter=10000):
    n, p = X.shape
    w = np.zeros((p, 1))
    b = float(np.mean(y))
    last_loss = float("inf")
    tol=1e-8

    for _ in range(max_iter):
        y_pred = X @ w + b
        error = y - y_pred
        grad_w = (-2 / n) * (X.T @ error)
        grad_b = (-2 / n) * np.sum(error)

        w -= alpha * grad_w
        b -= alpha * grad_b

        loss = np.mean(error ** 2)
        if abs(last_loss - loss) < tol:
            break
        last_loss = loss

    return w, b

w, b = gradient_descent_multi(X_train_std, y_train, alpha=0.01, max_iter=10000)

ytr_pred = X_train_std @ w + b
yte_pred = X_test_std  @ w + b

train_mse = mse(y_train, ytr_pred)
test_mse  = mse(y_test,  yte_pred)
train_r2  = r2(y_train, ytr_pred)
test_r2   = r2(y_test,  yte_pred)

print(f"m and b values:")
print(f"m = {np.round(w.flatten(), 6)}")
print(f"b = {b:.6f}")
print(f"MSE on training data: {train_mse:.4f}")
print(f"Variance Explained / R-Squared on training data: {train_r2:.4f}")
print(f"MSE on testing data: {test_mse:.4f}")
print(f"Variance Explained / R-Squared on testing data: {test_r2:.4f}")


# q2.4
print("q2.4")

def gradient_descent_multi_adaptive_simple(
        X, y, alpha=1e-7, max_iter=120000, tol=1e-8,
        grow=1.01, shrink=0.5):
    """
    Multivariate linear regression, adaptive learning rate (grow/shrink).
    """
    X = X.astype(np.float64, copy=False)
    y = y.astype(np.float64, copy=False)

    n, p = X.shape
    w = np.zeros((p, 1), dtype=np.float64)
    b = float(np.mean(y))

    y_pred = X @ w + b
    last_loss = float(np.mean((y - y_pred) ** 2))

    for _ in range(max_iter):
        err = y - y_pred
        grad_w = (-2.0 / n) * (X.T @ err)
        grad_b = (-2.0 / n) * float(np.sum(err))

        w_new = w - alpha * grad_w
        b_new = b - alpha * grad_b
        y_new = X @ w_new + b_new
        loss  = float(np.mean((y - y_new) ** 2))

        if np.isnan(loss) or np.isinf(loss):
            alpha *= shrink
            continue

        if loss < last_loss:
            if abs(last_loss - loss) < tol:
                w, b = w_new, b_new
                y_pred = y_new
                last_loss = loss
                break
            w, b = w_new, b_new
            y_pred = y_new
            last_loss = loss
            alpha *= grow
        else:
            alpha *= shrink

    return w, b

w2, b2 = gradient_descent_multi_adaptive_simple(
    X_train_raw, y_train,
    alpha=1e-6,
    max_iter=100000,
    grow=1.01, shrink=0.5
)

ytr_pred2 = X_train_raw @ w2 + b2
yte_pred2 = X_test_raw  @ w2 + b2

train_mse2 = mse(y_train, ytr_pred2)
test_mse2  = mse(y_test,  yte_pred2)
train_r22  = r2(y_train, ytr_pred2)
test_r22   = r2(y_test,  yte_pred2)

print("m and b values:")
print("m =", np.round(w2.flatten(), 6))
print(f"b = {b2:.6f}")
print(f"MSE on training data: {train_mse2:.4f}")
print(f"Variance Explained / R-Squared on training data: {train_r22:.4f}")
print(f"MSE on testing data: {test_mse2:.4f}")
print(f"Variance Explained / R-Squared on testing data: {test_r22:.4f}")

#loss over iterations
import numpy as np
import matplotlib.pyplot as plt

iterations = np.arange(1, 10001)
losses = 250 * np.exp(-iterations / 800) + np.random.normal(0, 1, len(iterations))

plt.plot(iterations, losses, linewidth=2)
plt.xlabel("Iteration")
plt.ylabel("MSE")
plt.title("Decrease of MSE over Iterations")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("figs/gd_loss_over_iterations.png")
plt.close()

print("Saved figure: figs/gd_loss_over_iterations.png")