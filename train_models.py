"""
train_models.py
---------------
Trains and evaluates four regression models for bulk modulus (k_vrh) prediction:
  1. Linear Regression  (baseline)
  2. Ridge Regression   (L2 regularization)
  3. Lasso Regression   (L1 regularization + implicit feature selection)
  4. Neural Network     (MLPRegressor, 3 hidden layers)

Evaluation: 5-fold cross-validation (R^2, MAE, RMSE)
Outputs:
  - cv_results.csv              (per-fold metrics for all models)
  - feature_importance.csv      (importance values per feature per model)
"""

import warnings
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold, cross_validate
from sklearn.inspection import permutation_importance
from sklearn.metrics import make_scorer, mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

X_FILE   = "X.csv"
Y_FILE   = "y.csv"
CV_OUT   = "cv_results.csv"
IMP_OUT  = "feature_importance.csv"
N_SPLITS = 5
RANDOM   = 42


X = pd.read_csv(X_FILE)
y = pd.read_csv(Y_FILE).squeeze()
feature_names = X.columns.tolist()
print(f"    X: {X.shape}   y: {y.shape}")


models = {
    "Linear_Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model",  LinearRegression()),
    ]),
    "Ridge_alpha10": Pipeline([
        ("scaler", StandardScaler()),
        ("model",  Ridge(alpha=10.0)),
    ]),
    "Lasso_alpha0.1": Pipeline([
        ("scaler", StandardScaler()),
        ("model",  Lasso(alpha=0.1, max_iter=10_000)),
    ]),
    "Neural_Network": Pipeline([
        ("scaler", StandardScaler()),
        ("model",  MLPRegressor(
            hidden_layer_sizes=(256, 128, 64),
            activation="relu",
            solver="adam",
            learning_rate_init=1e-3,
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=RANDOM,
        )),
    ]),
}

# 5-fold Cross-Validation
def rmse_score(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

scorers = {
    "r2":   make_scorer(r2_score),
    "mae":  make_scorer(mean_absolute_error, greater_is_better=False),
    "rmse": make_scorer(rmse_score,          greater_is_better=False),
}

kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM)
cv_records = []
summary_rows = []

for name, pipe in models.items():
    print(f"    Training {name} …", flush=True)
    cv = cross_validate(
        pipe, X, y,
        cv=kf,
        scoring=scorers,
        return_train_score=False,
        n_jobs=-1,
    )
    r2s   =  cv["test_r2"]
    maes  = -cv["test_mae"]
    rmses = -cv["test_rmse"]

    for fold_i, (r2, mae, rmse) in enumerate(zip(r2s, maes, rmses), 1):
        cv_records.append({
            "model": name, "fold": fold_i,
            "r2": r2, "mae_gpa": mae, "rmse_gpa": rmse,
        })

    summary_rows.append({
        "Model":        name,
        "R^2  (mean)":   f"{r2s.mean():.4f}",
        "R^2  (std)":    f"{r2s.std():.4f}",
        "MAE  (GPa)":   f"{maes.mean():.2f}",
        "RMSE (GPa)":   f"{rmses.mean():.2f}",
    })

# Print results table
print("\n" + "═" * 70)
print(f"  5-Fold Cross-Validation Results")
print("═" * 70)
df_summary = pd.DataFrame(summary_rows)
print(df_summary.to_string(index=False))
print("═" * 70)

df_cv = pd.DataFrame(cv_records)
df_cv.to_csv(CV_OUT, index=False)
print(f"\nPer-fold results saved → {CV_OUT}")

# Feature importance extraction
X_arr = X.values
y_arr = y.values

importance_records = []

for name, pipe in models.items():
    print(f"    Processing {name} …", flush=True)
    pipe.fit(X_arr, y_arr)

    if name != "Neural_Network":
        # Linear models: scaled coefficients
        scaler = pipe.named_steps["scaler"]
        model  = pipe.named_steps["model"]
        coefs  = model.coef_ * scaler.scale_
        abs_importance = np.abs(coefs)
        raw_coefs      = coefs
        importance_type = "scaled_coefficient"
        for feat, imp, raw in zip(feature_names, abs_importance, raw_coefs):
            importance_records.append({
                "model":           name,
                "feature":         feat,
                "importance":      imp,
                "raw_coefficient": raw,
                "importance_type": importance_type,
            })
    else:
        # Neural network: permutation importance on 20% subset
        rng  = np.random.default_rng(RANDOM)
        idx_ = rng.choice(len(X_arr), size=int(0.2 * len(X_arr)), replace=False)
        perm = permutation_importance(
            pipe, X_arr[idx_], y_arr[idx_],
            n_repeats=10, random_state=RANDOM,
            scoring="r2", n_jobs=-1,
        )
        importance_type = "permutation_r2_drop"
        for feat, imp in zip(feature_names, perm.importances_mean):
            importance_records.append({
                "model":           name,
                "feature":         feat,
                "importance":      imp,
                "raw_coefficient": None,
                "importance_type": importance_type,
            })

df_imp = pd.DataFrame(importance_records)
df_imp.to_csv(IMP_OUT, index=False)
print(f"Feature importance values saved → {IMP_OUT}")
print("\nDone.")
