"""
=============================================================
 src/train_models.py
 Real Estate ML Project — Model Training Module
=============================================================
 Purpose : Train, evaluate, and persist models for:
           - Clustering   (KMeans)
           - Classification (price tier: budget/mid/premium)
           - Regression   (price prediction)
=============================================================
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from sklearn.cluster         import KMeans
from sklearn.preprocessing   import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model    import LinearRegression, LogisticRegression
from sklearn.ensemble        import RandomForestClassifier, RandomForestRegressor
from sklearn.ensemble        import GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.metrics         import (
    silhouette_score,
    accuracy_score, f1_score, classification_report,
    mean_absolute_error, mean_squared_error, r2_score,
)

MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

# ── FEATURE SETS ──────────────────────────────────────────────────────────────
# Core numeric features used across all models
BASE_FEATURES = [
    "bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors",
    "waterfront", "view", "condition", "sqft_above", "sqft_basement",
    "yr_built", "property_age", "is_renovated", "years_since_renov",
    "basement_ratio", "above_ratio", "lot_density",
    "sale_year", "sale_month", "sale_quarter",
    "city_mean_price", "zipcode",
]

CLUSTER_FEATURES = [
    "sqft_living", "bedrooms", "bathrooms", "condition",
    "view", "waterfront", "city_mean_price", "property_age",
]


# ══════════════════════════════════════════════════════════════════════════════
# 1.  CLUSTERING
# ══════════════════════════════════════════════════════════════════════════════
def train_kmeans(
    df: pd.DataFrame,
    n_clusters: int = 4,
    features: list[str] = CLUSTER_FEATURES,
    save: bool = True,
) -> tuple[KMeans, StandardScaler, pd.Series]:
    """
    Fit a KMeans model on the given feature set.

    Steps
    -----
    1. Scale features (KMeans is distance-based → scale matters)
    2. Fit KMeans with k-means++ initialisation
    3. Evaluate with silhouette score
    4. Assign cluster labels back to df

    Returns
    -------
    (kmeans_model, scaler, cluster_labels)
    """
    print("\n── CLUSTERING ──────────────────────────────────────")
    X = df[features].copy().fillna(0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=n_clusters, init="k-means++", n_init=10, random_state=42)
    labels = kmeans.fit_predict(X_scaled)

    sil = silhouette_score(X_scaled, labels)
    inertia = kmeans.inertia_

    print(f"  k = {n_clusters}  |  Silhouette = {sil:.4f}  |  Inertia = {inertia:,.0f}")
    print(f"  Cluster sizes: {pd.Series(labels).value_counts().sort_index().to_dict()}")

    if save:
        joblib.dump(kmeans, MODELS_DIR / "kmeans.joblib")
        joblib.dump(scaler, MODELS_DIR / "kmeans_scaler.joblib")
        print(f"  Saved → models/kmeans.joblib, models/kmeans_scaler.joblib")

    return kmeans, scaler, pd.Series(labels, index=df.index, name="cluster")


def find_optimal_k(df: pd.DataFrame, k_range: range = range(2, 9),
                   features: list[str] = CLUSTER_FEATURES) -> pd.DataFrame:
    """
    Compute inertia and silhouette score for each k.
    Returns a DataFrame for plotting the elbow + silhouette curves.
    """
    X = StandardScaler().fit_transform(df[features].fillna(0))
    results = []
    for k in k_range:
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
        labels = km.fit_predict(X)
        sil = silhouette_score(X, labels) if k > 1 else 0
        results.append({"k": k, "inertia": km.inertia_, "silhouette": sil})
    return pd.DataFrame(results)


# ══════════════════════════════════════════════════════════════════════════════
# 2.  CLASSIFICATION  (predict price_tier: 0 / 1 / 2)
# ══════════════════════════════════════════════════════════════════════════════
def train_classifiers(
    df: pd.DataFrame,
    features: list[str] = BASE_FEATURES,
    target: str = "price_tier",
    test_size: float = 0.2,
    save: bool = True,
) -> dict:
    """
    Train and compare multiple classifiers. Saves the best model.

    Models compared
    ---------------
    - Logistic Regression  (baseline linear model)
    - Random Forest        (ensemble, handles non-linearity)
    - Gradient Boosting    (sequential ensemble, usually strongest)

    Metric: weighted F1-score (handles class imbalance fairly).

    Returns
    -------
    dict with results and best model
    """
    print("\n── CLASSIFICATION ─────────────────────────────────")
    available = [f for f in features if f in df.columns]
    X = df[available].fillna(0)
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=42
    )
    print(f"  Train: {len(X_train):,}  |  Test: {len(X_test):,}")

    candidates = {
        "LogisticRegression":  LogisticRegression(max_iter=1000, random_state=42),
        "RandomForest":        RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
        "GradientBoosting":    GradientBoostingClassifier(n_estimators=200, random_state=42),
    }

    results = {}
    best_score, best_name, best_model = -1, None, None

    for name, model in candidates.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        f1  = f1_score(y_test, preds, average="weighted")
        results[name] = {"accuracy": acc, "f1_weighted": f1, "model": model}
        print(f"  {name:<25}  acc={acc:.4f}  f1={f1:.4f}")
        if f1 > best_score:
            best_score, best_name, best_model = f1, name, model

    print(f"\n  🏆 Best: {best_name}  (f1={best_score:.4f})")
    print("\n" + classification_report(y_test, best_model.predict(X_test),
                                       target_names=["Budget","Mid-range","Premium"]))

    if save:
        joblib.dump(best_model,                     MODELS_DIR / "classifier.joblib")
        joblib.dump(available,                      MODELS_DIR / "classifier_features.joblib")
        print(f"  Saved → models/classifier.joblib")

    results["best"] = {"name": best_name, "model": best_model,
                       "features": available, "score": best_score}
    results["X_test"]  = X_test
    results["y_test"]  = y_test
    return results


# ══════════════════════════════════════════════════════════════════════════════
# 3.  REGRESSION  (predict price)
# ══════════════════════════════════════════════════════════════════════════════
def train_regressors(
    df: pd.DataFrame,
    features: list[str] = BASE_FEATURES,
    target: str = "log_price",       # train on log_price, convert predictions back
    test_size: float = 0.2,
    save: bool = True,
) -> dict:
    """
    Train and compare regression models for price prediction.

    Models compared
    ---------------
    - Linear Regression   (interpretable baseline)
    - Random Forest       (captures non-linear interactions)
    - Gradient Boosting   (typically best for tabular regression)

    Target
    ------
    We train on `log_price` to normalise the skewed distribution.
    Predictions are exponentiated (np.expm1) before reporting RMSE/MAE
    in original dollar units.

    Metrics
    -------
    RMSE : penalises large errors heavily → good for real estate
           where a $100k miss is much worse than a $10k miss
    MAE  : average absolute dollar error → intuitive to explain
    R²   : proportion of variance explained (0–1, higher is better)

    Returns
    -------
    dict with results and best model
    """
    print("\n── REGRESSION ─────────────────────────────────────")
    available = [f for f in features if f in df.columns]
    X = df[available].fillna(0)
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
    print(f"  Train: {len(X_train):,}  |  Test: {len(X_test):,}  |  Target: {target}")

    candidates = {
        "LinearRegression": LinearRegression(),
        "RandomForest":     RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(n_estimators=200, random_state=42),
    }

    results = {}
    best_rmse, best_name, best_model = np.inf, None, None

    for name, model in candidates.items():
        model.fit(X_train, y_train)
        preds_log = model.predict(X_test)

        # Convert log-price predictions back to dollar price
        preds_price = np.expm1(preds_log)
        true_price  = np.expm1(y_test)

        rmse = np.sqrt(mean_squared_error(true_price, preds_price))
        mae  = mean_absolute_error(true_price, preds_price)
        r2   = r2_score(y_test, preds_log)          # R² on log scale

        results[name] = {"rmse": rmse, "mae": mae, "r2": r2, "model": model}
        print(f"  {name:<22}  RMSE=${rmse:>10,.0f}  MAE=${mae:>9,.0f}  R²={r2:.4f}")

        if rmse < best_rmse:
            best_rmse, best_name, best_model = rmse, name, model

    print(f"\n  🏆 Best: {best_name}  (RMSE=${best_rmse:,.0f})")

    if save:
        joblib.dump(best_model,  MODELS_DIR / "regressor.joblib")
        joblib.dump(available,   MODELS_DIR / "regressor_features.joblib")
        print(f"  Saved → models/regressor.joblib")

    results["best"] = {"name": best_name, "model": best_model,
                       "features": available, "rmse": best_rmse}
    results["X_test"]  = X_test
    results["y_test"]  = y_test
    return results


# ── FEATURE IMPORTANCE HELPER ─────────────────────────────────────────────────
def get_feature_importance(model, feature_names: list[str]) -> pd.DataFrame:
    """
    Extract feature importances for tree-based models.
    Returns a sorted DataFrame for easy plotting.
    """
    if not hasattr(model, "feature_importances_"):
        raise ValueError("Model does not expose feature_importances_")
    imp = pd.DataFrame({
        "feature":    feature_names,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    return imp


# ── QUICK SELF-TEST ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.append(".")
    from src.data_preprocessing import run_preprocessing
    from src.feature_engineering import run_feature_engineering

    df = run_preprocessing(save=False)
    df, _  = run_feature_engineering(df)

    # Clustering
    km, scaler, labels = train_kmeans(df, n_clusters=4)

    # Classification
    df["cluster"] = labels
    clf_results = train_classifiers(df)

    # Regression
    reg_results = train_regressors(df)
