"""
=============================================================
 src/predict.py
 Real Estate ML Project — Inference / Prediction Module
=============================================================
 Purpose : Load trained models and make predictions on new
           single-row inputs (used by Streamlit app).
           Also provides a human-readable LLM-style explanation.
=============================================================
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path


MODELS_DIR = Path("models")

TIER_LABELS = {0: "Budget 🏚", 1: "Mid-Range 🏠", 2: "Premium 🏡"}
TIER_COLORS = {0: "#e74c3c",  1: "#f39c12",      2: "#27ae60"}


# ── LOADERS ───────────────────────────────────────────────────────────────────
def load_models() -> dict:
    """
    Load all saved models and their feature lists.
    Returns a dict with keys: regressor, classifier, kmeans, kmeans_scaler,
    regressor_features, classifier_features.
    """
    models = {}
    for name, path in [
        ("regressor",           "models/regressor.joblib"),
        ("regressor_features",  "models/regressor_features.joblib"),
        ("classifier",          "models/classifier.joblib"),
        ("classifier_features", "models/classifier_features.joblib"),
        ("kmeans",              "models/kmeans.joblib"),
        ("kmeans_scaler",       "models/kmeans_scaler.joblib"),
    ]:
        p = Path(path)
        if p.exists():
            models[name] = joblib.load(p)
        else:
            models[name] = None
            print(f"[warn] {path} not found — train models first (main.py)")
    return models


# ── FEATURE PREPARATION ───────────────────────────────────────────────────────
def prepare_input(raw_input: dict, feature_list: list[str]) -> pd.DataFrame:
    """
    Convert a flat dict of house attributes into a model-ready row.

    Parameters
    ----------
    raw_input    : dict of feature_name → value (from Streamlit widgets)
    feature_list : list of feature names the model expects (in order)

    Returns
    -------
    pd.DataFrame with exactly one row and columns matching feature_list.
    """
    row = {f: raw_input.get(f, 0) for f in feature_list}
    return pd.DataFrame([row])


# ── PREDICT PRICE ─────────────────────────────────────────────────────────────
def predict_price(raw_input: dict, models: dict) -> dict:
    """
    Predict house price (in dollars) from raw feature input.

    Returns
    -------
    {
        "predicted_price": float,   — dollar amount
        "price_range": (low, high), — ±15% confidence band
    }
    """
    model    = models["regressor"]
    features = models["regressor_features"]

    X = prepare_input(raw_input, features)
    log_pred = model.predict(X)[0]
    price    = np.expm1(log_pred)

    return {
        "predicted_price": round(price, -3),          # round to nearest $1,000
        "price_range":     (round(price * 0.85, -3),
                            round(price * 1.15, -3)),  # ±15% indicative band
    }


# ── PREDICT TIER ──────────────────────────────────────────────────────────────
def predict_tier(raw_input: dict, models: dict) -> dict:
    """
    Predict the price tier (Budget / Mid-Range / Premium).

    Returns
    -------
    {
        "tier_code":  int,   — 0, 1, or 2
        "tier_label": str,   — human-readable label
        "probabilities": dict — {label: probability}
    }
    """
    model    = models["classifier"]
    features = models["classifier_features"]

    X = prepare_input(raw_input, features)
    tier_code = int(model.predict(X)[0])

    probs = {}
    if hasattr(model, "predict_proba"):
        p = model.predict_proba(X)[0]
        probs = {TIER_LABELS[i]: round(float(p[i]), 3) for i in range(3)}

    return {
        "tier_code":     tier_code,
        "tier_label":    TIER_LABELS[tier_code],
        "probabilities": probs,
    }


# ── PREDICT CLUSTER ───────────────────────────────────────────────────────────
CLUSTER_FEATURES = [
    "sqft_living", "bedrooms", "bathrooms", "condition",
    "view", "waterfront", "city_mean_price", "property_age",
]

CLUSTER_DESCRIPTIONS = {
    0: "Compact Urban",
    1: "Suburban Family",
    2: "Luxury / Waterfront",
    3: "Spacious Rural",
}


def predict_cluster(raw_input: dict, models: dict) -> dict:
    """
    Assign the property to a market cluster.

    Returns
    -------
    {
        "cluster_id":   int,
        "cluster_name": str,
    }
    """
    kmeans  = models["kmeans"]
    scaler  = models["kmeans_scaler"]

    X = pd.DataFrame([{f: raw_input.get(f, 0) for f in CLUSTER_FEATURES}])
    X_scaled = scaler.transform(X)
    cluster_id = int(kmeans.predict(X_scaled)[0])

    return {
        "cluster_id":   cluster_id,
        "cluster_name": CLUSTER_DESCRIPTIONS.get(cluster_id, f"Cluster {cluster_id}"),
    }


# ── HUMAN-READABLE EXPLANATION ────────────────────────────────────────────────
def generate_explanation(raw_input: dict, price_result: dict, tier_result: dict) -> str:
    """
    Generate a plain-English explanation of the prediction.

    This is a rule-based template explanation.
    For LLM-powered explanations, replace this with an Anthropic API call.
    """
    price  = price_result["predicted_price"]
    lo, hi = price_result["price_range"]
    tier   = tier_result["tier_label"]

    sqft    = raw_input.get("sqft_living", 0)
    beds    = int(raw_input.get("bedrooms", 0))
    baths   = raw_input.get("bathrooms", 0)
    age     = raw_input.get("property_age", 0)
    cond    = raw_input.get("condition", 3)
    renov   = raw_input.get("is_renovated", 0)
    water   = raw_input.get("waterfront", 0)

    cond_map  = {1: "poor", 2: "fair", 3: "average", 4: "good", 5: "excellent"}
    cond_str  = cond_map.get(int(cond), "average")
    renov_str = "has been renovated" if renov else "has not been renovated"
    water_str = "has waterfront access" if water else "is not waterfront"

    explanation = (
        f"Based on the provided features, this {sqft:,} sq ft property with "
        f"{beds} bedroom(s) and {baths} bathroom(s) is estimated to be worth "
        f"**${price:,.0f}** (range: ${lo:,.0f} – ${hi:,.0f}).\n\n"
        f"It falls in the **{tier}** category. "
        f"The property is approximately {int(age)} years old, is in **{cond_str}** condition, "
        f"{renov_str}, and {water_str}.\n\n"
        f"Key price drivers for this property likely include its living area "
        f"({sqft:,} sq ft), location value, and condition rating of {int(cond)}/5."
    )
    return explanation


# ── FULL PREDICTION PIPELINE ──────────────────────────────────────────────────
def full_predict(raw_input: dict, models: dict) -> dict:
    """
    Run all three predictions and return a unified result dict.

    Parameters
    ----------
    raw_input : dict of engineered features (post feature_engineering)
    models    : loaded models dict from load_models()

    Returns
    -------
    Combined dict with price, tier, cluster, and explanation.
    """
    price_result   = predict_price(raw_input, models)
    tier_result    = predict_tier(raw_input, models)
    cluster_result = predict_cluster(raw_input, models)
    explanation    = generate_explanation(raw_input, price_result, tier_result)

    return {
        **price_result,
        **tier_result,
        **cluster_result,
        "explanation": explanation,
    }


# ── QUICK TEST ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    sample = {
        "bedrooms": 3, "bathrooms": 2.0, "sqft_living": 1800,
        "sqft_lot": 7500, "floors": 1.0, "waterfront": 0,
        "view": 0, "condition": 3, "sqft_above": 1800,
        "sqft_basement": 0, "yr_built": 1985, "property_age": 29,
        "is_renovated": 0, "years_since_renov": 0,
        "basement_ratio": 0.0, "above_ratio": 1.0, "lot_density": 0.24,
        "sale_year": 2014, "sale_month": 5, "sale_quarter": 2,
        "city_mean_price": 530000.0, "zipcode": 98052.0,
    }
    models = load_models()
    result = full_predict(sample, models)
    for k, v in result.items():
        if k != "explanation":
            print(f"  {k}: {v}")
    print(f"\n  Explanation:\n{result['explanation']}")
