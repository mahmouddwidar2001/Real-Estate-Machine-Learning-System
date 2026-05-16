"""
=============================================================
 src/feature_engineering.py
 Real Estate ML Project — Feature Engineering Module
=============================================================
 Purpose : Create informative features from raw columns.
           Called after preprocessing, before model training.
           Centralised here so notebooks + app use same code.
=============================================================
"""

import pandas as pd
import numpy as np
from pathlib import Path


# ── 1. DATE FEATURES ─────────────────────────────────────────────────────────
def extract_date_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Decompose `date` into numeric components and drop the original.

    New columns
    -----------
    sale_year   : int  — year of sale (e.g. 2014)
    sale_month  : int  — month of sale (1–12)
    sale_quarter: int  — quarter of sale (1–4)

    WHY: Raw datetime is unusable by most ML models. Year separates
    market cycles; month captures seasonal demand patterns (spring
    buying season, year-end slowdown). Quarter is a softer version
    that reduces noise for small datasets.
    """
    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        df["date"] = pd.to_datetime(df["date"])

    df["sale_year"]    = df["date"].dt.year
    df["sale_month"]   = df["date"].dt.month
    df["sale_quarter"] = df["date"].dt.quarter
    df = df.drop(columns=["date"])
    print("[feat]  Extracted date → sale_year, sale_month, sale_quarter")
    return df


# ── 2. RENOVATION FLAG ────────────────────────────────────────────────────────
def add_renovation_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer renovation-related features from `yr_renovated`.

    New columns
    -----------
    is_renovated     : int (0/1) — was the house ever renovated?
    years_since_renov: int — years between renovation and sale year
                        (0 if never renovated)

    WHY: yr_renovated=0 encodes "never", not year 0. Treating it
    numerically would create a ~2,000-year phantom gap. Splitting
    into a binary flag + a time-delta cleanly separates the
    "has it been renovated?" signal from "how recently?".
    """
    df["is_renovated"] = (df["yr_renovated"] > 0).astype(int)

    sale_yr = df.get("sale_year", pd.Timestamp("today").year)
    df["years_since_renov"] = np.where(
        df["yr_renovated"] > 0,
        sale_yr - df["yr_renovated"],
        0
    )
    print("[feat]  Engineered is_renovated, years_since_renov")
    return df


# ── 3. PROPERTY AGE ──────────────────────────────────────────────────────────
def add_age_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the age of the property at time of sale.

    New column
    ----------
    property_age : int — sale_year minus yr_built

    WHY: Raw yr_built encodes a calendar year; models prefer
    relative distance. Older properties typically sell at a discount
    unless they are heritage/luxury, which the model can capture
    through interaction with condition and renovation status.
    """
    sale_yr = df.get("sale_year", 2014)
    df["property_age"] = sale_yr - df["yr_built"]
    # Guard against rare negative values (data entry where yr_built > sale year)
    df["property_age"] = df["property_age"].clip(lower=0)
    print("[feat]  Engineered property_age")
    return df


# ── 4. SPACE EFFICIENCY RATIOS ────────────────────────────────────────────────
def add_space_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive ratio features that capture how a property uses its space.

    New columns
    -----------
    basement_ratio  : sqft_basement / sqft_living  (0 if no basement)
    above_ratio     : sqft_above / sqft_living
    lot_density     : sqft_living / sqft_lot  (how built-up the lot is)

    WHY: Raw square footages are correlated with each other and with
    price, but ratios encode architectural style and density independent
    of absolute size — a penthouse and a mansion can have similar
    above_ratio even at vastly different scales. Ratios often add
    signal orthogonal to the raw sizes.
    """
    df["basement_ratio"] = (df["sqft_basement"] / df["sqft_living"]).round(4)
    df["above_ratio"]    = (df["sqft_above"]    / df["sqft_living"]).round(4)
    df["lot_density"]    = (df["sqft_living"]   / df["sqft_lot"].replace(0, np.nan)).round(6)
    df["lot_density"]    = df["lot_density"].fillna(0)
    print("[feat]  Engineered basement_ratio, above_ratio, lot_density")
    return df


# ── 5. PRICE-TIER TARGET ENCODING PREP ───────────────────────────────────────
def add_price_tier(df: pd.DataFrame) -> pd.DataFrame:
    """
    Bin `price` into 3 ordinal tiers for the classification task.

    Tiers (based on quantiles, not arbitrary round numbers)
    -------------------------------------------------------
    0 — Budget   : price < 33rd percentile
    1 — Mid-range: 33rd ≤ price < 67th percentile
    2 — Premium  : price ≥ 67th percentile

    WHY: Quantile-based bins ensure balanced classes, which is
    critical for classification accuracy metrics to be meaningful.
    Hard-coded dollar thresholds would create heavily imbalanced
    classes as the market shifts over time.
    """
    q33 = df["price"].quantile(0.33)
    q67 = df["price"].quantile(0.67)
    df["price_tier"] = pd.cut(
        df["price"],
        bins=[-np.inf, q33, q67, np.inf],
        labels=[0, 1, 2]
    ).astype(int)
    counts = df["price_tier"].value_counts().sort_index()
    print(f"[feat]  price_tier distribution: {counts.to_dict()}")
    return df


# ── 6. CITY TARGET ENCODING (MEAN PRICE) ─────────────────────────────────────
def add_city_mean_price(df: pd.DataFrame, city_means: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """
    Replace the `city` string column with its mean sale price.

    WHY: One-hot encoding 44 cities would add 44 sparse columns and
    risk overfitting. Target (mean) encoding collapses city into a
    single dense numeric feature that directly captures the price
    premium or discount associated with each location.

    NOTE: In production, city_means should be fit on train set only
    and passed in when transforming the test set (to avoid leakage).

    Parameters
    ----------
    df         : dataframe containing a `city` column
    city_means : pre-computed mapping {city: mean_price}.
                 If None, computed from `df` itself.

    Returns
    -------
    (df_transformed, city_means_dict)
    """
    if city_means is None:
        city_means = df.groupby("city")["price"].mean().to_dict()

    overall_mean = df["price"].mean()
    df["city_mean_price"] = df["city"].map(city_means).fillna(overall_mean)
    df = df.drop(columns=["city"])
    print(f"[feat]  Target-encoded 'city' → 'city_mean_price'  ({len(city_means)} cities)")
    return df, city_means


# ── 7. STATEZIP SIMPLIFICATION ────────────────────────────────────────────────
def encode_statezip(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract the numeric ZIP code from `statezip` (format: 'WA 98001').

    WHY: The 'WA ' prefix is constant — only the 5-digit ZIP carries
    signal. ZIP code as an integer lets tree models split on geo-clusters
    without requiring one-hot encoding.
    """
    if "statezip" in df.columns:
        df["zipcode"] = df["statezip"].str.extract(r"(\d{5})").astype(float)
        df = df.drop(columns=["statezip"])
        print("[feat]  Extracted zipcode from statezip")
    return df


# ── MASTER FUNCTION ───────────────────────────────────────────────────────────
def run_feature_engineering(
    df: pd.DataFrame,
    city_means: dict | None = None,
    add_target_tier: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """
    Run the full feature-engineering pipeline.

    Parameters
    ----------
    df              : cleaned dataframe (output of preprocessing)
    city_means      : pass pre-fitted city encoding to avoid leakage
    add_target_tier : whether to add price_tier (set False for inference)

    Returns
    -------
    (df_engineered, city_means_dict)
    """
    print("\n" + "=" * 55)
    print(" FEATURE ENGINEERING PIPELINE")
    print("=" * 55)

    df = extract_date_features(df)
    df = add_renovation_features(df)
    df = add_age_features(df)
    df = add_space_ratios(df)
    df = encode_statezip(df)
    df, city_means = add_city_mean_price(df, city_means)

    if add_target_tier:
        df = add_price_tier(df)

    print(f"\n[done]  Shape after feature engineering: {df.shape}")
    print(f"        Final columns: {list(df.columns)}")
    print("=" * 55 + "\n")
    return df, city_means


# ── QUICK SELF-TEST ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.append(".")
    from src.data_preprocessing import run_preprocessing

    df_clean = run_preprocessing(save=False)
    df_eng, city_map = run_feature_engineering(df_clean)
    print(df_eng.head(3).to_string())
