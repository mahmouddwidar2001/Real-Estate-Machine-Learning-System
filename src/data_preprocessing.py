"""
=============================================================
 src/data_preprocessing.py
 Real Estate ML Project — Data Preprocessing Module
=============================================================
 Purpose : All data-cleaning and preprocessing logic lives
           here so every notebook and the Streamlit app
           share identical transformations (no drift).
=============================================================
"""

import pandas as pd
import numpy as np
from pathlib import Path


# ── CONSTANTS ─────────────────────────────────────────────────────────────────
RAW_DATA_PATH       = Path("data/raw/house_sales.csv")
PROCESSED_DATA_PATH = Path("data/processed/cleaned_data.csv")

# Columns with zero variance across the whole dataset → provide no signal
ZERO_VARIANCE_COLS = ["country"]

# Too high-cardinality for direct encoding; location captured via `city`
HIGH_CARDINALITY_COLS = ["street"]

# Quantile cap for sqft_lot to suppress extreme outliers
LOT_CAP_QUANTILE = 0.99


# ── STEP 1 : LOAD ─────────────────────────────────────────────────────────────
def load_raw_data(path: str | Path = RAW_DATA_PATH) -> pd.DataFrame:
    """
    Load the raw CSV and parse the date column.

    Returns
    -------
    pd.DataFrame
        Raw dataframe with `date` cast to datetime.
    """
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    print(f"[load]  Loaded {len(df):,} rows × {df.shape[1]} cols from '{path}'")
    return df


# ── STEP 2 : REMOVE INVALID ROWS ─────────────────────────────────────────────
def remove_invalid_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop rows where `price` ≤ 0 (data-entry errors / filler rows).

    WHY: A model trained on zero-price houses learns incorrect patterns
    and a single zero can dominate loss functions that use squared error.
    """
    before = len(df)
    df = df[df["price"] > 0].copy()
    dropped = before - len(df)
    print(f"[clean] Removed {dropped} rows with price ≤ 0  →  {len(df):,} rows remain")
    return df


# ── STEP 3 : FIX ZERO BEDROOMS / BATHROOMS ───────────────────────────────────
def fix_zero_rooms(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replace 0-bedroom and 0-bathroom entries with the column median.

    WHY: A house cannot have 0 bedrooms or bathrooms; these are almost
    certainly data-entry errors. Median is robust to the skew in these
    columns and preserves the overall distribution.
    """
    for col in ["bedrooms", "bathrooms"]:
        n_zeros = (df[col] == 0).sum()
        if n_zeros > 0:
            median_val = df[col][df[col] > 0].median()
            df[col] = df[col].replace(0, median_val)
            print(f"[fix]   Replaced {n_zeros} zero(s) in '{col}' with median={median_val:.1f}")
    return df


# ── STEP 4 : HANDLE OUTLIERS IN sqft_lot ─────────────────────────────────────
def cap_sqft_lot(df: pd.DataFrame, quantile: float = LOT_CAP_QUANTILE) -> pd.DataFrame:
    """
    Winsorise `sqft_lot` at the given upper quantile.

    WHY: The 99th-pct cap preserves real large lots while preventing one
    24-acre parcel from dominating distance-based or linear models.
    Winsorising is preferred over dropping so we keep the row's other info.
    """
    cap_val = df["sqft_lot"].quantile(quantile)
    n_capped = (df["sqft_lot"] > cap_val).sum()
    df["sqft_lot"] = df["sqft_lot"].clip(upper=cap_val)
    print(f"[cap]   Capped {n_capped} sqft_lot values above {cap_val:,.0f} (p{int(quantile*100)})")
    return df


# ── STEP 5 : DROP USELESS COLUMNS ────────────────────────────────────────────
def drop_useless_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove zero-variance and hyper-high-cardinality columns.

    WHY: `country` = 'USA' for every row → contributes nothing.
    `street` has ~4,500 near-unique values → cannot be encoded
    without severe overfitting; location signal is captured by `city`.
    """
    cols_to_drop = [c for c in ZERO_VARIANCE_COLS + HIGH_CARDINALITY_COLS if c in df.columns]
    df = df.drop(columns=cols_to_drop)
    print(f"[drop]  Removed columns: {cols_to_drop}")
    return df


# ── STEP 6 : LOG-TRANSFORM PRICE ─────────────────────────────────────────────
def add_log_price(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add `log_price` = log1p(price) as an additional target column.

    WHY: Price is right-skewed (mean >> median). Linear regression assumes
    a normally distributed target; log-transforming compresses the upper
    tail and dramatically improves model fit and residual behaviour.
    We keep original `price` for interpretability.
    """
    df["log_price"] = np.log1p(df["price"])
    print("[feat]  Added 'log_price' column")
    return df


# ── MASTER FUNCTION ───────────────────────────────────────────────────────────
def run_preprocessing(
    input_path:  str | Path = RAW_DATA_PATH,
    output_path: str | Path = PROCESSED_DATA_PATH,
    save: bool = True,
) -> pd.DataFrame:
    """
    Execute the full cleaning pipeline and optionally save the result.

    Pipeline order
    --------------
    1. Load raw data
    2. Remove rows with price ≤ 0
    3. Fix zero bedrooms / bathrooms
    4. Cap sqft_lot outliers
    5. Drop useless columns
    6. Add log_price

    Parameters
    ----------
    input_path  : path to raw CSV
    output_path : where to write the cleaned CSV
    save        : if True, write cleaned CSV to output_path

    Returns
    -------
    pd.DataFrame  clean, analysis-ready dataframe
    """
    print("\n" + "=" * 55)
    print(" DATA PREPROCESSING PIPELINE")
    print("=" * 55)

    df = load_raw_data(input_path)
    df = remove_invalid_rows(df)
    df = fix_zero_rooms(df)
    df = cap_sqft_lot(df)
    df = drop_useless_columns(df)
    df = add_log_price(df)

    print(f"\n[done]  Final shape: {df.shape[0]:,} rows × {df.shape[1]} cols")

    if save:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"[save]  Cleaned data saved → '{output_path}'")

    print("=" * 55 + "\n")
    return df


# ── QUICK SELF-TEST ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    df_clean = run_preprocessing()
    print(df_clean.head(3).to_string())
