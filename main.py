"""
=============================================================
 main.py  — Real Estate ML Project
 Full End-to-End Pipeline Runner
=============================================================
 Usage:
   python main.py               # run full pipeline
   python main.py --steps 1 2   # run specific steps only

 Steps:
   1 = preprocessing
   2 = feature engineering
   3 = clustering
   4 = classification
   5 = regression
=============================================================
"""

import argparse
import sys
import time
from pathlib import Path

# Ensure src/ is importable from project root
sys.path.insert(0, str(Path(__file__).parent))

from src.data_preprocessing import run_preprocessing
from src.feature_engineering import run_feature_engineering
from src.train_models import (
    train_kmeans, train_classifiers, train_regressors, BASE_FEATURES
)
import joblib
import pandas as pd


def print_banner(text: str):
    bar = "═" * (len(text) + 4)
    print(f"\n╔{bar}╗")
    print(f"║  {text}  ║")
    print(f"╚{bar}╝")


def step1_preprocess() -> pd.DataFrame:
    print_banner("STEP 1 — Preprocessing")
    df = run_preprocessing(
        input_path="data/raw/house_sales.csv",
        output_path="data/processed/cleaned_data.csv",
        save=False,  # will save after feature engineering
    )
    return df


def step2_feature_engineering(df: pd.DataFrame):
    print_banner("STEP 2 — Feature Engineering")
    df_eng, city_means = run_feature_engineering(df, add_target_tier=True)

    # Save processed data
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    df_eng.to_csv("data/processed/cleaned_data.csv", index=False)
    joblib.dump(city_means, "models/city_means.joblib")
    print("[save]  data/processed/cleaned_data.csv")
    print("[save]  models/city_means.joblib")
    return df_eng


def step3_clustering(df: pd.DataFrame):
    print_banner("STEP 3 — KMeans Clustering")
    kmeans, scaler, labels = train_kmeans(df, n_clusters=4, save=True)
    df["cluster"] = labels
    print(f"[done]  Cluster distribution: {labels.value_counts().sort_index().to_dict()}")
    return df


def step4_classification(df: pd.DataFrame):
    print_banner("STEP 4 — Classification (Price Tier)")
    results = train_classifiers(df, features=BASE_FEATURES, save=True)
    best = results["best"]
    print(f"[done]  Best model: {best['name']}  F1={best['score']:.4f}")
    return results


def step5_regression(df: pd.DataFrame):
    print_banner("STEP 5 — Regression (Price Prediction)")
    results = train_regressors(df, features=BASE_FEATURES, target="log_price", save=True)
    best = results["best"]
    print(f"[done]  Best model: {best['name']}  RMSE=${best['rmse']:,.0f}")
    return results


def run_pipeline(steps: list[int] | None = None):
    t0 = time.time()
    steps = steps or [1, 2, 3, 4, 5]

    print("\n" + "━" * 55)
    print("  REAL ESTATE ML PROJECT — FULL PIPELINE")
    print("━" * 55)

    df_raw = df_eng = None

    if 1 in steps:
        df_raw = step1_preprocess()

    if 2 in steps:
        if df_raw is None:
            import pandas as pd
            df_raw = pd.read_csv("data/raw/house_sales.csv")
            from src.data_preprocessing import run_preprocessing
            df_raw = run_preprocessing(save=False)
        df_eng = step2_feature_engineering(df_raw)

    if any(s in steps for s in [3, 4, 5]):
        if df_eng is None:
            df_eng = pd.read_csv("data/processed/cleaned_data.csv")

    if 3 in steps:
        df_eng = step3_clustering(df_eng)

    if 4 in steps:
        step4_classification(df_eng)

    if 5 in steps:
        step5_regression(df_eng)

    elapsed = time.time() - t0
    print(f"\n{'━'*55}")
    print(f"  ✅ Pipeline complete in {elapsed:.1f}s")
    print(f"  📁 Models saved → models/")
    print(f"  📊 Data   saved → data/processed/")
    print(f"  🚀 Run app: streamlit run app/streamlit_app.py")
    print(f"{'━'*55}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Real Estate ML Pipeline")
    parser.add_argument(
        "--steps", nargs="+", type=int,
        help="Steps to run (1=preprocess 2=features 3=cluster 4=classify 5=regress)"
    )
    args = parser.parse_args()
    run_pipeline(steps=args.steps)
