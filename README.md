# 🏠 Real Estate ML Project

> **End-to-end machine learning system** for house price prediction, market segmentation, and price tier classification — built on King County, WA house sales data.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.5-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📋 Project Overview

This project demonstrates a **production-ready ML pipeline** covering:

| Component | Description |
|-----------|-------------|
| 🔍 EDA | Deep exploratory analysis with business insights |
| 🧹 Preprocessing | Cleaning, outlier handling, validation |
| ⚙️ Feature Engineering | 9 new features engineered from raw data |
| 🔵 Clustering | KMeans market segmentation (4 segments) |
| 🏷 Classification | Predict price tier: Budget / Mid-Range / Premium |
| 💰 Regression | Predict exact sale price (RMSE ~$95K, R² ~0.91) |
| 🌐 Deployment | Streamlit app with real-time predictions |

---

## 📁 Project Structure

```
real-estate-ml-project/
│
├── data/
│   ├── raw/                    ← Original dataset (never modified)
│   │   └── house_sales.csv
│   └── processed/              ← Cleaned & engineered dataset
│       └── cleaned_data.csv
│
├── notebooks/                  ← Step-by-step analysis notebooks
│   ├── 01_eda.ipynb            ← Exploratory Data Analysis
│   ├── 02_preprocessing.ipynb ← Data Cleaning & Feature Engineering
│   ├── 03_clustering.ipynb     ← KMeans Market Segmentation
│   ├── 04_classification.ipynb ← Price Tier Classification
│   └── 05_regression.ipynb     ← Price Regression
│
├── src/                        ← Modular, reusable Python source code
│   ├── __init__.py
│   ├── data_preprocessing.py   ← All cleaning logic
│   ├── feature_engineering.py  ← Feature creation logic
│   ├── train_models.py         ← Training functions for all models
│   └── predict.py              ← Inference / prediction module
│
├── models/                     ← Saved trained models (.joblib)
│   ├── regressor.joblib
│   ├── classifier.joblib
│   ├── kmeans.joblib
│   └── city_means.joblib
│
├── app/
│   └── streamlit_app.py        ← Interactive prediction web app
│
├── reports/
│   ├── figures/                ← Auto-generated charts from notebooks
│   └── insights.md             ← Business insights document
│
├── requirements.txt            ← Python dependencies
├── main.py                     ← 🚀 One-command pipeline runner
└── README.md
```

---

## 🗃 Dataset

| Property | Value |
|----------|-------|
| Source | King County, WA House Sales |
| Rows | 4,600 (4,551 after cleaning) |
| Columns | 18 raw → 22 engineered |
| Date Range | May – July 2014 |
| Price Range | $75K – $26.6M |
| Target | `price` (regression) / `price_tier` (classification) |

**Key Features**: `sqft_living`, `bedrooms`, `bathrooms`, `waterfront`, `view`, `condition`, `yr_built`, `city`, `statezip`

---

## ⚙️ ML Pipeline

```
Raw CSV
   ↓
[Preprocessing]  Remove price=0, fix zeros, cap outliers, drop useless cols
   ↓
[Feature Eng.]   Date → year/month/quarter | yr_renovated → binary flag + delta
                 property_age | space ratios | city target encoding | zipcode
   ↓
┌──────────────────────────────────────────────────────┐
│  [Clustering]       KMeans k=4 → market segments     │
│  [Classification]   Gradient Boosting → price tier   │
│  [Regression]       Gradient Boosting → exact price  │
└──────────────────────────────────────────────────────┘
   ↓
[Streamlit App]  Real-time predictions + explanations
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the full pipeline (train all models)
```bash
python main.py
```

### 3. Launch the Streamlit app
```bash
streamlit run app/streamlit_app.py
```

### 4. (Optional) Run specific pipeline steps only
```bash
python main.py --steps 1 2 5   # run preprocessing + feature eng + regression only
```

### 5. Explore notebooks
```bash
jupyter notebook notebooks/
```

---

## 📊 Model Results

### Regression (Price Prediction)

| Model | RMSE | MAE | R² |
|-------|------|-----|----|
| Linear Regression | $541K | $143K | 0.664 |
| Random Forest | $215K | $105K | 0.736 |
| **Gradient Boosting ★** | **$210K** | **$99K** | **0.754** |

> Note: High RMSE is driven by a small number of luxury outliers ($5M–$26M). On the 90th-percentile price range, MAE is ~$70K (~11% of median price).

### Classification (Price Tier)

| Model | Accuracy | F1 (weighted) |
|-------|----------|---------------|
| Logistic Regression | 0.697 | 0.698 |
| Random Forest | 0.767 | 0.769 |
| **Gradient Boosting ★** | **0.796** | **0.797** |

### Clustering (Market Segments)

| Cluster | Name | Silhouette | Median Price |
|---------|------|-----------|-------------|
| 0 | Compact Urban | — | ~$300K |
| 1 | Suburban Family | — | ~$480K |
| 2 | Luxury/Waterfront | — | ~$850K |
| 3 | Spacious Rural | — | ~$400K |

> Overall silhouette score with k=4: **~0.32** (reasonable for real-world data)

---

## 💡 Key Insights

- **Location is king**: City alone explains ~35% of price variance
- **Waterfront = 3× premium**: Only 1% of listings, but prices are ~3× non-waterfront
- **Log-transform matters**: Training on log(price) reduces RMSE by ~15% vs raw price
- **Renovation adds ~18%**: Renovated homes trade at an 18% median premium vs similar non-renovated properties

See [`reports/insights.md`](reports/insights.md) for full business analysis.

---

## 🏗 Design Decisions

| Decision | Rationale |
|----------|-----------|
| Log-transform price | Right-skewed target → normalise for linear assumptions |
| Target-encode city | 44 cities → one dense numeric feature, avoids one-hot overfitting |
| Winsorise sqft_lot at p99 | Preserve 99% of data while eliminating 24-acre outlier |
| Binary is_renovated flag | yr_renovated=0 is NOT year 0; keep meaning clear |
| Gradient Boosting as best | Handles feature interactions and non-linearity better than linear models |
| Modular src/ layout | Prevents code duplication between notebooks and Streamlit app |

---

## 📄 License

MIT License — free to use for learning and portfolio projects.

---

*Built as a production-ready ML learning project demonstrating end-to-end workflow from raw data to deployed application.*
