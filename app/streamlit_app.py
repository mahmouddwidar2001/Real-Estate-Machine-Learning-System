"""
=============================================================
 app/streamlit_app.py
 Real Estate ML Project — Streamlit Prediction App
=============================================================
 Run with:  streamlit run app/streamlit_app.py
=============================================================
"""

import sys
sys.path.append(".")

import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

from src.predict import load_models, full_predict

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🏠 Real Estate Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2rem; font-weight: 700;
        background: linear-gradient(90deg, #1a3a5c, #2e86ab);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .metric-card {
        background: #f8f9fa; border-radius: 12px;
        padding: 1.2rem 1.5rem; border-left: 4px solid #2e86ab;
    }
    .price-display {
        font-size: 2.4rem; font-weight: 700; color: #1a3a5c;
    }
    .tier-badge {
        display: inline-block; padding: 6px 18px;
        border-radius: 20px; font-weight: 600; font-size: 1rem;
    }
    .tier-0 { background: #fde8e8; color: #c0392b; }
    .tier-1 { background: #fef3cd; color: #d68910; }
    .tier-2 { background: #d5f5e3; color: #1e8449; }
</style>
""", unsafe_allow_html=True)


# ── Load Models ───────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading models...")
def get_models():
    return load_models()

@st.cache_data
def get_city_means():
    p = Path("models/city_means.joblib")
    return joblib.load(p) if p.exists() else {}

models = get_models()
city_means = get_city_means()

models_ready = all(v is not None for k, v in models.items() if k != "kmeans_scaler")


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<p class="main-header">🏠 Real Estate Price Predictor</p>', unsafe_allow_html=True)
st.markdown("*King County, WA — ML-powered property valuation*")

if not models_ready:
    st.warning("⚠️ Models not found. Run `python main.py` first to train all models.")
    st.stop()

st.divider()

# ── Sidebar — Input Form ──────────────────────────────────────────────────────
st.sidebar.header("🏡 Property Details")
st.sidebar.markdown("Fill in the property features below:")

with st.sidebar:
    # Basic features
    st.subheader("Basic Info")
    bedrooms   = st.slider("Bedrooms",   1, 9, 3)
    bathrooms  = st.select_slider("Bathrooms",  options=[1.0,1.5,2.0,2.5,3.0,3.5,4.0,4.5,5.0], value=2.0)
    floors     = st.select_slider("Floors",     options=[1.0, 1.5, 2.0, 2.5, 3.0], value=1.0)

    st.subheader("Size")
    sqft_living   = st.slider("Living Area (sqft)",   500,  10000, 2000, step=50)
    sqft_lot      = st.slider("Lot Size (sqft)",      500, 100000, 7500, step=500)
    sqft_basement = st.slider("Basement (sqft)",        0,   3000,    0, step=50)
    sqft_above    = sqft_living - sqft_basement

    st.subheader("Property Details")
    yr_built      = st.slider("Year Built",      1900, 2014, 1985)
    is_renovated  = st.checkbox("Was it renovated?", value=False)
    yr_renovated  = st.slider("Year Renovated", 1950, 2014, 2000) if is_renovated else 0

    st.subheader("Quality & Location")
    condition  = st.select_slider("Condition",  options=[1,2,3,4,5], value=3,
                                  format_func=lambda x: {1:"Poor",2:"Fair",3:"Average",4:"Good",5:"Excellent"}[x])
    view       = st.select_slider("View Rating",options=[0,1,2,3,4], value=0,
                                  format_func=lambda x: {0:"None",1:"Fair",2:"Average",3:"Good",4:"Excellent"}[x])
    waterfront = st.checkbox("Waterfront property?", value=False)

    city_list  = sorted(city_means.keys()) if city_means else ["Seattle"]
    city       = st.selectbox("City", city_list, index=city_list.index("Seattle") if "Seattle" in city_list else 0)
    zipcode_in = st.number_input("ZIP Code", min_value=98001, max_value=98199, value=98052)

    predict_btn = st.button("🔮 Predict Price", type="primary", use_container_width=True)


# ── Build Input Dict ──────────────────────────────────────────────────────────
property_age      = 2014 - yr_built
city_mean_price   = city_means.get(city, np.mean(list(city_means.values())) if city_means else 530000)
basement_ratio    = round(sqft_basement / sqft_living, 4) if sqft_living > 0 else 0
above_ratio       = round(sqft_above    / sqft_living, 4) if sqft_living > 0 else 1
lot_density       = round(sqft_living   / sqft_lot,    6) if sqft_lot    > 0 else 0
years_since_renov = (2014 - yr_renovated) if is_renovated else 0

raw_input = {
    "bedrooms": bedrooms, "bathrooms": bathrooms, "sqft_living": sqft_living,
    "sqft_lot": sqft_lot, "floors": floors, "waterfront": int(waterfront),
    "view": view, "condition": condition, "sqft_above": sqft_above,
    "sqft_basement": sqft_basement, "yr_built": yr_built,
    "property_age": property_age, "is_renovated": int(is_renovated),
    "years_since_renov": years_since_renov, "basement_ratio": basement_ratio,
    "above_ratio": above_ratio, "lot_density": lot_density,
    "sale_year": 2014, "sale_month": 6, "sale_quarter": 2,
    "city_mean_price": city_mean_price, "zipcode": float(zipcode_in),
}


# ── Main Panel ────────────────────────────────────────────────────────────────
col_left, col_right = st.columns([3, 2])

with col_left:
    st.subheader("📊 Property Summary")
    
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🛏 Bedrooms",  bedrooms)
    c2.metric("🚿 Bathrooms", bathrooms)
    c3.metric("📐 Living Area", f"{sqft_living:,} sqft")
    c4.metric("🏗 Year Built", yr_built)
    
    c5, c6, c7, c8 = st.columns(4)
    c5.metric("🌿 Lot Size",  f"{sqft_lot:,} sqft")
    c6.metric("🏙 Condition", {1:"Poor",2:"Fair",3:"Avg",4:"Good",5:"Excellent"}[condition])
    c7.metric("🌊 Waterfront", "Yes ✅" if waterfront else "No")
    c8.metric("🏙 City", city)

with col_right:
    st.subheader("🔧 Engineered Features Preview")
    eng_df = pd.DataFrame({
        "Feature": ["property_age","is_renovated","basement_ratio","lot_density","city_mean_price"],
        "Value":   [property_age, int(is_renovated), f"{basement_ratio:.3f}",
                    f"{lot_density:.4f}", f"${city_mean_price:,.0f}"]
    })
    eng_df["Value"] = eng_df["Value"].astype(str)
    st.dataframe(eng_df, hide_index=True, use_container_width=True)


# ── Prediction Results ────────────────────────────────────────────────────────
if predict_btn:
    with st.spinner("Running predictions..."):
        result = full_predict(raw_input, models)

    st.divider()
    st.subheader("🎯 Prediction Results")

    r1, r2, r3 = st.columns(3)

    with r1:
        price = result["predicted_price"]
        lo, hi = result["price_range"]
        st.markdown(f"""
        <div class="metric-card">
            <p style="color:#666; margin:0 0 4px;">💰 Estimated Price</p>
            <p class="price-display">${price:,.0f}</p>
            <p style="color:#888; font-size:0.85rem; margin:4px 0 0;">
                Range: ${lo:,.0f} – ${hi:,.0f}
            </p>
        </div>""", unsafe_allow_html=True)

    with r2:
        tier = result["tier_code"]
        tier_label = result["tier_label"]
        tier_cls = f"tier-{tier}"
        st.markdown(f"""
        <div class="metric-card">
            <p style="color:#666; margin:0 0 8px;">🏷 Price Tier</p>
            <span class="tier-badge {tier_cls}">{tier_label}</span>
        </div>""", unsafe_allow_html=True)

        if result.get("probabilities"):
            st.markdown("")
            for lbl, prob in result["probabilities"].items():
                st.progress(prob, text=f"{lbl}: {prob:.1%}")

    with r3:
        cluster_name = result.get("cluster_name", "Unknown")
        st.markdown(f"""
        <div class="metric-card">
            <p style="color:#666; margin:0 0 8px;">📍 Market Segment</p>
            <p style="font-size:1.2rem; font-weight:600; color:#1a3a5c; margin:0;">
                {cluster_name}
            </p>
        </div>""", unsafe_allow_html=True)

    # Explanation
    st.divider()
    st.subheader("💬 AI Explanation")
    st.markdown(result["explanation"])

    # Download
    st.divider()
    result_df = pd.DataFrame([{
        "predicted_price": result["predicted_price"],
        "price_low":       result["price_range"][0],
        "price_high":      result["price_range"][1],
        "tier":            result["tier_label"],
        "segment":         result.get("cluster_name"),
        **{k: v for k, v in raw_input.items()},
    }])
    st.download_button(
        "⬇️ Download Prediction CSV",
        data=result_df.to_csv(index=False),
        file_name="prediction.csv",
        mime="text/csv",
    )

else:
    st.info("👈 Fill in property details in the sidebar and click **Predict Price**")


# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    "<p style='text-align:center; color:gray; font-size:0.8rem;'>"
    "Real Estate ML Project · King County WA Dataset · "
    "Built with Scikit-learn & Streamlit"
    "</p>",
    unsafe_allow_html=True
)
