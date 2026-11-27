
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "house_price_model.sav"
DATA_PATH = BASE_DIR / "house_price_cleaned.csv"

st.set_page_config(page_title="Rwanda House Price Predictor", page_icon="🏠")
st.title("🏠 Rwanda House Price Predictor")
st.write("Estimate a house selling price in million Rwandan francs (RWF) from its characteristics.")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

if not MODEL_PATH.exists():
    st.error("house_price_model.sav is missing. Run the notebook first.")
    st.stop()
if not DATA_PATH.exists():
    st.error("house_price_cleaned.csv is missing. Run the notebook first.")
    st.stop()

model = load_model()
data = load_data()
neighborhoods = sorted(data["Neighborhood"].dropna().unique().tolist())

st.subheader("House details")
left, right = st.columns(2)
with left:
    area = st.number_input("Area (m²)", min_value=1.0, value=float(data["Area_m2"].median()), step=1.0)
    bedrooms = st.number_input("Bedrooms", min_value=0, value=int(round(data["Bedrooms"].median())), step=1)
    bathrooms = st.number_input("Bathrooms", min_value=0, value=int(round(data["Bathrooms"].median())), step=1)
    age = st.number_input("House age (years)", min_value=0.0, value=float(data["House_Age_Years"].median()), step=1.0)
with right:
    distance = st.number_input("Distance to city centre (km)", min_value=0.0, value=float(data["Distance_to_City_km"].median()), step=0.5)
    parking = st.number_input("Parking spaces", min_value=0, value=int(round(data["Parking_Spaces"].median())), step=1)
    neighborhood = st.selectbox("Neighborhood", neighborhoods)

if st.button("Predict", type="primary"):
    if area <= 0:
        st.error("Area must be greater than zero.")
    else:
        row = pd.DataFrame([{
            "Area_m2": float(area),
            "Bedrooms": float(bedrooms),
            "Bathrooms": float(bathrooms),
            "House_Age_Years": float(age),
            "Distance_to_City_km": float(distance),
            "Parking_Spaces": float(parking),
            "Neighborhood": neighborhood
        }])
        values = {
            "Area_m2": area, "Bedrooms": bedrooms, "Bathrooms": bathrooms,
            "House_Age_Years": age, "Distance_to_City_km": distance,
            "Parking_Spaces": parking
        }
        outside = []
        for col, value in values.items():
            low, high = float(data[col].min()), float(data[col].max())
            if value < low or value > high:
                outside.append(f"{col}: observed range {low:g}–{high:g}")
        if outside:
            st.warning("Input outside observed data range: " + "; ".join(outside) +
                       ". Treat this estimate with caution.")
        estimate = float(model.predict(row)[0])
        st.success(f"Estimated price: {estimate:,.2f} million RWF")
        st.caption("This is a model estimate, not a formal property valuation.")
