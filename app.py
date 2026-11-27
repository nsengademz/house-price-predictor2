from pathlib import Path
import warnings
import joblib
import pandas as pd
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "house_price_model.sav"
DATA_PATH = BASE_DIR / "house_price_cleaned.csv"

NUMERIC_FEATURES = [
    "Area_m2", "Bedrooms", "Bathrooms", "House_Age_Years",
    "Distance_to_City_km", "Parking_Spaces"
]
CATEGORICAL_FEATURES = ["Neighborhood"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "House_Price_Million_RWF"

st.set_page_config(page_title="Rwanda House Price Predictor", page_icon="🏠")
st.title("🏠 Rwanda House Price Predictor")
st.write("Estimate a house selling price in million Rwandan francs (RWF) from its characteristics.")

@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH.name}")
    frame = pd.read_csv(DATA_PATH)
    required = FEATURE_COLUMNS + [TARGET]
    missing = [col for col in required if col not in frame.columns]
    if missing:
        raise ValueError("Dataset is missing required columns: " + ", ".join(missing))
    frame = frame.dropna(subset=[TARGET]).copy()
    if frame.empty:
        raise ValueError("The cleaned dataset contains no rows with a known target price.")
    return frame

def build_model(frame):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore"))
    ])
    preprocessing = ColumnTransformer([
        ("num", numeric_pipeline, NUMERIC_FEATURES),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES)
    ])
    pipeline = Pipeline([
        ("preprocessor", preprocessing),
        ("regressor", LinearRegression())
    ])
    pipeline.fit(frame[FEATURE_COLUMNS], frame[TARGET])
    return pipeline

@st.cache_resource
def load_model():
    # First try the submitted model artifact. If its pickle references an
    # unavailable internal Python/Scikit-learn object, rebuild from the
    # cleaned training data using the same Multiple Linear Regression design.
    if MODEL_PATH.exists():
        try:
            return joblib.load(MODEL_PATH), "Saved model loaded successfully."
        except Exception as exc:
            st.warning(
                "The uploaded house_price_model.sav could not be loaded "
                f"({type(exc).__name__}). A compatible model is being rebuilt "
                "from house_price_cleaned.csv so the application can continue."
            )
    frame = load_data()
    rebuilt = build_model(frame)
    try:
        joblib.dump(rebuilt, MODEL_PATH)
        message = "A compatible model was rebuilt and saved during this app run."
    except Exception:
        message = "A compatible model was rebuilt in memory for this app run."
    return rebuilt, message

try:
    data = load_data()
    model, model_status = load_model()
except Exception as exc:
    st.error(f"Application setup failed: {type(exc).__name__}: {exc}")
    st.stop()

st.caption(model_status)
neighborhoods = sorted(data["Neighborhood"].dropna().astype(str).unique().tolist())
if not neighborhoods:
    st.error("No valid Neighborhood values were found in the cleaned dataset.")
    st.stop()

st.subheader("House details")
left, right = st.columns(2)
with left:
    area = st.number_input("Area (m²)", min_value=1.0, value=max(1.0, float(data["Area_m2"].median())), step=1.0)
    bedrooms = st.number_input("Bedrooms", min_value=0, value=max(0, int(round(data["Bedrooms"].median()))), step=1)
    bathrooms = st.number_input("Bathrooms", min_value=0, value=max(0, int(round(data["Bathrooms"].median()))), step=1)
    age = st.number_input("House age (years)", min_value=0.0, value=max(0.0, float(data["House_Age_Years"].median())), step=1.0)
with right:
    distance = st.number_input("Distance to city centre (km)", min_value=0.0, value=max(0.0, float(data["Distance_to_City_km"].median())), step=0.5)
    parking = st.number_input("Parking spaces", min_value=0, value=max(0, int(round(data["Parking_Spaces"].median()))), step=1)
    neighborhood = st.selectbox("Neighborhood", neighborhoods)

if st.button("Predict", type="primary"):
    row = pd.DataFrame([{
        "Area_m2": float(area),
        "Bedrooms": float(bedrooms),
        "Bathrooms": float(bathrooms),
        "House_Age_Years": float(age),
        "Distance_to_City_km": float(distance),
        "Parking_Spaces": float(parking),
        "Neighborhood": neighborhood
    }], columns=FEATURE_COLUMNS)

    range_warnings = []
    numeric_values = {
        "Area_m2": area, "Bedrooms": bedrooms, "Bathrooms": bathrooms,
        "House_Age_Years": age, "Distance_to_City_km": distance,
        "Parking_Spaces": parking
    }
    for column, value in numeric_values.items():
        low = float(data[column].min())
        high = float(data[column].max())
        if value < low or value > high:
            range_warnings.append(f"{column}: observed range {low:g} to {high:g}")
    if range_warnings:
        st.warning(
            "One or more inputs are outside the training-data range: "
            + "; ".join(range_warnings)
            + ". Interpret this estimate cautiously."
        )

    try:
        estimate = float(model.predict(row)[0])
        st.success(f"Estimated price: {estimate:,.2f} million RWF")
        st.caption("This is a model estimate, not a formal property valuation.")
    except Exception as exc:
        st.error(f"Prediction failed: {type(exc).__name__}: {exc}")
