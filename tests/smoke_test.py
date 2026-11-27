from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "house_price_cleaned.csv"

NUMERIC = [
    "Area_m2", "Bedrooms", "Bathrooms", "House_Age_Years",
    "Distance_to_City_km", "Parking_Spaces",
]
CATEGORICAL = ["Neighborhood"]
TARGET = "House_Price_Million_RWF"
REQUIRED = NUMERIC + CATEGORICAL + [TARGET]


def main():
    assert DATA.exists(), "house_price_cleaned.csv is missing"
    frame = pd.read_csv(DATA)
    missing_columns = [column for column in REQUIRED if column not in frame.columns]
    assert not missing_columns, f"Missing columns: {missing_columns}"
    assert len(frame) > 0, "Cleaned dataset is empty"
    assert frame[REQUIRED].notna().all().all(), "Required modelling data contains missing values"
    assert (frame[TARGET] > 0).all(), "Target contains non-positive prices"

    preprocessor = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), NUMERIC),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore")),
        ]), CATEGORICAL),
    ])
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression()),
    ])
    X = frame[NUMERIC + CATEGORICAL]
    y = frame[TARGET]
    model.fit(X, y)
    prediction = model.predict(X.iloc[:1])
    assert len(prediction) == 1
    assert pd.notna(prediction[0])
    print(f"PASS: {len(frame)} cleaned rows loaded.")
    print("PASS: all model input columns are present and complete.")
    print(f"PASS: model trained and predicted {prediction[0]:.2f} million RWF.")


if __name__ == "__main__":
    main()
