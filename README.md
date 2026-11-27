# Rwanda House Price Predictor

A Streamlit application that estimates house selling prices in **million Rwandan francs (RWF)** using Multiple Linear Regression.

## Dataset

The project uses the supplied 125-row raw dataset and its cleaned modelling dataset. The cleaning notebook removes exact duplicate records, drops rows without a target price, median-imputes missing numeric predictors, and mode-imputes missing neighbourhoods. IQR outliers are flagged for review rather than automatically deleted.

Predictors:
- `Area_m2`
- `Bedrooms`
- `Bathrooms`
- `House_Age_Years`
- `Distance_to_City_km`
- `Parking_Spaces`
- `Neighborhood`

Target: `House_Price_Million_RWF`

`House_ID` is an identifier and is excluded from model predictors.

## Model

Multiple Linear Regression in a Scikit-learn pipeline. Numeric features use median imputation; `Neighborhood` uses most-frequent imputation and one-hot encoding with one category dropped. The notebook uses an 80/20 train/test split with `random_state=42`.

## Run locally

Use Python 3.12:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Saved model recovery

The app first attempts to load `house_price_model.sav`. If the saved artifact is incompatible or cannot be deserialized, it rebuilds the same preprocessing and regression pipeline from `house_price_cleaned.csv` so that the prediction interface can still start. For a reproducible saved artifact, run the notebook from top to bottom using the pinned core library versions, then commit the regenerated model file.

## Repository files

- `app.py` — Streamlit prediction application
- `Untitled.ipynb` — data exploration, cleaning, training and evaluation
- `house_price_prediction_dataset.csv` — raw dataset
- `house_price_cleaned.csv` — cleaned modelling dataset
- `house_price_model.sav` — serialized model
- `requirements.txt` — runtime and notebook dependencies
- `tests/smoke_test.py` — data and model smoke test

## Deployment

Deploy this repository with Streamlit Community Cloud, selecting `app.py` as the main file and Python 3.12 in the advanced settings. A successful GitHub update triggers the app's configured deployment rebuild.
