# Rwanda House Price Predictor

A Streamlit application that estimates a house selling price in **million Rwandan francs (RWF)** using Multiple Linear Regression.

## Project objective
Estimate a property's price from its physical characteristics and neighbourhood.

## Dataset
The project uses `house_price_prediction_dataset.csv` and the cleaned dataset `house_price_cleaned.csv`.

Predictor columns:
- `Area_m2`
- `Bedrooms`
- `Bathrooms`
- `House_Age_Years`
- `Distance_to_City_km`
- `Parking_Spaces`
- `Neighborhood`

Target: `House_Price_Million_RWF`

`House_ID` is an identifier and is not used as a predictor.

## Machine-learning method
Multiple Linear Regression in a Scikit-learn pipeline. Numeric predictors are median-imputed; the categorical `Neighborhood` feature is most-frequent-imputed and one-hot encoded.

## Run locally
Use Python 3.12 and install the pinned dependencies:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Model loading and recovery
The app first tries to load `house_price_model.sav`. If the saved artifact cannot be loaded because of a serialization or library compatibility problem, the app rebuilds the same preprocessing and regression pipeline from `house_price_cleaned.csv` so predictions can still be made.

For a reproducible saved artifact, run the model-training and save/reload cells in `Untitled.ipynb` using the versions in `requirements.txt`, then commit the newly generated `house_price_model.sav`.

## Main files
- `app.py` — Streamlit application
- `requirements.txt` — pinned runtime dependencies
- `house_price_model.sav` — serialized trained pipeline
- `house_price_cleaned.csv` — cleaned modelling data
- `house_price_prediction_dataset.csv` — source dataset
- `Untitled.ipynb` — exploration, cleaning, training and evaluation notebook

## Deployment
Deploy `app.py` from this GitHub repository using Streamlit Community Cloud. Select Python 3.12 in the deployment's advanced settings.
