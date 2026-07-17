# California House Price Predictor

A machine learning project that estimates median house values in California based on location and demographic data, built with Scikit-Learn and wrapped in an interactive Streamlit dashboard.

## Overview

This project tackles a classic regression problem: predicting house prices from structured, tabular data. Instead of using a synthetic or scraped dataset, it relies on the **California Housing dataset** — a well-known benchmark dataset derived from the 1990 U.S. Census, where each row represents a block group (a small geographic area) rather than an individual house.

The goal was to build something that goes beyond a Jupyter notebook: a trained model that's saved to disk, loaded independently, and served through a proper GUI where someone with no coding background can move sliders and get an instant price estimate.

## Dataset

The dataset comes bundled with Scikit-Learn (`sklearn.datasets.fetch_california_housing`) and contains about 20,000 records with 8 features:

| Feature | Description |
|---|---|
| `MedInc` | Median income in the block group (tens of thousands of $) |
| `HouseAge` | Median house age in the block group |
| `AveRooms` | Average number of rooms per household |
| `AveBedrms` | Average number of bedrooms per household |
| `Population` | Block group population |
| `AveOccup` | Average number of household members |
| `Latitude` | Block group latitude |
| `Longitude` | Block group longitude |

The target variable is the median house value, expressed in units of $100,000.

## Model

I used a **Random Forest Regressor** (`n_estimators=200`) rather than a simple linear model, since housing prices don't move linearly with features like location — a Random Forest handles these non-linear relationships and feature interactions much better without needing manual feature engineering.

The data is split 80/20 into training and test sets (`random_state=42` for reproducibility), and the model is evaluated using:
- **MAE (Mean Absolute Error)** — average dollar error in predictions
- **R² score** — how much of the price variance the model explains

After training, the model is serialized with `joblib` so it only needs to be trained once — the GUI simply loads the saved `.joblib` file at startup instead of retraining every time.

Based on the trained model's feature importances, `MedInc` (median income) is by far the strongest predictor of house value, followed by geographic location (`Latitude`/`Longitude`) and average occupancy — which lines up with real-world intuition about what drives housing prices.

## How it works

1. `train.py` loads the dataset, trains the Random Forest model, prints MAE/R² to the console, and saves two files: `house_price_model.joblib` (the trained model) and `feature_names.joblib` (the feature order, needed so the app feeds inputs to the model correctly).
2. `app.py` loads those saved files and renders a Streamlit interface with sliders/inputs for each feature. When you click **Predict Price**, it feeds your inputs into the model and displays the estimated house value along with a breakdown of which features the model weighted most heavily for that prediction.

## Project Structure

```
project2_housing_price/
├── train.py                  # Trains the model and saves it to disk
├── app.py                    # Streamlit GUI for making predictions
├── requirements.txt
├── house_price_model.joblib  # Generated after running train.py (not in repo)
├── feature_names.joblib      # Generated after running train.py (not in repo)
└── README.md
```

## Setup & Usage

```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux

pip install -r requirements.txt
python train.py               # trains the model (downloads dataset on first run)
streamlit run app.py          # launches the GUI
```

## Possible Improvements

- Add cross-validation and hyperparameter tuning (e.g. `GridSearchCV`) instead of fixed parameters
- Compare against other models (Gradient Boosting, XGBoost) to benchmark performance
- Add a map view so users can pick a location visually instead of typing lat/long
- Deploy the Streamlit app publicly (Streamlit Community Cloud) instead of running it only locally

## Tech Stack

- **Scikit-Learn** — model training and evaluation
- **Pandas / NumPy** — data handling
- **Joblib** — model serialization
- **Streamlit** — GUI / web interface