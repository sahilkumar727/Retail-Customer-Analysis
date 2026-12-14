# Retail Customer Analysis

A Python machine-learning project that analyzes retail customer counts and estimates the **Customers** target from store-operation attributes.

> **Dataset note:** The supplied `RoS_test.csv` contains a `Customers` column but does not contain `Sales` or revenue. This repository is therefore accurately named *Retail Customer Analysis*, not Sales Forecasting.

## Features
- Data cleaning and missing-value handling
- Numeric and categorical preprocessing with scikit-learn pipelines
- Random Forest regression
- MAE, RMSE and R² evaluation
- Monthly average-customer visualization

## Dataset
Place the original `RoS_test.csv` in the project root. The raw data is not committed. See [DATASET_SOURCE.txt](DATASET_SOURCE.txt).

## Setup and run
```bash
pip install -r requirements.txt
python retail_customer_analysis.py --data RoS_test.csv
```

The script saves the monthly chart under `outputs/` and prints evaluation metrics.

## Project structure
- `retail_customer_analysis.py` — preprocessing, training, evaluation and visualization
- `requirements.txt` — Python dependencies
- `ARCHITECTURE.md` — workflow and architecture diagram

## Limitations
This is a baseline evaluation using a random train/test split. It is not a future-period sales forecast. A genuine sales forecast needs a sales/revenue target and reliable store/date identifiers.
