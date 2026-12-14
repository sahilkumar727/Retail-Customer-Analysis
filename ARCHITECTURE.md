# Architecture — Retail Customer Analysis

## Workflow

```mermaid
flowchart TD
    A[RoS_test.csv] --> B[Load with pandas]
    B --> C[Normalize column names]
    C --> D[Validate Customers target]
    D --> E[Drop identifiers and invalid rows]
    E --> F[Train/Test Split]
    F --> G[Preprocessing Pipeline]
    G --> H[Numeric: median imputation]
    G --> I[Categorical: mode imputation + one-hot encoding]
    H --> J[Random Forest Regressor]
    I --> J
    J --> K[Predictions]
    K --> L[MAE / RMSE / R²]
    B --> M[Monthly customer aggregation]
    M --> N[Save chart in outputs/]
```

## Components
1. **Input:** CSV containing a numeric `Customers` target and store-operation features.
2. **Validation:** Standardizes column names, removes empty rows and excludes ID-like columns.
3. **Preprocessing:** Median-imputes numeric fields; most-frequent-imputes and one-hot encodes categorical fields.
4. **Model:** RandomForestRegressor baseline.
5. **Evaluation:** Reports MAE, RMSE and R² on a held-out split.
6. **Visualization:** Aggregates average customers by month when a month field exists.

## Data limitation
The provided source has no `Sales` target. Model output must be interpreted as estimated customer count, not revenue or sales.
