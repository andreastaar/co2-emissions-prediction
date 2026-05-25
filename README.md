# CO2 Emissions Prediction

Predicting vehicle CO2 emissions using regression models — comparing linear, polynomial, and ensemble approaches.

## Overview

Governments and automakers need accurate CO2 emission estimates before vehicles hit the road. This project applies and compares multiple regression techniques to predict emissions from vehicle specifications (engine size, cylinders, fuel consumption).

**Dataset:** Natural Resources Canada — fuel consumption ratings for vehicles (public domain).

## Approach

1. **EDA** — distributions, correlations, outliers
2. **Feature Engineering** — polynomial features, interaction terms
3. **Models** — Linear, Ridge, Lasso, Random Forest, XGBoost
4. **Explainability** — feature importance, partial dependence plots

## Results

| Model | R² | MAE (g/km) | RMSE |
|-------|----|-----------|------|
| Linear Regression | 0.87 | 12.4 | 16.8 |
| Ridge Regression | 0.88 | 11.9 | 16.1 |
| Random Forest | 0.96 | 6.2 | 9.4 |
| XGBoost | **0.97** | **5.8** | **8.7** |

## Tech Stack

- Python, Pandas, NumPy
- Scikit-learn, XGBoost
- Matplotlib, Seaborn
- Jupyter Notebook

## Project Structure

```
├── data/
│   └── co2_canada.csv
├── notebooks/
│   └── co2_prediction.ipynb
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt
jupyter notebook notebooks/co2_prediction.ipynb
```

## Key Findings

- Engine size and fuel consumption are the top predictors (combined importance: 78%)
- Ensemble models outperform linear models by ~10% R²
- Cylinder count adds marginal value when fuel consumption is already included
