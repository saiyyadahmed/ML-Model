# Superstore Profit Prediction ML Model

This repository features an end-to-end Machine Learning pipeline utilizing a **Linear Regression** model to predict the transactional profitability of a retail superstore using the classic `Sample - Superstore` dataset.

## 🚀 Project Overview
The primary objective of this project is to analyze business drivers—such as transactional sales volume, product item quantities, and discount rates—along with spatial and category variables to accurately model and forecast **Profit**.

## 📊 Dataset Features
The model operates on a mixture of numerical and categorical variables extracted from the business transaction records:
* **Numerical Features**: `Sales`, `Quantity`, `Discount`
* **Categorical Features**: `Ship Mode`, `Segment`, `Region`, `Category`, `Sub-Category`
* **Target Variable**: `Profit`

## 🛠️ Pipeline Architecture
The project leverages a robust `scikit-learn` Pipeline framework ensuring safe and structured data transformations:
1. **Data Cleaning**: Implements row-wise drop policies handling structural missing attributes.
2. **Feature Preprocessing**: 
   * Passes numerical data directly without scaling changes (`passthrough`).
   * Transmutes categorical attributes using `OneHotEncoder` configuration handling unexpected variables dynamically during runtime.
3. **Model Engine**: Employs a classical multivariate **Linear Regression** estimator framework.

## 📈 Evaluation Results
The execution and validation metrics generated over the test split configuration yield the following baseline thresholds:

* **Mean Absolute Error (MAE)**: 67.80
* **Mean Squared Error (MSE)**: 79762.59
* **Root Mean Squared Error (RMSE)**: 282.42
* **R² Score**: -0.6451

> *Note: The negative R² indicates that global variances behave with significant non-linear characteristics. Transitioning to gradient boosting tree estimators or applying deeper feature transformations is recommended to capture non-linear patterns.*

## 💻 Tech Stack
* **Language**: Python 3.x
* **Core Libraries**: `pandas`, `numpy`, `scikit-learn`
* **Visualization Tools**: `matplotlib`, `seaborn`

## 🔮 Future Enhancements
* Implement non-linear tree-based ensembles like **Random Forests** or **XGBoost**.
* Scale and normalize wide numeric bounds using standard robust scalers.
* Engineering localized features from text descriptors and historical transaction patterns.
# ML-Model
