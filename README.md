# 🏡 House Price Regression with LightGBM (Ames Housing Dataset)

This project applies **LightGBM** to predict residential sale prices using the **Ames Housing Dataset**. It walks through a full machine learning pipeline—from preprocessing to training, evaluation, and interpretability—with a strong focus on clarity, rigor, and best practices. The final model achieves:

- 📈 R² ≈ 0.91  
- 📉 RMSE ≈ \$26,400  

---

## 📌 Project Highlights

- Robust data preprocessing: imputation, encoding, scaling
- Gradient boosting regression using LightGBM
- Evaluation metrics: R², RMSE, residual analysis
- Visual tools: predicted vs. actual, residual plots, heatmaps, feature importance
- Model explainability via **Partial Dependence Plots** and **Feature Importance**

---

## 🧠 Why House Price Prediction?

- 💰 **Real-world impact**: Helps appraisers, buyers, lenders, and governments estimate housing value
- 🏙️ **Urban planning**: Aggregate price data informs policy and investment
- 📊 **Machine learning teaching**: The Ames dataset is rich, challenging, and educational
- 🔍 **Interpretability**: Enables deeper understanding of which home features drive valuation

---

## 📁 Dataset Overview

- **Rows**: ~2,930 housing records
- **Original Features**: ~80
- **After One-Hot Encoding**: 262 features
- **Target**: `SalePrice` (house sale price in USD)

---

## 🛠️ Preprocessing Pipeline

1. **Missing Values**:  
   - Numeric: Median/zero imputation  
   - Categorical: Mode or new category (e.g., "None")

2. **One-Hot Encoding**:  
   - All categorical features using `pd.get_dummies()`  
   - Optionally `drop_first=True` to reduce collinearity

3. **Feature Scaling**:  
   - Applied `StandardScaler` to numeric features

4. **Train-Test Split**:  
   - 80% training / 20% testing (random_state=42)

---

## 🔧 LightGBM Model Configuration

- `objective='regression'`
- `learning_rate=0.05`
- `n_estimators=200`
- `random_state=42`

---

## 📈 Model Evaluation

| Metric | Value |
|--------|-------|
| R²     | ~0.91 |
| RMSE   | ~$26,400 |

> The model explains ~91% of the variance in sale prices with a typical prediction error of around \$26k.

---

## 📊 Visualizations

- **Predicted vs. Actual Plot**: Reveals strong alignment with a diagonal fit
- **Residual Plot**: Diagnoses heteroscedasticity and outliers
- **Feature Importance**: GrLivArea, OverallQual, GarageCars dominate
- **Partial Dependence**: Visualizes how features like GrLivArea affect predicted price
- **Correlation Heatmap**: Quick insight into feature interdependence

---

## 🧠 Key Insights

- 🏠 Bigger, higher-quality homes (e.g., high `GrLivArea` and `OverallQual`) yield higher sale prices
- 📍 Neighborhoods significantly impact price, though their one-hot encoding leads to sparse contributions
- 💡 A small number of features carry the majority of predictive power

---

## 📈 Potential Improvements

- Hyperparameter tuning (e.g., `num_leaves`, `max_depth`)
- K-Fold Cross-validation for robustness
- Feature engineering (e.g., total area = basement + floor)
- SHAP/LIME for individual prediction explanations
- Ensemble with CatBoost, XGBoost, or stacked regressors

---

## 📚 Teaching Takeaways

- Demonstrates end-to-end regression workflow
- Introduces LightGBM as a powerful tree-based algorithm
- Emphasizes both evaluation (R², RMSE) and interpretability (PDP, importance)
- Meets academic rubrics with thorough documentation, plots, and commentary

---

## 🚀 Getting Started

```bash
git clone https://github.com/yourusername/Ames-Housing-LightGBM.git
cd Ames-Housing-LightGBM
pip install -r requirements.txt
jupyter notebook notebooks/ames_lightgbm.ipynb
