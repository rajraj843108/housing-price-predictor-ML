# 🏠 USA Housing Price Predictor

An interactive machine learning web application built with **Ridge-Tuned Linear Regression**, **Streamlit**, and **Plotly**. This project predicts residential house prices in real time based on key neighborhood metrics and provides visual breakdowns of how each feature influences the estimated valuation.

---

## ✨ Features

* **Real-Time Price Prediction:** Adjust property and area sliders in the sidebar to instantly calculate estimated house prices (displayed in both **USD ($)** and **INR (₹ Crores)**).
* **Market Positioning Gauge:** Interactive gauge chart comparing the predicted price against the dataset's market average (`~$1.23M`).
* **Feature Impact Waterfall:** Visual breakdown showing how the intercept and each individual feature add to or subtract from the final price.
* **Radar Profile Comparison:** Compares your selected property profile against the market average across all five features.
* **What-If Sensitivity Simulator:** Pick any feature to see how changing it affects the predicted price while holding all other inputs constant.
* **Model Insights & Export:** View the exact Ridge Regression coefficients, dollar contributions, and download your prediction summary as a CSV file.

---

## 📁 Project Structure

```text
Housing_price_prediction/
├── app.py                                 # Main Streamlit interactive dashboard
├── lr_housing_price_prediction.ipynb      # EDA, data cleaning & model training notebook
├── lr_housing_price prediction_ques.ipynb # Practice / Q&A notebook
├── usa_house_price_model.pkl              # Saved Ridge Regression model (scikit-learn 1.7.2)
├── USA_Housing.csv                        # Dataset (5,000 rows, 7 columns)
└── README.md                              # Project documentation
```

---

## 📊 Dataset Overview

The model is trained on `USA_Housing.csv`, which contains **5,000 records** and **7 columns** with zero missing values and zero duplicates.

| Column | Type | Description |
| :--- | :--- | :--- |
| `Avg. Area Income` | `float64` | Average income of residents in the area |
| `Avg. Area House Age` | `float64` | Average age of houses in the area |
| `Avg. Area Number of Rooms` | `float64` | Average number of rooms for houses in the area |
| `Avg. Area Number of Bedrooms` | `float64` | Average number of bedrooms for houses in the area |
| `Area Population` | `float64` | Population of the area where the house is located |
| `Price` | `float64` | Target variable — house selling price ($) |
| `Address` | `object` | Street address (excluded from numeric correlation & modeling) |

---

## 🧠 Model Details

* **Algorithm:** Linear Regression with Ridge Regularization (`sklearn.linear_model.Ridge`)
* **Hyperparameters:** `alpha=1.0`, `fit_intercept=True`, `solver="cholesky"`
* **Library Version:** `scikit-learn == 1.7.2`
* **Input Features (5):**
  1. `Avg. Area Income`
  2. `Avg. Area House Age`
  3. `Avg. Area Number of Rooms`
  4. `Avg. Area Number of Bedrooms`
  5. `Area Population`

---

## 🛠️ Tech Stack

* **Language:** Python 3
* **Data Handling:** NumPy, Pandas
* **Visualization:** Matplotlib, Seaborn, Plotly
* **Machine Learning:** Scikit-learn (`Ridge`), Pickle
* **Web Dashboard:** Streamlit

---

## 🚀 Getting Started (Run Locally)

### 1. Clone the repository
```bash
git clone [https://github.com/](https://github.com/)<your-username>/usa-housing-price-predictor.git
cd usa-housing-price-predictor
```

### 2. Install the required libraries
```bash
pip install streamlit plotly pandas numpy seaborn matplotlib scikit-learn==1.7.2
```

### 3. Run the Streamlit dashboard
```bash
streamlit run app.py
```

The app will open automatically in your browser at **`http://localhost:8501`**.

---

## 📓 Notebook Workflow (`lr_housing_price_prediction.ipynb`)

1. **Problem Understanding** — Define target (`Price`) and numeric input features.
2. **Data Loading** — Read `USA_Housing.csv` into a Pandas DataFrame.
3. **EDA & Data Cleaning** — Check shape, data types, summary statistics, missing values, and duplicates.
4. **Data Visualization** — Histogram (Price distribution), scatter plot (Income vs. Price), pairplot, and correlation heatmap (`df.corr(numeric_only=True)`).
5. **Model Training & Tuning** — Train Linear Regression with Ridge regularization and export the trained model as `usa_house_price_model.pkl`.

---

## 🔮 Future Improvements

* Add cross-validation metrics (R², MAE, RMSE) directly inside the **Model Insights** tab.
* Support batch price predictions by allowing users to upload a CSV file.**.