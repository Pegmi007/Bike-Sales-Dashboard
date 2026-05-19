# 🚴 Decision Intelligence Dashboard - Bike Sales

This project is an interactive **Decision Intelligence Dashboard** built with Python and Streamlit. It provides operational, analytical, and predictive insights based on bicycle sales data.

## 📊 Features

1. **Operational Layer**: Real-time KPIs (Total Profit, Revenue, Units Sold, Margin) and dynamic filtering by date, country, product category, gender, and age group.
2. **Analytical Layer (Correlation & Inferential)**: 
   - Correlation matrices and interactive scatter plots.
   - Inferential statistics including ANOVA for group comparisons and T-tests for gender analysis.
3. **Predictive Layer**: Time-series forecasting using Facebook's **Prophet** (or Linear Regression as a fallback) to predict future profits with interactive horizon selection.

## 📁 Project Structure

- `dashall.py`: The main Streamlit application containing the dashboard logic.
- `Bike_Sales_2021.xlsx`: The dataset used for the analysis (2021 bike sales data).

## 🛠️ Installation & Usage

1. **Install the dependencies:**
   ```bash
   pip install streamlit pandas numpy plotly scipy prophet scikit-learn matplotlib openpyxl
   ```

2. **Run the dashboard:**
   ```bash
   python -m streamlit run dashall.py
   ```
   The dashboard will automatically open in your default web browser at `http://localhost:8501`.
