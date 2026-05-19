import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import scipy.stats as stats
from scipy.stats import f_oneway, ttest_ind
import warnings
from datetime import datetime

warnings.filterwarnings('ignore')

# Tentative d'import de Prophet
try:
    from prophet import Prophet
    prophet_available = True
except ImportError:
    prophet_available = False

st.set_page_config(page_title="Decision Intelligence Dashboard", layout="wide")
st.title("🚴 Decision Intelligence Dashboard - Bike Sales")
st.markdown("**Opérationnel** · **Analytique (corrélation + inférentielle)** · **Prédictif**")

# ------------------ CHARGEMENT DES DONNEES ------------------
@st.cache_data
def load_data(file_path):
    df = pd.read_excel(file_path)
    df['Date'] = pd.to_datetime(df['Date'])
    numeric_cols = ['Order_Quantity', 'Unit_Cost', 'Unit_Price', 'Profit', 'Cost', 'Revenue', 'Customer_Age']
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    # Recalcul pour éviter les formules Excel
    df['Revenue_calc'] = df['Order_Quantity'] * df['Unit_Price']
    df['Cost_calc'] = df['Order_Quantity'] * df['Unit_Cost']
    df['Profit_calc'] = df['Revenue_calc'] - df['Cost_calc']
    df['Profit'] = df['Profit'].fillna(df['Profit_calc'])
    df['Revenue'] = df['Revenue'].fillna(df['Revenue_calc'])
    df.dropna(subset=['Profit', 'Order_Quantity', 'Date'], inplace=True)
    return df

try:
    df = load_data("Bike_Sales_2021.xlsx")
    st.success(f"Données chargées : {df.shape[0]} lignes")
except Exception as e:
    st.error(f"Erreur de chargement : {e}. Vérifiez que 'Bike_Sales_2021.xlsx' est présent.")
    st.stop()

# ------------------ FILTRES INTERACTIFS ------------------
st.sidebar.header("🔍 Filtres dynamiques")
min_date, max_date = df['Date'].min(), df['Date'].max()
date_range = st.sidebar.date_input("Période", [min_date, max_date], min_value=min_date, max_value=max_date)
filtered = df.copy()
if len(date_range) == 2:
    filtered = filtered[(filtered['Date'] >= pd.to_datetime(date_range[0])) & 
                        (filtered['Date'] <= pd.to_datetime(date_range[1]))]

sel_country = st.sidebar.selectbox("Pays", ["All"] + sorted(df['Country'].unique()))
if sel_country != "All":
    filtered = filtered[filtered['Country'] == sel_country]

sel_category = st.sidebar.selectbox("Catégorie produit", ["All"] + sorted(df['Product_Category'].unique()))
if sel_category != "All":
    filtered = filtered[filtered['Product_Category'] == sel_category]

sel_age = st.sidebar.selectbox("Groupe d'âge", ["All"] + sorted(df['Age_Group'].dropna().unique()))
if sel_age != "All":
    filtered = filtered[filtered['Age_Group'] == sel_age]

sel_gender = st.sidebar.selectbox("Genre", ["All"] + sorted(df['Customer_Gender'].dropna().unique()))
if sel_gender != "All":
    filtered = filtered[filtered['Customer_Gender'] == sel_gender]

# ------------------ COUCHE OPERATIONNELLE ------------------
st.header("📊 Opérationnel : Que se passe‑t‑il maintenant ?")
col1, col2, col3, col4 = st.columns(4)
total_profit = filtered['Profit'].sum()
total_revenue = filtered['Revenue'].sum()
total_units = filtered['Order_Quantity'].sum()
margin = (total_profit / total_revenue * 100) if total_revenue else 0
col1.metric("💰 Bénéfice total", f"${total_profit:,.0f}")
col2.metric("📈 Chiffre d'affaires", f"${total_revenue:,.0f}")
col3.metric("🚲 Unités vendues", f"{total_units:,.0f}")
col4.metric("📊 Marge bénéficiaire", f"{margin:.1f}%")

# Comparaison Mois en cours / Mois précédent
filtered['MonthYear'] = filtered['Date'].dt.to_period('M')
curr_month = filtered['MonthYear'].max()
prev_month = curr_month - 1
if prev_month in filtered['MonthYear'].unique():
    curr_profit = filtered[filtered['MonthYear']==curr_month]['Profit'].sum()
    prev_profit = filtered[filtered['MonthYear']==prev_month]['Profit'].sum()
    change = ((curr_profit - prev_profit) / prev_profit * 100) if prev_profit else 0
    st.metric("Évolution mensuelle du bénéfice", f"{change:+.1f}%")

st.subheader("📋 Dernières transactions")
st.dataframe(filtered.sort_values('Date', ascending=False).head(10)[['Date','Country','Product_Category','Order_Quantity','Profit']])

# Tendance quotidienne
daily_profit = filtered.groupby('Date')['Profit'].sum().reset_index()
fig_trend = px.line(daily_profit, x='Date', y='Profit', title="Tendance quotidienne du bénéfice", markers=True)
st.plotly_chart(fig_trend, use_container_width=True)

col_left, col_right = st.columns(2)
with col_left:
    profit_country = filtered.groupby('Country')['Profit'].sum().reset_index()
    fig_country = px.bar(profit_country, x='Country', y='Profit', title="Bénéfice par pays")
    st.plotly_chart(fig_country, use_container_width=True)
with col_right:
    profit_product = filtered.groupby('Product')['Profit'].sum().nlargest(10).reset_index()
    fig_prod = px.bar(profit_product, x='Profit', y='Product', title="Top 10 produits", orientation='h')
    st.plotly_chart(fig_prod, use_container_width=True)

# ------------------ COUCHE ANALYTIQUE (CORRÉLATION + INFÉRENTIELLE) ------------------
st.header("🔬 Analytique : Pourquoi cela arrive‑t‑il ?")
# Matrice de corrélation
numeric = filtered[['Profit','Revenue','Order_Quantity','Unit_Cost','Unit_Price','Customer_Age']].dropna()
corr = numeric.corr()
st.plotly_chart(px.imshow(corr, text_auto=True, title="Matrice de corrélation"), use_container_width=True)

# Graphique interactif X/Y
col_x = st.selectbox("Axe X", numeric.columns, index=2)
col_y = st.selectbox("Axe Y", numeric.columns, index=0)
fig_scatter = px.scatter(numeric, x=col_x, y=col_y, trendline="ols", title=f"{col_y} vs {col_x}")
st.plotly_chart(fig_scatter, use_container_width=True)

# Analyse inférentielle (ANOVA)
st.subheader("Comparaison de groupes (ANOVA)")
cat_var = st.selectbox("Variable catégorielle", ['Customer_Gender','Age_Group','Country','Product_Category'])
groups = [filtered[filtered[cat_var]==val]['Profit'].dropna() for val in filtered[cat_var].unique() if len(filtered[filtered[cat_var]==val])>=2]
if len(groups)>=2:
    f_stat, p_val = f_oneway(*groups)
    st.write(f"**{cat_var} vs Profit** : F = {f_stat:.3f}, p = {p_val:.5f}")
    st.success("Différence significative (p<0.05)" if p_val<0.05 else "Pas de différence significative")
    fig_box = px.box(filtered, x=cat_var, y='Profit', title=f"Distribution du profit par {cat_var}")
    st.plotly_chart(fig_box, use_container_width=True)

# Test t supplémentaire (genre)
if filtered['Customer_Gender'].nunique()==2:
    male = filtered[filtered['Customer_Gender']=='M']['Profit']
    female = filtered[filtered['Customer_Gender']=='F']['Profit']
    t_stat, p_t = ttest_ind(male, female, equal_var=False)
    st.write(f"**Test t Homme vs Femme** : t = {t_stat:.3f}, p = {p_t:.5f}")

# ------------------ COUCHE PREDICTIVE ------------------
st.header("🔮 Prédictif : Que va‑t‑il se passer ?")
# Agrégation mensuelle
monthly = filtered.groupby(filtered['Date'].dt.to_period('M'))['Profit'].sum().reset_index()
monthly['Date'] = monthly['Date'].dt.start_time
monthly = monthly.sort_values('Date')
monthly.rename(columns={'Date':'ds','Profit':'y'}, inplace=True)

if len(monthly) >= 4:
    horizon = st.slider("Horizon de prévision (mois)", 1, 6, 3)
    if prophet_available:
        model = Prophet(yearly_seasonality=False, weekly_seasonality=False, daily_seasonality=False)
        model.fit(monthly)
        future = model.make_future_dataframe(periods=horizon, freq='ME')
        forecast = model.predict(future)
        fig_forecast = model.plot(forecast, xlabel='Date', ylabel='Bénéfice (USD)')
        st.pyplot(fig_forecast)
        st.dataframe(forecast[['ds','yhat','yhat_lower','yhat_upper']].tail(horizon))
    else:
        from sklearn.linear_model import LinearRegression
        import matplotlib.pyplot as plt
        monthly['t'] = np.arange(len(monthly))
        lr = LinearRegression().fit(monthly[['t']], monthly['y'])
        future_t = np.arange(len(monthly), len(monthly)+horizon).reshape(-1,1)
        pred = lr.predict(future_t)
        fig, ax = plt.subplots()
        ax.plot(monthly['ds'], monthly['y'], label='Historique')
        future_dates = pd.date_range(start=monthly['ds'].iloc[-1] + pd.DateOffset(months=1), periods=horizon, freq='ME')
        ax.plot(future_dates, pred, 'r--', label='Prévision (linéaire)')
        ax.legend(); ax.set_title("Prévision bénéfice")
        st.pyplot(fig)
        st.warning("Installez Prophet pour des prévisions avec intervalles de confiance.")
else:
    st.warning("Pas assez de données mensuelles pour la prévision (minimum 4 mois).")

st.caption("Tableau de bord Decision Intelligence – interactif, corrélations, tests statistiques, prévisions.")