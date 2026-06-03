# app.py
import streamlit as st
import pandas as pd
import numpy as np
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error
import plotly.express as px

st.set_page_config(page_title="Sales Forecast Dashboard", layout="wide")

# ----------------------------
# 1️⃣ Load data
# ----------------------------
@st.cache_data
def load_data():
    df = pd.read_csv('Sample - Superstore2.csv')
    df['Order Date'] = pd.to_datetime(df['Order Date'].astype(str).str.strip(), errors='coerce')
    df['Ship Date'] = pd.to_datetime(df['Ship Date'].astype(str).str.strip(), errors='coerce')
    df['Category_Segment'] = df['Category'] + '_' + df['Segment']
    return df

df = load_data()

# ----------------------------
# 2️⃣ Sidebar filters
# ----------------------------
st.sidebar.header("Filters")
time_granularity = st.sidebar.radio("Select Time Granularity", ["Weekly", "Monthly", "Yearly"])
regions = df['Region'].unique().tolist()
categories = df['Category_Segment'].unique().tolist()

selected_region = st.sidebar.selectbox("Select Region", ["All"] + regions)
selected_category = st.sidebar.selectbox("Select Category × Segment", ["All"] + categories)

df_filtered = df.copy()
if selected_region != "All":
    df_filtered = df_filtered[df_filtered['Region'] == selected_region]
if selected_category != "All":
    df_filtered = df_filtered[df_filtered['Category_Segment'] == selected_category]

# ----------------------------
# 3️⃣ Aggregate sales based on granularity
# ----------------------------
freq = 'W' if time_granularity == "Weekly" else 'M' if time_granularity == "Monthly" else 'Y'

agg_sales = df_filtered.groupby([pd.Grouper(key='Order Date', freq=freq), 'Category_Segment', 'Region'])['Sales'].sum() \
            .unstack(['Category_Segment', 'Region'], fill_value=0).reset_index()

agg_sales['y'] = agg_sales.iloc[:, 1:].sum(axis=1)
agg_sales['y'] = agg_sales['y'].replace(0, 1)
agg_sales['y'] = agg_sales['y'].clip(upper=agg_sales['y'].quantile(0.99))
agg_sales['y'] = agg_sales['y'].rolling(3, min_periods=1).mean()

agg_sales.columns = ['ds'] + ['{}_{}'.format(col[0], col[1]) for col in agg_sales.columns[1:-1]] + ['y']
prophet_df = agg_sales.copy()

# ----------------------------
# 4️⃣ Initialize Prophet
# ----------------------------
model = Prophet(
    weekly_seasonality=(freq == 'W'),
    yearly_seasonality=True,
    seasonality_mode='additive',
    changepoint_prior_scale=0.2
)

for col in prophet_df.columns[1:-1]:
    model.add_regressor(col, mode='additive')

model.fit(prophet_df)

# ----------------------------
# 5️⃣ Future dataframe
# ----------------------------
n_future = 52 if freq == 'W' else 12 if freq == 'M' else 5
future = model.make_future_dataframe(periods=n_future, freq=freq)

for col in prophet_df.columns[1:-1]:
    last_values = prophet_df[col].values
    if len(last_values) > 1:
        safe_values = np.where(last_values[:-1] == 0, 1, last_values[:-1])
        growth_rates = np.diff(last_values) / safe_values
        avg_growth = np.nanmean(growth_rates)
    else:
        avg_growth = 0
    avg_growth = np.clip(avg_growth, -0.05, 0.05)
    last_value = last_values[-1]
    future_values = [last_value * ((1 + avg_growth) ** i) for i in range(1, n_future + 1)]
    future.loc[:, col] = list(last_values) + future_values

forecast = model.predict(future)
forecast['yhat'] = forecast['yhat'].clip(lower=0)

# ----------------------------
# 6️⃣ Evaluation metrics
# ----------------------------
df_eval = forecast[forecast['ds'].isin(prophet_df['ds'])]
y_true = prophet_df['y'].values
y_pred = df_eval['yhat'].values

mae = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))
smape = 100 * np.mean(2 * np.abs(y_pred - y_true) / (np.abs(y_pred) + np.abs(y_true)))

st.title(f"📈 Sales Forecast Dashboard ({time_granularity})")
st.markdown(f"**Forecast Metrics:** MAE = {mae:.2f}, RMSE = {rmse:.2f}, SMAPE = {smape:.2f}%")

# ----------------------------
# Dynamic Title
# ----------------------------
region_text = selected_region if selected_region != "All" else "All Regions"
category_text = selected_category if selected_category != "All" else "All Categories"
st.markdown(f"**Region:** {region_text} | **Category × Segment:** {category_text}")

# ----------------------------
# 7️⃣ Insight cards (fixed delta)
# ----------------------------
top_period = agg_sales.loc[agg_sales['y'].idxmax()]
low_period = agg_sales.loc[agg_sales['y'].idxmin()]

prev_top_y = agg_sales['y'].iloc[agg_sales['y'].idxmax() - 1] if agg_sales['y'].idxmax() > 0 else 0
prev_low_y = agg_sales['y'].iloc[agg_sales['y'].idxmin() - 1] if agg_sales['y'].idxmin() > 0 else 0

col1, col2 = st.columns(2)

# Top Period
top_delta = top_period['y'] - prev_top_y if agg_sales['y'].idxmax() > 0 else 0
col1.metric(
    label=f"Top Period ({top_period['ds'].strftime('%B %Y') if freq != 'Y' else top_period['ds'].year})",
    value=f"{top_period['y']:.2f}",
    delta=f"{top_delta:.2f}",
)

# Low Period
low_delta = low_period['y'] - prev_low_y if agg_sales['y'].idxmin() > 0 else -low_period['y']
col2.metric(
    label=f"Low Period ({low_period['ds'].strftime('%B %Y') if freq != 'Y' else low_period['ds'].year})",
    value=f"{low_period['y']:.2f}",
    delta=f"{low_delta:.2f}",
)

# ----------------------------
# 8️⃣ Forecast plot
# ----------------------------
st.subheader(f"{time_granularity} Forecast")
fig_forecast = px.line(forecast, x='ds', y='yhat', title=f'{time_granularity} Sales Forecast')
fig_forecast.add_scatter(x=prophet_df['ds'], y=prophet_df['y'], mode='markers', name='Actual')

# Highlight top and low periods
fig_forecast.add_scatter(x=[top_period['ds']], y=[top_period['y']], mode='markers+text',
                         marker=dict(color='green', size=12), text=["Top"], textposition="top center")
fig_forecast.add_scatter(x=[low_period['ds']], y=[low_period['y']], mode='markers+text',
                         marker=dict(color='red', size=12), text=["Low"], textposition="bottom center")

st.plotly_chart(fig_forecast, use_container_width=True)

# ----------------------------
# 9️⃣ Forecast components
# ----------------------------
st.subheader(f"{time_granularity} Forecast Components")
fig_components = model.plot_components(forecast)
st.pyplot(fig_components)
