"""
Business Outcome Predictor — Sales Forecasting (Full Project)
Author: Generated sample
This script is designed to be run locally. It performs:
 - Loading of retail_sales.csv
 - Cleaning and aggregation
 - EDA (saves plots)
 - Feature engineering (lags, rolling means, calendar features)
 - Train two models (RandomForest, XGBoost or GradientBoosting)
 - Evaluation and saving outputs (models, predictions, metrics, plots)

Run:
    python retail_sales_notebook.py

Outputs:
 - ./models/ (saved pipelines)
 - predictions_test_set.csv
 - metrics_comparison.csv
 - plots: global_sales.png, sample_store_timeseries.png, residuals_rf.png, feature_importances.png
"""

import warnings
warnings.filterwarnings("ignore")

import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / 'retail_sales.csv'
if not DATA_PATH.exists():
    raise FileNotFoundError("Place retail_sales.csv in the same folder as this script.")

print("Loading data:", DATA_PATH)
df = pd.read_csv(DATA_PATH, parse_dates=['date'])
print("Raw rows:", len(df))

# Compute sales if missing
if 'sales' not in df.columns and {'price','quantity'}.issubset(df.columns):
    df['sales'] = df['price'] * df['quantity']

# Aggregate to daily store-level sales
daily = df.groupby(['date','store_id'], as_index=False)['sales'].sum()

# --- Cleaning ---
daily = daily.dropna(subset=['date','sales'])
daily = daily[daily['sales'] >= 0]
upper = daily['sales'].quantile(0.999)
daily = daily[daily['sales'] <= upper]

# Reindex to full date range per store
min_date = daily['date'].min()
max_date = daily['date'].max()
full_dates = pd.date_range(min_date, max_date, freq='D')
stores = daily['store_id'].unique()
rows = []
for s in stores:
    tmp = daily[daily['store_id']==s].set_index('date').reindex(full_dates).rename_axis('date').reset_index()
    tmp['store_id'] = s
    tmp['sales'] = tmp['sales'].fillna(0)
    rows.append(tmp)
daily = pd.concat(rows, ignore_index=True)
daily = daily.sort_values(['store_id','date']).reset_index(drop=True)

# --- EDA (save plots) ---
os.makedirs(BASE_DIR / 'plots', exist_ok=True)
agg_global = daily.groupby('date', as_index=False)['sales'].sum()

plt.figure(figsize=(12,4))
plt.plot(agg_global['date'], agg_global['sales'])
plt.title('Global daily sales')
plt.xlabel('Date'); plt.ylabel('Sales')
plt.tight_layout(); plt.savefig(BASE_DIR / 'plots' / 'global_sales.png'); plt.close()

# sample store
sample_store = stores[0]
tmp = daily[daily['store_id']==sample_store]
plt.figure(figsize=(12,4))
plt.plot(tmp['date'], tmp['sales'])
plt.title(f'Daily sales - store {sample_store}')
plt.tight_layout(); plt.savefig(BASE_DIR / 'plots' / 'sample_store_timeseries.png'); plt.close()

plt.figure(figsize=(6,4))
plt.hist(daily['sales'], bins=60)
plt.title('Sales distribution (store-days)')
plt.tight_layout(); plt.savefig(BASE_DIR / 'plots' / 'sales_distribution.png'); plt.close()

# --- Feature engineering ---
daily['dayofweek'] = daily['date'].dt.dayofweek
daily['month'] = daily['date'].dt.month
daily['day'] = daily['date'].dt.day
daily['is_month_start'] = daily['date'].dt.is_month_start.astype(int)

for lag in (1,7,14):
    daily[f'lag_{lag}'] = daily.groupby('store_id')['sales'].shift(lag)

daily['roll_mean_7'] = daily.groupby('store_id')['sales'].shift(1).rolling(window=7).mean().reset_index(level=0, drop=True)
daily['roll_mean_30'] = daily.groupby('store_id')['sales'].shift(1).rolling(window=30).mean().reset_index(level=0, drop=True)

daily_model = daily.dropna().copy()
print("Rows after feature engineering:", len(daily_model))

FEATURES = ['dayofweek','month','day','is_month_start','lag_1','lag_7','lag_14','roll_mean_7','roll_mean_30']
TARGET = 'sales'

X = daily_model[FEATURES]
y = daily_model[TARGET]

# Train/test split by date (last 20% as test)
split_date = daily_model['date'].quantile(0.8)
train_idx = daily_model['date'] <= split_date
X_train, X_test = X[train_idx], X[~train_idx]
y_train, y_test = y[train_idx], y[~train_idx]
print("Train rows:", len(X_train), "Test rows:", len(X_test))

# Preprocessing
cat_features = ['dayofweek','month','is_month_start']
num_features = [c for c in FEATURES if c not in cat_features]

preprocessor = ColumnTransformer(transformers=[
    ('num', StandardScaler(), num_features),
    ('cat', OneHotEncoder(handle_unknown='ignore'), cat_features),
])

os.makedirs(BASE_DIR / 'models', exist_ok=True)

# Model 1: Random Forest
rf_pipeline = Pipeline([('pre', preprocessor), ('model', RandomForestRegressor(n_estimators=150, random_state=42))])
rf_pipeline.fit(X_train, y_train)
rf_pred = rf_pipeline.predict(X_test)

# Model 2: XGBoost or GradientBoosting
try:
    from xgboost import XGBRegressor
    model2 = XGBRegressor(n_estimators=300, random_state=42, verbosity=0)
except Exception:
    model2 = GradientBoostingRegressor(n_estimators=300, random_state=42)

model2_pipeline = Pipeline([('pre', preprocessor), ('model', model2)])
model2_pipeline.fit(X_train, y_train)
model2_pred = model2_pipeline.predict(X_test)

# Metrics
def regression_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mask = y_true != 0
    mape = (np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])).mean() * 100 if mask.sum()>0 else np.nan
    return {'rmse': rmse, 'mae': mae, 'r2': r2, 'mape%': mape}

metrics_rf = regression_metrics(y_test, rf_pred)
metrics_m2 = regression_metrics(y_test, model2_pred)

import pandas as pd
cmp = pd.DataFrame([metrics_rf, metrics_m2], index=['RandomForest','Model2'])
cmp.to_csv(BASE_DIR / 'models' / 'metrics_comparison.csv')

# Save predictions
pred_df = daily_model.loc[~train_idx, ['date','store_id']].copy()
pred_df['actual'] = y_test.values
pred_df['rf_pred'] = rf_pred
pred_df['model2_pred'] = model2_pred
pred_df.to_csv(BASE_DIR / 'predictions_test_set.csv', index=False)

# Save models
joblib.dump(rf_pipeline, BASE_DIR / 'models' / 'rf_pipeline.joblib')
joblib.dump(model2_pipeline, BASE_DIR / 'models' / 'model2_pipeline.joblib')

# Plots: residuals and feature importances
resid = y_test.values - rf_pred
plt.figure(figsize=(6,4))
plt.hist(resid, bins=50)
plt.title('Residuals (RF)')
plt.tight_layout(); plt.savefig(BASE_DIR / 'plots' / 'residuals_rf.png'); plt.close()

try:
    rf_feat = rf_pipeline.named_steps['model']
    ohe = rf_pipeline.named_steps['pre'].named_transformers_['cat']
    ohe_features = list(ohe.get_feature_names_out(cat_features))
    all_feat_names = num_features + ohe_features
    importances = rf_feat.feature_importances_
    feat_imp = pd.Series(importances, index=all_feat_names).sort_values(ascending=False).head(30)
    plt.figure(figsize=(10,4))
    feat_imp.plot(kind='bar')
    plt.tight_layout(); plt.savefig(BASE_DIR / 'plots' / 'feature_importances.png'); plt.close()
except Exception as e:
    print("Feature importances skipped:", e)

print("Saved models, predictions, metrics, and plots.")
