import nbformat as nbf

nb = nbf.v4.new_notebook()

# 1. Title Markdown
title_md = """# AI-Powered Football Transfer Recommendation Engine
**Author:** Krishna
**Project Goal:** Build an end-to-end Machine Learning pipeline to predict Football Transfer ROI (Return on Investment) and recommend players based on behavioral clustering.

This project solves three distinct ML problems:
1. **Unsupervised Learning (K-Means):** Clustering players into tactical roles based on per-90 match event data.
2. **Supervised Learning (LightGBM):** Predicting if a multimillion-dollar permanent transfer will be a 'Success' (ROI > 15%).
3. **Recommendation Engine:** Combining the models to recommend high-ROI transfer targets for clubs."""

# 2. Imports
imports_code = """import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
import warnings
warnings.filterwarnings('ignore')"""

# 3. Data Loading
data_md = """## 1. Data Ingestion & Preprocessing
Loading the Transfermarkt dataset and filtering for the Top 5 European Leagues."""
data_code = """players = pd.read_csv('players.csv')
appearances = pd.read_csv('appearances.csv')
transfers = pd.read_csv('transfers.csv')
valuations = pd.read_csv('player_valuations.csv')

top_5_leagues = ['GB1', 'ES1', 'IT1', 'L1', 'FR1']
players = players[players['current_club_domestic_competition_id'].isin(top_5_leagues)]
print(f"Total players in Top 5 Leagues: {len(players)}")"""

# 4. Clustering
cluster_md = """## 2. Unsupervised Clustering (Playing Styles)
We aggregate event data to calculate per-90 metrics, then use K-Means to discover hidden tactical roles (Clusters)."""
cluster_code = """app_agg = appearances.groupby('player_id').agg({
    'minutes_played': 'sum', 'goals': 'sum', 'assists': 'sum', 
    'yellow_cards': 'sum', 'red_cards': 'sum'
}).reset_index()

df = pd.merge(players[['player_id', 'name', 'position']], app_agg, on='player_id', how='inner')
df = df[(df['minutes_played'] >= 900) & (df['position'] != 'Goalkeeper')].copy()

df['goals_per_90'] = (df['goals'] / df['minutes_played']) * 90
df['assists_per_90'] = (df['assists'] / df['minutes_played']) * 90
df['cards_per_90'] = ((df['yellow_cards'] + df['red_cards']) / df['minutes_played']) * 90

features = ['goals_per_90', 'assists_per_90', 'cards_per_90']
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[features])

kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X_scaled)

clusters = df[['player_id', 'Cluster', 'goals_per_90', 'assists_per_90', 'cards_per_90']]
print("Players successfully clustered into 4 behavioral profiles.")"""

# 5. Target Definition
target_md = """## 3. Defining Transfer ROI and Financial Features
We define a transfer as a 'Success' (1) if the player's market value increased by at least 15% within 18 months. We explicitly filter out loan transfers, as they do not generate permanent financial ROI for the borrowing club."""
target_code = """transfers['transfer_date'] = pd.to_datetime(transfers['transfer_date'], errors='coerce')
valuations['date'] = pd.to_datetime(valuations['date'], errors='coerce')
players['date_of_birth'] = pd.to_datetime(players['date_of_birth'], errors='coerce')

transfers = transfers[transfers['player_id'].isin(clusters['player_id'])].copy()
transfers = transfers[transfers['transfer_date'].dt.year >= 2015].copy()

# Filter out loans
transfers['transfer_fee'] = transfers['transfer_fee'].astype(str).str.lower()
transfers = transfers[~transfers['transfer_fee'].str.contains('loan', na=False)].copy()

def clean_fee(fee_str):
    if pd.isna(fee_str) or fee_str in ['nan', '-']: return 0.0
    fee_str = str(fee_str).lower().replace('€', '')
    if 'free transfer' in fee_str or '?' in fee_str: return 0.0
    mult = 1000000 if 'm' in fee_str else (1000 if 'k' in fee_str else 1)
    fee_str = fee_str.replace('m', '').replace('k', '')
    try: return float(fee_str) * mult
    except: return 0.0

transfers['transfer_fee_numeric'] = transfers['transfer_fee'].apply(clean_fee)

def get_roi_features(row):
    pid, t_date = row['player_id'], row['transfer_date']
    p_vals = valuations[valuations['player_id'] == pid]
    if p_vals.empty: return pd.Series({'val_at_transfer': 0.0, 'Target_Success': np.nan})
        
    vals_before = p_vals[p_vals['date'] <= t_date]
    val_at_transfer = p_vals['market_value_in_eur'].iloc[0] if vals_before.empty else vals_before.sort_values('date', ascending=False)['market_value_in_eur'].iloc[0]
        
    end_date = t_date + pd.DateOffset(months=18)
    vals_after = p_vals[(p_vals['date'] > t_date) & (p_vals['date'] <= end_date)]
    if vals_after.empty: return pd.Series({'val_at_transfer': val_at_transfer, 'Target_Success': 0})
        
    max_val_after = vals_after['market_value_in_eur'].max()
    if val_at_transfer == 0: success = 1 if max_val_after > 0 else 0
    else: success = 1 if ((max_val_after - val_at_transfer) / val_at_transfer) >= 0.15 else 0
        
    return pd.Series({'val_at_transfer': val_at_transfer, 'Target_Success': success})

roi_features = transfers.apply(get_roi_features, axis=1)
transfers = pd.concat([transfers, roi_features], axis=1).dropna(subset=['Target_Success'])
print(f"Success Rate (Target=1): {transfers['Target_Success'].mean():.2%}")"""

# 6. Classification
clf_md = """## 4. Advanced LightGBM Classification
Training an optimized Gradient Boosting model with advanced features like `age_squared` (to capture non-linear aging) and financial investment baselines."""
clf_code = """transfers = pd.merge(transfers, players[['player_id', 'date_of_birth']], on='player_id', how='left')
transfers['age_at_transfer'] = (transfers['transfer_date'] - transfers['date_of_birth']).dt.days / 365.25
transfers['age_squared'] = transfers['age_at_transfer'] ** 2
transfers = pd.merge(transfers, clusters[['player_id', 'Cluster', 'goals_per_90', 'assists_per_90', 'cards_per_90']], on='player_id', how='left')

features = ['age_at_transfer', 'age_squared', 'transfer_fee_numeric', 'val_at_transfer', 'Cluster', 'goals_per_90', 'assists_per_90', 'cards_per_90']
X = transfers[features]
y = transfers['Target_Success'].astype(int)
X['Cluster'] = X['Cluster'].astype('category')

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = lgb.LGBMClassifier(n_estimators=800, max_depth=6, learning_rate=0.01, reg_alpha=0.1, reg_lambda=0.1, random_state=42)
model.fit(X_train, y_train)

preds = model.predict_proba(X_test)[:, 1]
print(f"ROC-AUC Score: {roc_auc_score(y_test, preds):.4f}")
print(f"Average Precision (AP): {average_precision_score(y_test, preds):.4f}")"""

# 7. Recommendation Engine
rec_md = """## 5. The Recommendation Engine
A business-facing function that takes a budget and a desired playing style, and returns the highest-ROI transfer targets."""
rec_code = """def recommend_transfer(budget_eur, target_cluster, top_n=5):
    pool = df[df['Cluster'] == target_cluster].copy()
    current_vals = valuations.sort_values('date').groupby('player_id').tail(1)
    pool = pd.merge(pool, current_vals[['player_id', 'market_value_in_eur']], on='player_id', how='left')
    
    pool = pool[(pool['market_value_in_eur'] > 0) & (pool['market_value_in_eur'] <= budget_eur)]
    
    pool = pd.merge(pool, players[['player_id', 'date_of_birth']], on='player_id', how='left')
    pool['age_at_transfer'] = (pd.Timestamp.now() - pd.to_datetime(pool['date_of_birth'])).dt.days / 365.25
    pool['age_squared'] = pool['age_at_transfer'] ** 2
    
    # We simulate a 'free transfer' fee for the recommendation pool to test pure player ROI
    pool['transfer_fee_numeric'] = 0.0
    pool['val_at_transfer'] = pool['market_value_in_eur']
    
    X_pool = pool[['age_at_transfer', 'age_squared', 'transfer_fee_numeric', 'val_at_transfer', 'Cluster', 'goals_per_90', 'assists_per_90', 'cards_per_90']]
    X_pool['Cluster'] = X_pool['Cluster'].astype('category')
    
    pool['ROI_Success_Probability'] = model.predict_proba(X_pool)[:, 1]
    
    return pool[['name', 'age_at_transfer', 'market_value_in_eur', 'ROI_Success_Probability']].sort_values('ROI_Success_Probability', ascending=False).head(top_n)

# Example: Recommend a player matching Tactical Cluster 3 for under €40M
recommendations = recommend_transfer(budget_eur=40000000, target_cluster=3)
print("Top Recommended Transfers (Budget < €40M, Tactical Cluster 3):")
display(recommendations)"""

# Add cells to notebook
nb.cells = [
    nbf.v4.new_markdown_cell(title_md),
    nbf.v4.new_code_cell(imports_code),
    nbf.v4.new_markdown_cell(data_md),
    nbf.v4.new_code_cell(data_code),
    nbf.v4.new_markdown_cell(cluster_md),
    nbf.v4.new_code_cell(cluster_code),
    nbf.v4.new_markdown_cell(target_md),
    nbf.v4.new_code_cell(target_code),
    nbf.v4.new_markdown_cell(clf_md),
    nbf.v4.new_code_cell(clf_code),
    nbf.v4.new_markdown_cell(rec_md),
    nbf.v4.new_code_cell(rec_code)
]

with open('Amazon_ML_Project.ipynb', 'w') as f:
    nbf.write(nb, f)
print("Advanced Jupyter Notebook 'Amazon_ML_Project.ipynb' created successfully!")
