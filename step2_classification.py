import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
import warnings
warnings.filterwarnings('ignore')

print("1. Loading Datasets...")
transfers = pd.read_csv('transfers.csv')
valuations = pd.read_csv('player_valuations.csv')
players = pd.read_csv('players.csv')
clusters = pd.read_csv('player_clusters.csv')

print("2. Formatting Dates and Cleaning Loan Transfers...")
transfers['transfer_date'] = pd.to_datetime(transfers['transfer_date'], errors='coerce')
valuations['date'] = pd.to_datetime(valuations['date'], errors='coerce')
players['date_of_birth'] = pd.to_datetime(players['date_of_birth'], errors='coerce')

# Filter for transfers of clustered players
transfers = transfers[transfers['player_id'].isin(clusters['player_id'])].copy()
transfers = transfers[transfers['transfer_date'].dt.year >= 2015].copy()

# FILTER OUT LOANS: Loans don't generate permanent ROI.
transfers['transfer_fee'] = transfers['transfer_fee'].astype(str).str.lower()
transfers = transfers[~transfers['transfer_fee'].str.contains('loan', na=False)].copy()

# Extract Numeric Transfer Fee
def clean_fee(fee_str):
    if pd.isna(fee_str) or fee_str == 'nan' or fee_str == '-':
        return 0.0
    fee_str = str(fee_str).lower().replace('€', '')
    if 'free transfer' in fee_str or '?' in fee_str:
        return 0.0
    multiplier = 1
    if 'm' in fee_str:
        multiplier = 1000000
        fee_str = fee_str.replace('m', '')
    elif 'k' in fee_str:
        multiplier = 1000
        fee_str = fee_str.replace('k', '')
    try:
        return float(fee_str) * multiplier
    except:
        return 0.0

transfers['transfer_fee_numeric'] = transfers['transfer_fee'].apply(clean_fee)

print("3. Calculating Transfer ROI and Baseline Market Value...")
def get_roi_features(row):
    pid = row['player_id']
    t_date = row['transfer_date']
    
    p_vals = valuations[valuations['player_id'] == pid]
    if p_vals.empty: return pd.Series({'val_at_transfer': 0.0, 'Target_Success': np.nan})
        
    vals_before = p_vals[p_vals['date'] <= t_date]
    val_at_transfer = p_vals['market_value_in_eur'].iloc[0] if vals_before.empty else vals_before.sort_values('date', ascending=False)['market_value_in_eur'].iloc[0]
        
    end_date = t_date + pd.DateOffset(months=18)
    vals_after = p_vals[(p_vals['date'] > t_date) & (p_vals['date'] <= end_date)]
    
    if vals_after.empty: 
        return pd.Series({'val_at_transfer': val_at_transfer, 'Target_Success': 0})
        
    max_val_after = vals_after['market_value_in_eur'].max()
    if val_at_transfer == 0:
        success = 1 if max_val_after > 0 else 0
    else:
        roi = (max_val_after - val_at_transfer) / val_at_transfer
        success = 1 if roi >= 0.15 else 0
        
    return pd.Series({'val_at_transfer': val_at_transfer, 'Target_Success': success})

roi_features = transfers.apply(get_roi_features, axis=1)
transfers = pd.concat([transfers, roi_features], axis=1)
transfers = transfers.dropna(subset=['Target_Success'])

print("4. Building Advanced Feature Matrix...")
# Age and Age Squared
transfers = pd.merge(transfers, players[['player_id', 'date_of_birth']], on='player_id', how='left')
transfers['age_at_transfer'] = (transfers['transfer_date'] - transfers['date_of_birth']).dt.days / 365.25
transfers['age_squared'] = transfers['age_at_transfer'] ** 2

# Cluster
transfers = pd.merge(transfers, clusters[['player_id', 'Cluster', 'goals_per_90', 'assists_per_90', 'cards_per_90']], on='player_id', how='left')

features = ['age_at_transfer', 'age_squared', 'transfer_fee_numeric', 'val_at_transfer', 'Cluster', 'goals_per_90', 'assists_per_90', 'cards_per_90']
X = transfers[features]
y = transfers['Target_Success'].astype(int)
X['Cluster'] = X['Cluster'].astype('category')

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("5. Training Optimized LightGBM Classifier...")
# Hyperparameter Tuning
model = lgb.LGBMClassifier(
    n_estimators=800, 
    max_depth=6, 
    learning_rate=0.01, 
    reg_alpha=0.1, 
    reg_lambda=0.1,
    random_state=42
)
model.fit(X_train, y_train)

preds = model.predict_proba(X_test)[:, 1]
print("\n--- Model Evaluation ---")
print(f"ROC-AUC Score: {roc_auc_score(y_test, preds):.4f}")
print(f"Average Precision (AP): {average_precision_score(y_test, preds):.4f}")

transfers.to_csv('merged_training_data.csv', index=False)
print("Done!")
