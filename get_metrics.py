import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, average_precision_score

# Load data
transfers = pd.read_csv('merged_training_data.csv')

features = ['age_at_transfer', 'age_squared', 'transfer_fee_numeric', 'val_at_transfer', 'Cluster', 'goals_per_90', 'assists_per_90', 'cards_per_90']
X = transfers[features]
y = transfers['Target_Success'].astype(int)
X['Cluster'] = X['Cluster'].astype('category')

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = lgb.LGBMClassifier(n_estimators=800, max_depth=6, learning_rate=0.01, reg_alpha=0.1, reg_lambda=0.1, random_state=42)
model.fit(X_train, y_train)

preds_proba = model.predict_proba(X_test)[:, 1]
preds_bin = model.predict(X_test)

print("--- Standard Metrics ---")
print(f"Accuracy: {accuracy_score(y_test, preds_bin):.4f}")
print(f"F1 Score: {f1_score(y_test, preds_bin):.4f}")
print(f"Precision: {precision_score(y_test, preds_bin):.4f}")
print(f"Recall: {recall_score(y_test, preds_bin):.4f}")
print(f"ROC-AUC: {roc_auc_score(y_test, preds_proba):.4f}")
print(f"Average Precision: {average_precision_score(y_test, preds_proba):.4f}")
