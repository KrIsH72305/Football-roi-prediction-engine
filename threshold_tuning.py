import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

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

# Find the threshold that maximizes accuracy
best_acc = 0
best_thresh = 0.5

for thresh in np.arange(0.3, 0.8, 0.01):
    preds_bin = (preds_proba >= thresh).astype(int)
    acc = accuracy_score(y_test, preds_bin)
    if acc > best_acc:
        best_acc = acc
        best_thresh = thresh

print(f"Default Accuracy (50% threshold): {accuracy_score(y_test, (preds_proba >= 0.5).astype(int)):.4f}")
print(f"Optimal Threshold: {best_thresh:.2f}")
print(f"Maximized Accuracy: {best_acc:.4f}")
