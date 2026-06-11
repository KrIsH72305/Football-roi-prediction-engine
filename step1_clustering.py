import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings('ignore')

print("1. Loading Data...")
players = pd.read_csv('players.csv')
appearances = pd.read_csv('appearances.csv')

print("2. Filtering for Top 5 European Leagues...")
top_5_leagues = ['GB1', 'ES1', 'IT1', 'L1', 'FR1']
players = players[players['current_club_domestic_competition_id'].isin(top_5_leagues)]

print(f"Total players in Top 5 Leagues: {len(players)}")

print("3. Aggregating Match Appearances...")
# Aggregate appearances to get total stats per player
app_agg = appearances.groupby('player_id').agg({
    'minutes_played': 'sum',
    'goals': 'sum',
    'assists': 'sum',
    'yellow_cards': 'sum',
    'red_cards': 'sum'
}).reset_index()

# Merge with players
df = pd.merge(players[['player_id', 'name', 'position']], app_agg, on='player_id', how='inner')

# Filter out players with less than 900 minutes (10 full games) to ensure statistical significance
df = df[df['minutes_played'] >= 900]

print("4. Feature Engineering (Per-90 Metrics)...")
df['goals_per_90'] = (df['goals'] / df['minutes_played']) * 90
df['assists_per_90'] = (df['assists'] / df['minutes_played']) * 90
df['cards_per_90'] = ((df['yellow_cards'] + df['red_cards']) / df['minutes_played']) * 90

# Select features for clustering (ignoring Goalkeepers for tactical clustering)
df_field = df[df['position'] != 'Goalkeeper'].copy()
features = ['goals_per_90', 'assists_per_90', 'cards_per_90']

X = df_field[features]

print("5. Running K-Means Clustering...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# We will cluster into 4 tactical roles (e.g., Goalscorers, Playmakers, Aggressive Defenders, Balanced)
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
df_field['Cluster'] = kmeans.fit_predict(X_scaled)

# Add PCA for 2D visualization later
pca = PCA(n_components=2)
pca_coords = pca.fit_transform(X_scaled)
df_field['PCA_X'] = pca_coords[:, 0]
df_field['PCA_Y'] = pca_coords[:, 1]

# View cluster centroids to name them
centroids = scaler.inverse_transform(kmeans.cluster_centers_)
centroid_df = pd.DataFrame(centroids, columns=features)
centroid_df['Cluster'] = range(4)
print("\nCluster Profiles (Average Per-90 Stats):")
print(centroid_df.to_string(index=False))

print("\nSaving clustered players to 'player_clusters.csv'...")
df_field.to_csv('player_clusters.csv', index=False)
print("Done!")
