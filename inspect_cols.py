import pandas as pd

clubs = pd.read_csv('clubs.csv', nrows=5)
appearances = pd.read_csv('appearances.csv', nrows=5)
players = pd.read_csv('players.csv', nrows=5)
transfers = pd.read_csv('transfers.csv', nrows=5)
valuations = pd.read_csv('player_valuations.csv', nrows=5)

print("CLUBS:", clubs.columns.tolist())
print("APPEARANCES:", appearances.columns.tolist())
print("PLAYERS:", players.columns.tolist())
print("TRANSFERS:", transfers.columns.tolist())
print("VALUATIONS:", valuations.columns.tolist())
