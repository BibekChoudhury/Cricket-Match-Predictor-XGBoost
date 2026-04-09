import pandas as pd
from elo_rating import build_elo_features, elo

data = {
    'team1': ['India', 'Australia', 'India', 'England'],
    'team2': ['Australia', 'India', 'England', 'India'],
    'winner': ['India', 'Australia', 'England', 'India' ],
    'venue': ['Mumbai', 'Sydney', 'London', 'Manchester']
}

df = pd.DataFrame(data)

df = build_elo_features(df, update=True)

print(df)