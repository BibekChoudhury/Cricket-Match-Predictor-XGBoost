import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score
import joblib
import os

# Import the custom tools we built in our other files
from elo_rating import build_elo_features, elo
from data_clean import load_and_combine_data, clean_data

# ---------------------------------------------------------
# 1. PREPARE THE DATA 
# ---------------------------------------------------------
# Clear the Elo memory just in case we run this script multiple times
elo.clear()

# Run our automated cleaning pipeline to grab the CSVs and polish the data
df = load_and_combine_data(folder_path="datasets/ICC-PyData-Project")
df = clean_data(df)

# TIME MACHINE SPLIT: 
# We train the model on the past (before 2019) so it learns the rules of cricket.
# Then we test it on the future (2019 onwards) to see if it can predict matches it has never seen.
train_df = df[df['date'] < '2019-01-01'].copy()
val_df = df[df['date'] >= '2019-01-01'].copy()

# ---------------------------------------------------------
# 2. CALCULATE THE ELO RATINGS (THE MATH ENGINE)
# ---------------------------------------------------------
# Update=True: The model calculates the pre-match rating, then updates the ratings based on who won.
train_df = build_elo_features(train_df, update=True)

# Update=False: We freeze the ratings! We just want to know how strong the teams were 
# going into these future matches without changing their baseline scores.
val_df = build_elo_features(val_df, update=False)

# ---------------------------------------------------------
# 3. SET UP THE TEST FOR XGBOOST
# ---------------------------------------------------------
# Our target goal: Did Team 1 win? (Creates a 1 if they won, 0 if they lost)
train_df['t1_win'] = (train_df['winner'] == train_df['team1']).astype(int)
val_df['t1_win'] = (val_df['winner'] == val_df['team1']).astype(int)

# The 4 specific clues (features) we are allowing the model to look at to make its guess
features = ['t1_elo', 't2_elo', 't1_home', 't2_home']

# X = The Clues. y = The Answers.
X_train = train_df[features]   # The clues from the past
y_train = train_df['t1_win']   # The answers from the past

X_val = val_df[features]       # The clues from the future (To test against)
y_val = val_df['t1_win']       # The answers from the future (To grade the test)

# ---------------------------------------------------------
# 4. TRAIN THE A.I. BRAIN
# ---------------------------------------------------------
model = xgb.XGBClassifier(
    n_estimators=100,      # How many decision trees to build (100 is enough for a small dataset)
    max_depth=3,           # How complex the rules can be (Kept low at 3 to prevent overthinking)
    learning_rate=0.1,     # How fast it learns from its mistakes
    subsample=0.8,         # Uses 80% of the data per tree to prevent memorizing the dataset
    colsample_bytree=0.8,  # Uses 80% of the features per tree
    random_state=42        # Ensures we get the exact same results every time we run it
)

# Feed the past clues and past answers to the model so it can learn the patterns
model.fit(X_train, y_train)

# ---------------------------------------------------------
# 5. GRADE THE EXAM & SAVE
# ---------------------------------------------------------
# Ask the model to guess the winners of the future matches using only the clues
y_pred = model.predict(X_val)

# Compare the model's guesses to the actual real-world answers
acc = accuracy_score(y_val, y_pred)
print("✅ Validation Accuracy:", round(acc * 100, 2), "%")

# Create a folder to store our saved files if it doesn't exist yet
if not os.path.exists("trained_model_file"):
    os.makedirs("trained_model_file")

# Save the trained brain (model) and the team ratings (elo_dict) so our UI can use them
joblib.dump(model, "trained_model_file/model.pkl")
joblib.dump(elo, "trained_model_file/elo_dict.pkl")

print("✅ Model and Elo Dictionary saved successfully")