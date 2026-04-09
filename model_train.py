import streamlit as st
import pandas as pd
import joblib

# 1. Load your trained model AND the Elo dictionary
model = joblib.load("trained_model_file/model.pkl")
elo_dict = joblib.load("trained_model_file/elo_dict.pkl")

# --- THE HEURISTIC OVERRIDE SETTINGS ---
# Since we didn't train the model on the toss, we manually apply a bonus!
TOSS_BONUS_PERCENT = 3.5  # Winning the toss gives a flat 3.5% bump

st.title("🏆 Live Match Predictor")
st.write("Enter the match conditions below to calculate the live win probability.")

# 2. UI Inputs 

# Create the master list of all 20 teams in your dataset
ALL_TEAMS = [
    "india", "australia", "england", "new zealand", "south africa", 
    "pakistan", "west indies", "sri lanka", "bangladesh", "afghanistan", 
    "zimbabwe", "ireland", "netherlands", "scotland", "uae", 
    "kenya", "canada", "namibia", "bermuda", "east africa"
]

col1, col2 = st.columns(2)
# 2. UI Inputs 
col1, col2 = st.columns(2)
with col1:
    # Uses the master list, defaults to the 1st item (india)
    team1 = st.selectbox("Select Team 1", ALL_TEAMS, index=0) 
with col2:
    # Uses the master list, defaults to the 2nd item (australia)
    team2 = st.selectbox("Select Team 2", ALL_TEAMS, index=1) 

# And remember your venue is now using the dictionary keys!
venue_list = list(FULL_VENUE_MAP.keys())
venue = st.selectbox("Match Venue", venue_list)

st.markdown("---")
st.subheader("🪙 Toss Conditions")
col_toss1, col_toss2 = st.columns(2)
with col_toss1:
    toss_winner = st.radio("Who won the toss?", [team1, team2])
with col_toss2:
    toss_decision = st.radio("What did they choose?", ["bat", "field"])

if st.button("Predict Match"):
    if team1 == team2:
        st.error("Teams must be different!")
    else:
        # 3. GET THE REAL ELO RATINGS
        t1_elo = elo_dict.get(team1, 1500)
        t2_elo = elo_dict.get(team2, 1500)
        
        # 4. CALCULATE REAL HOME ADVANTAGE
        # 4. CALCULATE REAL HOME ADVANTAGE
        venue_country_map = {
            'hobart': 'australia', 'canberra': 'australia', 'sydney': 'australia', 'melbourne': 'australia', 'brisbane': 'australia', 'adelaide': 'australia', 'perth': 'australia',
            'auckland': 'new zealand', 'dunedin': 'new zealand', 'nelson': 'new zealand', 'napier': 'new zealand', 'wellington': 'new zealand', 'christchurch': 'new zealand', 'hamilton': 'new zealand',
            'mumbai': 'india', 'chennai': 'india', 'kolkata': 'india', 'delhi': 'india', 'ahmedabad': 'india', 'punjab': 'india', 'bangalore': 'india',
            'london': 'england', 'birmingham': 'england', 'manchester': 'england', 'leeds': 'england', 'nottingham': 'england', 'southampton': 'england',
            'capetown': 'south africa', 'johannesburg': 'south africa', 'durban': 'south africa', 'pretoria': 'south africa', 'port elizabeth': 'south africa',
            'karachi': 'pakistan', 'lahore': 'pakistan', 'colombo': 'sri lanka', 'kandy': 'sri lanka', 'mirpur': 'bangladesh', 'dhaka': 'bangladesh'
        }
        host_country = venue_country_map.get(venue, 'neutral')
        t1_home = 1 if team1 == host_country else 0
        t2_home = 1 if team2 == host_country else 0
        
        # 5. Build the 4-feature list XGBoost expects
        features = pd.DataFrame([[t1_elo, t2_elo, t1_home, t2_home]], columns=['t1_elo', 't2_elo', 't1_home', 't2_home'])
        
        # 6. Get the BASE prediction from XGBoost
        probabilities = model.predict_proba(features)[0]
        t1_prob = probabilities[1] * 100
        t2_prob = probabilities[0] * 100
        
        # 7. APPLY THE HEURISTIC TOSS BONUS
        if toss_winner == team1:
            t1_prob += TOSS_BONUS_PERCENT
            t2_prob -= TOSS_BONUS_PERCENT
        elif toss_winner == team2:
            t2_prob += TOSS_BONUS_PERCENT
            t1_prob -= TOSS_BONUS_PERCENT
            
        # Ensure probabilities don't accidentally go over 100 or under 0
        t1_prob = max(min(t1_prob, 99.9), 0.1)
        t2_prob = max(min(t2_prob, 99.9), 0.1)
        
        # Display Results
        st.markdown("---")
        st.subheader("📊 Match Prediction")
        
        # UI Badges to show what advantages are active
        if t1_home == 1: st.info(f"🏟️ {team1.capitalize()} has Home Advantage")
        if t2_home == 1: st.info(f"🏟️ {team2.capitalize()} has Home Advantage")
        st.success(f"🪙 {toss_winner.capitalize()} gained a +{TOSS_BONUS_PERCENT}% advantage for winning the toss and choosing to {toss_decision}.")
        
        col_res1, col_res2 = st.columns(2)
        with col_res1:
            st.metric(label=f"{team1.capitalize()} Win Prob", value=f"{round(t1_prob, 1)}%")
            st.write(f"Current Elo: {round(t1_elo)}")
        with col_res2:
            st.metric(label=f"{team2.capitalize()} Win Prob", value=f"{round(t2_prob, 1)}%")
            st.write(f"Current Elo: {round(t2_elo)}")