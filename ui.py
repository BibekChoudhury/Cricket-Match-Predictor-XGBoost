import streamlit as st  # The library that builds our interactive web webpage
import pandas as pd     # The library we use to structure data into tables (DataFrames)
import joblib           # The tool we use to load our saved files

# ---------------------------------------------------------
# 1. LOAD THE "BRAIN" AND THE "MEMORY"
# ---------------------------------------------------------
# Load the XGBoost model we trained earlier (The Brain)
model = joblib.load("trained_model_file/model.pkl")

# Load the dictionary containing every team's current rating (The Memory)
elo_dict = joblib.load("trained_model_file/elo_dict.pkl")

# ---------------------------------------------------------
# 2. BUILD THE VISUAL WEBSITE (USER INTERFACE)
# ---------------------------------------------------------
st.title("🏆 Live Match Predictor")
st.write("Enter the match conditions below to calculate the live win probability.")

# Create two columns sitting side-by-side on the screen for the team dropdowns
col1, col2 = st.columns(2)

# Put the Team 1 dropdown in the left column
with col1:
    team1 = st.selectbox("Select Team 1", ["india", "australia", "england", "new zealand", "south africa", "pakistan", "sri lanka", "bangladesh"])

# Put the Team 2 dropdown in the right column
with col2:
    team2 = st.selectbox("Select Team 2", ["australia", "india", "england", "new zealand", "south africa", "pakistan", "sri lanka", "bangladesh"])

# Add a dropdown for the venue below the teams
venue = st.selectbox("Match Venue", ["mumbai", "melbourne", "london", "auckland", "capetown", "dubai", "dhaka"])

# ---------------------------------------------------------
# 3. THE MAGIC BUTTON (WHAT HAPPENS WHEN YOU CLICK PREDICT)
# ---------------------------------------------------------
# Everything indented under this line only happens when the user clicks the button
if st.button("Predict Match"):
    
    # Safety Check: You can't play against yourself!
    if team1 == team2:
        st.error("Teams must be different!")
        
    else:
        # --- STEP A: GET THE TEAM STRENGTHS ---
        # Look up the teams in our saved Elo dictionary. 
        # If a team isn't found, give them a totally average score of 1500.
        t1_elo = elo_dict.get(team1, 1500)
        t2_elo = elo_dict.get(team2, 1500)
        
        # --- STEP B: FIGURE OUT WHO IS AT HOME ---
        # A mini-dictionary that tells us which country owns which stadium
        venue_country_map = {
            'mumbai': 'india', 'melbourne': 'australia', 'london': 'england', 
            'auckland': 'new zealand', 'capetown': 'south africa', 'dhaka': 'bangladesh'
        }
        
        # Look at the venue the user selected and find the matching country.
        # If the venue isn't in our dictionary, assume it's a 'neutral' ground.
        host_country = venue_country_map.get(venue, 'neutral')
        
        # Give a '1' if the team is playing in their home country, otherwise a '0'
        t1_home = 1 if team1 == host_country else 0
        t2_home = 1 if team2 == host_country else 0
        
        # --- STEP C: PACKAGE THE DATA FOR THE MODEL ---
        # Our XGBoost model is very strict. It expects data inside a Pandas DataFrame 
        # with these exact 4 column names in this exact order.
        features = pd.DataFrame(
            [[t1_elo, t2_elo, t1_home, t2_home]], 
            columns=['t1_elo', 't2_elo', 't1_home', 't2_home']
        )
        
        # --- STEP D: MAKE THE PREDICTION ---
        # .predict_proba() gives us two percentages: [Chance of T2 winning, Chance of T1 winning]
        # The [0] at the end just grabs the first set of results from the list.
        probabilities = model.predict_proba(features)[0]
        
        # Pull out the percentages and round them to 1 decimal place (like 65.4%)
        t1_prob = round(probabilities[1] * 100, 1)
        t2_prob = round(probabilities[0] * 100, 1)
        
        # ---------------------------------------------------------
        # 4. DISPLAY THE FINAL RESULTS TO THE USER
        # ---------------------------------------------------------
        st.markdown("---") # Draws a horizontal line on the screen
        st.subheader("📊 Match Prediction")
        
        # If someone has a home advantage (a '1'), pop up a blue info box telling the user
        if t1_home == 1: st.info(f"🏟️ {team1.capitalize()} has Home Advantage")
        if t2_home == 1: st.info(f"🏟️ {team2.capitalize()} has Home Advantage")
        
        # Create two more side-by-side columns to show the final math beautifully
        col_res1, col_res2 = st.columns(2)
        
        with col_res1:
            # st.metric creates those big, bold numbers you see on dashboards
            st.metric(label=f"{team1.capitalize()} Win Prob", value=f"{t1_prob}%")
            st.write(f"Current Elo: {round(t1_elo)}") # Show their strength rating below
            
        with col_res2:
            st.metric(label=f"{team2.capitalize()} Win Prob", value=f"{t2_prob}%")
            st.write(f"Current Elo: {round(t2_elo)}")