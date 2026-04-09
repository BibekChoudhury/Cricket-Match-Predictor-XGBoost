import pandas as pd

# Global dictionary to store the current, real-time Elo rating of each team
elo = {}

# K-factor determines how volatile the ratings are. 
# A higher K (like 27) means newer match results cause larger swings in a team's rating.
K = 27

# Bonus points temporarily added to a team's rating during the math calculation 
# to account for the statistical advantage of playing at their home venue.
Home_Advantage = 50

def get_elo(team):
    """
    Fetches the current Elo rating for a team. 
    If the team doesn't exist in the dictionary yet, it defaults to a baseline of 1500.
    """
    return elo.get(team, 1500)

def update_elo(t1, t2, winner, t1_home=0, t2_home=0):
    """
    Calculates the expected outcome of a match, compares it to the actual outcome,
    and updates both teams' ratings accordingly.
    """
    # Standardize text to lowercase and remove hidden spaces to prevent mismatch errors
    t1_clean = str(t1).strip().lower()
    t2_clean = str(t2).strip().lower()
    win_clean = str(winner).strip().lower()
    
    # Fetch the true baseline ratings for both teams
    elo1 = get_elo(t1)
    elo2 = get_elo(t2)
    
    # Calculate "effective" ratings by adding the home advantage bonus if applicable.
    # This is only used for the probability calculation, not the permanent record.
    effective_elo1 = elo1 + (Home_Advantage * t1_home)
    effective_elo2 = elo2 + (Home_Advantage * t2_home)
    
    # Calculate the expected win probability for Team 1 using the standard Elo formula
    elo_rating = 1 / (1 + 10** ((effective_elo2 - effective_elo1) / 400))
    
    # Determine the actual numeric score for Team 1 based on the match result
    if win_clean == t1_clean: 
        score_1 = 1    # Team 1 won
    elif win_clean == t2_clean:
        score_1 = 0    # Team 1 lost
    elif 'tie' in win_clean or 'draw' in win_clean or 'no result' in win_clean:
        score_1 = 0.5  # Match was a draw/tie, both teams get partial credit
    else:
        # Error handling if the winner text doesn't match either team name
        print(f"FAILED MATCH: Winner '{win_clean}' didn't match '{t1_clean}' or '{t2_clean}'")
        return
    
    # Calculate the total points to shift. 
    # If a team was expected to win (high elo_rating) and did (score_1 = 1), the shift is small.
    # If they were expected to lose but won (an upset), the shift is massive.
    shift = K * (score_1 - elo_rating)
    
    # Update the global dictionary, adding points to Team 1 and deducting them from Team 2
    elo[t1] = elo1 + shift
    elo[t2] = elo2 - shift
    
def build_elo_features(df, update=True):
    """
    Iterates chronologically through a DataFrame of matches, calculating and storing 
    what each team's Elo rating was *before* the match began.
    """
    t1_elo = []
    t2_elo = []
    
    # Loop through every row (match) in the dataset
    for _, row in df.iterrows():
        t1 = row['team1']
        t2 = row['team2']
        winner = row['winner']
        
        # Safely extract home advantage flags. .get() ensures the script doesn't crash 
        # if the t1_home/t2_home columns haven't been created yet.
        t1_home = row.get('t1_home', 0)
        t2_home = row.get('t2_home', 0)
        
        # Append the ratings the teams held exactly prior to this specific match
        t1_elo.append(get_elo(t1))
        t2_elo.append(get_elo(t2))
        
        # If update is True (like for Training data), process the match result 
        # to shift the ratings for the next chronological iteration.
        if update:
            update_elo(t1, t2, winner, t1_home, t2_home)
            
    # Attach the generated historical rating lists to the DataFrame as new columns
    df['t1_elo'] = t1_elo
    df['t2_elo'] = t2_elo
    
    return df