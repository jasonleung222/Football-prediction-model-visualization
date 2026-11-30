import sqlite3
import pandas as pd
import math
import os

# ========== 1. Connecting the Database ==========
current_dir = os.path.dirname(os.path.abspath(__file__))
db_path = os.path.join(current_dir, 'footballgame.db')
conn = sqlite3.connect(db_path)

# ========== 2. Read data ==========
query = """
    SELECT 
        m.MatchID, m.HomeTeamID, m.AwayTeamID,
        m.HomeScore, m.AwayScore, m.Result, m.MatchDate
    FROM MatchTable m
    WHERE m.Result IN ('H', 'D', 'A') 
    ORDER BY m.MatchDate ASC, m.MatchID ASC
"""
matches = pd.read_sql_query(query, conn)
conn.close()

# ========== 3. Divide into training and test sets ==========
train_size = int(len(matches) * 0.8)
train = matches[:train_size].copy()
test = matches[train_size:].copy()

# ========== 4. Calculate team statistical characteristics ==========
league_avg_home_goals = train['HomeScore'].mean()
league_avg_away_goals = train['AwayScore'].mean()

def compute_team_stats(df):
    stats = {}
    all_teams = set(df['HomeTeamID'].unique()) | set(df['AwayTeamID'].unique())
    alpha = 5
    
    for team_id in all_teams:
        home = df[df['HomeTeamID'] == team_id]
        away = df[df['AwayTeamID'] == team_id]
        
        h_games, a_games = len(home), len(away)
        
        stats[team_id] = {
            'home_avg_goals': (home['HomeScore'].sum() + alpha * league_avg_home_goals) / (h_games + alpha),
            'home_avg_conceded': (home['AwayScore'].sum() + alpha * league_avg_away_goals) / (h_games + alpha),
            'away_avg_goals': (away['AwayScore'].sum() + alpha * league_avg_away_goals) / (a_games + alpha),
            'away_avg_conceded': (away['HomeScore'].sum() + alpha * league_avg_home_goals) / (a_games + alpha)
        }
    return stats

team_stats = compute_team_stats(train)

# ========== 5. Poisson Predictive Model ==========
def poisson_pmf(k, lam):
    if lam <= 0: return 1.0 if k == 0 else 0.0
    return (lam**k * math.exp(-lam)) / math.factorial(k)

def predict_match(home_id, away_id, stats):
    if home_id not in stats or away_id not in stats:
        return 0.45, 0.25, 0.30
        
    home = stats[home_id]
    away = stats[away_id]
    
    # Calculate the expected number of goals (xG)
    lambda_home = (home['home_avg_goals'] + away['away_avg_conceded']) / 2
    lambda_away = (away['away_avg_goals'] + home['home_avg_conceded']) / 2
    
    max_goals = 6
    home_win_prob, draw_prob, away_win_prob = 0.0, 0.0, 0.0
    
    for i in range(max_goals):
        for j in range(max_goals):
            prob = poisson_pmf(i, lambda_home) * poisson_pmf(j, lambda_away)
            if i > j: home_win_prob += prob
            elif i == j: draw_prob += prob
            else: away_win_prob += prob
            
    total = home_win_prob + draw_prob + away_win_prob
    return home_win_prob/total, draw_prob/total, away_win_prob/total

# ========== 6. Backtesting was performed on the test set (pure Poisson, no manual thresholding) ==========
correct = 0
total = 0
results_log = []
baseline_correct = 0

for _, match in test.iterrows():
    actual = match['Result']
    if actual == 'H': baseline_correct += 1
        
    h_prob, d_prob, a_prob = predict_match(match['HomeTeamID'], match['AwayTeamID'], team_stats)
    
    # Determine the win, loss, or draw directly using the highest probability.
    probs = {'H': h_prob, 'D': d_prob, 'A': a_prob}
    predicted = max(probs, key=probs.get)
    
    total += 1
    if predicted == actual:
        correct += 1
        
    results_log.append({
        'MatchID': match['MatchID'],
        'Predicted': predicted,
        'Actual': actual,
        'Home_Prob': round(h_prob * 100, 1),
        'Draw_Prob': round(d_prob * 100, 1),
        'Away_Prob': round(a_prob * 100, 1)
    })

# ========== 7. Output result ==========
accuracy = correct / total if total > 0 else 0
baseline_acc = baseline_correct / total if total > 0 else 0
res_df = pd.DataFrame(results_log)

print(f"\n========== Final backtesting results (pure Poisson model) ==========")
print(f"Test set competition number: {total}")
print(f"Model accuracy: {accuracy:.1%}")
print(f"[Benchmark] Accuracy of predicting the home win on all predictions: {baseline_acc:.1%}")

print("\n--- Predicted distribution ---")
print(res_df['Predicted'].value_counts().to_string())

print("\n--- Confusion Matrix ---")
print(pd.crosstab(res_df['Actual'], res_df['Predicted'], rownames=['actual'], colnames=['prediction']))

# Output the top 5 matches with the highest probability of a draw to prove that the system is calculating draws.
print("\n--- The system calculated the top 5 matches with the highest probability of a draw (proving the system understands the concept of draws). ---")
top_draws = res_df.sort_values(by='Draw_Prob', ascending=False).head(5)
print(top_draws[['MatchID', 'Home_Prob', 'Draw_Prob', 'Away_Prob', 'Actual']].to_string(index=False))

res_df.to_csv('final_poisson_backtest.csv', index=False)