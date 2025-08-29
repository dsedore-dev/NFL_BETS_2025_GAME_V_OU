import os
import pandas as pd
import numpy as np
import csv
from datetime import datetime
import format_team_file as ftf
from format_bet_file import BetFile
from format_prediction import FormatPrediction
from xgb_training_class import OUPredictor
from app_dashboard import ConfidenceAccuracyDash as cd
from uuid import uuid4


################## Step 0: Betting file setup ##################
file_path = r"C:\NFL\Bets_V2\scrape\NFL_Basic.csv"
file_path2 = r"C:\NFL\V4\2025\all_teams\20250727_203406_new_all_after_opp.csv"

team_abbr_map = {
    "Tennessee": "OTI", "Miami": "MIA", "Kansas City": "KAN", "Philadelphia": "PHI", "Denver": "DEN",
    "Minnesota": "MIN", "N.Y. Jets": "NYJ", "Detroit": "DET", "Dallas": "DAL", "San Francisco": "SFO",
    "Jacksonville": "JAX", "Washington": "WAS", "St. Louis": "RAM", "Chicago": "CHI", "Buffalo": "BUF",
    "San Diego": "SDG", "Arizona": "CRD", "Tampa Bay": "TAM", "Seattle": "SEA", "Pittsburgh": "PIT",
    "Baltimore": "RAV", "Oakland": "RAI", "Houston": "HTX", "New England": "NWE", "Cincinnati": "CIN",
    "New Orleans": "NOR", "Carolina": "CAR", "Cleveland": "CLE", "N.Y. Giants": "NYG", "Indianapolis": "CLT",
    "Green Bay": "GNB", "Atlanta": "ATL", "Los Angeles": "RAM", "L.A. Rams": "RAM", "L.A. Chargers": "SDG",
    "Las Vegas": "RAI"
}

drop_cols = [
    "Game ID", "Date", "Away Team", "Away Score", "Away Spread Close", "Away Spread Close Odds",
    "Away MoneyLine Close", "Over Close", "Over Close Odds", "Home Team", "Home Score",
    "Home Spread Close", "Home Spread Close Odds", "Home MoneyLine Close", "Under Close",
    "Under Close Odds", "Away_Abbr", "Home_Abbr", "Date_Formatted", "game_cd", "Away_Score",
    "Home_Score", "total_score", "over_win", "under_win", "ou_push", "opponent_o_Day",
    "opponent_o_Date", "opponent_o_ToP", "opponent_d_ToP", "o_ToP", "d_ToP", "opponent_target",
    "h_cover", "a_cover", "cover_spread", "opponent_game_cd", "Home Spread Open", "Away Spread Open",
    "opponent_Win", "opponent_Home", "opponent_o_Opp", "opponent_Team"
]

target_cols = ["h_cover", "a_cover", "cover_spread", "h_over_win",
               "h_under_win", "h_ou_push", "a_over_win", "a_under_win", "a_ou_push"]

################## Step 1: Prediction file setup ##################
team_number_map = {
    'CRD': 1, 'ATL': 2, 'RAV': 3, 'BUF': 4, 'CAR': 5, 'CHI': 6, 'CIN': 7, 'CLE': 8,
    'DAL': 9, 'DEN': 10, 'DET': 11, 'GNB': 12, 'HTX': 13, 'CLT': 14, 'JAX': 15, 'KAN': 16,
    'SDG': 17, 'RAM': 18, 'RAI': 19, 'MIA': 20, 'MIN': 21, 'NWE': 22, 'NOR': 23, 'NYG': 24,
    'NYJ': 25, 'PHI': 26, 'PIT': 27, 'SEA': 28, 'SFO': 29, 'TAM': 30, 'OTI': 31, 'WAS': 32
}

match_info = {
    "team_1": "NYJ",
    "team_2": "PIT",
    "Season": 2025,
    "Away_Spread_Open_Odds": -3,
    "Away_MoneyLine_Open": -164,
    "Over_Open": 38.5,
    "Over_Open_Odds": -115,
    "Home_Spread_Open_Odds": 3,
    "Home_MoneyLine_Open": 138,
    "Under_Open": 38.5,
    "Under_Open_Odds": -105,
    "Day": 'Sun',
    "Date": "9/10/2025",
    "Week": 2
}

def align_dataframe_columns(df1, df2, ignore_cols='ou'):
    ignore_cols = set(ignore_cols or [])
    df1_cols = [col for col in df1.columns if col not in ignore_cols]
    df2_cols = [col for col in df2.columns if col not in ignore_cols]
    if set(df1_cols) != set(df2_cols):
        missing = set(df1_cols) - set(df2_cols)
        extra = set(df2_cols) - set(df1_cols)
        raise ValueError(f"❌ Column mismatch:\nMissing in df2: {missing}\nExtra in df2: {extra}")
    ordered_cols = df1_cols + [col for col in df2.columns if col in ignore_cols]
    return df2[ordered_cols]

df = pd.read_csv(file_path)
bf = BetFile(df, team_abbr_map, drop_cols, target_cols)
team_df = bf.format()

game_df = ftf.FormatGame(team_df).format()
game_df = game_df.drop(columns=["Season"])

training_df = game_df[game_df["target"].notna() & (game_df["target"] != "")]
training_df = training_df.drop(columns=["target"])
prediction_df = game_df[game_df["target"].isna() | (game_df["target"] == "")]
prediction_df = prediction_df.drop(columns=["target"])

prediction_df.to_csv(r"C:\NFL\Bets_game\prediction_file\predict_file.csv")

training_df = training_df[training_df["Home"] == 1].copy()
training_df = training_df.drop(columns=["Home"])
print('Home')

predictor = OUPredictor(training_df)
predictor.clean_data()
dash_df, metrics = predictor.train_model()

pr = FormatPrediction(prediction_df, team_number_map, match_info)
test_df = pr.format()
test_df.to_csv(r"C:\NFL\Bets_game\prediction_file\predict_fileerere.csv")
test_df = test_df.drop(columns=['Season', 'a_Win'])

test_df = align_dataframe_columns(prediction_df, test_df, ['ou'])
test_df.to_csv(r"C:\NFL\Bets_game\prediction_file\predict_fileerereasfdasdsa.csv")

pred = predictor.predict_games(test_df)

print(f'pred {pred}')



dash_df['h_Team_cd'] = dash_df['h_Team_cd'].astype(int)
dash_df['a_Team_cd'] = dash_df['a_Team_cd'].astype(int)



def already_exported(output_path, team_1, team_2, week):
    if not os.path.exists(output_path):
        return False
    try:
        df = pd.read_csv(output_path)
        return ((df["team_1"] == team_1) & (df["team_2"] == team_2) & (df["Week"] == week)).any()
    except Exception as e:
        print(f"⚠️ Could not read file for duplicate check: {e}")
        return False

def export_basic_prediction(pred_df, match_info, output_path):
    print("📤 Preparing to export prediction...")
    print(f"🔍 pred_df shape: {pred_df.shape}")

    if pred_df.empty:
        print("❌ Prediction DataFrame is empty. Nothing to export.")
        return

    if already_exported(output_path, match_info["team_1"], match_info["team_2"], match_info["Week"]):
        print("⚠️ Matchup already exported — skipping.")
        return

    row = pred_df.iloc[0]

    required_cols = ["prediction", "confidence", "prob_under", "prob_over"]
    missing = [col for col in required_cols if col not in row]
    if missing:
        print(f"⚠️ Missing expected columns in prediction row: {missing}")

    output = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "export_id": str(uuid4()),
        "team_1": match_info["team_1"],
        "team_2": match_info["team_2"],
        "Season": match_info["Season"],
        "Week": match_info["Week"],
        "Day": match_info["Day"],
        "Date": match_info["Date"],
        "Away_Spread_Open_Odds": match_info["Away_Spread_Open_Odds"],
        "Away_MoneyLine_Open": match_info["Away_MoneyLine_Open"],
        "Over_Open": match_info["Over_Open"],
        "Over_Open_Odds": match_info["Over_Open_Odds"],
        "Home_Spread_Open_Odds": match_info["Home_Spread_Open_Odds"],
        "Home_MoneyLine_Open": match_info["Home_MoneyLine_Open"],
        "Under_Open": match_info["Under_Open"],
        "Under_Open_Odds": match_info["Under_Open_Odds"],
        "Predicted": row.get("prediction", ""),
        "Confidence": round(row.get("confidence", 0), 5),
        "Prob_Under": round(row.get("prob_under", 0), 5),
        "Prob_Over": round(row.get("prob_over", 0), 5)
    }

    fieldnames = list(output.keys())
    write_header = not os.path.exists(output_path)

    try:
        with open(output_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerow(output)
        print(f"✅ Prediction saved to {output_path}")
    except Exception as e:
        print(f"❌ Failed to write prediction: {e}")
        return

    try:
        with open(output_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
            print(f"📄 Final file row count (excluding header): {len(lines) - 1}")
    except Exception as e:
        print(f"⚠️ Could not read file for row count: {e}")



print("📤 Calling export_basic_prediction...")
output_path = r"C:\NFL\output\summary_ou.csv"
pred_single = pred.iloc[[0]].copy()
export_basic_prediction(pred_single, match_info, output_path)

dashboard = cd(dash_df)
dashboard.run()




