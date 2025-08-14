import os
import pandas as pd
import numpy as np
import format_team_file as  ftf
from format_bet_file import BetFile
from format_prediction import FormatPrediction
from xgb_training_class import OUPredictor
import dash
from dash import dcc, html
import plotly.express as px
#from dashboard_app import DashboardApp  # 📦 Modular dashboard class

from app_dashboard import ConfidenceAccuracyDash as cd


################## Step 0: Betting file setup ##################
file_path = r"C:\NFL\Bets_V2\scrape\NFL_Basic.csv"
file_path2=  R"C:\NFL\V4\2025\all_teams\20250727_203406_new_all_after_opp.csv"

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
    "opponent_Win","opponent_Home","opponent_o_Opp","opponent_Team"]

target_cols = [ "h_cover", "a_cover", "cover_spread","h_over_win",
"h_under_win","h_ou_push","a_over_win","a_under_win","a_ou_push"]
#target_cols = [ "h_cover", "a_cover", "cover_spread",
#"under_win","ou_push","over_win"]

################## Step 1: Prediction file setup ##################
team_number_map = {
    'CRD': 1, 'ATL': 2, 'RAV': 3, 'BUF': 4, 'CAR': 5, 'CHI': 6, 'CIN': 7, 'CLE': 8,
    'DAL': 9, 'DEN': 10, 'DET': 11, 'GNB': 12, 'HTX': 13, 'CLT': 14, 'JAX': 15, 'KAN': 16,
    'SDG': 17, 'RAM': 18, 'RAI': 19, 'MIA': 20, 'MIN': 21, 'NWE': 22, 'NOR': 23, 'NYG': 24,
    'NYJ': 25, 'PHI': 26, 'PIT': 27, 'SEA': 28, 'SFO': 29, 'TAM': 30, 'OTI': 31, 'WAS': 32
}

explicit_opponent_cols = [
    "opponent_Away MoneyLine Open", "opponent_Away Spread Open Odds", "opponent_Away_Spread_Open",
    "opponent_Home MoneyLine Open", "opponent_Home Spread Open Odds", "opponent_Home_Spread_Open",
    "opponent_Over Open", "opponent_Over Open Odds", "opponent_Over_Open", "opponent_Under Open",
    "opponent_Under Open Odds", "opponent_a_cover_streak", "opponent_cover_spread_streak",
    "opponent_h_cover_streak", "opponent_o_Date", "opponent_o_Day", "opponent_ou",
    "opponent_ou_push_streak", "opponent_over_win_streak", "opponent_under_win_streak"
]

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
    "Date": 9/4/2025,
    "Week": 1
}



def align_dataframe_columns(df1, df2, ignore_cols='ou'):
    """
    Reorders df2 to match df1's column order, ignoring specified columns.

    Parameters:
        df1 (pd.DataFrame): Reference DataFrame.
        df2 (pd.DataFrame): DataFrame to reorder.
        ignore_cols (list or set): Columns to exclude from comparison and reordering.

    Returns:
        pd.DataFrame: df2 reordered to match df1.
    """
    ignore_cols = set(ignore_cols or [])

    # Columns to align
    df1_cols = [col for col in df1.columns if col not in ignore_cols]
    df2_cols = [col for col in df2.columns if col not in ignore_cols]

    # Validate column sets
    if set(df1_cols) != set(df2_cols):
        missing = set(df1_cols) - set(df2_cols)
        extra = set(df2_cols) - set(df1_cols)
        raise ValueError(f"❌ Column mismatch:\nMissing in df2: {missing}\nExtra in df2: {extra}")

    # Reorder df2
    ordered_cols = df1_cols + [col for col in df2.columns if col in ignore_cols]
    return df2[ordered_cols]

df = pd.read_csv(file_path)
bf = BetFile(df, team_abbr_map, drop_cols, target_cols)
team_df = bf.format()


game_df = ftf.FormatGame(team_df)
game_df = game_df.format()
game_df =game_df.drop(columns=["Season"])


training_df = game_df[game_df["target"].notna() & (game_df["target"] != "")]
training_df = training_df.drop(columns=["target"])
prediction_df = game_df[game_df["target"].isna() | (game_df["target"] == "")]
prediction_df = prediction_df.drop(columns=["target"])

path3 = R"C:\NFL\Bets_game\prediction_file\predict_file.csv"

prediction_df.to_csv(path3)

training_df = training_df[training_df["Home"] == 1].copy()
training_df  =training_df.drop(columns=["Home"])
print('Home')


predictor = OUPredictor(training_df)
predictor.clean_data()
dash_df, metrics = predictor.train_model()

path4 = R"C:\NFL\Bets_game\prediction_file\predict_fileerere.csv"
pr = FormatPrediction(prediction_df,team_number_map,match_info)
test_df = pr.format()
test_df.to_csv(path4)
test_df= test_df.drop(columns = ['Season', 'a_Win'])

#align_dataframe_columns(prediction_df,test_df)
test_df=align_dataframe_columns(prediction_df,test_df, ['ou'])
path5 = R"C:\NFL\Bets_game\prediction_file\predict_fileerereasfdasdsa.csv"

test_df.to_csv(path5)

predictor.predict_games(test_df)

# self.export_to_csv(prediction_df, R"C:\NFL\Bets_V2\prediction", "prediction.csv")
# self.export_to_csv(training_df, R"C:\NFL\Bets_V2\target", "training.csv")

dash_df['h_Team_cd'] = dash_df['h_Team_cd'].astype(int)
dash_df['a_Team_cd'] = dash_df['a_Team_cd'].astype(int)



print(dash_df.columns)
dashboard = cd(dash_df)
dashboard.run()

