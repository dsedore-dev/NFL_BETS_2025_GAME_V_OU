import pandas as pd
import os
import numpy as np

h_cols = [
    "h_Win", "h_WinStreak", "h_LossStreak", "h_rolling_diff", "h_score_std", "h_consistency_score", "h_momentum_score",
    "h_Team_cd", "h_Opp_cd",

    # Offense — 3-game averages
    "h_o_Pts_3_gavg", "h_o_PtsO_3_gavg", "h_o_Cmp_3_gavg", "h_o_pass_at_3_gavg", "h_o_Cmp%_3_gavg",
    "h_o_passing_yards_3_gavg", "h_o_passing_td_3_gavg", "h_o_ygppa_3_gavg", "h_o_AY/A_3_gavg", "h_o_Rate_3_gavg",
    "h_o_Sk_3_gavg", "h_o_yrds_lst_sk_3_gavg", "h_o_rsh_at_3_gavg", "h_o_rsh_yds_3_gavg", "h_o_rush_td_3_gavg",
    "h_o_rsh_yds_per_att_3_gavg", "h_o_Ply_3_gavg", "h_o_total_yards_3_gavg", "h_o_Y/P_3_gavg",
    "h_o_FGA_3_gavg", "h_o_FGM_3_gavg", "h_o_XPA_3_gavg", "h_o_XPM_3_gavg", "h_o_Pnt_3_gavg", "h_o_punt_yds_3_gavg",
    "h_o_pass_fd_3_gavg", "h_o_rsh_fd_3_gavg", "h_o_pen_fd_3_gavg", "h_o_1stD_3_gavg",
    "h_o_3DConv_3_gavg", "h_o_3DAtt_3_gavg", "h_o_4DConv_3_gavg", "h_o_4DAtt_3_gavg",
    "h_o_off_pen_3_gavg", "h_o_off_pen_yards_3_gavg", "h_o_FL_3_gavg", "h_o_Int_3_gavg", "h_o_TO_3_gavg",

    # Defense — 3-game averages
    "h_d_Cmp_3_gavg", "h_d_pass_at_3_gavg", "h_d_Cmp%_3_gavg", "h_d_passing_yards_3_gavg", "h_d_passing_td_3_gavg",
    "h_d_ygppa_3_gavg", "h_d_adj_ygppa_3_gavg", "h_d_Rate_3_gavg", "h_d_Sk_3_gavg", "h_d_yrds_lst_sk_3_gavg",
    "h_d_rsh_at_3_gavg", "h_d_rsh_yds_3_gavg", "h_d_rush_td_3_gavg", "h_d_rsh_yds_per_att_3_gavg",
    "h_d_Ply_3_gavg", "h_d_total_yards_3_gavg", "h_d_Y/P_3_gavg",
    "h_d_FGA_3_gavg", "h_d_FGM_3_gavg", "h_d_XPA_3_gavg", "h_d_XPM_3_gavg", "h_d_Pnt_3_gavg", "h_d_punt_yds_3_gavg",
    "h_d_pass_fd_3_gavg", "h_d_rsh_fd_3_gavg", "h_d_pen_fd_3_gavg", "h_d_1stD_3_gavg",
    "h_d_3DConv_3_gavg", "h_d_3DAtt_3_gavg", "h_d_4DConv_3_gavg", "h_d_4DAtt_3_gavg",
    "h_d_off_pen_3_gavg", "h_d_off_pen_yards_3_gavg", "h_d_FL_3_gavg", "h_d_Int_3_gavg", "h_d_TO_3_gavg",

    # Composite metrics — 3-game
    "h_dppy_3_gavg", "h_oppy_3_gavg", "h_defence_top_3_gavg", "h_offence_top_3_gavg",
    "h_to_margin_3_gavg", "h_point_diff_3_gavg", "h_win_streak_3_gavg",

    # Offense — 17-game averages
    "h_o_Pts_17_gavg", "h_o_PtsO_17_gavg", "h_o_Cmp_17_gavg", "h_o_pass_at_17_gavg", "h_o_Cmp%_17_gavg",
    "h_o_passing_yards_17_gavg", "h_o_passing_td_17_gavg", "h_o_ygppa_17_gavg", "h_o_AY/A_17_gavg", "h_o_Rate_17_gavg",
    "h_o_Sk_17_gavg", "h_o_yrds_lst_sk_17_gavg", "h_o_rsh_at_17_gavg", "h_o_rsh_yds_17_gavg", "h_o_rush_td_17_gavg",
    "h_o_rsh_yds_per_att_17_gavg", "h_o_Ply_17_gavg", "h_o_total_yards_17_gavg", "h_o_Y/P_17_gavg",
    "h_o_FGA_17_gavg", "h_o_FGM_17_gavg", "h_o_XPA_17_gavg", "h_o_XPM_17_gavg", "h_o_Pnt_17_gavg", "h_o_punt_yds_17_gavg",
    "h_o_pass_fd_17_gavg", "h_o_rsh_fd_17_gavg", "h_o_pen_fd_17_gavg", "h_o_1stD_17_gavg",
    "h_o_3DConv_17_gavg", "h_o_3DAtt_17_gavg", "h_o_4DConv_17_gavg", "h_o_4DAtt_17_gavg",
    "h_o_off_pen_17_gavg", "h_o_off_pen_yards_17_gavg", "h_o_FL_17_gavg", "h_o_Int_17_gavg", "h_o_TO_17_gavg",

    # Defense — 17-game averages
    "h_d_Cmp_17_gavg", "h_d_pass_at_17_gavg", "h_d_Cmp%_17_gavg", "h_d_passing_yards_17_gavg", "h_d_passing_td_17_gavg",
    "h_d_ygppa_17_gavg", "h_d_adj_ygppa_17_gavg", "h_d_Rate_17_gavg", "h_d_Sk_17_gavg", "h_d_yrds_lst_sk_17_gavg",
    "h_d_rsh_at_17_gavg", "h_d_rsh_yds_17_gavg", "h_d_rush_td_17_gavg", "h_d_rsh_yds_per_att_17_gavg",
    "h_d_Ply_17_gavg", "h_d_total_yards_17_gavg", "h_d_Y/P_17_gavg",
    "h_d_FGA_17_gavg", "h_d_FGM_17_gavg", "h_d_XPA_17_gavg", "h_d_XPM_17_gavg", "h_d_Pnt_17_gavg", "h_d_punt_yds_17_gavg",
    "h_d_pass_fd_17_gavg", "h_d_rsh_fd_17_gavg", "h_d_pen_fd_17_gavg", "h_d_1stD_17_gavg",
    "h_d_3DConv_17_gavg", "h_d_3DAtt_17_gavg", "h_d_4DConv_17_gavg", "h_d_4DAtt_17_gavg",
    "h_d_off_pen_17_gavg", "h_d_off_pen_yards_17_gavg", "h_d_FL_17_gavg", "h_d_Int_17_gavg", "h_d_TO_17_gavg",

    # Composite metrics — 17-game
    "h_dppy_17_gavg", "h_oppy_17_gavg", "h_defence_top_17_gavg", "h_offence_top_17_gavg",
    "h_to_margin_17_gavg", "h_point_diff_17_gavg", "h_win_streak_17_gavg","h_cover_streak","h_over_win_streak","h_under_win_streak","h_ou_push_streak"
]

a_cols = [
    "a_WinStreak", "a_LossStreak", "a_rolling_diff", "a_score_std", "a_consistency_score", "a_momentum_score",
    "a_Team_cd", "a_Opp_cd",

    # Offense — 3-game averages
    "a_o_Pts_3_gavg", "a_o_PtsO_3_gavg", "a_o_Cmp_3_gavg", "a_o_pass_at_3_gavg", "a_o_Cmp%_3_gavg",
    "a_o_passing_yards_3_gavg", "a_o_passing_td_3_gavg", "a_o_ygppa_3_gavg", "a_o_AY/A_3_gavg", "a_o_Rate_3_gavg",
    "a_o_Sk_3_gavg", "a_o_yrds_lst_sk_3_gavg", "a_o_rsh_at_3_gavg", "a_o_rsh_yds_3_gavg", "a_o_rush_td_3_gavg",
    "a_o_rsh_yds_per_att_3_gavg", "a_o_Ply_3_gavg", "a_o_total_yards_3_gavg", "a_o_Y/P_3_gavg",
    "a_o_FGA_3_gavg", "a_o_FGM_3_gavg", "a_o_XPA_3_gavg", "a_o_XPM_3_gavg", "a_o_Pnt_3_gavg", "a_o_punt_yds_3_gavg",
    "a_o_pass_fd_3_gavg", "a_o_rsh_fd_3_gavg", "a_o_pen_fd_3_gavg", "a_o_1stD_3_gavg",
    "a_o_3DConv_3_gavg", "a_o_3DAtt_3_gavg", "a_o_4DConv_3_gavg", "a_o_4DAtt_3_gavg",
    "a_o_off_pen_3_gavg", "a_o_off_pen_yards_3_gavg", "a_o_FL_3_gavg", "a_o_Int_3_gavg", "a_o_TO_3_gavg",

    # Defense — 3-game averages
    "a_d_Cmp_3_gavg", "a_d_pass_at_3_gavg", "a_d_Cmp%_3_gavg", "a_d_passing_yards_3_gavg", "a_d_passing_td_3_gavg",
    "a_d_ygppa_3_gavg", "a_d_adj_ygppa_3_gavg", "a_d_Rate_3_gavg", "a_d_Sk_3_gavg", "a_d_yrds_lst_sk_3_gavg",
    "a_d_rsh_at_3_gavg", "a_d_rsh_yds_3_gavg", "a_d_rush_td_3_gavg", "a_d_rsh_yds_per_att_3_gavg",
    "a_d_Ply_3_gavg", "a_d_total_yards_3_gavg", "a_d_Y/P_3_gavg",
    "a_d_FGA_3_gavg", "a_d_FGM_3_gavg", "a_d_XPA_3_gavg", "a_d_XPM_3_gavg", "a_d_Pnt_3_gavg", "a_d_punt_yds_3_gavg",
    "a_d_pass_fd_3_gavg", "a_d_rsh_fd_3_gavg", "a_d_pen_fd_3_gavg", "a_d_1stD_3_gavg",
    "a_d_3DConv_3_gavg", "a_d_3DAtt_3_gavg", "a_d_4DConv_3_gavg", "a_d_4DAtt_3_gavg",
    "a_d_off_pen_3_gavg", "a_d_off_pen_yards_3_gavg", "a_d_FL_3_gavg", "a_d_Int_3_gavg", "a_d_TO_3_gavg",

    # Composite metrics — 3-game
    "a_dppy_3_gavg", "a_oppy_3_gavg", "a_defence_top_3_gavg", "a_offence_top_3_gavg",
    "a_to_margin_3_gavg", "a_point_diff_3_gavg", "a_win_streak_3_gavg",

    # Offense — 17-game averages
    "a_o_Pts_17_gavg", "a_o_PtsO_17_gavg", "a_o_Cmp_17_gavg", "a_o_pass_at_17_gavg", "a_o_Cmp%_17_gavg",
    "a_o_passing_yards_17_gavg", "a_o_passing_td_17_gavg", "a_o_ygppa_17_gavg", "a_o_AY/A_17_gavg", "a_o_Rate_17_gavg",
    "a_o_Sk_17_gavg", "a_o_yrds_lst_sk_17_gavg", "a_o_rsh_at_17_gavg", "a_o_rsh_yds_17_gavg", "a_o_rush_td_17_gavg",
    "a_o_rsh_yds_per_att_17_gavg", "a_o_Ply_17_gavg", "a_o_total_yards_17_gavg", "a_o_Y/P_17_gavg",
    "a_o_FGA_17_gavg", "a_o_FGM_17_gavg", "a_o_XPA_17_gavg", "a_o_XPM_17_gavg", "a_o_Pnt_17_gavg", "a_o_punt_yds_17_gavg",
    "a_o_pass_fd_17_gavg", "a_o_rsh_fd_17_gavg", "a_o_pen_fd_17_gavg", "a_o_1stD_17_gavg",
    "a_o_3DConv_17_gavg", "a_o_3DAtt_17_gavg", "a_o_4DConv_17_gavg", "a_o_4DAtt_17_gavg",
    "a_o_off_pen_17_gavg", "a_o_off_pen_yards_17_gavg", "a_o_FL_17_gavg", "a_o_Int_17_gavg", "a_o_TO_17_gavg",

    # Defense — 17-game averages
    "a_d_Cmp_17_gavg", "a_d_pass_at_17_gavg", "a_d_Cmp%_17_gavg", "a_d_passing_yards_17_gavg", "a_d_passing_td_17_gavg",
    "a_d_ygppa_17_gavg", "a_d_adj_ygppa_17_gavg", "a_d_Rate_17_gavg", "a_d_Sk_17_gavg", "a_d_yrds_lst_sk_17_gavg",
    "a_d_rsh_at_17_gavg", "a_d_rsh_yds_17_gavg", "a_d_rush_td_17_gavg", "a_d_rsh_yds_per_att_17_gavg",
    "a_d_Ply_17_gavg", "a_d_total_yards_17_gavg", "a_d_Y/P_17_gavg",
    "a_d_FGA_17_gavg", "a_d_FGM_17_gavg", "a_d_XPA_17_gavg", "a_d_XPM_17_gavg", "a_d_Pnt_17_gavg", "a_d_punt_yds_17_gavg",
    "a_d_pass_fd_17_gavg", "a_d_rsh_fd_17_gavg", "a_d_pen_fd_17_gavg", "a_d_1stD_17_gavg",
    "a_d_3DConv_17_gavg", "a_d_3DAtt_17_gavg", "a_d_4DConv_17_gavg", "a_d_4DAtt_17_gavg",
    "a_d_off_pen_17_gavg", "a_d_off_pen_yards_17_gavg", "a_d_FL_17_gavg", "a_d_Int_17_gavg", "a_d_TO_17_gavg",

    # Composite metrics — 17-game
    "a_dppy_17_gavg", "a_oppy_17_gavg", "a_defence_top_17_gavg", "a_offence_top_17_gavg",
    "a_to_margin_17_gavg", "a_point_diff_17_gavg", "a_win_streak_17_gavg","a_cover_streak","a_over_win_streak","a_under_win_streak","a_ou_push_streak"
]

meta_cols = [
    "Away Spread Open Odds", "Away MoneyLine Open", "Over Open", "Over Open Odds",
    "Home Spread Open Odds", "Home MoneyLine Open", "Under Open", "Under Open Odds", "Over_Open",
    "Home_Team", "Week", "Date", "Day", "Home", "AWAY_Team",
    "Home_Spread_Open", "Away_Spread_Open"
]




class FormatPrediction:
    def __init__(self,df,team_number_map,match_info):
        self.match_ifo = match_info
        self.team_number_map = team_number_map
        self.team_1 = match_info["team_1"]
        self.team_2 = match_info["team_2"]
        self.Season = match_info["Season"]
        self.Away_Spread_Open_Odds = match_info["Away_Spread_Open_Odds"]
        self.Away_MoneyLine_Open = match_info["Away_MoneyLine_Open"]
        self.Over_Open = match_info["Over_Open"]
        self.Over_Open_Odds = match_info["Over_Open_Odds"]
        self.Home_Spread_Open_Odds = match_info["Home_Spread_Open_Odds"]
        self.Home_MoneyLine_Open = match_info["Home_MoneyLine_Open"]
        self.Under_Open = match_info["Under_Open"]
        self.Under_Open_Odds = match_info["Under_Open_Odds"]
        self.day = match_info['Day']
        self.week = match_info['Week']
        self.date = match_info['Date']
        self.predict_df = df
        self.prediction_df2 =''

    def export_to_csv(self,df, output_dir, output_name="merged_nfl.csv"):
        """
        Saves DataFrame to output_dir with the given file name.
        Ensures directory exists.
        """
        try:
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, output_name)
            df.to_csv(output_path, index=False)
            print(f"✅ File saved to: {output_path}")
        except Exception as e:
            print(f"❌ Export failed: {e}")

    def insert_values(self):

        self.prediction_df2['Away Spread Open Odds'] = self.Away_Spread_Open_Odds
        self.prediction_df2['Away MoneyLine Open'] = self.Away_MoneyLine_Open
        self.prediction_df2['Over_Open'] = self.Over_Open
        self.prediction_df2['Over Open Odds'] = self.Over_Open_Odds
        self.prediction_df2['Home Spread Open Odds'] =  self.Home_Spread_Open_Odds
        self.prediction_df2['Home MoneyLine Open'] =self.Home_MoneyLine_Open
        self.prediction_df2['Under Open'] = self.Under_Open
        self.prediction_df2['Under Open Odds'] = self.Under_Open_Odds
        self.prediction_df2['Season'] = self.Season
        self.prediction_df2['Over Open'] = self.Over_Open,
        self.prediction_df2['Date'] = self.date,
        self.prediction_df2['Week'] = self.week,
        self.prediction_df2['Day'] = self.day,
        self.prediction_df2['Home_Team'] = self.team_1
        self.prediction_df2['AWAY_Team'] = self.team_2
        reverse_map = {v: k for k, v in self.team_number_map.items()}

        self.prediction_df2['a_Team_cd'] = self.team_number_map[self.team_2]
        self.prediction_df2['a_Opp_cd'] = self.team_number_map[self.team_1]
        self.prediction_df2['h_Team_cd'] = self.team_number_map[self.team_1]
        self.prediction_df2['h_Opp_cd'] = self.team_number_map[self.team_2]

        self.prediction_df2['Home_Spread_Open'] = self.Home_Spread_Open_Odds,
        self.prediction_df2['Away_Spread_Open'] = self.Away_Spread_Open_Odds

        return self.prediction_df2

    def extract_team_rows(self, df, team1, team2, h_cols, meta_cols):
        # Grab one row per team from Home_Team
        team1_row_raw = df[df['Home_Team'] == team1]
        team2_row_raw = df[df['Home_Team'] == team2]

        if team1_row_raw.empty or team2_row_raw.empty:
            raise ValueError("One or both teams not found as Home_Team in the source DataFrame.")

        row1 = team1_row_raw.iloc[0]
        row2 = team2_row_raw.iloc[0]

        # Home team data: use as-is
        h_data = row1[h_cols]

        # Away team data: rename only columns that start with 'h_'
        a_data_raw = row2[h_cols]
        a_data = a_data_raw.copy()
        a_data.index = [f"a_{col[2:]}" if col.startswith("h_") else col for col in a_data.index]

        # Meta data: untouched
        meta_data = row1[meta_cols]

        # Combine into one row
        combined_row = pd.concat([h_data, a_data, meta_data])

        return pd.DataFrame([combined_row])


    def format (self):
        # 🧹 Drop columns containing "opponent"
        columns_to_drop = [col for col in self.predict_df.columns if "a_" in col]
        prediction_df = self.predict_df.drop(columns=columns_to_drop)

        # ⚠️ Defensive check: make sure teams are found
        if self.team_1 not in self.predict_df['Home_Team'].values:
            raise ValueError(f"Team {self.team_1} not found in prediction_df")
        if self.team_2 not in prediction_df['Home_Team'].values:
            raise ValueError(f"Team {self.team_2} not found in prediction_df")

        self.prediction_df2=self.extract_team_rows(self.predict_df, self.team_1, self.team_2, h_cols, meta_cols)

        self.insert_values()


        #self.prediction_df2.drop(columns=['Home_Spread_Open','Away_Spread_Open','Home'], inplace=True)

        return self.prediction_df2



