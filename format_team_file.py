
import os

class FormatGame:
    def __init__(self, df):
        self.game_df =  df
        self.columns_to_drop = ['o_Rk','o_Gtm','d_ToP','o_ToP',"opponent_Season","opponent_o_Rk","cover_spread_streak","a_o_Gtm","cover_spread_streak",
                                "opponent_o_Gtm" ,"opponent_o_Week","opponent_o_Date","opponent_o_Day",	"opponent_Home,opponent_Win",
                                "opponent_o_ToP","opponent_d_ToP","opponent_game_cd","opponent_target","h_over_win","h_under_win","h_ou_push","a_over_win","a_under_win","a_ou_push"]

    def rename_column(self):
        self.game_df = self.game_df.rename(columns={"Team": "Home_Team"})
        self.game_df = self.game_df.rename(columns={"o_Opp": "AWAY_Team"})
        self.game_df = self.game_df.rename(columns={"o_Week": "Week"})
        self.game_df = self.game_df.rename(columns={"o_Date": "Date"})
        self.game_df = self.game_df.rename(columns={"o_Day": "Day"})

        self.game_df = self.game_df.drop(columns=self.columns_to_drop, errors="ignore")

        exceptions = [
            "Home_Team", "AWAY_Team", "Season", "Week", "Date", "Day", "game_cd", "target",
            "Away Spread Open Odds", "Away MoneyLine Open", "Over Open", "Over Open Odds",
            "Home Spread Open Odds", "Home MoneyLine Open", "Under Open", "Under Open Odds",
            "Over_Open", "ou", "Home_Spread_Open", "Away_Spread_Open",
            "over_win_streak", "under_win_streak", "ou_push_streak",
            "h_cover_streak", "a_cover_streak", "cover_spread_streak","Home",
            "h_over_win_streak","h_under_win_streak","h_ou_push_streak","a_over_win_streak","a_under_win_streak","a_ou_push_streak"]

        self.game_df = self.game_df.rename(columns={
            col: f"h_{col}" if not col.startswith("opponent_") and col not in exceptions else col
            for col in self.game_df.columns
        })

        self.game_df.columns = [
            col.replace("opponent_", "a_") if col.startswith("opponent_") else col
            for col in self.game_df.columns
        ]

    def export_to_csv(self, df, output_dir, output_name="merged_nfl.csv"):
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

    def format(self):
        path = R"C:\NFL\Bets_game\game_file"
        file_name = "game_file.csv"
        self.rename_column()

        self.export_to_csv(self.game_df,path,file_name)


        return self.game_df



