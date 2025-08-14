import pandas as pd
import numpy as np
import os


class BetFile():
    def __init__(self,df,team_abbr_map,drop_cols,target_cols):
        self.df = df
        self.team_abbr_map = team_abbr_map
        self.drop_cols = drop_cols
        self.target_cols = target_cols

    def format_date_mmddyyyy_single_slash(self, date_col="Date", new_col="Date_Formatted"):
        """
        Converts 'YYYYMMDD' strings to 'MM/DD/YYYY' format (e.g., '09/10/2025').
        """
        try:
            parsed = pd.to_datetime(self.df[date_col].astype(str), format="%Y%m%d", errors="coerce")
            formatted = parsed.dt.strftime("%m/%d/%Y")  # Zero-padded with single slashes
            self.df[new_col] = formatted
            return self.df
        except Exception as e:
            print(f"❌ Date formatting failed: {e}")
            return self.df

    def build_game_code(self):
        """
        Creates a game code like 'ATL_0_CAR_38_2015-12-13' from game metadata.
        """
        try:
            self.df["game_cd"] = (
                    self.df["Away_Abbr"].astype(str) + "_" +
                    self.df["Away Score"].astype(str) + "_" +
                    self.df["Home_Abbr"].astype(str) + "_" +
                    self.df["Home Score"].astype(str) + "_" +
                    pd.to_datetime(self.df["Date"], format="%Y%m%d", errors="coerce").dt.strftime("%Y-%m-%d")
            )
            return self.df
        except Exception as e:
            print(f"❌ Failed to generate Game_Code: {e}")
            return self.df

    def calculate_over_under_flags(self):
        """
        Ensures numeric types and computes score outcome flags:
        - total_score
        - over_win
        - under_win
        - ou_push
        - ou (1 if total_score >= Over Open, else 0)
        """
        try:
            # Coerce key columns to numeric
            self.df["Away_Score"] = pd.to_numeric(self.df["Away Score"], errors="coerce")
            self.df["Home_Score"] = pd.to_numeric(self.df["Home Score"], errors="coerce")
            self.df["Over_Open"] = pd.to_numeric(self.df["Over Open"], errors="coerce")

            # Compute total score
            self.df["total_score"] = self.df["Away_Score"] + self.df["Home_Score"]

            # Apply outcome flags
            self.df["h_over_win"] = (self.df["total_score"] > self.df["Over Open"]).astype(int)
            self.df["h_under_win"] = (self.df["total_score"] < self.df["Over Open"]).astype(int)
            self.df["h_ou_push"] = (self.df["total_score"] == self.df["Over Open"]).astype(int)
            self.df["a_over_win"] = (self.df["total_score"] > self.df["Over Open"]).astype(int)
            self.df["a_under_win"] = (self.df["total_score"] < self.df["Over Open"]).astype(int)
            self.df["a_ou_push"] = (self.df["total_score"] == self.df["Over Open"]).astype(int)
            self.df["ou"] = (self.df["total_score"] >= self.df["Over Open"]).astype(int)

            return self.df
        except Exception as e:
            print(f"❌ Failed to compute totals or flags: {e}")
            return self.df

    def merge_with_external(self,external_path):
        """
        Merges df with an external CSV on 'game_cd' using inner join.
        Returns merged DataFrame.
        """
        try:
            external_df = pd.read_csv(external_path)
            self.df = self.df.merge(external_df, how="inner", on="game_cd")
            return self.df
        except Exception as e:
            print(f"❌ Merge failed: {e}")
            return self.df

    def calculate_cover_spread(self):
        """
        Adds three binary columns:
        - cover_spread: 1 if selected side covered, else 0
        - a_cover: 1 if away team covered vs home score
        - h_cover: 1 if home team covered vs away score
        """
        try:
            # Coerce required columns to numeric
            self.df["Home"] = pd.to_numeric(self.df["Home"], errors="coerce")
            self.df["Home_Score"] = pd.to_numeric(self.df["Home Score"], errors="coerce")
            self.df["Away_Score"] = pd.to_numeric(self.df["Away Score"], errors="coerce")
            self.df["Home_Spread_Open"] = pd.to_numeric(self.df["Home Spread Open"], errors="coerce")
            self.df["Away_Spread_Open"] = pd.to_numeric(self.df["Away Spread Open"], errors="coerce")

            # Compute h_cover and a_cover
            self.df["h_cover"] = (self.df["Home_Score"] + self.df["Home_Spread_Open"] >= self.df["Away_Score"]).astype(int)
            self.df["a_cover"] = (self.df["Away_Score"] + self.df["Away_Spread_Open"] >= self.df["Home_Score"]).astype(int)

            # Compute cover_spread based on Home flag
            self.df["cover_spread"] = np.where(
                self.df["Home"] == 1, self.df["h_cover"],
                np.where(self.df["Home"] == 0, self.df["a_cover"], 0)
            )

            return self.df

        except Exception as e:
            print(f"❌ Spread calculation failed: {e}")
            return self.df

    def compute_prior_streaks(self, team_col: str, date_col: str, target_cols: list) -> pd.DataFrame:
        self.df = self.df.sort_values([team_col, date_col]).copy()

        for col in target_cols:
            streak_col = f"{col}_streak"
            self.df[streak_col] = 0  # Pre-allocate

            for team, team_df in self.df.groupby(team_col, sort=False):
                idxs = team_df.index.tolist()
                prior_streak = 0

                for i in range(len(idxs)):
                    ix = idxs[i]
                    raw_val = self.df.at[ix, col]
                    val = int(raw_val) if pd.notnull(raw_val) else 0

                    # Assign current row's streak from prior value history
                    self.df.at[ix, streak_col] = prior_streak

                    # Update prior streak tracker
                    prior_streak = prior_streak + 1 if val == 1 else 0

        return self.df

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

    def format(self):
        self.df["Away_Abbr"] = self.df["Away Team"].map(self.team_abbr_map)
        self.df["Home_Abbr"] = self.df["Home Team"].map(self.team_abbr_map)
        self.df = self.format_date_mmddyyyy_single_slash('Date')
        self.df = self.build_game_code()
        self.df = self.calculate_over_under_flags()
        self.df = self.merge_with_external( R"C:\NFL\V4\2025\all_teams\20250727_203406_new_all_after_opp.csv")
        self.df = self.calculate_cover_spread()
        self.df = self.compute_prior_streaks( team_col="Team", date_col="o_Date", target_cols=self.target_cols)
        self.df = self.df.drop(columns=[col for col in self.drop_cols if col in self.df.columns])
        #training_df = self.df[self.df["target"].notna() & (self.df["target"] != "")]
        #training_df = training_df.drop(columns=["target"])
        #prediction_df = self.df[self.df["target"].isna() | (self.df["target"] == "")]
        #prediction_df = prediction_df.drop(columns=["target"])

        #self.export_to_csv(prediction_df, R"C:\NFL\Bets_V2\prediction", "prediction.csv")
        #self.export_to_csv(training_df, R"C:\NFL\Bets_V2\target", "training.csv")
        self.export_to_csv(self.df, R"C:\NFL\Bets_V2\target", "game.csv")

        return self.df