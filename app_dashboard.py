import dash
from dash import dcc, html, Input, Output
import dash_table
import plotly.graph_objects as go
import pandas as pd
import numpy as np

class ConfidenceAccuracyDash:
    def __init__(self, preds_df):
        self.df = preds_df.copy()
        self.app = dash.Dash(__name__)
        self.team_number_map = {
            'CRD': 1, 'ATL': 2, 'RAV': 3, 'BUF': 4, 'CAR': 5, 'CHI': 6, 'CIN': 7, 'CLE': 8,
            'DAL': 9, 'DEN': 10, 'DET': 11, 'GNB': 12, 'HTX': 13, 'CLT': 14, 'JAX': 15, 'KAN': 16,
            'SDG': 17, 'RAM': 18, 'RAI': 19, 'MIA': 20, 'MIN': 21, 'NWE': 22, 'NOR': 23, 'NYG': 24,
            'NYJ': 25, 'PHI': 26, 'PIT': 27, 'SEA': 28, 'SFO': 29, 'TAM': 30, 'OTI': 31, 'WAS': 32
        }
        self.team_code_map = {v: k for k, v in self.team_number_map.items()}
        self.top_games, self.bottom_games = self.get_game_level_accuracy()
        self.top_games_reversed, _ = self.get_game_level_accuracy(reverse=True)
        self._setup_layout()
        self._setup_callbacks()

    def _compute_stats(self, bin_width):
        bins = np.arange(0.5, 1.01, bin_width)
        self.df['conf_bin'] = pd.cut(self.df['confidence'], bins=bins)
        grouped = self.df.groupby('conf_bin')
        bin_centers = [interval.mid for interval in grouped.groups.keys()]
        accuracies = grouped.apply(lambda g: (g['actual'] == g['predicted']).mean()).values
        counts = grouped.size().values
        return bin_centers, accuracies, counts

    def _setup_layout(self):
        self.app.layout = html.Div([
            html.H2("📊 Confidence vs. Accuracy Dashboard"),

            dcc.Slider(
                id='bin-slider',
                min=0.01, max=0.1, step=0.01, value=0.05,
                marks={i: f"{i:.2f}" for i in np.arange(0.01, 0.11, 0.01)},
                tooltip={"placement": "bottom", "always_visible": True}
            ),

            dcc.Graph(id='conf-acc-plot'),

            html.H3("🎯 Game-Level Accuracy"),
            dcc.RadioItems(
                id='matchup-toggle',
                options=[
                    {'label': 'Most Accurate Matchups', 'value': 'top'},
                    {'label': 'Least Accurate Matchups', 'value': 'bottom'},
                    {'label': 'Most Accurate Matchups (Away First)', 'value': 'top_reversed'}
                ],
                value='top',
                inline=True
            ),
            dash_table.DataTable(
                id='matchup-table',
                columns=[
                    {'name': 'Matchup', 'id': 'GameName'},
                    {'name': 'Confidence', 'id': 'confidence', 'type': 'numeric', 'format': {'specifier': '.3f'}},
                    {'name': 'Correctness', 'id': 'correct', 'type': 'numeric', 'format': {'specifier': '.3f'}},
                    {'name': 'Score', 'id': 'score', 'type': 'numeric', 'format': {'specifier': '.3f'}},
                    {'name': 'Samples', 'id': 'sample_size', 'type': 'numeric'}
                ],
                style_table={'overflowX': 'auto'},
                style_cell={'textAlign': 'center'},
                page_size=10
            ),

            html.H3("🏈 Team-Level Accuracy"),
            dcc.RadioItems(
                id='team-accuracy-toggle',
                options=[
                    {'label': 'Most Accurate Home Teams', 'value': 'top_home'},
                    {'label': 'Least Accurate Home Teams', 'value': 'bottom_home'},
                    {'label': 'Most Accurate Away Teams', 'value': 'top_away'},
                    {'label': 'Least Accurate Away Teams', 'value': 'bottom_away'}
                ],
                value='top_home',
                inline=True
            ),
            dash_table.DataTable(
                id='team-accuracy-table',
                columns=[
                    {'name': 'Team', 'id': 'team'},
                    {'name': 'Accuracy', 'id': 'accuracy', 'type': 'numeric', 'format': {'specifier': '.3f'}},
                    {'name': 'Sample Size', 'id': 'sample_size', 'type': 'numeric'}
                ],
                style_table={'overflowX': 'auto'},
                style_cell={'textAlign': 'center'},
                page_size=10
            )
        ])

    def _setup_callbacks(self):
        self.app.callback(
            Output('conf-acc-plot', 'figure'),
            Input('bin-slider', 'value')
        )(self._update_plot)

        self.app.callback(
            Output('matchup-table', 'data'),
            Input('matchup-toggle', 'value')
        )(self._update_table)

        self.app.callback(
            Output('team-accuracy-table', 'data'),
            Input('team-accuracy-toggle', 'value')
        )(self._update_team_accuracy_table)

    def _update_plot(self, bin_width):
        bin_centers, accuracies, counts = self._compute_stats(bin_width)

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(x=bin_centers, y=accuracies, mode='lines+markers', name='Accuracy', line=dict(color='blue')))
        fig.add_trace(
            go.Bar(x=bin_centers, y=counts, name='Sample Count', marker=dict(color='rgba(200,200,200,0.5)'),
                   yaxis='y2'))

        fig.update_layout(
            title="Confidence vs. Accuracy",
            xaxis_title="Confidence Bin Center",
            yaxis=dict(title="Accuracy", range=[0, 1]),
            yaxis2=dict(title="Sample Count", overlaying='y', side='right'),
            legend=dict(x=0.01, y=0.99),
            margin=dict(t=40, b=40)
        )
        return fig

    def _update_table(self, view):
        if view == 'top':
            return self.top_games.to_dict('records')
        elif view == 'bottom':
            return self.bottom_games.to_dict('records')
        elif view == 'top_reversed':
            return self.top_games_reversed.to_dict('records')
        else:
            return []

    def _update_team_accuracy_table(self, view):
        if view in ['top_home', 'bottom_home']:
            self.compute_team_correctness()
            top_teams, bottom_teams = self.team_accuracy_summary(top_n=10, min_games=10)
            return top_teams.to_dict('records') if view == 'top_home' else bottom_teams.to_dict('records')
        else:
            top_away, bottom_away = self.away_team_accuracy_summary(top_n=10, min_games=10)
            return top_away.to_dict('records') if view == 'top_away' else bottom_away.to_dict('records')

    def compute_team_correctness(self):
        df = self.df.copy()
        df['correctness'] = (df['actual'] == df['predicted']).astype(int)

        home_df = df[['h_Team_cd', 'correctness']].rename(columns={'h_Team_cd': 'team'})
        away_df = df[['a_Team_cd', 'correctness']].rename(columns={'a_Team_cd': 'team'})

        team_df = pd.concat([home_df, away_df], ignore_index=True)
        self.team_df = team_df

    def team_accuracy_summary(self, top_n=5, min_games=10):
        if not hasattr(self, 'team_df'):
            return pd.DataFrame(), pd.DataFrame()

        df = self.team_df.copy()
        df['correctness'] = pd.to_numeric(df['correctness'], errors='coerce')
        df_clean = df.dropna(subset=['correctness'])

        team_stats = (
            df_clean.groupby('team')
            .agg(accuracy=('correctness', 'mean'), sample_size=('correctness', 'count'))
            .query('sample_size >= @min_games')
            .sort_values(by='accuracy', ascending=False)
        )

        most_accurate = team_stats.head(top_n).reset_index()
        least_accurate = team_stats.tail(top_n).reset_index()

        most_accurate['team'] = most_accurate['team'].apply(self._map_team_name)
        least_accurate['team'] = least_accurate['team'].apply(self._map_team_name)

        return most_accurate, least_accurate

    def away_team_accuracy_summary(self, top_n=5, min_games=10):
        df = self.df.copy()
        df['correctness'] = (df['actual'] == df['predicted']).astype(int)

        away_df = df[['a_Team_cd', 'correctness']].rename(columns={'a_Team_cd': 'team'})
        away_df['correctness'] = pd.to_numeric(away_df['correctness'], errors='coerce')
        away_df = away_df.dropna(subset=['correctness'])

        team_stats = (
            away_df.groupby('team')
            .agg(accuracy=('correctness', 'mean'), sample_size=('correctness', 'count'))
            .query('sample_size >= @min_games')
            .sort_values(by='accuracy', ascending=False)
        )

        most_accurate = team_stats.head(top_n).reset_index()
        least_accurate = team_stats.tail(top_n).reset_index()

        most_accurate['team'] = most_accurate['team'].apply(self._map_team_name)
        least_accurate['team'] = least_accurate['team'].apply(self._map_team_name)

        return most_accurate, least_accurate

    def _map_team_name(self, code):
        try:
            return self.team_code_map.get(int(float(code)), str(code))
        except Exception:
            return str(code)

    def get_game_level_accuracy(self, team_col='h_Team_cd', opp_col='a_Team_cd', top_n=10, reverse=False):
        df = self.df.copy()
        reverse_team_map = {v: k for k, v in self.team_number_map.items()}

        df['GameID'] = df.apply(
            lambda row: '_'.join(sorted([
                str(int(float(row[team_col]))),
                str(int(float(row[opp_col])))
            ])),
            axis=1
        )

        df['correct'] = (df['actual'] == df['predicted'])
        grouped = df.groupby('GameID').agg({
            'confidence': 'mean',
            'correct': 'mean',
            'actual': 'count'
        }).reset_index()

        grouped.rename(columns={'actual': 'sample_size'}, inplace=True)
        grouped = grouped[grouped['sample_size'] > 3]
        grouped['score'] = grouped['confidence'] * grouped['correct']

        def decode_game_id(game_id):
            codes = game_id.split('_')
            names = []
            for c in codes:
                try:
                    code_int = int(float(c))
                    name = reverse_team_map.get(code_int, f"UNK_{code_int}")
                except Exception:
                    name = f"ERR_{c}"
                names.append(name)
            return f"{names[1]} (A) vs {names[0]} (H)" if reverse else f"{names[0]} (H) vs {names[1]} (A)"

        grouped['GameName'] = grouped['GameID'].apply(decode_game_id)

        top_games = grouped.sort_values(by='score', ascending=False).head(top_n)
        bottom_games = grouped.sort_values(by='score', ascending=True).head(top_n)

        return top_games, bottom_games

    def run(self, port=8050):
        self.app.run(debug=True, port=port)



