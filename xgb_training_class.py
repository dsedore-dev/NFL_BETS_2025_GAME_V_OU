import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss, pairwise_distances

class OUPredictor:
    def __init__(self, df: pd.DataFrame, target_col="ou"):
        self.df = df.copy()
        self.target_col = target_col
        self.model = None
        self.X_columns = None

    def clean_data(self):
        df = self.df
        df = df[df[self.target_col].notna() & (df[self.target_col] != "")]
        df[self.target_col] = df[self.target_col].astype(int)

        for col in df.select_dtypes(include="object").columns:
            if col != self.target_col:
                try:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
                except Exception:
                    df[col] = df[col].astype("category")

        self.df = df

    def train_model(self, test_size=0.2, random_state=42):
        # Prepare data
        X = self.df.drop(columns=[self.target_col])
        y = self.df[self.target_col]
        X = X.select_dtypes(include=["int", "float", "bool"])
        self.X_columns = X.columns

        # Train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

        # Train model
        self.model = xgb.XGBClassifier(n_estimators=100, eval_metric="logloss")
        self.model.fit(X_train, y_train)

        # Predictions
        preds = self.model.predict(X_test)
        probs = self.model.predict_proba(X_test)[:, 1]

        # Metrics
        acc = accuracy_score(y_test, preds)
        auc = roc_auc_score(y_test, probs)
        loss = log_loss(y_test, probs)

        print(f"✅ Accuracy: {acc:.4f}")
        print(f"🎯 ROC-AUC: {auc:.4f}")
        print(f"📉 Log Loss: {loss:.4f}")

        # Diagnostic DataFrame for dashboard
        preds_df = pd.DataFrame({
            "actual": y_test,
            "predicted": preds,
            "confidence": probs
        })

        # Inject team codes
        preds_df["h_Team_cd"] = self.df.loc[y_test.index, "h_Team_cd"].values
        preds_df["a_Team_cd"] = self.df.loc[y_test.index, "a_Team_cd"].values

        # Optional: class-specific feature breakdown
        X_test_copy = X_test.copy()
        X_test_copy["predicted"] = preds

        for label in [0, 1]:
            subset = X_test_copy[X_test_copy["predicted"] == label].drop(columns=["predicted"])
            pred_subset = preds_df[preds_df["predicted"] == label]

            mean_conf = pred_subset["confidence"].mean()
            acc_class = (pred_subset["actual"] == label).mean()
            top_feats = subset.mean().sort_values(ascending=False).head(5)

            print(f"\n🔎 Class {label} — Predicted {'Under' if label == 0 else 'Over'}")
            print(f"✅ Accuracy: {acc_class:.4f}")
            print(f"🎯 Mean Confidence: {mean_conf:.4f}")
            print("📊 Top Features Driving This Class:")
            for feat, val in top_feats.items():
                print(f"   {feat}: {val:.4f}")

        return preds_df, (acc, auc, loss)

    def align_row(self, row: pd.Series) -> pd.DataFrame:
        row_df = row.to_frame().T
        row_df = row_df.reindex(columns=self.X_columns, fill_value=0.0)

        for col in row_df.columns:
            if row_df[col].dtype == "object":
                try:
                    row_df[col] = pd.to_numeric(row_df[col], errors="coerce")
                except Exception:
                    row_df[col] = row_df[col].astype("category")

        return row_df

    def predict_game(self, row: pd.Series, threshold=0.60):
        if self.model is None or self.X_columns is None:
            raise ValueError("Model not trained. Call train_model() first.")

        row_df = self.align_row(row)

        missing = set(self.X_columns) - set(row.index)
        extra = set(row.index) - set(self.X_columns)

        if missing:
            print(f"🚨 Missing features: {sorted(missing)}")
        if extra:
            print(f"⚠️ Extra features: {sorted(extra)}")

        nan_counts = row_df.isna().sum()
        if nan_counts.any():
            print(f"🚫 NaNs in row: {nan_counts[nan_counts > 0].to_dict()}")

        zero_only = row_df.columns[(row_df == 0.0).all()]
        if len(zero_only) > 0:
            print(f"⚠️ Zero-only features: {list(zero_only)}")

        probs = self.model.predict_proba(row_df)[0]
        pred = int(probs[1] > threshold)
        confidence = probs[1] if pred == 1 else 1 - probs[1]

        print(f"\n🔮 Prediction = {pred}, Confidence = {confidence:.4f}")

        if confidence > 0.95:
            importances = self.model.feature_importances_
            top_features = row_df.columns[np.argsort(importances)[::-1][:5]]
            print(f"🧠 Top contributing features: {list(top_features)}")

            try:
                distances = pairwise_distances(row_df, self.df[self.X_columns])
                min_dist = np.min(distances)
                print(f"📏 Min Euclidean distance to training data: {min_dist:.4f}")
            except Exception as e:
                print(f"⚠️ Distance computation failed: {e}")

        return pred, confidence, probs

    def predict_games(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.model is None or self.X_columns is None:
            raise ValueError("Model not trained. Call train_model() first.")

        results = []
        for idx, row in df.iterrows():
            print(f"\n📍 Row {idx}")
            pred, conf, probs = self.predict_game(row, threshold=0.5)
            results.append({
                "index": idx,
                "prediction": pred,
                "confidence": conf,
                "prob_under": probs[0],
                "prob_over": probs[1]
            })

        return pd.DataFrame(results).set_index("index")