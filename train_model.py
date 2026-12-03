import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)
from xgboost import XGBClassifier

DATA_PATH = "dataset/volleyball_matches.csv"
MODEL_DIR = "model"

FEATURES = [
    "attack_difference",
    "block_difference",
    "ace_difference",
    "dig_difference",
    "error_difference",
    "win_rate_difference",
]


def load_and_prepare_data():
    df = pd.read_csv(DATA_PATH)

    required = [
        "team_a_attack", "team_b_attack",
        "team_a_blocks", "team_b_blocks",
        "team_a_aces", "team_b_aces",
        "team_a_digs", "team_b_digs",
        "team_a_errors", "team_b_errors",
        "team_a_win_rate", "team_b_win_rate",
        "winner",
    ]

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in dataset: {missing}")

    df = df.dropna(subset=["winner"]).copy()

    # Team A is class 1, Team B is class 0.
    df["target"] = (df["winner"] == df["team_a"]).astype(int)

    # Feature engineering: relative strength of Team A vs Team B.
    df["attack_difference"] = df["team_a_attack"] - df["team_b_attack"]
    df["block_difference"] = df["team_a_blocks"] - df["team_b_blocks"]
    df["ace_difference"] = df["team_a_aces"] - df["team_b_aces"]
    df["dig_difference"] = df["team_a_digs"] - df["team_b_digs"]

    # Lower errors are better, so reverse the subtraction.
    df["error_difference"] = df["team_b_errors"] - df["team_a_errors"]
    df["win_rate_difference"] = (
        df["team_a_win_rate"] - df["team_b_win_rate"]
    )

    X = df[FEATURES]
    y = df["target"]

    return df, X, y


def main():
    print("=" * 60)
    print("AI-BASED VOLLEYBALL MATCH WINNER PREDICTION")
    print("=" * 60)

    df, X, y = load_and_prepare_data()

    print(f"\nDataset shape: {df.shape}")
    print(f"Team A wins: {int(y.sum())}")
    print(f"Team B wins: {int((1 - y).sum())}")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    models = {
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000)),
        ]),
        "Decision Tree": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", DecisionTreeClassifier(
                max_depth=5,
                min_samples_leaf=4,
                random_state=42,
            )),
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(
                n_estimators=300,
                max_depth=8,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1,
            )),
        ]),
        "SVM": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", SVC(
                probability=True,
                C=1.0,
                random_state=42,
            )),
        ]),
        "XGBoost": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", XGBClassifier(
                n_estimators=250,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                eval_metric="logloss",
                random_state=42,
                n_jobs=2,
            )),
        ]),
    }

    results = []
    fitted_models = {}

    print("\nMODEL COMPARISON")
    print("-" * 60)

    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)

        accuracy = accuracy_score(y_test, pred)
        precision = precision_score(y_test, pred, zero_division=0)
        recall = recall_score(y_test, pred, zero_division=0)
        f1 = f1_score(y_test, pred, zero_division=0)

        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1,
        })
        fitted_models[name] = model

        print(
            f"{name:22s} "
            f"Accuracy={accuracy:.4f}  "
            f"F1={f1:.4f}"
        )

    results_df = pd.DataFrame(results).sort_values(
        "Accuracy", ascending=False
    ).reset_index(drop=True)

    best_name = results_df.loc[0, "Model"]
    best_model = fitted_models[best_name]

    print("\nBEST MODEL")
    print("-" * 60)
    print(best_name)
    print(f"Accuracy: {results_df.loc[0, 'Accuracy'] * 100:.2f}%")

    print("\nClassification report for best model:")
    best_pred = best_model.predict(X_test)
    print(
        classification_report(
            y_test,
            best_pred,
            target_names=["Team B wins", "Team A wins"],
            zero_division=0,
        )
    )

    os.makedirs(MODEL_DIR, exist_ok=True)

    joblib.dump(best_model, os.path.join(MODEL_DIR, "volleyball_model.pkl"))
    joblib.dump(FEATURES, os.path.join(MODEL_DIR, "features.pkl"))
    joblib.dump(results_df, os.path.join(MODEL_DIR, "model_results.pkl"))
    joblib.dump(
        {
            "best_model": best_name,
            "test_size": 0.20,
            "random_state": 42,
            "features": FEATURES,
        },
        os.path.join(MODEL_DIR, "model_info.pkl"),
    )

    print("\nSaved:")
    print("  model/volleyball_model.pkl")
    print("  model/features.pkl")
    print("  model/model_results.pkl")
    print("  model/model_info.pkl")
    print("\nTraining completed successfully.")


if __name__ == "__main__":
    main()
