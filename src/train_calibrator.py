"""Train a logistic-regression post-hoc calibrator on TRAIN predictions."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "self_reported_confidence",
    "mean_token_probability",
    "mean_token_entropy",
    "mean_token_nll",
    "min_token_probability",
    "self_consistency",
    "num_scored_tokens",
]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="outputs/train_predictions.scored.csv")
    parser.add_argument("--model-out", default="outputs/calibrator.joblib")
    parser.add_argument("--target", choices=["correct", "correct_em"], default="correct")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    df = df.dropna(subset=[args.target])
    if df[args.target].nunique() < 2:
        raise ValueError("Training data must contain both correct and incorrect predictions.")
    X = df.reindex(columns=FEATURES)
    y = df[args.target].astype(int)
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
        ("logreg", LogisticRegression(max_iter=2000)),
    ])
    pipeline.fit(X, y)
    out = Path(args.model_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "features": FEATURES, "target": args.target}, out)
    print(f"Saved calibrator to {out}")
    print(f"Training examples: {len(df)} | positive rate: {y.mean():.3f}")

if __name__ == "__main__":
    main()
