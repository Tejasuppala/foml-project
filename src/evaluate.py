"""Evaluate confidence signals and calibrator on held-out predictions."""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, roc_auc_score

RAW_SIGNALS = {
    "self_reported_confidence": True,
    "mean_token_probability": True,
    "mean_token_entropy": False,
    "mean_token_nll": False,
    "min_token_probability": True,
    "self_consistency": True,
    "num_scored_tokens": True,
}


def expected_calibration_error(y, p, n_bins=10):
    y, p = np.asarray(y), np.asarray(p)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        # Include p=0 in the first bin and p=1 in the last bin.
        if i == 0:
            mask = (p >= edges[i]) & (p <= edges[i + 1])
        else:
            mask = (p > edges[i]) & (p <= edges[i + 1])
        if mask.any():
            ece += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(ece)


def risk_coverage(y, confidence):
    """Return risk after accepting complete confidence-tie groups only."""
    y = np.asarray(y, dtype=float)
    confidence = np.asarray(confidence, dtype=float)
    if y.size == 0:
        return np.array([]), np.array([])
    if y.shape[0] != confidence.shape[0]:
        raise ValueError("y and confidence must have the same length.")

    # Replace non-finite ranking scores with the least-confident finite score.
    finite = np.isfinite(confidence)
    if not finite.any():
        confidence = np.zeros_like(confidence)
    else:
        confidence = confidence.copy()
        confidence[~finite] = np.min(confidence[finite])

    order = np.argsort(-confidence, kind="stable")
    y_sorted = y[order]
    confidence_sorted = confidence[order]
    cumulative_correct = np.cumsum(y_sorted)
    cumulative_total = np.arange(1, len(y_sorted) + 1)

    # A cutoff must not split examples with identical confidence.
    group_ends = np.r_[
        np.flatnonzero(confidence_sorted[:-1] != confidence_sorted[1:]),
        len(confidence_sorted) - 1,
    ]
    coverage = cumulative_total[group_ends] / len(y_sorted)
    risk = 1.0 - cumulative_correct[group_ends] / cumulative_total[group_ends]
    return coverage, risk


def safe_auc(y, score):
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, score))


def threshold_metrics(y, probabilities, threshold):
    answered = probabilities >= threshold
    coverage = float(answered.mean()) if len(answered) else float("nan")
    if answered.any():
        accuracy = float(y[answered].mean())
        risk = 1.0 - accuracy
    else:
        accuracy = float("nan")
        risk = float("nan")
    return {
        "threshold": float(threshold),
        "coverage": coverage,
        "answered_examples": int(answered.sum()),
        "selective_accuracy": accuracy,
        "selective_risk": risk,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="outputs/validation_predictions.scored.csv")
    parser.add_argument("--calibrator", default="outputs/calibrator.joblib")
    parser.add_argument("--target", choices=["correct", "correct_em"], default="correct")
    parser.add_argument("--outdir", default="outputs/evaluation")
    parser.add_argument("--threshold", type=float, default=0.8,
                        help="Selected calibrated correctness probability required to answer.")
    parser.add_argument(
        "--threshold-grid", type=float, nargs="+",
        default=[0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        help="Thresholds for the validation operating-point sweep.",
    )
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    if any(not 0 <= t <= 1 for t in args.threshold_grid):
        parser.error("Every --threshold-grid value must be between 0 and 1")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.input).dropna(subset=[args.target]).copy()
    if df.empty:
        raise ValueError("No labelled examples found in the evaluation input.")
    y = df[args.target].astype(int).to_numpy()

    results = []
    score_columns = {}
    for name, higher_is_confident in RAW_SIGNALS.items():
        if name not in df:
            continue
        values = pd.to_numeric(df[name], errors="coerce")
        # Convert uncertainty (entropy/NLL) to a ranking score where larger means more confident.
        confidence = values if higher_is_confident else -values
        median = confidence.median()
        confidence = confidence.fillna(median if pd.notna(median) else 0.0).to_numpy()
        score_columns[name] = confidence
        results.append({
            "method": name,
            "AUROC_correctness": safe_auc(y, confidence),
            # Raw ranking scores are not probabilities; these metrics are not applicable.
            "Brier": np.nan,
            "ECE": np.nan,
        })

    bundle = joblib.load(args.calibrator)
    X = df.reindex(columns=bundle["features"])
    p_cal = bundle["pipeline"].predict_proba(X)[:, 1]
    score_columns["combined_calibrator"] = p_cal
    results.append({
        "method": "combined_calibrator",
        "AUROC_correctness": safe_auc(y, p_cal),
        "Brier": float(brier_score_loss(y, p_cal)),
        "ECE": expected_calibration_error(y, p_cal),
    })
    pd.DataFrame(results).to_csv(outdir / "method_comparison.csv", index=False)

    # Diagnose self-reported confidence by correctness and answerability.
    if "self_reported_confidence" in df and "is_impossible" in df:
        diagnostic = df.copy()
        diagnostic["question_type"] = np.where(
            diagnostic["is_impossible"].astype(bool), "unanswerable", "answerable"
        )
        diagnostic["correctness_group"] = np.where(y == 1, "correct", "incorrect")
        diagnostic["self_reported_confidence"] = pd.to_numeric(
            diagnostic["self_reported_confidence"], errors="coerce"
        )
        confidence_diagnostic = (
            diagnostic.groupby(
                ["question_type", "correctness_group"], dropna=False
            )["self_reported_confidence"]
            .agg(["count", "mean", "median", "std"])
            .reset_index()
        )
        confidence_diagnostic.to_csv(
            outdir / "self_confidence_by_group.csv", index=False
        )

    # Risk-coverage plot.
    plt.figure()
    for name, score in score_columns.items():
        cov, risk = risk_coverage(y, score)
        plt.plot(cov, risk, label=name)
    plt.xlabel("Coverage (fraction answered)")
    plt.ylabel("Selective risk (error rate among answered)")
    plt.title("Risk-Coverage")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(outdir / "risk_coverage.png", dpi=160)
    plt.close()

    # Reliability diagram for the calibrator.
    frac_pos, mean_pred = calibration_curve(y, p_cal, n_bins=10, strategy="uniform")
    plt.figure()
    plt.plot(mean_pred, frac_pos, marker="o", label="Calibrator")
    plt.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
    plt.xlabel("Predicted probability")
    plt.ylabel("Observed accuracy")
    plt.title("Reliability Diagram")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(outdir / "reliability_diagram.png", dpi=160)
    plt.close()

    # Save a threshold sweep so coverage-risk trade-offs can be inspected.
    threshold_rows = [threshold_metrics(y, p_cal, t) for t in args.threshold_grid]
    threshold_df = pd.DataFrame(threshold_rows).sort_values("threshold")
    threshold_df.to_csv(outdir / "threshold_sweep.csv", index=False)

    selected = threshold_metrics(y, p_cal, args.threshold)
    summary = {
        "examples": int(len(df)),
        **selected,
        "calibrator_AUROC": safe_auc(y, p_cal),
        "calibrator_Brier": float(brier_score_loss(y, p_cal)),
        "calibrator_ECE": expected_calibration_error(y, p_cal),
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(pd.DataFrame(results).to_string(index=False))
    print("\nThreshold sweep:")
    print(threshold_df.to_string(index=False))
    print("\nSelected-threshold summary:")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved plots and metrics in {outdir}")


if __name__ == "__main__":
    main()
