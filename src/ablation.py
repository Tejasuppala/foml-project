"""Run feature-group, leave-one-feature-out, and paired-bootstrap ablations.

Fits every variant on the same training CSV and evaluates it on the same
validation CSV. No answer generation or GPU inference is required.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ALL_FEATURES = [
    "self_reported_confidence",
    "mean_token_probability",
    "mean_token_entropy",
    "mean_token_nll",
    "min_token_probability",
    "self_consistency",
    "num_scored_tokens",
]
TOKEN_FEATURES = [
    "mean_token_probability", "mean_token_entropy", "mean_token_nll",
    "min_token_probability", "num_scored_tokens",
]

# Feature-family ablations. Duplicate feature sets are detected and skipped below.
ABLATIONS = {
    "full_model": ALL_FEATURES,
    "token_uncertainty_only": TOKEN_FEATURES,
    "self_consistency_only": ["self_consistency"],
    "self_reported_confidence_only": ["self_reported_confidence"],
    "token_uncertainty_plus_self_consistency": TOKEN_FEATURES + ["self_consistency"],
    "token_uncertainty_plus_self_reported_confidence": TOKEN_FEATURES + ["self_reported_confidence"],
}


def expected_calibration_error(y, p, n_bins=10):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = ((p >= edges[i]) if i == 0 else (p > edges[i])) & (p <= edges[i + 1])
        if mask.any():
            ece += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(ece)


def _clean_scores(y, confidence):
    y = np.asarray(y, dtype=float)
    confidence = np.asarray(confidence, dtype=float)
    if y.ndim != 1 or confidence.ndim != 1 or len(y) != len(confidence):
        raise ValueError("y and confidence must be one-dimensional arrays of equal length")
    if len(y) == 0:
        return y, confidence
    finite = np.isfinite(confidence)
    replacement = np.min(confidence[finite]) if finite.any() else 0.0
    confidence = np.where(finite, confidence, replacement)
    return y, confidence


def risk_coverage_curve(y, confidence):
    """Return risk at complete confidence-group endpoints for plotting."""
    y, confidence = _clean_scores(y, confidence)
    if len(y) == 0:
        return np.array([]), np.array([])
    order = np.argsort(-confidence, kind="stable")
    ys, scores = y[order], confidence[order]
    ends = np.r_[np.flatnonzero(scores[:-1] != scores[1:]), len(ys) - 1]
    counts = ends + 1
    coverage = counts / len(ys)
    risk = 1.0 - np.cumsum(ys)[ends] / counts
    return coverage, risk


def aurc(y, confidence):
    """Tie-aware discrete AURC, averaging expected risk at every coverage k/n.

    Within each tied-confidence group, the expected ordering is random. This
    makes the result independent of arbitrary row ordering within a tie.
    """
    y, confidence = _clean_scores(y, confidence)
    n = len(y)
    if n == 0:
        return float("nan")
    order = np.argsort(-confidence, kind="stable")
    ys, scores = y[order], confidence[order]
    total_errors = 0.0
    total_area = 0.0
    start = 0
    while start < n:
        end = start + 1
        while end < n and scores[end] == scores[start]:
            end += 1
        group_size = end - start
        group_errors = float(np.sum(1.0 - ys[start:end]))
        prior_errors = total_errors
        for j in range(1, group_size + 1):
            expected_errors = prior_errors + j * group_errors / group_size
            total_area += (expected_errors / (start + j)) / n
        total_errors += group_errors
        start = end
    return float(total_area)


def risk_at_coverage(y, confidence, target_coverage):
    """Expected risk at top-k coverage, randomizing only boundary ties."""
    y, confidence = _clean_scores(y, confidence)
    n = len(y)
    if n == 0:
        return float("nan")
    k = max(1, min(n, int(np.ceil(target_coverage * n))))
    order = np.argsort(-confidence, kind="stable")
    ys, scores = y[order], confidence[order]
    cutoff = scores[k - 1]
    above = scores > cutoff
    tied = scores == cutoff
    n_above = int(above.sum())
    n_from_tie = k - n_above
    errors_above = float(np.sum(1.0 - ys[above]))
    tie_error_rate = float(np.mean(1.0 - ys[tied])) if tied.any() else 0.0
    expected_errors = errors_above + n_from_tie * tie_error_rate
    return float(expected_errors / k)


def make_pipeline(seed):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
        ("logreg", LogisticRegression(max_iter=2000, random_state=seed)),
    ])


def paired_bootstrap_auroc(y, probabilities, model_a, model_b,
                           n_bootstrap=2000, seed=42):
    """Paired percentile bootstrap CIs for AUROCs and AUROC(A)-AUROC(B).

    Both models are evaluated on the exact same resampled validation rows.
    The intervals are conditional on the already-fitted calibrators; they do
    not include variation from retraining on a different training sample.
    """
    y = np.asarray(y, dtype=int)
    p_a = np.asarray(probabilities[model_a], dtype=float)
    p_b = np.asarray(probabilities[model_b], dtype=float)
    if len(y) != len(p_a) or len(y) != len(p_b):
        raise ValueError("Bootstrap arrays must have equal lengths")

    rng = np.random.default_rng(seed)
    auc_a_samples, auc_b_samples, delta_samples = [], [], []
    n = len(y)
    for _ in range(n_bootstrap):
        indices = rng.integers(0, n, size=n)
        y_sample = y[indices]
        # AUROC is undefined when a resample contains only one class.
        if np.unique(y_sample).size < 2:
            continue
        auc_a = roc_auc_score(y_sample, p_a[indices])
        auc_b = roc_auc_score(y_sample, p_b[indices])
        auc_a_samples.append(auc_a)
        auc_b_samples.append(auc_b)
        delta_samples.append(auc_a - auc_b)

    if not delta_samples:
        raise RuntimeError("No valid bootstrap samples contained both target classes")

    def ci(values):
        return np.percentile(np.asarray(values), [2.5, 97.5])

    point_a = roc_auc_score(y, p_a)
    point_b = roc_auc_score(y, p_b)
    return {
        "model_a": model_a,
        "model_b": model_b,
        "auc_a": point_a,
        "auc_b": point_b,
        "delta": point_a - point_b,
        "auc_a_ci": ci(auc_a_samples),
        "auc_b_ci": ci(auc_b_samples),
        "delta_ci": ci(delta_samples),
        "valid_bootstrap_samples": len(delta_samples),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default="outputs/train_predictions.scored.csv")
    parser.add_argument("--validation", default="outputs/validation_predictions.scored.csv")
    parser.add_argument("--target", choices=["correct", "correct_em"], default="correct")
    parser.add_argument("--outdir", default="outputs/ablation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ece-bins", type=int, default=10)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    args = parser.parse_args()

    if args.bootstrap_samples < 100:
        raise ValueError("Use at least 100 bootstrap samples; 2000 or more is recommended.")
    train = pd.read_csv(args.train).dropna(subset=[args.target]).copy()
    valid = pd.read_csv(args.validation).dropna(subset=[args.target]).copy()
    if train.empty or valid.empty:
        raise ValueError("Training and validation files must both contain labelled examples.")
    y_train = train[args.target].astype(int).to_numpy()
    y_valid = valid[args.target].astype(int).to_numpy()
    if not set(np.unique(y_train)).issubset({0, 1}) or not set(np.unique(y_valid)).issubset({0, 1}):
        raise ValueError("Target column must contain only binary values 0 and 1.")
    if np.unique(y_train).size < 2:
        raise ValueError("Training target must contain both correct and incorrect examples.")
    if np.unique(y_valid).size < 2:
        raise ValueError("Validation target must contain both correct and incorrect examples for AUROC.")

    experiments = dict(ABLATIONS)
    for feature in ALL_FEATURES:
        experiments[f"full_model_without_{feature}"] = [f for f in ALL_FEATURES if f != feature]

    # Keep each distinct feature set once; report duplicate aliases explicitly.
    seen, unique_experiments, duplicate_aliases = {}, {}, []
    for name, features in experiments.items():
        signature = frozenset(features)
        if signature in seen:
            duplicate_aliases.append((name, seen[signature]))
            continue
        seen[signature] = name
        unique_experiments[name] = features
    experiments = unique_experiments

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rows, curves, probability_by_experiment = [], {}, {}

    for name, features in experiments.items():
        missing_train = [f for f in features if f not in train.columns]
        missing_valid = [f for f in features if f not in valid.columns]
        if missing_train or missing_valid:
            raise ValueError(f"{name}: missing columns; train={missing_train}, validation={missing_valid}")
        model = make_pipeline(args.seed)
        model.fit(train.reindex(columns=features), y_train)
        probabilities = model.predict_proba(valid.reindex(columns=features))[:, 1]
        probability_by_experiment[name] = probabilities
        coverage, risk = risk_coverage_curve(y_valid, probabilities)
        curves[name] = (coverage, risk)
        rows.append({
            "experiment": name,
            "features": ";".join(features),
            "num_features": len(features),
            "train_examples": len(train),
            "validation_examples": len(valid),
            "validation_positive_rate": float(y_valid.mean()),
            "AUROC": float(roc_auc_score(y_valid, probabilities)),
            "Brier": float(brier_score_loss(y_valid, probabilities)),
            "ECE": expected_calibration_error(y_valid, probabilities, args.ece_bins),
            "AURC": aurc(y_valid, probabilities),
            "risk_at_50pct_coverage": risk_at_coverage(y_valid, probabilities, 0.50),
            "risk_at_70pct_coverage": risk_at_coverage(y_valid, probabilities, 0.70),
            "risk_at_90pct_coverage": risk_at_coverage(y_valid, probabilities, 0.90),
        })

    results = pd.DataFrame(rows).sort_values("AUROC", ascending=False)
    results.to_csv(outdir / "ablation_results.csv", index=False)

    # Compare the full calibrator with the strongest raw standalone signal.
    # This is a paired comparison: both scores use the same validation rows.
    if "min_token_probability" not in valid.columns:
        raise ValueError("Validation data is missing min_token_probability.")
    raw_baseline = pd.to_numeric(
        valid["min_token_probability"], errors="coerce"
    ).to_numpy(dtype=float)
    finite = np.isfinite(raw_baseline)
    replacement = np.nanmedian(raw_baseline) if finite.any() else 0.0
    raw_baseline[~finite] = replacement
    probability_by_experiment["minimum_token_probability"] = raw_baseline

    # Paired bootstrap comparisons. The first comparison is the headline
    # full-calibrator versus minimum-token-probability baseline.
    comparisons = [
        ("full_model", "minimum_token_probability"),
        ("full_model_without_num_scored_tokens", "full_model"),
        ("token_uncertainty_only", "full_model"),
        ("token_uncertainty_plus_self_consistency", "full_model"),
    ]
    bootstrap_rows = []
    for model_a, model_b in comparisons:
        result = paired_bootstrap_auroc(
            y_valid, probability_by_experiment, model_a, model_b,
            n_bootstrap=args.bootstrap_samples, seed=args.seed,
        )
        bootstrap_rows.append({
            "model_a": model_a,
            "model_b": model_b,
            "AUROC_A": result["auc_a"],
            "AUROC_A_CI_lower": result["auc_a_ci"][0],
            "AUROC_A_CI_upper": result["auc_a_ci"][1],
            "AUROC_B": result["auc_b"],
            "AUROC_B_CI_lower": result["auc_b_ci"][0],
            "AUROC_B_CI_upper": result["auc_b_ci"][1],
            "AUROC_difference_A_minus_B": result["delta"],
            "difference_CI_lower": result["delta_ci"][0],
            "difference_CI_upper": result["delta_ci"][1],
            "valid_bootstrap_samples": result["valid_bootstrap_samples"],
        })
    bootstrap_df = pd.DataFrame(bootstrap_rows)
    bootstrap_path = outdir / "bootstrap_auroc_comparisons.csv"
    bootstrap_df.to_csv(bootstrap_path, index=False)

    # AUROC comparison plot.
    plt.figure(figsize=(11, 7))
    plot_df = results.sort_values("AUROC", ascending=True)
    plt.barh(plot_df["experiment"], plot_df["AUROC"])
    plt.xlabel("Validation AUROC (higher is better)")
    plt.title("Ablation Study: Correctness Prediction")
    plt.xlim(0.0, 1.0)
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(outdir / "ablation_auroc.png", dpi=180)
    plt.close()

    # Risk-coverage plot.
    plt.figure(figsize=(10, 7))
    for name, (coverage, risk) in curves.items():
        plt.plot(coverage, risk, label=name)
    plt.xlabel("Coverage (fraction answered)")
    plt.ylabel("Selective risk (error rate among answered)")
    plt.title("Ablation Study: Risk-Coverage")
    plt.legend(fontsize=7)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(outdir / "ablation_risk_coverage.png", dpi=180)
    plt.close()

    print("Ablation results (validation set):")
    print(f"Unique experiments run: {len(experiments)}")
    if duplicate_aliases:
        print("Skipped duplicate feature configurations:")
        for alias, original in duplicate_aliases:
            print(f"  {alias} == {original}")
    print(results[[
        "experiment", "num_features", "AUROC", "Brier", "ECE", "AURC",
        "risk_at_50pct_coverage", "risk_at_70pct_coverage", "risk_at_90pct_coverage",
    ]].to_string(index=False))
    print("\nPaired bootstrap AUROC comparisons (A minus B):")
    print(bootstrap_df.to_string(index=False))
    print(f"\nSaved results and plots in {outdir}")
    print(f"Bootstrap table: {bootstrap_path}")


if __name__ == "__main__":
    main()
