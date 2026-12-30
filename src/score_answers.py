"""Attach SQuAD EM/F1 correctness labels to generated predictions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import read_jsonl, squad_em, squad_f1, ensure_dir

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="")
    parser.add_argument("--f1-threshold", type=float, default=0.5,
                        help="Binary correct label threshold based on max SQuAD F1.")
    args = parser.parse_args()

    rows = read_jsonl(args.input)
    for row in rows:
        row["exact_match"] = squad_em(row["prediction"], row["gold_answers"])
        row["f1"] = squad_f1(row["prediction"], row["gold_answers"])
        row["correct"] = int(row["f1"] >= args.f1_threshold)
        # A second, stricter label is retained for sensitivity analysis.
        row["correct_em"] = int(row["exact_match"] == 1.0)

    out = Path(args.output or str(Path(args.input).with_suffix(".scored.csv")))
    ensure_dir(out.parent)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Scored {len(rows)} examples -> {out}")
    print(f"Mean EM: {np.mean([r['exact_match'] for r in rows]):.4f}")
    print(f"Mean F1: {np.mean([r['f1'] for r in rows]):.4f}")
    print(f"Binary correct rate (F1 >= {args.f1_threshold}): "
          f"{np.mean([r['correct'] for r in rows]):.4f}")

if __name__ == "__main__":
    main()
