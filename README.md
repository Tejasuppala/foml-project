# Selective Question Answering with Uncertainty Estimation

A project on **when a question-answering language model should answer and when it should abstain**. The experiment studies whether a lightweight post-hoc calibrator combining multiple uncertainty signals can rank answer correctness better than individual signals.

**Model:** `Qwen/Qwen2.5-3B-Instruct`  
**Dataset:** [SQuAD 2.0](https://huggingface.co/datasets/rajpurkar/squad_v2)  
**Framework:** Hugging Face Transformers, PyTorch and scikit-learn

> **Submission note:** This repository is being prepared as the project handover. The source code is present. The final report, slides, literature files, Kaggle notebook and final result artifacts will be added to their designated folders. See [Project materials](#project-materials).

## Project overview

The pipeline:
1. Loads SQuAD 2.0 and generates context-grounded answers with Qwen2.5-3B-Instruct.
2. Extracts uncertainty signals from generated answers and additional model outputs.
3. Scores predictions using SQuAD exact match (EM) and token-level F1.
4. Fits a logistic-regression correctness calibrator using training predictions.
5. Evaluates standalone signals and the combined calibrator using AUROC, Brier score, ECE and risk–coverage analysis.
6. Applies a selective prediction rule: answer when the calibrated correctness probability meets a chosen threshold; otherwise abstain.

The binary correctness target used in the reported experiment is **F1 ≥ 0.5**. Exact match is retained as a stricter secondary metric.

## Repository structure

```text
foml-project/
├── README.md
├── config.py                 # Model, dataset and generation configuration
├── requirements.txt          # Python dependencies
├── src/
│   ├── generate_answers.py   # Answer generation and uncertainty extraction
│   ├── estimators.py         # Token-level and self-consistency features
│   ├── common.py             # Shared utilities and SQuAD scoring helpers
│   ├── score_answers.py      # EM/F1 scoring and binary correctness labels
│   ├── train_calibrator.py   # Logistic-regression calibrator
│   ├── evaluate.py           # Calibration and selective-risk evaluation
│   └── ablation.py            # Feature ablations and bootstrap analysis
├── notebooks/                # Kaggle experiment notebook(s)
├── results/                  # Final metrics, CSV/JSON outputs and diagnostics
├── figures/                  # Plots used in the report and slides
├── literature/               # Papers and bibliography
└── report/                   # Final PDF report and associated slides
```

Some of the folders are placeholders and will be populated as the final submission materials are added.

## Experimental setup

### Dataset and split protocol

The dataset is `rajpurkar/squad_v2`, which contains answerable and unanswerable questions. The public dataset provides official `train` and `validation` splits; it does **not** provide a separate public labelled test split.

The experiment uses:
- **Training:** 2,000 examples from the official training split.
- **Validation:** first 1,000 examples after shuffling the official validation split with seed 42.
- **Held-out test subset:** next 1,000 examples from the same shuffled official validation split (indices 1000–1999).

The test subset is disjoint from the validation subset by construction, and the generation script checks IDs against the validation predictions file before running test inference. It should therefore be described as a held-out subset of the official validation split, not as the official SQuAD test set.

### Model and uncertainty signals

The default model is Qwen2.5-3B-Instruct. The seven features used by the reported calibrator are:
- Self-reported confidence
- Mean token probability
- Mean token entropy
- Mean token negative log-likelihood (NLL)
- Minimum token probability
- Self-consistency across sampled answers
- Number of scored answer tokens

A logistic-regression model combines these features. Missing values are handled through median imputation with missingness indicators, followed by feature standardization. The calibrator is fitted on training predictions; validation is used for assessment and operating-point selection. The held-out test subset is reserved for final evaluation.

### Selective prediction

For calibrated correctness probability (p) and threshold (	au):
- Answer if (p \geq \tau).
- Abstain otherwise.

**Coverage** is the fraction of examples answered. **Selective risk** is the error rate among answered examples. The reported operating point uses (	au = 0.8); this is an evaluated threshold, not a formally optimized risk-constrained threshold.

## Reported results

The corrected final experiment reported:
- Test AUROC of the combined calibrator: **0.7177**.
- Best standalone test AUROC (minimum token probability): **0.6411**.
- Difference in AUROC: **0.0766**, with paired-bootstrap 95% percentile CI **[0.04886, 0.10521]**.
- At (	au = 0.8): test coverage **30.9%**, selective accuracy **82.20%**, and selective risk **17.80%**.

Class-wise selective accuracy differs substantially: **97.18%** on accepted answerable examples and **62.12%** on accepted unanswerable examples. This remains an important limitation.

These numbers refer to the corrected saved experiment artifacts. The corresponding result files and plots will be placed in `results/` and `figures/` before final submission. Do not treat the repository as fully self-contained until those files and the notebook have been added.

## Project materials

| Material | Location / access |
|---|---|
| Source code | `src/`, `config.py` |
| Dependencies | `requirements.txt` |
| Kaggle notebook | `notebooks/` (to be added); include the public Kaggle URL here once available |
| Dataset | [SQuAD 2.0 on Hugging Face](https://huggingface.co/datasets/rajpurkar/squad_v2) |
| Literature | `literature/` (to be added) |
| Results and diagnostics | `results/` (to be added) |
| Figures | `figures/` (to be added) |
| Final report and slides | `report/` (to be added) |

## Setup

Use Python 3.10 or 3.11. Create and activate a virtual environment, then install a PyTorch build compatible with your CUDA environment before installing the remaining dependencies.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

Check whether PyTorch can see the GPU:

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## Running the pipeline

Run commands from the repository root.

### 1. Generate predictions

Training example:

```bash
python -m src.generate_answers --split train --limit 2000 --seed 42
```

Validation example:

```bash
python -m src.generate_answers --split validation --limit 1000 --seed 42
```

For the held-out test subset, use the next slice of the same deterministically shuffled official validation split and verify no ID overlap:

```bash
python -m src.generate_answers --split test --limit 1000 --start-index 1000 \
  --seed 42 --check-against outputs/validation_predictions.jsonl \
  --output outputs/test_predictions.jsonl
```

Generation is the most computationally expensive stage. The test command requires an existing validation predictions JSONL file for the overlap check.

### 2. Score predictions

```bash
python -m src.score_answers --input outputs/train_predictions.jsonl
python -m src.score_answers --input outputs/validation_predictions.jsonl
python -m src.score_answers --input outputs/test_predictions.jsonl
```

The script writes scored CSV files next to the input files by default.

### 3. Fit the calibrator

```bash
python -m src.train_calibrator --input outputs/train_predictions.scored.csv
```

This fits the logistic-regression calibrator on training predictions only and writes `outputs/calibrator.joblib`.

### 4. Evaluate

```bash
python -m src.evaluate --input outputs/validation_predictions.scored.csv
```

The evaluation script writes a method comparison, threshold sweep, risk–coverage plot, reliability diagram and summary JSON under `outputs/evaluation/`.

### 5. Run feature ablations

```bash
python -m src.ablation \
  --train outputs/train_predictions.scored.csv \
  --validation outputs/validation_predictions.scored.csv \
  --outdir outputs/ablation
```

## Reproducibility and interpretation notes

- Token probabilities and model-reported confidence are uncertainty signals, not automatically calibrated probabilities of answer correctness.
- Entropy and NLL are uncertainty measures; they are reversed when used as confidence-ranking scores.
- SQuAD EM/F1 are lexical-overlap metrics and do not perfectly measure semantic correctness.
- The held-out test subset is drawn from the official validation split. It is not the hidden official test set.
- Do not fit the calibrator on validation or test labels. Do not use test results to revise the feature set or threshold and then report the same test results as an unbiased final evaluation.
- The final corrected scoring convention treats recognized no-answer outputs as valid for unanswerable examples. Ensure that the scoring implementation and saved corrected result artifacts used for the final report are the versions submitted together; do not mix older scoring outputs with corrected metrics.

## Citation

If you use this code or reproduce the experiment, cite the SQuAD 2.0 dataset paper and the relevant model and uncertainty/calibration literature listed in `literature/` once that folder is populated.
