# LLM Abstention on SQuAD 2.0

A starter experiment for comparing uncertainty signals for a frozen instruction-tuned LLM, then training a lightweight post-hoc correctness calibrator.

## What this project does

1. Loads SQuAD 2.0 (`rajpurkar/squad_v2`).
2. Generates a context-grounded answer with a local Hugging Face causal LLM.
3. Records self-reported confidence, selected-token probability, token entropy, token NLL, and self-consistency.
4. Scores generated answers against SQuAD references using EM and token F1.
5. Trains a logistic-regression calibrator on **train-split predictions only**.
6. Evaluates confidence ranking, calibration, risk-coverage, and threshold-based abstention on held-out data.

Default model: `Qwen/Qwen2.5-3B-Instruct`.

## Setup

Use Python 3.10 or 3.11 in a fresh virtual environment. Install a CUDA-compatible PyTorch build appropriate for your machine first, then:

```bash
pip install -r requirements.txt
```

Check CUDA:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## Run the experiment

Run from the project root.

### 1. Generate training predictions

```bash
python -m src.generate_answers --split train --limit 500
```

Start with a small subset to validate the setup. For a final experiment, remove `--limit 500` and generate the full training split if compute permits.

### 2. Generate validation predictions

```bash
python -m src.generate_answers --split validation --limit 500
```

For a final experiment, remove the limit. Do not use test labels for fitting the calibrator or selecting thresholds.

### 3. Score predictions

```bash
python -m src.score_answers --input outputs/train_predictions.jsonl
python -m src.score_answers --input outputs/validation_predictions.jsonl
```

This creates `.scored.csv` files. The default binary correctness label is `F1 >= 0.5`; `correct_em` is also retained for stricter analysis.

### 4. Train the post-hoc calibrator

```bash
python -m src.train_calibrator --input outputs/train_predictions.scored.csv
```

The calibrator predicts whether an answer will be correct from the confidence features. The target can be changed to `correct_em`.

### 5. Evaluate on validation data

```bash
python -m src.evaluate --input outputs/validation_predictions.scored.csv
```

Use validation results to choose a threshold. After the design is fixed, generate the test split once, score it, and run the final evaluation without changing the model or threshold.

## Useful options

```bash
python -m src.generate_answers --split validation --limit 100 \
  --model Qwen/Qwen2.5-3B-Instruct \
  --self-consistency-samples 5 \
  --max-input-tokens 3072 \
  --max-new-tokens 80
```

If memory is insufficient and `bitsandbytes` is supported in your environment, install it and try:

```bash
pip install bitsandbytes
python -m src.generate_answers --split validation --limit 100 --use-4bit
```

The default generation is greedy. Self-consistency uses additional sampled generations and therefore increases inference time.

## Important methodological notes

- **Do not interpret token probability as probability of answer correctness.** It is the probability assigned to generated tokens under the model's next-token distribution.
- Entropy is computed over the full vocabulary distribution at each generated step. Mean token NLL and mean token probability are separate sequence-level summaries.
- The self-reported confidence is a model-generated estimate, not a calibrated probability.
- The current verifier is not implemented as a separate model. Add a verifier as a separate experiment only after the baseline pipeline works.
- SQuAD EM/F1 are lexical overlap metrics. They do not perfectly capture semantic correctness. Inspect samples and consider a separate human/LLM-judge audit, reported separately.
- The `correct` label uses `F1 >= 0.5` by default. This is an experimental operational definition, not a universal definition of correctness. Report sensitivity to other thresholds and to exact match.
- The generated dataset is split by the official SQuAD train/validation split. Train the calibrator on train predictions, tune abstention thresholds on validation predictions, and reserve test data for final reporting if you obtain/use a test set with labels.
- The Hugging Face SQuAD 2.0 validation split has labels. Use it for threshold selection; do not repeatedly tune on a final held-out evaluation set.

## Outputs

- `outputs/{split}_predictions.jsonl`: prompts' examples, generated answers and confidence features.
- `outputs/{split}_predictions.scored.csv`: correctness labels and metrics.
- `outputs/calibrator.joblib`: trained logistic-regression calibrator.
- `outputs/evaluation/`: method table, risk-coverage plot, reliability diagram and summary JSON.


## Final held-out test run (without rerunning train/validation)

This project uses the official SQuAD 2.0 `train` and `validation` splits; the dataset does not expose a separate official test split. If the existing validation predictions were generated with `--seed 42 --limit 1000` (the configured default seed is 42), the first 1,000 rows of the shuffled validation split are already used. Reserve the next 1,000 rows as test: the generator maps `--split test` to the official validation split, applies the same deterministic shuffle, and selects indices `[1000:2000]`. It also checks the generated test IDs against the existing validation JSONL and aborts if any overlap is found.

Run only the following commands from the project root (assuming the existing files are in `outputs/`):

```bash
# 1. Generate only the unused test examples. This is the only Qwen inference step.
python -m src.generate_answers --split test --limit 1000 --start-index 1000 \
  --seed 42 --check-against outputs/validation_predictions.jsonl \
  --output outputs/test_predictions.jsonl

# 2. Add SQuAD correctness labels.
python -m src.score_answers --input outputs/test_predictions.jsonl \
  --output outputs/test_predictions.scored.csv

# 3. Evaluate with the already-trained calibrator; do NOT run train_calibrator again.
# Replace 0.8 below if a different threshold was frozen from validation.
python -m src.evaluate --input outputs/test_predictions.scored.csv \
  --calibrator outputs/calibrator.joblib --threshold 0.8 \
  --threshold-grid 0.8 --outdir outputs/test_evaluation
```

Important: this `[1000:2000]` test slice is disjoint from validation only if the existing validation run used the same `--seed 42` shuffle and selected `[0:1000]`. The ID-overlap check verifies disjointness against the actual validation prediction file. Do not use test metrics to change the feature set, calibrator, or abstention threshold.
