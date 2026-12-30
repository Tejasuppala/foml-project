# Selective Question Answering Through Uncertainty Estimation and Calibration

**When should a language model answer a question, and when should it abstain?**

This project investigates selective question answering: instead of returning an answer to every question, a language model estimates whether its generated answer is likely to be correct and abstains when confidence is insufficient. We study whether combining several uncertainty signals in a lightweight post-hoc calibrator improves the ranking of correct and incorrect answers.

| Component | Choice |
|---|---|
| Language model | [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) |
| Dataset | [SQuAD 2.0](https://huggingface.co/datasets/rajpurkar/squad_v2) |
| Calibration model | Logistic regression |
| Main evaluation | AUROC, Brier score, ECE, coverage and selective risk |
| Implementation | Python, PyTorch, Hugging Face Transformers and scikit-learn |

## 1. Project overview

The language model is kept fixed. A separate calibrator uses signals extracted from its outputs to estimate the probability that a generated answer is correct. At inference time, the system returns the answer only when this estimated probability meets a threshold; otherwise, it abstains.

The binary correctness target in the reported experiments is **token-level F1 ≥ 0.5**. Exact match (EM) is also calculated as a stricter evaluation metric.

The experimental pipeline is:

1. Generate an answer from the supplied passage and question.
2. Extract uncertainty and consistency features from the model output.
3. Compare the generated answer with the reference answer using SQuAD EM and F1.
4. Fit a logistic-regression calibrator on the training predictions.
5. Evaluate individual signals and the combined calibrator.
6. Apply a confidence threshold to trade answer coverage against error among accepted answers.

## 2. Repository structure

```text
foml-project/
├── README.md
├── config.py
├── requirements.txt
├── src/
│   ├── generate_answers.py
│   ├── estimators.py
│   ├── common.py
│   ├── score_answers.py
│   ├── train_calibrator.py
│   ├── evaluate.py
│   ├── ablation.py
│   └── ablation_updated.py
├── notebooks/
├── results/
├── figures/
├── literature/
└── report/
```

The Python modules in `src/` implement answer generation, feature extraction, scoring, calibration, evaluation and ablation experiments. The remaining directories organize the experiment notebook, result artifacts, figures, literature and final submission documents.

## 3. Reproducing the pipeline

Run the commands from the repository root. The scripts download SQuAD 2.0 through the Hugging Face Datasets library and download the model from Hugging Face on first use; no manual dataset file path is required. Answer generation requires a compatible PyTorch installation and sufficient memory for Qwen2.5-3B-Instruct. The default model and dataset identifiers are defined in `config.py`.

```bash
# Create and activate an environment (Windows PowerShell activation shown).
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

# Generate training predictions.
python -m src.generate_answers --split train --limit 2000 --output outputs/train_predictions.jsonl

# Create article-disjoint validation and test partitions from SQuAD's
# official validation split. Each article title belongs to only one partition.
python -m src.generate_answers --split validation --limit 1000 --seed 42 \
  --output outputs/validation_predictions.jsonl
python -m src.generate_answers --split test --limit 1000 --seed 42 \
  --check-against outputs/validation_predictions.jsonl \
  --output outputs/test_predictions.jsonl

# Score predictions; by default, each .jsonl file produces a matching .scored.csv file.
python -m src.score_answers --input outputs/train_predictions.jsonl
python -m src.score_answers --input outputs/validation_predictions.jsonl
python -m src.score_answers --input outputs/test_predictions.jsonl

# Train the calibrator using training predictions only.
python -m src.train_calibrator --input outputs/train_predictions.scored.csv \
  --model-out outputs/calibrator.joblib

# Evaluate validation and test predictions separately.
python -m src.evaluate --input outputs/validation_predictions.scored.csv \
  --calibrator outputs/calibrator.joblib --outdir outputs/validation_evaluation
python -m src.evaluate --input outputs/test_predictions.scored.csv \
  --calibrator outputs/calibrator.joblib --outdir outputs/test_evaluation

# Run feature ablations on training and validation data.
python -m src.ablation --train outputs/train_predictions.scored.csv \
  --validation outputs/validation_predictions.scored.csv --outdir outputs/ablation
```

Validation and test are now assigned by article title from the labelled official SQuAD 2.0 validation split. The partitioner deterministically assigns complete article titles to one side, approximately balancing example counts; it does not split examples from the same article across validation and test. The test command checks both ID and title overlap against the validation prediction file. The `--limit` option selects a prefix within the assigned partition; use the same seed for both commands. Generation can be expensive because each example uses the language model and sampled answers.

**Result status:** the metrics in the Results section below describe the earlier example-level split and are retained as historical, preliminary results. They are not results from the new article-disjoint split. The checked-in evaluation summaries are also from the earlier run and have not yet been regenerated. Do not treat either set as the final result of the revised protocol. Run the complete pipeline and replace the reported numbers only after the new outputs have been inspected and verified.

The updated `src/evaluate.py` reports all seven raw signals in its standalone comparison and writes `self_confidence_by_group.csv`, which summarizes self-reported confidence by answerability and correctness. The updated `src/ablation.py` includes a paired-bootstrap comparison between the full calibrator and minimum token probability.

### Ablation scripts

`src/ablation.py` is the primary ablation entry point documented above. It includes feature-family and leave-one-feature-out experiments, along with paired-bootstrap AUROC comparisons. `src/ablation_updated.py` is an alternate implementation of the feature-group and leave-one-out analysis; it does not implement the same paired-bootstrap comparison output. Both files are retained in the repository, so use `src/ablation.py` when reproducing the ablation workflow described here.

### Usage and licensing

No `LICENSE` file is currently included. Therefore, the repository does not grant an explicit open-source license; do not assume that reuse, redistribution, or modification is permitted.

## 4. Dataset and experimental split

We use **SQuAD 2.0**, a reading-comprehension dataset containing questions that are answerable from a passage and questions for which the passage does not contain an answer. This makes it suitable for studying abstention as well as answer correctness.

The revised protocol uses the following subsets:

| Partition | Examples | Source and purpose |
|---|---:|---|
| Training | 2,000 | Subset of the official training split; used to fit the calibrator |
| Validation | Up to 1,000 | Article-title partition of the official validation split; used for model assessment |
| Held-out test subset | Up to 1,000 | Complementary article-title partition of the official validation split; used for final evaluation |

Validation and test are disjoint by both example ID and article title. The exact counts depend on the number and sizes of article groups and may be lower than 1,000 when the selected partition is smaller. The test subset is **not** the hidden official SQuAD test set; it is drawn from the labelled official validation split.

## 5. Method

### 5.1 Answer generation

We use Qwen2.5-3B-Instruct to generate answers conditioned on the passage and question. For each example, the experiment generates one greedy answer and four sampled answers. Sampling uses temperature 0.8 and top-p 0.9. The base language model is not fine-tuned for this project; only the post-hoc calibrator is fitted.

### 5.2 Uncertainty features

Seven signals are extracted for each generated answer:

| Feature | Interpretation |
|---|---|
| Self-reported confidence | Confidence estimate elicited from the model in a separate prompt |
| Mean token probability | Average probability assigned to generated answer tokens |
| Mean token entropy | Average uncertainty in the next-token distributions |
| Mean token NLL | Average negative log-probability of generated tokens |
| Minimum token probability | Probability of the least-confident generated token |
| Self-consistency | Agreement among the sampled answers |
| Scored token count | Number of answer tokens included in token-level scoring |

Entropy and negative log-likelihood are uncertainty measures, so their direction is reversed when they are used as confidence-ranking scores.

### 5.3 Scoring and calibration

Generated answers are evaluated against the SQuAD reference answers using normalized exact match and token-level F1. The binary correctness label is 1 when F1 is at least 0.5 and 0 otherwise.

For unanswerable questions, the following normalized outputs are accepted as correct no-answer responses: an empty output, `UNANSWERABLE`, `UNANSWERED`, `NO ANSWER` and `NOT ANSWERABLE`. This convention is applied consistently across the training, validation and test predictions.

The seven features are combined using logistic regression. Missing feature values are handled using median imputation with missingness indicators, followed by standardization. The calibrator is fitted on the training predictions. Validation data is used to assess the model and inspect the operating threshold; test data is used for the reported held-out evaluation.

### 5.4 Selective prediction

Let `p` be the calibrated probability that an answer is correct, and let `τ` be the decision threshold:

- Return the generated answer when `p ≥ τ`.
- Abstain when `p < τ`.

**Coverage** is the fraction of questions answered. **Selective risk** is the error rate among the answered questions; selective accuracy is one minus selective risk. The reported operating point is `τ = 0.8`. This is an evaluated operating point, not a threshold formally optimized to satisfy a prespecified risk constraint.

## 6. Results

### 6.1 Correctness ranking

On the held-out test subset, the combined calibrator achieves an AUROC of **0.7177**, compared with **0.6411** for the strongest standalone signal, minimum token probability.

The AUROC improvement is **0.0766**. A paired bootstrap with 2,000 resamples gives a 95% percentile confidence interval of **[0.04886, 0.10521]** for this difference.

### 6.2 Selective performance

At `τ = 0.8`, the combined calibrator answers 30.9% of test questions. Among accepted answers, 82.20% are correct, corresponding to a selective risk of 17.80%. Without abstention, test correctness is 68.80%.

| Test group | Number of examples | Coverage | Selective accuracy |
|---|---:|---:|---:|
| Answerable | 486 | 36.42% | 97.18% |
| Unanswerable | 514 | 25.68% | 62.12% |
| Overall | 1,000 | 30.90% | 82.20% |

The difference between answerable and unanswerable questions is substantial. In particular, accepted answers to unanswerable questions remain less reliable, indicating that no-answer detection is an important area for improvement.

### 6.3 Calibration and ablation

On validation, the combined calibrator achieves AUROC **0.7179**, Brier score **0.1881** and ECE **0.0403**. On test, its Brier score is **0.1777** and ECE is **0.0247**.

The validation ablation study shows that token-level uncertainty features carry much of the predictive signal. The combination of token signals and self-reported confidence achieves AUROC 0.7196, while token signals alone achieve 0.7191. The full seven-feature model achieves 0.7179. These small differences were not tested for statistical significance.

## 7. Discussion and limitations

The results suggest that combining heterogeneous uncertainty signals can improve the ranking of correct and incorrect answers compared with the strongest individual signal in this experiment. The improvement is supported by the paired-bootstrap interval, which is positive over the reported interval.

Several limitations qualify this result:

- The evaluation uses one language model and one dataset.
- The held-out test subset is drawn from the official SQuAD 2.0 validation split, rather than a separate hidden test set.
- F1 ≥ 0.5 treats partial lexical overlap as correct and is not a complete measure of semantic correctness.
- Performance on accepted unanswerable questions is substantially weaker than on answerable questions.
- The threshold of 0.8 was inspected on validation data rather than selected through a prespecified risk constraint.
- The corrected no-answer scoring convention was applied consistently to all splits, but the need for this correction was identified while inspecting outputs that included the test subset. This should be considered when interpreting the test evaluation.

A practical lesson from the experiment is that small implementation details in answer normalization and no-answer handling can materially affect measured performance. Overall metrics also conceal important differences between answerable and unanswerable examples, so class-wise evaluation is necessary.

## 8. Future work

Further work could evaluate the approach across more datasets, domains and model sizes; develop features specifically for detecting unanswerable questions; select thresholds against a prespecified risk or coverage target; and test robustness to changes in prompts, decoding settings and sampling variability. An independent test set would provide a stronger assessment of generalization.

## 9. References

1. P. Rajpurkar, R. Jia and P. Liang, “Know What You Don’t Know: Unanswerable Questions for SQuAD,” *Proceedings of ACL*, 2018. [Paper](https://aclanthology.org/P18-2124/).
2. Qwen Team, “Qwen2.5-3B-Instruct” model card and model documentation. [Hugging Face model page](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct).
3. C. Guo, G. Pleiss, Y. Sun and K. Q. Weinberger, “On Calibration of Modern Neural Networks,” *Proceedings of ICML*, 2017. [Paper](https://proceedings.mlr.press/v70/guo17a.html).
4. Y. Geifman and R. El-Yaniv, “Selective Classification for Deep Neural Networks,” *Advances in Neural Information Processing Systems*, 2017. [Paper](https://papers.nips.cc/paper_files/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html).
5. S. Kadavath et al., “Language Models (Mostly) Know What They Know,” 2022. [arXiv](https://arxiv.org/abs/2207.05221).
6. P. Manakul, A. Liusie and M. J. F. Gales, “SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection for Generative Large Language Models,” *Proceedings of EMNLP*, 2023. [Paper](https://aclanthology.org/2023.emnlp-main.557/).
