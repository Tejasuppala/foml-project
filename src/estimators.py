"""Confidence features computed from generation probabilities and repeated samples."""
import math
import re
from collections import Counter

import numpy as np
import torch

def token_probability_features(step_scores, generated_token_ids):
    """
    step_scores: tuple of [batch, vocab] tensors returned by generate(output_scores=True).
    Uses the actual generated token at each step.
    """
    if not step_scores or len(generated_token_ids) == 0:
        return {
            "mean_token_probability": 0.0,
            "mean_token_entropy": 0.0,
            "mean_token_nll": 0.0,
            "min_token_probability": 0.0,
            "num_scored_tokens": 0,
        }

    probs_chosen, entropies, nlls = [], [], []
    count = min(len(step_scores), len(generated_token_ids))
    for step in range(count):
        logits = step_scores[step][0].float()
        log_probs = torch.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        token_id = int(generated_token_ids[step])
        chosen_logp = float(log_probs[token_id].item())
        entropy = float((-(probs * log_probs).sum()).item())
        probs_chosen.append(math.exp(chosen_logp))
        entropies.append(entropy)
        nlls.append(-chosen_logp)

    return {
        "mean_token_probability": float(np.mean(probs_chosen)),
        "mean_token_entropy": float(np.mean(entropies)),
        "mean_token_nll": float(np.mean(nlls)),
        "min_token_probability": float(np.min(probs_chosen)),
        "num_scored_tokens": int(count),
    }

def simple_answer_key(text):
    """Normalize answer text, merging accepted no-answer aliases."""
    text = (text or "").lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    key = " ".join(text.split())
    if key in {"", "unanswerable", "unanswered", "no answer", "not answerable"}:
        return "__no_answer__"
    return key

def agreement_score(answers):
    """Fraction of sampled answers matching the modal normalized answer."""
    keys = [simple_answer_key(a) for a in answers]
    keys = [k for k in keys if k]
    if not keys:
        return 0.0
    counts = Counter(keys)
    return max(counts.values()) / len(keys)
