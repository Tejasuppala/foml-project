import json
import random
import re
import string
from pathlib import Path

import numpy as np
import torch

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)

def normalize_answer(text: str) -> str:
    """SQuAD normalization: lowercase, remove punctuation/articles, collapse spaces."""
    text = (text or "").lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())

def squad_em(prediction: str, gold_answers) -> float:
    golds = [a for a in (gold_answers or []) if a]
    if not golds:
        return float(normalize_answer(prediction) in {"", "unanswerable", "no answer", "not answerable"})
    return float(any(normalize_answer(prediction) == normalize_answer(g) for g in golds))

def squad_f1(prediction: str, gold_answers) -> float:
    pred = normalize_answer(prediction).split()
    golds = [a for a in (gold_answers or []) if a]
    if not golds:
        return float(len(pred) == 0 or normalize_answer(prediction) in {"unanswerable", "no answer", "not answerable"})
    best = 0.0
    for gold in golds:
        target = normalize_answer(gold).split()
        common = {}
        for token in pred:
            common[token] = min(pred.count(token), target.count(token))
        overlap = sum(common.values())
        if overlap == 0:
            score = 0.0
        else:
            precision, recall = overlap / max(len(pred), 1), overlap / max(len(target), 1)
            score = 2 * precision * recall / (precision + recall)
        best = max(best, score)
    return best

def parse_json_object(text: str):
    """Best-effort JSON extraction from an instruction-tuned model response."""
    text = (text or "").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    return {}

def append_jsonl(path, row):
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

def read_jsonl(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
