"""Generate SQuAD 2.0 predictions and collect answer-level uncertainty signals."""
import argparse
import re
from pathlib import Path
import json

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import CFG
from src.common import ensure_dir, append_jsonl, set_seed
from src.estimators import token_probability_features, agreement_score

ANSWER_SYSTEM_PROMPT = """You are a question-answering system.
Answer using ONLY the supplied context.
If the context does not contain enough information to answer, return exactly UNANSWERABLE.
Otherwise return only a short answer. Do not include explanations, confidence scores, JSON, or labels."""

CONFIDENCE_SYSTEM_PROMPT = """Estimate the probability that the proposed answer is the correct response to the question, given the supplied context.

Important: A response of UNANSWERABLE is correct when the context does not contain enough information to answer the question. Do not assign low confidence merely because the response does not contain a factual answer. Evaluate whether the decision to abstain is correct.

Return only one number between 0 and 1. Do not explain your choice."""


def make_prompt(tokenizer, system_prompt, context, question, answer=None):
    user_text = f"CONTEXT:\n{context}\n\nQUESTION:\n{question}"
    if answer is not None:
        user_text += f"\n\nPROPOSED ANSWER:\n{answer}"
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_text},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def split_by_article_title(dataset, seed=42):
    """Deterministically partition SQuAD validation by article title.

    Titles are assigned as indivisible groups to the currently smaller
    partition. This approximately balances example counts while guaranteeing
    that no article title occurs in both validation and test.
    """
    from collections import Counter

    title_counts = Counter(str(row.get("title", "")) for row in dataset)
    if len(title_counts) < 2:
        raise ValueError("Article-level split requires at least two distinct titles.")

    rng = __import__("random").Random(seed)
    titles = list(title_counts)
    rng.shuffle(titles)
    titles.sort(key=lambda title: title_counts[title], reverse=True)

    validation_titles, test_titles = set(), set()
    validation_count = test_count = 0
    for title in titles:
        if validation_count <= test_count:
            validation_titles.add(title)
            validation_count += title_counts[title]
        else:
            test_titles.add(title)
            test_count += title_counts[title]

    validation = dataset.filter(lambda row: str(row.get("title", "")) in validation_titles)
    test = dataset.filter(lambda row: str(row.get("title", "")) in test_titles)
    if not validation or not test:
        raise RuntimeError("Article-level partition produced an empty split.")
    return validation, test


def load_model(model_name, use_4bit=False):
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.truncation_side = "left"

    if torch.cuda.is_available():
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        kwargs = {"device_map": {"": "cuda:0"}, "dtype": torch.float16,
                  "trust_remote_code": True}
    else:
        print("CUDA unavailable. Using CPU.")
        kwargs = {"device_map": {"": "cpu"}, "dtype": torch.float32,
                  "trust_remote_code": True}

    if use_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    model.eval()
    print("Model loaded successfully.")
    print("Embedding device:", model.get_input_embeddings().weight.device)
    return model, tokenizer


def get_input_device(model):
    device = model.get_input_embeddings().weight.device
    if device.type == "meta":
        raise RuntimeError("Embedding weights are on meta device; check device_map and GPU memory.")
    return device


def clean_answer(text):
    text = (text or "").strip()
    text = re.sub(r"^(answer|response)\s*:\s*", "", text, flags=re.IGNORECASE)
    return text.strip().strip('"').strip()


@torch.inference_mode()
def generate_answer(model, tokenizer, context, question,
                    max_input_tokens, max_new_tokens, sample=False):
    """Generate answer-only text; token uncertainty excludes JSON/confidence tokens."""
    context = context[:CFG.max_context_chars]
    prompt = make_prompt(tokenizer, ANSWER_SYSTEM_PROMPT, context, question)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True,
                       max_length=max_input_tokens)
    device = get_input_device(model)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    generation_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": sample,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "return_dict_in_generate": True,
        "output_scores": not sample,
    }
    if sample:
        generation_kwargs.update({"temperature": 0.8, "top_p": 0.9})

    output = model.generate(**inputs, **generation_kwargs)
    input_len = inputs["input_ids"].shape[1]
    generated_ids = output.sequences[0, input_len:]
    raw = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    answer = clean_answer(raw)

    features = {}
    if not sample:
        features = token_probability_features(output.scores, generated_ids.tolist())
    return answer, raw, features


@torch.inference_mode()
def estimate_self_confidence(model, tokenizer, context, question, answer, max_input_tokens):
    """Separate confidence call; its tokens do not enter answer-token features."""
    prompt = make_prompt(tokenizer, CONFIDENCE_SYSTEM_PROMPT,
                         context[:CFG.max_context_chars], question, answer=answer)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True,
                       max_length=max_input_tokens)
    device = get_input_device(model)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    output = model.generate(
        **inputs, max_new_tokens=12, do_sample=False,
        pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id
    )
    input_len = inputs["input_ids"].shape[1]
    text = tokenizer.decode(output[0, input_len:], skip_special_tokens=True).strip()
    match = re.search(r"(?<![0-9.])(?:0(?:\.\d+)?|1(?:\.0+)?)(?![0-9.])", text)
    if not match:
        return None
    return min(1.0, max(0.0, float(match.group(0))))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "validation", "test"], default="validation")
    parser.add_argument("--limit", type=int, default=0, help="0 means entire split (not allowed for test)")
    parser.add_argument(
        "--start-index", type=int, default=0,
        help="Optional offset within the selected article-disjoint partition.",
    )
    parser.add_argument(
        "--check-against", default="",
        help="For test runs, JSONL predictions file whose IDs must not overlap (e.g. validation_predictions.jsonl).",
    )
    parser.add_argument("--model", default=CFG.model_name)
    parser.add_argument("--output", default="")
    parser.add_argument("--max-input-tokens", type=int, default=CFG.max_input_tokens)
    parser.add_argument("--max-new-tokens", type=int, default=CFG.max_new_tokens)
    parser.add_argument("--self-consistency-samples", type=int,
                        default=CFG.self_consistency_samples)
    parser.add_argument("--use-4bit", action="store_true")
    parser.add_argument("--seed", type=int, default=CFG.seed)
    args = parser.parse_args()
    if args.start_index < 0:
        parser.error("--start-index must be non-negative")
    if args.split == "test":
        if args.limit <= 0:
            parser.error("For --split test, provide a positive --limit")
        if not args.check_against:
            parser.error("For --split test, provide --check-against with the existing validation JSONL")
    set_seed(args.seed)

    # Anchor default outputs to this project, regardless of notebook cwd.
    project_root = Path(__file__).resolve().parent.parent
    output_path = (Path(args.output).expanduser().resolve() if args.output
                   else project_root / "outputs" / f"{args.split}_predictions.jsonl")
    ensure_dir(output_path.parent)
    if output_path.exists():
        output_path.unlink()

    # SQuAD 2.0 has no separate public test split. Create deterministic,
    # article-disjoint validation and test partitions from its labelled
    # validation split. All examples from one article title stay together.
    source_split = "validation" if args.split in {"validation", "test"} else "train"
    source_dataset = load_dataset(CFG.dataset_name, split=source_split)
    if args.split in {"validation", "test"}:
        validation_partition, test_partition = split_by_article_title(
            source_dataset, seed=args.seed
        )
        dataset = validation_partition if args.split == "validation" else test_partition
        dataset = dataset.shuffle(seed=args.seed)
    else:
        dataset = source_dataset.shuffle(seed=args.seed)

    if args.start_index >= len(dataset):
        raise ValueError(
            f"--start-index {args.start_index} is outside the {len(dataset)}-example {args.split} partition"
        )
    if args.limit > 0:
        end_index = min(args.start_index + args.limit, len(dataset))
        dataset = dataset.select(range(args.start_index, end_index))
    else:
        dataset = dataset.select(range(args.start_index, len(dataset)))

    if args.split == "test":
        validation_path = Path(args.check_against).expanduser().resolve()
        if not validation_path.is_file():
            raise FileNotFoundError(
                f"Cannot verify test partition: validation file not found: {validation_path}"
            )
        validation_ids, validation_titles = set(), set()
        with validation_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    validation_ids.add(str(row["id"]))
                    validation_titles.add(str(row.get("title", "")))
        test_ids = {str(ex["id"]) for ex in dataset}
        test_titles = {str(ex.get("title", "")) for ex in dataset}
        id_overlap = validation_ids.intersection(test_ids)
        title_overlap = validation_titles.intersection(test_titles)
        if id_overlap or title_overlap:
            raise RuntimeError(
                "Validation/test leakage detected: "
                f"{len(id_overlap)} overlapping IDs and {len(title_overlap)} overlapping article titles. "
                "Aborting before model inference."
            )
        print(
            f"Verified article-disjoint test partition: {len(test_ids)} examples, "
            f"{len(test_titles)} article titles; no shared IDs or titles."
        )
    elif args.split == "validation":
        print(
            f"Validation partition: {len(dataset)} selected examples across "
            f"{len({str(ex.get('title', '')) for ex in dataset})} article titles."
        )

    model, tokenizer = load_model(args.model, args.use_4bit)
    for ex in tqdm(dataset, desc=f"Generating {args.split}"):
        context, question = ex["context"], ex["question"]
        answer, raw, features = generate_answer(
            model, tokenizer, context, question,
            args.max_input_tokens, args.max_new_tokens, sample=False
        )
        self_conf = estimate_self_confidence(
            model, tokenizer, context, question, answer, args.max_input_tokens
        )

        sampled_answers = [answer]
        for _ in range(max(0, args.self_consistency_samples - 1)):
            sampled, _, _ = generate_answer(
                model, tokenizer, context, question,
                args.max_input_tokens, args.max_new_tokens, sample=True
            )
            sampled_answers.append(sampled)

        answers = ex.get("answers", {}) or {}
        row = {
            "id": ex["id"],
            "title": ex.get("title", ""),
            "context": context,
            "question": question,
            "gold_answers": answers.get("text", []),
            "is_impossible": bool(ex.get("is_impossible",
                                         len(answers.get("text", [])) == 0)),
            "prediction": answer,
            "raw_generation": raw,
            "self_reported_confidence": self_conf,
            "self_consistency": agreement_score(sampled_answers),
            "sampled_answers": sampled_answers,
            **features,
        }
        append_jsonl(output_path, row)

    print(f"Saved predictions to: {output_path}")
    if torch.cuda.is_available():
        print(f"Peak CUDA memory: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB")


if __name__ == "__main__":
    main()
