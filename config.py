"""Central configuration for the SQuAD 2.0 abstention experiment."""
from dataclasses import dataclass
from pathlib import Path

@dataclass
class Config:
    model_name: str = "Qwen/Qwen2.5-3B-Instruct"
    dataset_name: str = "rajpurkar/squad_v2"
    output_dir: Path = Path("outputs")
    max_context_chars: int = 6000
    max_input_tokens: int = 4096
    max_new_tokens: int = 96
    self_consistency_samples: int = 5
    seed: int = 42

CFG = Config()
