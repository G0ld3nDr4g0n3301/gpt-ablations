import json
from pathlib import Path

from gpt_ablations.tokenizer.train import build_vocab

output_file = (
    Path(__file__).resolve().parent.parent
    / "datasets"
    / "pretokenize_results_parallel.json"
)
vocab: dict[bytes, int] = dict(build_vocab().most_common())
hex_vocab: dict[str, int] = {k.hex(): v for k, v in vocab.items()}
with output_file.open("w", encoding="utf-8") as f:
    json.dump(hex_vocab, f, indent=2, ensure_ascii=False)
