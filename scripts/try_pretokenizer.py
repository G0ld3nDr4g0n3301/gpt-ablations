import json
from pathlib import Path

from gpt_ablations.tokenizer.pretokenize import pretokenize

output_file = (
    Path(__file__).resolve().parent.parent / "datasets" / "pretokenize_results.json"
)
vocab: dict[str, int] = dict(pretokenize().most_common())
with output_file.open("w", encoding="utf-8") as f:
    json.dump(vocab, f, indent=2, ensure_ascii=False)
