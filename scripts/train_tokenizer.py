from pathlib import Path

from gpt_ablations.tokenizer.config import (
    CHUNK_SIZE,
    EOT,
    PROJECT_ROOT,
    TINYSTORIES_FILE,
)
from gpt_ablations.tokenizer.io import save_tokenizer
from gpt_ablations.tokenizer.train import build_vocab, train_bpe

TOKENIZER_PATH: Path = PROJECT_ROOT / "artifacts"
TOKENIZER_PATH.mkdir(exist_ok=True)
TOKENIZER_FILE: Path = TOKENIZER_PATH / "tokenizer.json"

save_tokenizer(
    *train_bpe(build_vocab(TINYSTORIES_FILE, EOT, CHUNK_SIZE)), TOKENIZER_FILE
)
