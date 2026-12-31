from pathlib import Path

import numpy as np

from gpt_ablations.tokenizer.config import (
    CHUNK_SIZE,
    EOT,
    PROJECT_ROOT,
    STORIES_BATCH_SIZE,
    TINYSTORIES_FILE,
)
from gpt_ablations.tokenizer.encode import encode_parallel
from gpt_ablations.tokenizer.io import load_tokenizer
from gpt_ablations.tokenizer.pretokenize import iter_batches

TOKENIZER_FILE: Path = PROJECT_ROOT / "artifacts" / "tokenizer.json"
TRAIN_BIN_FILE_LOCATION: Path = TINYSTORIES_FILE.parent / "train.bin"
TINYSTORIES_FILE_VAL: Path = TINYSTORIES_FILE.parent / "TinyStoriesV2-GPT4-valid.txt"
VAL_BIN_FILE_LOCATION: Path = TINYSTORIES_FILE.parent / "val.bin"

if __name__ == "__main__":
    merge_ranks, merge_ids, _, specail_tokens, _ = load_tokenizer(TOKENIZER_FILE)
    eos_id: int = specail_tokens["<|eos|>"]
    bos_id: int = specail_tokens["<|bos|>"]

    for src, dst in [
        (TINYSTORIES_FILE, TRAIN_BIN_FILE_LOCATION),
        (TINYSTORIES_FILE_VAL, VAL_BIN_FILE_LOCATION),
    ]:
        with dst.open("wb") as f:
            for batch in encode_parallel(
                iter_batches(src, EOT, CHUNK_SIZE, STORIES_BATCH_SIZE),
                merge_ranks,
                merge_ids,
            ):
                buf: list[int] = []
                for story in batch:
                    buf.append(bos_id)
                    buf.extend(story)
                    buf.append(eos_id)
                np.asarray(buf, dtype=np.uint16).tofile(f)
