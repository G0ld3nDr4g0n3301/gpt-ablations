import json
import time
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
META_FILE: Path = TINYSTORIES_FILE.parent / "meta.json"

if __name__ == "__main__":
    merge_ranks, merge_ids, vocab, specail_tokens, _ = load_tokenizer(TOKENIZER_FILE)
    eos_id: int = specail_tokens["<|eos|>"]
    bos_id: int = specail_tokens["<|bos|>"]
    eot_bytes = len(EOT.encode("utf-8"))
    meta: dict[str, object] = {"vocab_size": len(vocab)}

    for split, src, dst in [
        ("train", TINYSTORIES_FILE, TRAIN_BIN_FILE_LOCATION),
        ("val", TINYSTORIES_FILE_VAL, VAL_BIN_FILE_LOCATION),
    ]:
        t0 = time.perf_counter()
        story_lens: list[int] = []
        used_tokens = np.zeros(len(vocab), dtype=bool)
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
                    story_lens.append(len(story) + 2)
                arr = np.asarray(buf, dtype=np.uint16)
                arr.tofile(f)
                used_tokens[arr] = True
        dt = time.perf_counter() - t0
        lens = np.asarray(story_lens)
        total_tokens = int(lens.sum())
        src_bytes_clean = src.stat().st_size - max(len(lens) - 1, 0) * eot_bytes
        stats = {
            "stories": len(lens),
            "tokens": total_tokens,
            "bytes_per_token": round(src_bytes_clean / total_tokens, 4),
            "vocab_coverage_percent": round(float(used_tokens.mean() * 100), 2),
            "len_mean": round(float(lens.mean()), 1),
            "len_p50": int(np.percentile(lens, 50)),
            "len_p95": int(np.percentile(lens, 95)),
            "len_max": int(lens.max()),
            "tokens_per_second": int(total_tokens / dt),
        }
        meta[split] = stats
        print(f"[{split}] {stats}")

    META_FILE.write_text(json.dumps(meta, indent=2), encoding="utf-8")
