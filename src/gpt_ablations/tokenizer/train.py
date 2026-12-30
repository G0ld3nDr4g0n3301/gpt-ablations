from collections import Counter
from multiprocessing import Pool, cpu_count
from pathlib import Path

from gpt_ablations.tokenizer.config import CHUNK_SIZE, EOT, TINYSTORIES_FILE
from gpt_ablations.tokenizer.pretokenize import iter_batches, pretokenize


def worker_counter(batch: list[str]) -> Counter[bytes]:
    counter: Counter[bytes] = Counter()
    for story in batch:
        counter.update(pretokenize(story))
    return counter


def build_vocab(
    path: Path = TINYSTORIES_FILE,
    eot: str = EOT,
    read_size: int = CHUNK_SIZE,
    batch_size: int = 1000,
    n_workers: int | None = None,
) -> Counter[bytes]:
    n_workers = n_workers or cpu_count()
    counter: Counter[bytes] = Counter()
    with Pool(processes=n_workers) as pool:
        for mini_counter in pool.imap_unordered(
            worker_counter, iter_batches(path, eot, read_size, batch_size)
        ):
            counter.update(mini_counter)
    return counter
