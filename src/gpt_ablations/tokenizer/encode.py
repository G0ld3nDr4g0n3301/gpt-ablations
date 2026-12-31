from collections.abc import Iterable
from functools import lru_cache
from itertools import pairwise
from multiprocessing import Pool, cpu_count

from gpt_ablations.tokenizer.pretokenize import pretokenize


# there is an alternative solution through heap
# pretty much like the one I already implemented earlier but a bit easier
# however on sequences shorter than roughly 32 bytes it works almost the same on average as naive solution
# sometimes even with a bigger overhead, thus making it slower than naive.
# usualy people do "return naive_merge(args) if len(tokens) < 32 else heap_merge(args)" but I don't think it's worth it on TinyStories.
def apply_merges_naive(
    tokens: list[int],
    merge_ranks: dict[tuple[int, int], int],
    merge_ids: dict[tuple[int, int], int],
) -> list[int]:

    while len(tokens) >= 2:
        best_pair: tuple[int, int] = min(
            pairwise(tokens),
            key=lambda pair: merge_ranks.get(pair, float("inf")),
        )

        if best_pair not in merge_ranks:
            break

        i = 0
        while i < len(tokens) - 1:
            if (tokens[i], tokens[i + 1]) == best_pair:
                tokens[i : i + 2] = [merge_ids[best_pair]]
            i += 1

    return tokens


@lru_cache(maxsize=65536)
def _apply_merges_cached(chunk: bytes) -> list[int]:
    assert _MERGE_RANKS is not None and _MERGE_IDS is not None
    return apply_merges_naive(list(chunk), _MERGE_RANKS, _MERGE_IDS)


_MERGE_RANKS: dict[tuple[int, int], int] | None = None
_MERGE_IDS: dict[tuple[int, int], int] | None = None


def setup_encode(
    merge_ranks: dict[tuple[int, int], int], merge_ids: dict[tuple[int, int], int]
) -> None:
    _apply_merges_cached.cache_clear()
    global _MERGE_RANKS, _MERGE_IDS
    _MERGE_RANKS = merge_ranks
    _MERGE_IDS = merge_ids


def _encode_worker(texts: list[str]) -> list[list[int]]:
    return [encode_text(batch) for batch in texts]


def encode_text(text: str) -> list[int]:
    chunks: list[bytes] = pretokenize(text)
    tokens: list[int] = []
    for chunk in chunks:
        tokens.extend(_apply_merges_cached(chunk))
    return tokens


def encode_parallel(
    batches: Iterable[list[str]],
    merge_ranks: dict[tuple[int, int], int],
    merge_ids: dict[tuple[int, int], int],
    workers: int | None = None,
) -> Iterable[list[list[int]]]:
    workers = workers or cpu_count()
    if workers == 1:
        setup_encode(merge_ranks, merge_ids)
        for batch in batches:
            yield [encode_text(s) for s in batch]
        return
    with Pool(
        processes=workers, initializer=setup_encode, initargs=(merge_ranks, merge_ids)
    ) as pool:
        yield from pool.imap(_encode_worker, batches)


def decode(ids: list[int], vocab: dict[int, bytes]) -> str:
    return b"".join([vocab[id] for id in ids]).decode("utf-8", errors="replace")
