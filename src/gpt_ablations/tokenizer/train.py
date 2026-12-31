import heapq
from array import ArrayType, array
from collections import Counter, defaultdict
from multiprocessing import Pool, cpu_count
from pathlib import Path

from gpt_ablations.tokenizer.config import (
    CHUNK_SIZE,
    EOT,
    STORIES_BATCH_SIZE,
    TINYSTORIES_FILE,
)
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
    batch_size: int = STORIES_BATCH_SIZE,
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


def train_bpe(
    chunks: Counter[bytes],
    vocab_size: int = 8192,
    special_tokens: list[str] | None = None,
) -> tuple[list[list[int]], dict[int, bytes], dict[str, int]]:
    if special_tokens is None:
        special_tokens = ["<|bos|>", "<|pad|>", "<|eos|>"]

    assert vocab_size >= 256 + len(special_tokens)

    N: int = sum(len(c) for c in chunks)
    token: ArrayType = array("H", [0]) * N
    prev_node: ArrayType = array("i", [-1]) * N
    next_node: ArrayType = array("i", [-1]) * N
    alive: bytearray = bytearray([1]) * N
    freq: ArrayType = array("I", [0]) * N

    pair_positions: defaultdict[tuple[int, int], set[tuple[int, int]]] = defaultdict(
        set
    )
    pair_counts: Counter[tuple[int, int]] = Counter()

    merges: int = vocab_size
    special_ids: dict[str, int] = {}
    for special in special_tokens:
        special_ids[special] = merges - 1
        merges -= 1

    merge_rules: list[list[int]] = []
    vocab: dict[int, bytes] = {x: bytes([x]) for x in range(256)}
    current_token_id: int = 256
    merges = vocab_size - len(special_tokens) - 256

    for special_symbol, sid in special_ids.items():
        vocab[sid] = special_symbol.encode("utf-8")

    node_id: int = 0
    for chunk in chunks:
        prev_node_id: int = -1
        chunk_freq: int = chunks[chunk]
        for byte_id in range(len(chunk)):
            token[node_id] = chunk[byte_id]
            freq[node_id] = chunk_freq
            prev_node[node_id] = prev_node_id
            if prev_node_id != -1:
                next_node[prev_node_id] = node_id
                curr_pair: tuple[int, int] = (chunk[byte_id - 1], chunk[byte_id])
                position: tuple[int, int] = (node_id - 1, node_id)
                pair_positions[curr_pair].add(position)
                pair_counts[curr_pair] += chunk_freq
            prev_node_id = node_id
            node_id += 1
        next_node[node_id - 1] = -1

    heap: list[tuple[int, tuple[int, int]]] = [
        (-count, pair) for pair, count in pair_counts.items()
    ]
    heapq.heapify(heap)

    while merges and heap:
        candidate: tuple[int, tuple[int, int]] = heapq.heappop(heap)
        if pair_counts[candidate[1]] != -candidate[0]:
            if pair_counts[candidate[1]] == 0:
                continue
            heapq.heappush(heap, (-pair_counts[candidate[1]], candidate[1]))
            continue
        pair: tuple[int, int] = candidate[1]
        occurances: list[tuple[int, int]] = sorted(
            pair_positions[pair]
        )  # copy! sorted for determenism as set is not determenisticly ordered.
        vocab[current_token_id] = vocab[pair[0]] + vocab[pair[1]]
        merge_rules.append([pair[0], pair[1], current_token_id])
        dirty_pairs: set[tuple[int, int]] = set()
        for f_id, s_id in occurances:
            if not (alive[f_id] and alive[s_id]):
                continue
            if (token[f_id], token[s_id]) != pair:
                continue

            if prev_node[f_id] != -1:
                prev_id: int = prev_node[f_id]
                prev_pair: tuple[int, int] = (token[prev_id], token[f_id])
                pair_counts[prev_pair] -= freq[f_id]
                pair_positions[prev_pair].discard((prev_id, f_id))

                new_pair_prev: tuple[int, int] = (token[prev_id], current_token_id)
                pair_counts[new_pair_prev] += freq[f_id]
                pair_positions[new_pair_prev].add((prev_id, f_id))

                dirty_pairs.add(new_pair_prev)

            if next_node[s_id] != -1:
                next_id: int = next_node[s_id]
                next_pair: tuple[int, int] = (token[s_id], token[next_id])
                pair_counts[next_pair] -= freq[s_id]
                pair_positions[next_pair].discard((s_id, next_id))
                prev_node[next_id] = f_id

                new_pair_next: tuple[int, int] = (current_token_id, token[next_id])
                pair_counts[new_pair_next] += freq[f_id]
                pair_positions[new_pair_next].add((f_id, next_id))

                dirty_pairs.add(new_pair_next)

            token[f_id] = current_token_id
            alive[s_id] = 0
            next_node[f_id] = next_node[s_id]

        for p in dirty_pairs:
            if pair_counts[p] > 0:
                heapq.heappush(heap, (-pair_counts[p], p))

        pair_positions.pop(pair, None)
        pair_counts.pop(pair, None)

        current_token_id += 1
        merges -= 1

    return (merge_rules, vocab, special_ids)
