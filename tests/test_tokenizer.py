from collections import Counter
from pathlib import Path

import pytest

from gpt_ablations.tokenizer.encode import (
    apply_merges_naive,
    decode,
    encode_parallel,
    encode_text,
    setup_encode,
)
from gpt_ablations.tokenizer.io import load_tokenizer, save_tokenizer
from gpt_ablations.tokenizer.pretokenize import get_story, pretokenize
from gpt_ablations.tokenizer.train import train_bpe

SAMPLE_TEXT = (
    "Once upon a time, there was a little girl named Lily.\n"
    'Lily\'s red ball rolled under a big tree! "Oh no!" she said.\n'
    "She looked 1, 2, 3 times... DON'T give up, Lily!\n"
    "Wait:   three spaces and   more   spaces.\n"
    "aaa aaaa ababab abxabxabxaby\n"
) * 15


def _build_merge_maps(
    merge_rules: list[list[int]],
) -> tuple[dict[tuple[int, int], int], dict[tuple[int, int], int]]:
    merge_ranks = {(a, b): rank for rank, (a, b, _) in enumerate(merge_rules)}
    merge_ids = {(a, b): new_id for a, b, new_id in merge_rules}
    return merge_ranks, merge_ids


def _naive_train_bpe_reference(
    chunks: Counter[bytes], vocab_size: int, num_special: int = 3
) -> list[list[int]]:
    words: list[tuple[list[int], int]] = [(list(c), freq) for c, freq in chunks.items()]
    merges = vocab_size - 256 - num_special
    rules: list[list[int]] = []
    next_id = 256

    for _ in range(merges):
        pair_counts: Counter[tuple[int, int]] = Counter()
        for word, freq in words:
            for i in range(len(word) - 1):
                pair_counts[(word[i], word[i + 1])] += freq
        if not pair_counts:
            break

        best_pair = min(pair_counts, key=lambda p: (-pair_counts[p], p))
        rules.append([best_pair[0], best_pair[1], next_id])

        new_words = []
        for word, freq in words:
            merged: list[int] = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and (word[i], word[i + 1]) == best_pair:
                    merged.append(next_id)
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1
            new_words.append((merged, freq))
        words = new_words
        next_id += 1

    return rules


def test_exact_merge_order_unambiguous():
    chunks = Counter([b"abxabxabxyab"])
    merge_rules, vocab, _ = train_bpe(chunks, vocab_size=256 + 3 + 2)

    assert merge_rules == [
        [ord("a"), ord("b"), 256],
        [256, ord("x"), 257],
    ]
    assert vocab[256] == b"ab"
    assert vocab[257] == b"abx"


def test_fast_train_matches_naive_reference():
    chunks = Counter(pretokenize(SAMPLE_TEXT))
    vocab_size = 330

    fast_rules, _, _ = train_bpe(chunks, vocab_size=vocab_size)
    ref_rules = _naive_train_bpe_reference(chunks, vocab_size=vocab_size)

    assert fast_rules == ref_rules


def test_apply_merges_respects_rank_priority():
    merge_ranks = {
        (ord("c"), ord("d")): 0,
        (ord("b"), ord("c")): 1,
        (ord("a"), ord("b")): 2,
    }
    merge_ids = {
        (ord("c"), ord("d")): 256,
        (ord("b"), ord("c")): 257,
        (ord("a"), ord("b")): 258,
    }
    result = apply_merges_naive(list(b"abcd"), merge_ranks, merge_ids)
    assert result == [258, 256]


@pytest.mark.parametrize(
    "text",
    [
        "",
        " ",
        "   ",
        "\n\n\t  \n",
        "Once upon a time, Lily's ball rolled.",
        "DON'T STOP! I'M 1234567890... ??!!",
        "Multiple   spaces   before   words.",
        "Привет, мир! Café — это уютно 🚀🦊✨",
        "Text with <|eos|> and <|bos|> and <|pad|> inside!",
    ],
)
def test_roundtrip_encode_decode(text: str):
    chunks = Counter(pretokenize(SAMPLE_TEXT))
    merge_rules, vocab, special_ids = train_bpe(chunks, vocab_size=330)
    merge_ranks, merge_ids = _build_merge_maps(merge_rules)
    setup_encode(merge_ranks, merge_ids)

    ids = encode_text(text)
    assert all(0 <= tid < 330 for tid in ids)
    assert all(tid not in special_ids.values() for tid in ids)
    assert decode(ids, vocab) == text


def test_special_tokens_and_invalid_utf8_decode_safety():
    chunks = Counter(pretokenize(SAMPLE_TEXT))
    _, vocab, special_ids = train_bpe(chunks, vocab_size=300)

    for sym, sid in special_ids.items():
        assert decode([sid], vocab) == sym

    broken_bytes_id = 0xF0
    decoded = decode([ord("a"), broken_bytes_id, ord("b")], vocab)
    assert decoded == "a\ufffdb"


def test_determinism():
    chunks = Counter(pretokenize(SAMPLE_TEXT))
    rules1, vocab1, _ = train_bpe(chunks, vocab_size=320)
    rules2, vocab2, _ = train_bpe(chunks, vocab_size=320)
    assert rules1 == rules2
    assert vocab1 == vocab2


def test_save_and_load_roundtrip(tmp_path: Path):
    chunks = Counter(pretokenize(SAMPLE_TEXT))
    merge_rules, vocab, special_ids = train_bpe(chunks, vocab_size=320)

    tok_path = tmp_path / "tokenizer.json"
    save_tokenizer(merge_rules, vocab, special_ids, path=tok_path)

    merge_ranks, merge_ids, loaded_vocab, loaded_specials, _ = load_tokenizer(tok_path)
    setup_encode(merge_ranks, merge_ids)

    test_str = "Lily's ball rolled 123 times — 🚀!"
    ids = encode_text(test_str)
    assert loaded_specials == special_ids
    assert decode(ids, loaded_vocab) == test_str


def test_encode_parallel_preserves_order():
    chunks = Counter(pretokenize(SAMPLE_TEXT))
    merge_rules, _, _ = train_bpe(chunks, vocab_size=320)
    merge_ranks, merge_ids = _build_merge_maps(merge_rules)

    batches = [
        ["First story.", "Second story!"],
        ["Third story...", "Fourth story: 123"],
        ["Fifth story 🚀"],
    ]

    seq_res = list(encode_parallel(batches, merge_ranks, merge_ids, workers=1))
    par_res = list(encode_parallel(batches, merge_ranks, merge_ids, workers=2))
    assert par_res == seq_res


def test_get_story_splits_across_read_boundary(tmp_path: Path):
    eot = "<|endoftext|>"
    raw_stories = ["Story one.", "Story two!", "Story three?"]
    file_path = tmp_path / "stories.txt"
    file_path.write_text(eot.join(raw_stories), encoding="utf-8")

    parsed = list(get_story(file_path, eot=eot, size=5))
    assert parsed == raw_stories
