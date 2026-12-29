from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import regex as re

TINYSTORIES_FILE: Path = (
    Path(__file__).resolve().parent.parent.parent.parent
    / "datasets"
    / "TinyStories"
    / "TinyStoriesV2-GPT4-train.txt"
)
CHUNK_SIZE_MB: int = 200
CHUNK_SIZE: int = CHUNK_SIZE_MB * (1 << 20)
GPT_PRETOKENIZE_RE: str = (
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+"""
)
GPT_PRETOKENIZE: re.Pattern[str] = re.compile(GPT_PRETOKENIZE_RE)
EOT: str = "<|endoftext|>"


def get_story(path: Path, eot: str, size: int) -> Iterator[str]:
    tail: str = ""
    with path.open("r", encoding="utf-8") as f:
        while chunk := f.read(size):
            stories: list[str] = (tail + chunk).split(eot)
            yield from stories[:-1]
            tail = stories[-1]
    if tail.strip():
        yield tail


def pretokenize(
    path: Path = TINYSTORIES_FILE, eot: str = EOT, size: int = CHUNK_SIZE
) -> Counter[str]:
    vocab: Counter[str] = Counter()
    for story in get_story(path, eot, size):
        vocab.update(GPT_PRETOKENIZE.findall(story))
    return vocab
