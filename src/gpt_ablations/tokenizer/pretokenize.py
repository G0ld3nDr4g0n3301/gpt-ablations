from collections.abc import Iterator
from pathlib import Path

import regex as re

from gpt_ablations.tokenizer.config import (
    GPT_PRETOKENIZE_RE,
)

GPT_PRETOKENIZE: re.Pattern[str] = re.compile(GPT_PRETOKENIZE_RE)


def get_story(path: Path, eot: str, size: int) -> Iterator[str]:
    tail: str = ""
    with path.open("r", encoding="utf-8") as f:
        while chunk := f.read(size):
            stories: list[str] = (tail + chunk).split(eot)
            yield from stories[:-1]
            tail = stories[-1]
    if tail.strip():
        yield tail


def iter_batches(
    path: Path, eot: str, read_size: int, batch_size: int
) -> Iterator[list[str]]:
    batch: list[str] = []
    for story in get_story(path, eot, read_size):
        batch.append(story)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def pretokenize(text: str) -> list[bytes]:
    return [chunk.encode("utf-8") for chunk in GPT_PRETOKENIZE.findall(text)]
