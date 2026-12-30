from collections.abc import Iterator
from pathlib import Path

import regex as re

from gpt_ablations.tokenizer.config import (
    CHUNK_SIZE,
    EOT,
    GPT_PRETOKENIZE_RE,
    TINYSTORIES_FILE,
)

GPT_PRETOKENIZE: re.Pattern[str] = re.compile(GPT_PRETOKENIZE_RE)


def get_story(
    path: Path = TINYSTORIES_FILE, eot: str = EOT, size: int = CHUNK_SIZE
) -> Iterator[str]:
    tail: str = ""
    with path.open("r", encoding="utf-8") as f:
        while chunk := f.read(size):
            stories: list[str] = (tail + chunk).split(eot)
            yield from stories[:-1]
            tail = stories[-1]
    if tail.strip():
        yield tail


def iter_batches(path: Path = TINYSTORIES_FILE, batch_size: int = 100):
    batch: list[str] = []
    for story in get_story(path=path):
        batch.append(story)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def pretokenize(text: str) -> list[bytes]:
    return [chunk.encode("utf-8") for chunk in GPT_PRETOKENIZE.findall(text)]
