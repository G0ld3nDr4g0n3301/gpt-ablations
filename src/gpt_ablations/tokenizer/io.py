import base64
import json
from pathlib import Path
from typing import Any

from gpt_ablations.tokenizer.config import GPT_PRETOKENIZE_RE, TOKENIZER_FILE_PATH


def save_tokenizer(
    merge_rules: list[list[int]],
    vocab: dict[int, bytes],
    special_tokens: dict[str, int],
    path: Path = TOKENIZER_FILE_PATH,
) -> None:
    base64_vocab = {
        token_id: base64.b64encode(token_bytes).decode("ascii")
        for token_id, token_bytes in vocab.items()
    }
    final_file: dict[str, Any] = {}
    final_file["merge_rules"] = merge_rules
    final_file["vocab"] = base64_vocab
    final_file["special_tokens"] = special_tokens
    final_file["regex"] = GPT_PRETOKENIZE_RE
    with path.open("w", encoding="utf-8") as file:
        json.dump(final_file, file, indent=2)


def load_tokenizer(
    path: Path = TOKENIZER_FILE_PATH,
) -> tuple[
    dict[tuple[int, int], int],
    dict[tuple[int, int], int],
    dict[int, bytes],
    dict[str, int],
    str,
]:
    with path.open("r", encoding="utf-8") as file:
        final_file: dict[str, Any] = json.load(file)

    special_tokens: dict[str, int] = {
        k: int(v) for k, v in final_file["special_tokens"].items()
    }
    vocab: dict[int, bytes] = {
        int(k): base64.b64decode(v) for k, v in final_file["vocab"].items()
    }
    merge_rules: list[list[int]] = [
        list(map(int, x)) for x in final_file["merge_rules"]
    ]
    regex: str = final_file["regex"]

    merge_ranks: dict[tuple[int, int], int] = {
        (token_id[0], token_id[1]): rank for rank, token_id in enumerate(merge_rules)
    }
    merge_ids: dict[tuple[int, int], int] = {
        (token_id[0], token_id[1]): token_id[2] for token_id in merge_rules
    }

    return merge_ranks, merge_ids, vocab, special_tokens, regex
