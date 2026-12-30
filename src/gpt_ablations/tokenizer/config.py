from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent.parent
TINYSTORIES_FILE: Path = (
    PROJECT_ROOT / "datasets" / "TinyStories" / "TinyStoriesV2-GPT4-train.txt"
)
CHUNK_SIZE_MB: int = 200
CHUNK_SIZE: int = CHUNK_SIZE_MB * (1 << 20)
GPT_PRETOKENIZE_RE: str = (
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+"""
)
EOT: str = "<|endoftext|>"
TOKENIZER_FILE_PATH: Path = PROJECT_ROOT / "datasets" / "tokenizer.json"
