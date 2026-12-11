"""Minimal offline text embedding for examples, NOT a semantic language model."""

import hashlib
import math
import re


def hash_embed(text: str, dimensions: int = 128) -> list[float]:
    """Deterministic lexical bag-of-words vector, suitable only for demos.

    For meaningful semantic search, provide embeddings from a trained model.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Text must be a non-empty string")
    if isinstance(dimensions, bool) or not isinstance(dimensions, int) or not 1 <= dimensions <= 4096:
        raise ValueError("Dimensions must be an integer from 1 to 4096")

    values = [0.0] * dimensions
    for token in re.findall(r"\b\w+\b", text.casefold(), flags=re.UNICODE):
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        position = int.from_bytes(digest[:4], "little") % dimensions
        direction = 1.0 if digest[4] & 1 else -1.0
        values[position] += direction

    magnitude = math.sqrt(math.fsum(v * v for v in values))
    if magnitude == 0:
        raise ValueError("No useful tokens were found")
    return [v / magnitude for v in values]
