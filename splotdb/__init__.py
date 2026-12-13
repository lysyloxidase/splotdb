"""SplotDB: a small persistent vector and relationship database."""

from .core import SplotDB, embedding_space_id
from .embeddings import hash_embed
from .biomedical import biomedical_metadata

__all__ = ["SplotDB", "embedding_space_id", "hash_embed", "biomedical_metadata"]
__version__ = "0.3.0"
