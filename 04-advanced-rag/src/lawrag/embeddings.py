from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from lawrag.config import settings


@lru_cache(maxsize=1)
def model() -> SentenceTransformer:
    m = SentenceTransformer(settings.embed_model, device=settings.embed_device)
    m.max_seq_length = 1024
    return m


def embed(texts: list[str], batch_size: int = 32) -> np.ndarray:
    vectors = model().encode(texts, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True)
    if vectors.shape[1] != settings.embed_dim:
        raise ValueError(f"{settings.embed_model} gives {vectors.shape[1]}-d vectors, schema expects {settings.embed_dim}")
    return vectors.astype(np.float32)


def embed_query(text: str) -> np.ndarray:
    return embed([text])[0]
