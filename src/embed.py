import os
from typing import Iterable, List

import numpy as np
from dotenv import load_dotenv
from numpy.linalg import norm
from openai import OpenAI


def _cosine_similarity(vec_a: Iterable[float], vec_b: Iterable[float]) -> float:
    A = np.array(vec_a)
    B = np.array(vec_b)

    # Calculate the cosine similarity
    cosine_similarity = np.dot(A, B) / (norm(A) * norm(B))
    return cosine_similarity


def embed(text: str) -> List[float]:
    load_dotenv()

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Ensure it is defined in your environment or .env file."
        )
    client = OpenAI()

    model: str = "text-embedding-3-small"
    response = client.embeddings.create(model=model, input=[text])
    return response.data[0].embedding


def _embed_and_print_cosine_difference(
    text_a: str,
    text_b: str,
    *,
    model: str = "text-embedding-3-small",
) -> None:
    """
    Generate embeddings for two strings and print their cosine difference (1 - cosine similarity).
    """
    load_dotenv()

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Ensure it is defined in your environment or .env file."
        )

    client = OpenAI()

    intent_a = "GARTEN"
    intent_b = "EISENWAREN"
    intent_c = "BAUSTOFFE"

    response = client.embeddings.create(
        model=model, input=[intent_a, intent_b, intent_c, text_a]
    )
    embedding_a = response.data[0].embedding
    embedding_b = response.data[1].embedding
    embedding_c = response.data[2].embedding
    embedding_text = response.data[3].embedding

    print(f"{intent_a}: {_cosine_similarity(embedding_a, embedding_text):.6f}")
    print(f"{intent_b}: {_cosine_similarity(embedding_b, embedding_text):.6f}")
    print(f"{intent_c}: {_cosine_similarity(embedding_c, embedding_text):.6f}")


if __name__ == "__main__":
    sample_text_a = "Haben Sie Schraubendreher?"
    sample_text_b = ""

    _embed_and_print_cosine_difference(sample_text_a, sample_text_b)
