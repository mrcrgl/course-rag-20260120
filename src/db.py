from dataclasses import dataclass
from datetime import datetime
from typing import Iterable, List

from qdrant_client import QdrantClient, models

from .chunker import Chunk

client = QdrantClient(url="http://localhost:6333")
collection_name = "stories_v1"


@dataclass
class EmbeddedChunk:
    chunk: Chunk
    embedding: List[float]


def create_collection():
    exists = client.collection_exists(collection_name=collection_name)

    if not exists:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=1536, distance=models.Distance.COSINE
            ),
        )


def upsert(chunks: Iterable[EmbeddedChunk]):
    client.upsert(
        collection_name=collection_name,
        points=[
            models.PointStruct(
                id=idx,
                vector=echunk.embedding,
                payload={
                    "story": echunk.chunk.story,
                    "content": " ".join(echunk.chunk.paragraphs),
                    "index.timestamp": datetime.now(),
                    "embedder.version": "v1",
                    "document.version": echunk.chunk.document_version,
                    "document.reference": echunk.chunk.document_reference,
                },
            )
            for idx, echunk in enumerate(chunks)
        ],
    )

def retrieve(
    embedding: List[float], limit: int = 200, score_threshold: float = 0.3
) -> List[models.ScoredPoint]:
    response = client.query_points(
        collection_name=collection_name,
        query=embedding,
        limit=limit,
        score_threshold=score_threshold,
    )

    return response.points
