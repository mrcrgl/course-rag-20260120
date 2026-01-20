from src.chunker import get_chunks
from src.db import EmbeddedChunk, create_collection, upsert
from src.embed import embed


def main():
    chunks = get_chunks()

    embedded_chunks = list()
    for idx, chunk in enumerate(chunks):
        text = " ".join(chunk.paragraphs)
        embedding = embed(text=text)
        echunk = EmbeddedChunk(embedding=embedding, chunk=chunk)
        print(f"{idx}: Embedded.")
        embedded_chunks.append(echunk)

    create_collection()
    upsert(embedded_chunks)
    print("Done!")


if __name__ == "__main__":
    main()
