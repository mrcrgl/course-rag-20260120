from src import db, reranker
from src.agent import generate_response
from src.embed import embed
from src.generator import generate_rag_prompt


def main():
    while True:
        data = input("User > ")

        if data == "exit":
            break

        if data == "":
            print("$ Available commands: exit")
            continue

        embedded_query = embed(data)
        points = db.retrieve(embedding=embedded_query, score_threshold=0.4, limit=200)

        print(f"Got {len(points)} results")

        # points = reranker.deduplicate_by_key(points)
        # print(f"Reduced to {len(points)} results using deduplicate_by_key")

        points = reranker.cutoff_top(points)
        print(f"Reduced to {len(points)} results using cutoff_top")

        response = generate_response(
            context_prompt=generate_rag_prompt(points), user_prompt=data
        )
        print(response)


if __name__ == "__main__":
    main()
