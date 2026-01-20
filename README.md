# course-rag-20260120

A minimal, educational Retrieval-Augmented Generation (RAG) project you can run locally. It indexes a small stories dataset into Qdrant, retrieves the most relevant chunks for a query, and asks an LLM to answer strictly from that context.

## Purpose

- Teach the end-to-end RAG pipeline with a small, self-contained codebase.
- Emphasize reproducibility and clarity over production features.
- Use widely available building blocks: Python, Qdrant, and OpenAI APIs.

## Prerequisites

- Python 3.10+ (virtual env recommended)
- Docker with Docker Compose (to run Qdrant locally)
- An OpenAI API key with access to:
  - Embeddings: text-embedding-3-small
  - A responses-capable chat model (the code uses "gpt-5.2"; ensure your account has access to it or update the model name)
- Internet connectivity (for OpenAI API calls)

## Quickstart

1) Clone and install dependencies

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

2) Provide your OpenAI API key

Create a .env file in the project root with:

```bash
echo 'OPENAI_API_KEY=sk-REPLACE_ME' > .env
```

The code loads this automatically via python-dotenv.

3) Start Qdrant

```bash
docker compose up -d
# Optional: verify Qdrant is reachable
curl http://localhost:6333/collections
```

4) Index the dataset

```bash
python3 run_index.py
```

You should see lines like:
- “Processed N chunks”
- “X: Embedded.”
- “Done!”

5) Query

```bash
python3 run_query.py
```

Enter questions interactively. Type “exit” to quit.

Sample queries (German):
- Was lag unter dem Stein?
- Warum war der Pfeifer boese auf den Buergermeister?
- Was lernten die Brueder?

## How it works

- Data: The file data/stories.txt contains short stories. Each story starts with a line like “1.”, “2.”, etc. Processing stops at the line “Kleine Gedichte.”.
- Chunking: src/chunker.py creates overlapping chunks per story (default: window_size=3, stride=1) to preserve context across paragraphs.
- Embeddings: src/embed.py uses OpenAI text-embedding-3-small (1536-dimension vectors).
- Vector DB: src/db.py stores and queries vectors in a local Qdrant instance (collection: stories_v1, cosine similarity).
- Retrieval: run_query.py embeds your question and queries the top relevant chunks from Qdrant (limit=200, score_threshold=0.4 by default there).
- Reranking/Filtering: src/reranker.py has utilities; by default, we keep only chunks near the top score (cutoff_top with a 10% window).
- Prompt assembly: src/generator.py formats retrieved chunks into an “Additional Context” section with metadata (score, id, story) and the raw text content.
- Answer generation: src/agent.py calls the OpenAI Responses API with a strict system prompt (“Use only provided context” + “References” section requirement).

## Project structure

- data/stories.txt — source texts to index
- run_index.py — chunk, embed, and upsert into Qdrant
- run_query.py — interactive query loop (retrieve, filter, prompt, answer)
- src/chunker.py — story parsing and chunking
- src/embed.py — embeddings via OpenAI
- src/db.py — Qdrant client, collection creation, upsert, query
- src/reranker.py — simple dedupe and top-cutoff helpers
- src/generator.py — builds the context prompt for the LLM
- src/agent.py — calls the OpenAI Responses API
- docker-compose.yaml — launches Qdrant locally
- qdrant_data/ — persisted Qdrant storage (created on first run)

## Configuration

- OPENAI_API_KEY is read via .env or environment variables.
- Qdrant URL is hardcoded to http://localhost:6333 in src/db.py.
- Embedding model: text-embedding-3-small (1536 dims). If you change the model, ensure Qdrant collection size matches.
- Retrieval tuning:
  - In run_query.py: score_threshold=0.4 and limit=200
  - In src/reranker.py: cutoff_top default max_diff_pct=0.1 (keeps chunks within 10% of the best score)
  - Optional dedup by story: uncomment in run_query.py
- Collection name: stories_v1 (src/db.py)

## Common workflows

- Rebuild the index after changing data:
  - Update data/stories.txt
  - Re-run python3 run_index.py
- Reset the DB:
  - Stop services: docker compose down
  - Wipe storage: docker compose down -v (WARNING: deletes all Qdrant data)
  - Start fresh: docker compose up -d and re-run indexing

## Troubleshooting

- OPENAI_API_KEY is not set
  - The app raises a clear RuntimeError. Create a .env with OPENAI_API_KEY=... or export it in your shell.

- Qdrant connection refused or empty results
  - Ensure Qdrant is running: docker compose up -d
  - Verify endpoint: curl http://localhost:6333/collections
  - Make sure you ran python3 run_index.py before querying.

- No or few results for a query
  - Lower retrieval threshold in run_query.py (e.g., score_threshold=0.2).
  - Increase limit or comment/uncomment reranker steps to include more chunks.

- Embedding dimension mismatch (if you change models)
  - Update src/db.py vectors_config size to match your embedding model’s dimension.
  - Recreate the collection (delete and re-index).

- Rate limits or API access errors
  - You may need access to the specified model (the code uses model="gpt-5.2" in src/agent.py). If you don’t, update the model name to one you can use.

- Type hints or payload type errors in src/agent.py with the Responses API
  - Some versions of the OpenAI Python SDK expect dict-shaped “Param” inputs rather than class instances. If you hit type errors like “ResponseInputText is not assignable…”, switch to a simpler single-input call (concatenate system/context/user):

```python
# In src/agent.py, replace the responses.create(...) call with something like:
response = client.responses.create(
    model="gpt-5.2",
    input=f"{system_prompt}\n{context_prompt}\n\nUser:\n{user_prompt}",
)
```

  - Or, use messages with dict-shaped content lists:
```python
response = client.responses.create(
    model="gpt-5.2",
    input={
        "messages": [
            {
                "role": "system",
                "content": [{"type": "input_text", "text": f"{system_prompt}\n{context_prompt}"}],
            },
            {
                "role": "user",
                "content": [{"type": "input_text", "text": user_prompt}],
            },
        ]
    },
)
```

## Notes on costs and safety

- OpenAI API usage incurs cost. This project uses small models and tiny inputs for affordability, but keep an eye on your usage.
- This is an educational demo. It does not include production-grade safeguards, observability, or security hardening.

## License

Educational use. Adapt as needed for your own learning or experimentation.