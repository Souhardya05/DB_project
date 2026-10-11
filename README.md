# Hybrid Graph RAG Pipeline

A small PDF question-answering pipeline. It indexes every text chunk in Qdrant, extracts entities and relationships into Neo4j, retrieves semantically relevant chunks and nearby graph relationships, then asks Groq to answer from that evidence.

## Components

- FastAPI and LangGraph for the query API and orchestration
- Qdrant for vector search, with FastEmbed `BAAI/bge-small-en-v1.5`
- Neo4j for extracted entities and relationships
- Groq for graph extraction and answer generation
- SQLite for semantic answer caching, using the same FastEmbed vectors as Qdrant

## Setup

Use Python 3.10 or newer. Start Neo4j and Qdrant (for example, with Docker):

```bash
docker run -d --name neo4j -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/my_secure_password neo4j:latest
docker run -d --name qdrant -p 6333:6333 -p 6334:6334 qdrant/qdrant
```

Create `.env` in this folder:

```env
USE_MOCKS=0
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=my_secure_password
QDRANT_URL=http://localhost:6333
GROQ_API_KEY=your_groq_api_key
# Optional; defaults to llama-3.3-70b-versatile for API answers.
GROQ_MODEL=llama-3.3-70b-versatile
# Optional; defaults to a local rag_cache.sqlite3 file and cosine threshold 0.8.
RAG_CACHE_DB=rag_cache.sqlite3
RAG_CACHE_THRESHOLD=0.8
```

Install dependencies and activate the virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Ingest a PDF

Put the document at `sample.pdf` in this folder, then run:

```bash
python ingest.py
```

Ingestion splits the PDF into overlapping passages, writes each passage to Qdrant (even if graph extraction returns no entities), and writes extracted entities and relationships to Neo4j. The first run may download the embedding model.

## Ask a question

Start the API from this folder:

```bash
uvicorn main:app --reload
```

Open [http://localhost:8000/docs](http://localhost:8000/docs), choose `POST /rag/query`, and submit:

```json
{"query": "What does the document say about ...?"}
```

Or use curl:

```bash
curl -X POST http://localhost:8000/rag/query \
  -H "Content-Type: application/json" \
  -d '{"query":"What does the document say about ...?"}'
```

The response contains the answer, retrieved passage and graph counts, source references, and whether it came from cache. On a cache miss, the answer and query embedding are saved in SQLite. A later query reuses the highest-scoring cached response only when cosine similarity is strictly greater than `RAG_CACHE_THRESHOLD`; a hit increments its hit count and skips RAG generation. The similarity metric is isolated in `cosine_similarity` and is injectable into `SemanticCache` to make trying another metric straightforward. Set `RAG_CACHE_DB` to choose a different local SQLite path.

Source references are recorded from the PDF filename and page number when available. The SQLite file and its WAL files are ignored by Git.

## Mock mode

`USE_MOCKS` defaults to `1` for the API, which uses in-memory mock retrieval and a fixed mock answer; it does not query the real indexes. Set `USE_MOCKS=0` in `.env` for database-backed retrieval and Groq generation. Ingestion requires `USE_MOCKS=0`.
