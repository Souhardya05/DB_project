# Hybrid Graph RAG Pipeline

A production-ready Retrieval-Augmented Generation (RAG) pipeline utilizing a dual-index architecture. This system combines the semantic search capabilities of a Vector Database (Qdrant) with the structured relationship traversal of a Knowledge Graph (Neo4j) to provide highly accurate, context-aware LLM generation.

## 🏗️ Architecture

- **Orchestration**: [LangGraph](https://python.langchain.com/docs/langgraph/)
- **API Framework**: [FastAPI](https://fastapi.tiangolo.com/)
- **Knowledge Graph**: [Neo4j](https://neo4j.com/)
- **Vector Database**: [Qdrant](https://qdrant.tech/)
- **LLM**: Google Gemini (via `langchain-google-genai`)
- **Embeddings**: FastEmbed (`BAAI/bge-small-en-v1.5`)

## 🚀 Features

- **Dual-Index Retrieval**: Embeds unstructured text chunks in Qdrant while simultaneously mapping strict Pydantic entities and triples into Neo4j.
- **Graph Traversal**: Uses Cypher queries to explore multi-hop relationships between entities extracted from the user's prompt.
- **Semantic Caching Layer**: Logs every user query as a node in the graph, linking it to the entities used to answer it to speed up future identical requests.
- **Mock Mode**: Built-in mock database layers to test the LLM and LangGraph workflow orchestration without needing to spin up Docker containers.

## 📦 Prerequisites

- Python 3.9+
- Docker Desktop (for running Neo4j and Qdrant locally)
- A Google Gemini API Key

## 🛠️ Setup Instructions

### 1. Start Database Containers
Ensure Docker is running, then spin up the local databases:
```bash
# Start Neo4j
docker run -d --name neo4j -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/my_secure_password neo4j:latest

# Start Qdrant
docker run -d -p 6333:6333 -p 6334:6334 qdrant/qdrant
```

### 2. Environment Variables
Create a `.env` file in the root directory:
```env
USE_MOCKS=0
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=my_secure_password
QDRANT_URL=http://localhost:6333
GOOGLE_API_KEY="your_gemini_api_key_here"
```

### 3. Install Dependencies
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## 📖 Usage

### Data Ingestion
To ingest custom documents (PDFs) into the Knowledge Graph and Vector Database:
1. Place a PDF named `sample.pdf` in the root folder.
2. Run the ingestion script:
```bash
python ingest.py
```

### Running the API Server
Start the FastAPI backend:
```bash
uvicorn main:app --reload
```
You can then access the Swagger UI and test the `/rag/query` endpoint interactively at: [http://localhost:8000/docs](http://localhost:8000/docs)
