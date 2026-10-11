import json
import math
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Callable, Optional, Sequence

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

load_dotenv()

from workflow import GraphRAGWorkflow
from database import GraphDBManager, VectorStoreManager


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    """Return cosine similarity; replace or inject this function to try other metrics."""
    if len(left) != len(right) or not left:
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


class SemanticCache:
    """SQLite-backed semantic response cache with a pluggable similarity metric."""

    def __init__(
        self,
        db_path: str,
        embedding_model,
        similarity_fn: Callable[[Sequence[float], Sequence[float]], float] = cosine_similarity,
        threshold: float = 0.8,
    ):
        self.db_path = db_path
        self.embedding_model = embedding_model
        self.similarity_fn = similarity_fn
        self.threshold = threshold
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                """CREATE TABLE IF NOT EXISTS semantic_cache (
                       id INTEGER PRIMARY KEY AUTOINCREMENT,
                       query_embedding TEXT NOT NULL,
                       query_text TEXT NOT NULL,
                       response TEXT NOT NULL,
                       source_references TEXT NOT NULL DEFAULT '[]',
                       timestamp TEXT NOT NULL,
                       hit_count INTEGER NOT NULL DEFAULT 0
                   )"""
            )

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(self.db_path, timeout=10)
        try:
            connection.row_factory = sqlite3.Row
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def embed_query(self, query: str) -> list[float]:
        return list(next(self.embedding_model.embed([query])).tolist())

    def find_similar(self, query: str) -> Optional[dict]:
        """Return and count the highest-scoring cached answer above the threshold."""
        query_embedding = self.embed_query(query)
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, query_text, query_embedding, response, source_references "
                "FROM semantic_cache"
            ).fetchall()
            best_row = None
            best_score = float("-inf")
            for row in rows:
                stored_embedding = json.loads(row["query_embedding"])
                score = self.similarity_fn(query_embedding, stored_embedding)
                if score > best_score:
                    best_row, best_score = row, score

            if best_row is None or best_score <= self.threshold:
                return None

            connection.execute(
                "UPDATE semantic_cache SET hit_count = hit_count + 1 WHERE id = ?",
                (best_row["id"],),
            )
            return {
                "answer": best_row["response"],
                "source_references": json.loads(best_row["source_references"]),
                "matched_query": best_row["query_text"],
                "similarity": best_score,
            }

    def store(self, query: str, response: str, source_references: Sequence[str]) -> None:
        embedding = self.embed_query(query)
        with self._connect() as connection:
            connection.execute(
                """INSERT INTO semantic_cache
                   (query_embedding, query_text, response, source_references, timestamp)
                   VALUES (?, ?, ?, ?, ?)""",
                (
                    json.dumps(embedding),
                    query,
                    response,
                    json.dumps(list(source_references)),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )


app = FastAPI(title="Graph RAG Backend API")


class MockLLM:
    def invoke(self, prompt):
        class Output:
            content = "Mock LLM Response based on provided context."

        return Output()


USE_MOCKS = os.getenv("USE_MOCKS", "1") == "1"

if not USE_MOCKS:
    vector_store = VectorStoreManager()
    graph_db = GraphDBManager()
    from langchain_groq import ChatGroq

    llm = ChatGroq(
        model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        temperature=0,
    )
else:
    print("⚠️ Using Mock Databases for API testing. Set USE_MOCKS=0 to connect to real databases.")
    from test_workflow import MockVectorStore, MockGraphDB

    vector_store = MockVectorStore()
    graph_db = MockGraphDB()
    llm = MockLLM()

workflow_engine = GraphRAGWorkflow(llm=llm, vector_store=vector_store, graph_db=graph_db)

# Reuse the Qdrant embedding model so query and cache vectors always share a space.
cache_embedding_model = getattr(vector_store, "embedding_model", None)
if cache_embedding_model is None:
    from fastembed import TextEmbedding

    cache_embedding_model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")

semantic_cache = SemanticCache(
    db_path=os.getenv("RAG_CACHE_DB", "rag_cache.sqlite3"),
    embedding_model=cache_embedding_model,
    threshold=float(os.getenv("RAG_CACHE_THRESHOLD", "0.8")),
)


class QueryRequest(BaseModel):
    query: str = Field(min_length=1)


class QueryResponse(BaseModel):
    answer: str
    cypher_executed: list[str]
    retrieved_chunks_count: int
    triples_count: int
    source_references: list[str]
    cache_hit: bool
    cache_similarity: Optional[float] = None


@app.post("/rag/query", response_model=QueryResponse)
def execute_graph_rag(req: QueryRequest):
    try:
        try:
            cached = semantic_cache.find_similar(req.query)
        except Exception as cache_error:
            # Cache failures should not prevent a response from the RAG pipeline.
            print(f"⚠️ Semantic cache lookup failed; running RAG: {cache_error}")
            cached = None

        if cached is not None:
            return QueryResponse(
                answer=cached["answer"],
                cypher_executed=[],
                retrieved_chunks_count=0,
                triples_count=0,
                source_references=cached["source_references"],
                cache_hit=True,
                cache_similarity=cached["similarity"],
            )

        result_state = workflow_engine.workflow.invoke({"query": req.query})
        answer = result_state.get("final_answer", "")
        source_references = result_state.get("source_references", [])

        try:
            semantic_cache.store(req.query, answer, source_references)
        except Exception as cache_error:
            print(f"⚠️ Could not store RAG response in semantic cache: {cache_error}")

        return QueryResponse(
            answer=answer,
            cypher_executed=result_state.get("cypher_queries_executed", []),
            retrieved_chunks_count=len(result_state.get("retrieved_chunks", [])),
            triples_count=len(result_state.get("subgraph_triples", [])),
            source_references=source_references,
            cache_hit=False,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
