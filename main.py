import json
import math
import os
import sqlite3
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Callable, Optional, Sequence

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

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
        """Return a matching answer and refresh its cache entry to the latest query."""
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
                """UPDATE semantic_cache
                   SET query_embedding = ?, query_text = ?, timestamp = ?,
                       hit_count = hit_count + 1
                   WHERE id = ?""",
                (
                    json.dumps(query_embedding),
                    query,
                    datetime.now(timezone.utc).isoformat(),
                    best_row["id"],
                ),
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


@app.get("/", response_class=HTMLResponse)
def home():
    return HTMLResponse(
        """
        <!doctype html>
        <html lang="en">
        <head>
            <meta charset="utf-8">
            <meta name="viewport" content="width=device-width, initial-scale=1">
            <title>Graph RAG</title>
            <style>
                * { box-sizing: border-box; }
                body { margin: 0; min-height: 100vh; padding: 56px 18px; background: linear-gradient(135deg, #eef4ff, #f8fafc 55%, #eefbf6); color: #172033; font-family: Inter, ui-sans-serif, system-ui, sans-serif; }
                main { max-width: 760px; margin: 0 auto; }
                .eyebrow { color: #4667c8; font-size: 0.78rem; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase; }
                h1 { margin: 8px 0; font-size: clamp(2rem, 6vw, 2.8rem); letter-spacing: -0.045em; }
                .intro { margin: 0 0 28px; color: #657087; }
                .card { margin-top: 18px; padding: 24px; border: 1px solid #e4e9f2; border-radius: 16px; background: rgba(255,255,255,0.92); box-shadow: 0 12px 36px rgba(34, 52, 86, 0.08); }
                h2 { margin: 0 0 6px; font-size: 1.15rem; }
                .hint { margin: 0 0 16px; color: #758096; font-size: 0.9rem; }
                textarea { display: block; width: 100%; min-height: 120px; resize: vertical; padding: 14px; border: 1px solid #d8deea; border-radius: 10px; outline: none; color: inherit; font: inherit; transition: border-color 0.15s, box-shadow 0.15s; }
                textarea:focus, input:focus-visible { border-color: #6684e8; box-shadow: 0 0 0 3px rgba(102,132,232,0.16); outline: none; }
                button, .file-picker { display: inline-flex; align-items: center; justify-content: center; min-height: 42px; padding: 0 16px; border: 0; border-radius: 9px; background: #4263d5; color: #fff; font: inherit; font-weight: 650; cursor: pointer; transition: background 0.15s, transform 0.15s; }
                button:hover:not(:disabled), .file-picker:hover { transform: translateY(-1px); background: #3453bf; }
                button:disabled { cursor: wait; opacity: 0.65; }
                .secondary { border: 1px solid #d8deea; background: #fff; color: #33415c; }
                .secondary:hover:not(:disabled) { background: #f3f6fb; }
                .actions { display: flex; flex-wrap: wrap; align-items: center; gap: 12px; margin-top: 14px; }
                #output { margin-top: 18px; padding: 18px; border: 1px solid #dfe6f2; border-radius: 10px; background: #f8faff; white-space: pre-wrap; overflow-wrap: anywhere; }
                #answer { margin: 0 0 10px; line-height: 1.65; }
                #details { color: #758096; font-size: 0.88rem; }
                #upload-status { margin: 14px 0 0; color: #53617a; font-size: 0.92rem; }
                .error { color: #b42335 !important; }
                .success { color: #18764b !important; }
                input[type="file"] { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0, 0, 0, 0); white-space: nowrap; clip-path: inset(50%); }
                .file-name { color: #758096; font-size: 0.88rem; overflow-wrap: anywhere; }
                @media (max-width: 520px) { body { padding: 32px 14px; } .card { padding: 19px; } .actions > button { width: 100%; } }
            </style>
        </head>
        <body>
            <main>
                <header>
                    <div class="eyebrow">Knowledge assistant</div>
                    <h1>Graph RAG</h1>
                    <p class="intro">Ask a question or add a PDF to your knowledge base.</p>
                </header>
                <section class="card">
                    <h2>Ask a question</h2>
                    <p class="hint">Search your documents using natural language.</p>
                    <form id="query-form">
                        <textarea id="query" placeholder="What would you like to know?" required></textarea>
                        <div class="actions"><button id="submit" type="submit">Send query</button></div>
                    </form>
                    <section id="output" aria-live="polite" hidden>
                        <p id="answer"></p>
                        <div id="details"></div>
                    </section>
                </section>
                <section class="card">
                    <h2>Add a PDF</h2>
                    <p class="hint">Upload a PDF (up to 20 MB) to ingest it into the knowledge base.</p>
                    <form id="upload-form">
                        <input id="pdf-file" type="file" accept=".pdf,application/pdf" required>
                        <div class="actions">
                            <label class="file-picker secondary" for="pdf-file">Choose PDF</label>
                            <span id="file-name" class="file-name">No file selected</span>
                            <button id="upload-submit" type="submit">Upload and ingest</button>
                        </div>
                        <p id="upload-status" role="status" aria-live="polite"></p>
                    </form>
                </section>
            </main>
            <script>
                const queryForm = document.getElementById("query-form");
                const queryInput = document.getElementById("query");
                const queryButton = document.getElementById("submit");
                const output = document.getElementById("output");
                const answer = document.getElementById("answer");
                const details = document.getElementById("details");

                queryForm.addEventListener("submit", async (event) => {
                    event.preventDefault();
                    const query = queryInput.value.trim();
                    if (!query) return;

                    queryButton.disabled = true;
                    queryButton.textContent = "Sending...";
                    output.hidden = false;
                    answer.classList.remove("error");
                    answer.textContent = "Getting an answer...";
                    details.textContent = "";

                    try {
                        const response = await fetch("/rag/query", {
                            method: "POST",
                            headers: { "Content-Type": "application/json" },
                            body: JSON.stringify({ query })
                        });
                        const result = await response.json();
                        if (!response.ok) {
                            throw new Error(result.detail || "The query could not be completed.");
                        }

                        answer.textContent = result.answer;
                        const cache = result.cache_hit ? "Yes" : "No";
                        const sources = result.source_references.length
                            ? "\\nSources: " + result.source_references.join(", ")
                            : "";
                        details.textContent = "Cache hit: " + cache + sources;
                    } catch (error) {
                        answer.classList.add("error");
                        answer.textContent = error.message;
                    } finally {
                        queryButton.disabled = false;
                        queryButton.textContent = "Send query";
                    }
                });

                const uploadForm = document.getElementById("upload-form");
                const pdfInput = document.getElementById("pdf-file");
                const uploadButton = document.getElementById("upload-submit");
                const fileName = document.getElementById("file-name");
                const uploadStatus = document.getElementById("upload-status");

                pdfInput.addEventListener("change", () => {
                    fileName.textContent = pdfInput.files.length ? pdfInput.files[0].name : "No file selected";
                    uploadStatus.textContent = "";
                    uploadStatus.className = "";
                });

                uploadForm.addEventListener("submit", async (event) => {
                    event.preventDefault();
                    const file = pdfInput.files[0];
                    if (!file) return;

                    uploadButton.disabled = true;
                    uploadButton.textContent = "Ingesting...";
                    uploadStatus.className = "";
                    uploadStatus.textContent = "Uploading and processing PDF...";

                    try {
                        const response = await fetch("/ingest/pdf?filename=" + encodeURIComponent(file.name), {
                            method: "POST",
                            headers: { "Content-Type": "application/pdf" },
                            body: file
                        });
                        const responseText = await response.text();
                        let result;
                        try {
                            result = responseText ? JSON.parse(responseText) : {};
                        } catch {
                            throw new Error(response.ok
                                ? "The server returned an invalid response."
                                : "The server could not process the PDF (HTTP " + response.status + ").");
                        }
                        if (!response.ok) {
                            throw new Error(result.detail || "The PDF could not be ingested (HTTP " + response.status + ").");
                        }
                        uploadStatus.classList.add("success");
                        uploadStatus.textContent = result.message;
                        uploadForm.reset();
                        fileName.textContent = "No file selected";
                    } catch (error) {
                        uploadStatus.classList.add("error");
                        uploadStatus.textContent = error.message;
                    } finally {
                        uploadButton.disabled = false;
                        uploadButton.textContent = "Upload and ingest";
                    }
                });
            </script>
        </body>
        </html>
        """
    )


MAX_PDF_SIZE = 20 * 1024 * 1024


@app.post("/ingest/pdf")
async def upload_pdf(request: Request, filename: str):
    if USE_MOCKS:
        raise HTTPException(
            status_code=503,
            detail="PDF ingestion requires USE_MOCKS=0 and running Qdrant and Neo4j services.",
        )

    filename = os.path.basename(filename.replace("\\", "/"))
    if not filename or not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Choose a PDF file.")

    content_length = request.headers.get("content-length")
    if content_length and content_length.isdigit() and int(content_length) > MAX_PDF_SIZE:
        raise HTTPException(status_code=413, detail="PDF must be 20 MB or smaller.")

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(prefix="graph-rag-", suffix=".pdf", delete=False) as temp_file:
            temp_path = temp_file.name
            size = 0
            header = bytearray()
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_PDF_SIZE:
                    raise HTTPException(status_code=413, detail="PDF must be 20 MB or smaller.")
                if len(header) < 1024:
                    header.extend(chunk[: 1024 - len(header)])
                temp_file.write(chunk)

        if size == 0:
            raise HTTPException(status_code=400, detail="The uploaded PDF is empty.")
        if b"%PDF-" not in header:
            raise HTTPException(status_code=400, detail="The uploaded file is not a valid PDF.")

        from ingest import ingest_pdf

        try:
            indexed_chunks = await run_in_threadpool(
                ingest_pdf, temp_path, vector_store, graph_db, filename
            )
        except Exception as error:
            print(f"PDF ingestion failed: {error!r}")
            raise HTTPException(
                status_code=500,
                detail=f"PDF ingestion failed ({type(error).__name__}). Check server logs.",
            ) from error
        return {"message": f"Indexed {indexed_chunks} text chunks from {filename}."}
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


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
