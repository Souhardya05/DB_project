import os
import time
from pathlib import Path
from dotenv import load_dotenv

# MUST come before importing database.py
load_dotenv()

from neo4j.exceptions import AuthError
from database import VectorStoreManager, GraphDBManager
from schemas import GraphExtraction

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq

USE_MOCKS = os.getenv("USE_MOCKS", "1") == "1"

if USE_MOCKS:
    print("⚠️  USE_MOCKS=1 is set. Set USE_MOCKS=0 and start your Docker containers.")
    exit(1)

vector_store = VectorStoreManager()
graph_db = GraphDBManager()


def extract_with_retry(structured_llm, prompt, retries=3):
    last_err = None
    for attempt in range(retries):
        try:
            return structured_llm.invoke(prompt)
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise last_err


def ingest_pdf(file_path: str):
    print(f"📄 Loading PDF: {file_path}")
    pages = PyPDFLoader(file_path).load()

    print("✂️  Chunking document...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(pages)
    print(f"✅ Generated {len(chunks)} chunks.")

    print("🧠 Initializing Groq LLM...")
    primary = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0,
        max_tokens=4096,
        reasoning_effort="low",   # stops it burning the budget on reasoning
    )
    backup = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,
        max_tokens=4096,
    )

    primary_s = primary.with_structured_output(GraphExtraction, method="json_schema")
    backup_s = backup.with_structured_output(GraphExtraction, method="json_mode")

    # If the primary fails or returns invalid JSON, the backup tries the same prompt
    structured_llm = primary_s.with_fallbacks([backup_s])
    # If json_schema errors on your schema, use the default method with the llama model instead:
    # structured_llm = llm.with_structured_output(GraphExtraction)

    for i, chunk in enumerate(chunks):
        print(f"⚙️  Extracting Graph for chunk {i+1}/{len(chunks)}...")
        prompt = (
            "Extract a knowledge graph (entities and triples) from the following text. "
            "Do not provide conversational text. Return only a JSON object with "
            '"entities" and "triples" arrays. Each entity must have "id", "name", '
            '"type", and optional "description". Each triple must have '
            '"source_entity_id", "relation", "target_entity_id", and optional "context".\n\n'
            f"Text:\n{chunk.page_content}"
        )
        node_ids = []
        stop_after_chunk = False
        try:
            extracted_graph = extract_with_retry(structured_llm, prompt)
            if extracted_graph and extracted_graph.entities:
                graph_db.insert_graph_extraction(extracted_graph)
                node_ids = [entity.id for entity in extracted_graph.entities]
        except AuthError as e:
            # Keep the text retrievable even if Neo4j credentials are incorrect.
            print(f"🛑 Neo4j authentication failed; indexing text without graph links: {e}")
            stop_after_chunk = True
        except Exception as e:
            print(f"❌ Graph extraction failed for chunk {i+1}; indexing text only: {e}")

        try:
            source = Path(chunk.metadata.get("source", file_path)).name
            page = chunk.metadata.get("page")
            source_reference = f"{source} (page {page + 1})" if isinstance(page, int) else source
            vector_store.ingest_chunks(
                text_chunks=[chunk.page_content],
                graph_node_ids=[node_ids],
                source_references=[source_reference],
            )
        except Exception as e:
            print(f"❌ Vector indexing failed for chunk {i+1}: {e}")

        if stop_after_chunk:
            break

    print("\n✅ Ingestion finished.")


if __name__ == "__main__":
    pdf_path = "sample.pdf"
    if os.path.exists(pdf_path):
        ingest_pdf(pdf_path)
    else:
        print(f"⚠️  Please place a '{pdf_path}' in the folder to test ingestion.")
