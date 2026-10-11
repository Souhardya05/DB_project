import os
import re
import uuid
import hashlib
from typing import List, Dict, Any, Optional

from dotenv import load_dotenv
from neo4j import GraphDatabase
from qdrant_client import QdrantClient
from qdrant_client.http import models
from fastembed import TextEmbedding

from schemas import GraphExtraction, Entity, Triple

# Load .env before anything reads os.environ
load_dotenv()


def _to_dict(model) -> Dict[str, Any]:
    """Works with both Pydantic v2 (model_dump) and v1 (dict)."""
    if hasattr(model, "model_dump"):
        return model.model_dump()
    return model.dict()


def _sanitize_label(value: Optional[str], default: str = "Thing") -> str:
    """Make an LLM-provided string safe to use as a Neo4j label."""
    cleaned = re.sub(r"\W+", "_", (value or "").strip()).strip("_")
    return cleaned or default


def _sanitize_rel_type(value: Optional[str], default: str = "RELATED_TO") -> str:
    """Make an LLM-provided string safe to use as a Neo4j relationship type."""
    cleaned = re.sub(r"\W+", "_", (value or "").strip()).strip("_").upper()
    return cleaned or default


# ==============================================================================
# 1. VECTOR DB & EMBEDDING MANAGER (QDRANT + FASTEMBED)
# ==============================================================================

class VectorStoreManager:
    def __init__(self, qdrant_url: Optional[str] = None, collection_name: str = "graph_chunks"):
        url = qdrant_url or os.getenv("QDRANT_URL", "http://localhost:6333")
        self.client = QdrantClient(url=url)
        self.collection_name = collection_name
        self.embedding_model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")  # Lightweight & fast

        # Ensure collection exists
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=384,  # bge-small dimension
                    distance=models.Distance.COSINE,
                ),
            )

    def generate_id(self, text: str) -> str:
        """Generate a deterministic UUID from text."""
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, text))

    def ingest_chunks(
        self,
        text_chunks: List[str],
        graph_node_ids: List[List[str]],
        source_references: Optional[List[str]] = None,
    ):
        """
        Ingest chunks into Qdrant.
        The payload includes `graph_node_ids`, which map to Neo4j Entity ids.
        """
        embeddings = list(self.embedding_model.embed(text_chunks))

        source_references = source_references or [""] * len(text_chunks)
        points = []
        for i, (chunk, vector) in enumerate(zip(text_chunks, embeddings)):
            points.append(
                models.PointStruct(
                    id=self.generate_id(chunk),
                    vector=vector.tolist(),
                    payload={
                        "text": chunk,
                        # Explicit linkage to the knowledge graph
                        "graph_node_ids": graph_node_ids[i],
                        "source_reference": source_references[i],
                    },
                )
            )

        self.client.upsert(collection_name=self.collection_name, points=points)

    def search(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """Recall chunks and their corresponding Neo4j node ids."""
        query_vector = list(self.embedding_model.embed([query]))[0].tolist()

        # query_points replaces the deprecated client.search
        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=limit,
        ).points

        return [hit.payload for hit in results]


# ==============================================================================
# 2. GRAPH DB MANAGER (NEO4J)
# ==============================================================================

class GraphDBManager:
    def __init__(
        self,
        uri: Optional[str] = None,
        user: Optional[str] = None,
        password: Optional[str] = None,
    ):
        # Read from .env; explicit arguments override. No silent fallbacks,
        # so a missing variable raises a KeyError instead of using a wrong default.
        uri = uri or os.environ["NEO4J_URI"]
        user = user or os.getenv("NEO4J_USERNAME") or os.environ["NEO4J_USER"]
        password = password or os.environ["NEO4J_PASSWORD"]

        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        # Fail fast on bad credentials instead of mid-ingestion
        self.driver.verify_connectivity()

        # Unique id per Entity makes MERGE fast and prevents duplicates
        with self.driver.session() as session:
            session.run(
                "CREATE CONSTRAINT entity_id_unique IF NOT EXISTS "
                "FOR (n:Entity) REQUIRE n.id IS UNIQUE"
            )

    def close(self):
        self.driver.close()

    def canonicalize_entity_id(self, entity_name: str) -> str:
        """Keep query entity IDs consistent with schemas._canonical_id."""
        return re.sub(r"\s+", "_", entity_name.strip().lower())

    def insert_graph_extraction(self, extraction: GraphExtraction):
        """Push extracted entities and triples into Neo4j (no APOC needed)."""
        from collections import defaultdict

        # Group by sanitized label / relationship type, since they can't be parameters
        entities_by_label = defaultdict(list)
        for e in extraction.entities:
            d = _to_dict(e)
            d["description"] = d.get("description") or ""
            entities_by_label[_sanitize_label(d.get("type"), "Thing")].append(d)

        triples_by_rel = defaultdict(list)
        for t in extraction.triples or []:
            d = _to_dict(t)
            d["context"] = d.get("context") or ""
            triples_by_rel[_sanitize_rel_type(d.get("relation"))].append(d)

        with self.driver.session() as session:
            for label, rows in entities_by_label.items():
                session.run(
                    f"""
                    UNWIND $rows AS e
                    MERGE (n:Entity {{id: e.id}})
                    ON CREATE SET n.name = e.name, n.type = e.type, n.description = e.description
                    SET n:`{label}`
                    """,
                    rows=rows,
                ).consume()

            for rel_type, rows in triples_by_rel.items():
                session.run(
                    f"""
                    UNWIND $rows AS t
                    MATCH (s:Entity {{id: t.source_entity_id}})
                    MATCH (o:Entity {{id: t.target_entity_id}})
                    MERGE (s)-[r:`{rel_type}`]->(o)
                    SET r.context = t.context
                    """,
                    rows=rows,
                ).consume()

    def fetch_2_hop_subgraph(self, node_ids: List[str], max_timeout_ms: int = 3000) -> Dict[str, Any]:
        """2-hop context around resolved Qdrant entities, with a server-side timeout."""
        from neo4j import Query

        query = """
        MATCH path = (start:Entity)-[*1..2]-(end:Entity)
        WHERE start.id IN $node_ids
        RETURN path LIMIT 50
        """

        with self.driver.session() as session:
            # Query(timeout=...) is in seconds and enforced by the server
            result = session.run(Query(query, timeout=max_timeout_ms / 1000), node_ids=node_ids)
            paths = [record["path"] for record in result]

        serialized_triples = []
        for path in paths:
            for rel in path.relationships:
                start_name = rel.start_node.get("name", rel.start_node.get("id", "?"))
                end_name = rel.end_node.get("name", rel.end_node.get("id", "?"))
                serialized_triples.append(f"{start_name} -> {rel.type} -> {end_name}")

        serialized_triples = list(set(serialized_triples))
        subgraph_hash = hashlib.sha256("".join(sorted(serialized_triples)).encode()).hexdigest()

        return {"triples": serialized_triples, "hash": subgraph_hash, "query_executed": query}
