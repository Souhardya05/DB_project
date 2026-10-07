import hashlib
from typing import List, Dict, Any
from neo4j import GraphDatabase
from qdrant_client import QdrantClient
from qdrant_client.http import models
from fastembed import TextEmbedding
from schemas import GraphExtraction, Entity, Triple

# ==============================================================================
# 1. VECTOR DB & EMBEDDING MANAGER (QDRANT + FASTEMBED)
# ==============================================================================

class VectorStoreManager:
    def __init__(self, qdrant_url="http://localhost:6333", collection_name="graph_chunks"):
        self.client = QdrantClient(url=qdrant_url)
        self.collection_name = collection_name
        self.embedding_model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5") # Lightweight & Fast
        
        # Ensure collection exists
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=384, # bge-small dim
                    distance=models.Distance.COSINE
                )
            )

    def generate_id(self, text: str) -> str:
        """Generate deterministic UUID from text."""
        import uuid
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, text))

    def ingest_chunks(self, text_chunks: List[str], graph_node_ids: List[List[str]]):
        """
        Phase 2: Ingests chunks into Qdrant. 
        CRITICAL: Qdrant payload includes `graph_node_ids` mapped to Neo4j.
        """
        embeddings = list(self.embedding_model.embed(text_chunks))
        
        points = []
        for i, (chunk, vector) in enumerate(zip(text_chunks, embeddings)):
            point_id = self.generate_id(chunk)
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=vector.tolist(),
                    payload={
                        "text": chunk,
                        # Crucial explicit linkage to the Knowledge Graph
                        "graph_node_ids": graph_node_ids[i] 
                    }
                )
            )
            
        self.client.upsert(
            collection_name=self.collection_name,
            points=points
        )

    def search(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """Recalls chunks and their corresponding Neo4j node IDs."""
        query_vector = list(self.embedding_model.embed([query]))[0].tolist()
        
        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            limit=limit
        )
        
        return [hit.payload for hit in results]

# ==============================================================================
# 2. GRAPH DB MANAGER (NEO4J)
# ==============================================================================

class GraphDBManager:
    def __init__(self, uri="bolt://localhost:7687", user="neo4j", password="password"):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        self.driver.close()

    def canonicalize_entity_id(self, entity_name: str) -> str:
        """Entity canonicalization: lowercase and replace spaces with underscores."""
        return entity_name.strip().lower().replace(" ", "_")

    def insert_graph_extraction(self, extraction: GraphExtraction):
        """Phase 2: Push extracted entities and triples into Neo4j."""
        
        # 1. Ingest Entities with specific labels dynamically using APOC or raw string mapping
        # For security and performance, we batch process with a unified 'Entity' label and specific type label.
        cypher_merge_entities = """
        UNWIND $entities AS e
        MERGE (n:Entity {id: e.id})
        ON CREATE SET n.name = e.name, n.type = e.type, n.description = e.description
        WITH n, e
        CALL apoc.create.addLabels(n, [e.type]) YIELD node
        RETURN node
        """
        
        # 2. Ingest Triples
        # NOTE: Using apoc.merge.relationship for dynamic relationship types.
        cypher_merge_triples = """
        UNWIND $triples AS t
        MATCH (source:Entity {id: t.source_entity_id})
        MATCH (target:Entity {id: t.target_entity_id})
        CALL apoc.merge.relationship(source, t.relation, {context: t.context}, {}, target) YIELD rel
        RETURN rel
        """

        with self.driver.session() as session:
            session.run(cypher_merge_entities, entities=[e.dict() for e in extraction.entities])
            if extraction.triples:
                session.run(cypher_merge_triples, triples=[t.dict() for t in extraction.triples])

    def fetch_2_hop_subgraph(self, node_ids: List[str], max_timeout_ms: int = 3000) -> Dict[str, Any]:
        """
        Phase 3: Cypher query to retrieve 2-hop context around resolved Qdrant entities.
        Includes strict timeouts as requested.
        """
        # Query traverses up to 2 hops, limits path length to avoid explosion
        query = f"""
        CALL apoc.cypher.runTimeOut(
            "MATCH path = (start:Entity)-[*1..2]-(end:Entity)
             WHERE start.id IN $node_ids
             RETURN path LIMIT 50",
            $max_timeout_ms,
            {{node_ids: $node_ids}}
        ) YIELD value
        RETURN value.path AS path
        """
        
        with self.driver.session() as session:
            result = session.run(query, node_ids=node_ids, max_timeout_ms=max_timeout_ms)
            paths = [record["path"] for record in result]
            
        # Serialize logic
        serialized_triples = []
        for path in paths:
            # Assuming 'path' is a Neo4j Path object; extracting nodes and rels
            for rel in path.relationships:
                start_node = rel.start_node
                end_node = rel.end_node
                rel_type = rel.type
                serialized_triples.append(f"{start_node['name']} -> {rel_type} -> {end_node['name']}")
                
        # Deduplicate
        serialized_triples = list(set(serialized_triples))
        
        # For caching layer: hash the subgraph
        subgraph_hash = hashlib.sha256("".join(sorted(serialized_triples)).encode()).hexdigest()
        
        return {
            "triples": serialized_triples,
            "hash": subgraph_hash,
            "query_executed": query
        }
